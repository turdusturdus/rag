
import ast
import json
import os
import re
import socket
import subprocess
import sys
import tarfile
import time
import traceback
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

import numpy as np
import torch
from datasets import load_from_disk
from minio import Minio
from tqdm.auto import tqdm
from transformers import (
    AutoTokenizer,
    DPRQuestionEncoderTokenizerFast,
    RagRetriever,
    RagSequenceForGeneration,
)


def env_str(name: str, default: str = "") -> str:
    value = os.environ.get(name)
    return value.strip() if isinstance(value, str) and value.strip() else default


def env_int(name: str, default: int) -> int:
    try:
        return int(env_str(name, str(default)))
    except Exception:
        return int(default)


def write_json_file(path: Path, payload: Dict[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return path


def read_jsonl(path: Path) -> Iterable[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def count_jsonl(path: Path) -> int:
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        return sum(1 for line in f if line.strip())


def write_jsonl(path: Path, rows: Iterable[Dict[str, Any]]) -> int:
    written = 0
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            written += 1
    return written


def log(message: str) -> None:
    line = f"[RAG-SEQUENCE-EVAL] {time.strftime('%Y-%m-%d %H:%M:%S', time.gmtime())} UTC | {message}"
    print(line, flush=True)
    with open(LOG_PATH, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def safe_extract_tar(tar_path: Path, target_dir: Path) -> None:
    target_dir = target_dir.resolve()
    with tarfile.open(tar_path, "r:gz") as tf:
        for member in tf.getmembers():
            member_path = (target_dir / member.name).resolve()
            if not str(member_path).startswith(str(target_dir)):
                raise RuntimeError(f"Niebezpieczna ścieżka w archiwum tar: {member.name}")
        tf.extractall(target_dir)


def first_file(root: Path, suffix: str) -> Optional[Path]:
    for path in root.rglob(f"*{suffix}"):
        if path.is_file():
            return path
    return None


def find_hf_dataset_dir(root: Path) -> Optional[Path]:
    preferred = root / "rag_retriever_artifacts" / "hf_dataset"
    if (preferred / "state.json").exists() or (preferred / "dataset_info.json").exists():
        return preferred
    for marker in list(root.rglob("state.json")) + list(root.rglob("dataset_info.json")):
        parent = marker.parent
        if any(parent.glob("*.arrow")) or (parent / "dataset_info.json").exists():
            return parent
    return None


def find_rag_model_dir(root: Path) -> Optional[Path]:
    preferred = root / "rag_sequence_model"
    if (preferred / "config.json").exists():
        return preferred
    for cfg in root.rglob("config.json"):
        parent = cfg.parent
        if (parent / "question_encoder").exists() or (parent / "generator").exists():
            return parent
    for cfg in root.rglob("config.json"):
        return cfg.parent
    return None


def value_at(values: Any, idx: int, default: Any = "") -> Any:
    try:
        return values[idx]
    except Exception:
        return default


def docs_from_doc_dict(doc_dict: Dict[str, Any], n_docs: int) -> List[Dict[str, str]]:
    rows: List[Dict[str, str]] = []
    ids = doc_dict.get("id", [])
    titles = doc_dict.get("title", [])
    texts = doc_dict.get("text", [])
    wikipedia_ids = doc_dict.get("wikipedia_id", [])
    for i in range(n_docs):
        pid = str(value_at(ids, i, "") or "").strip()
        title = str(value_at(titles, i, "") or "").strip()
        text = str(value_at(texts, i, "") or "").strip()
        wid = str(value_at(wikipedia_ids, i, "") or "").strip()
        if not wid and pid:
            wid = pid.split("_", 1)[0]
        rows.append({"id": pid, "title": title, "text": text, "wikipedia_id": wid})
    return rows


def provenance_from_docs(docs: List[Dict[str, str]], limit: int) -> List[Dict[str, str]]:
    seen = set()
    provenance = []
    for doc in docs:
        wid = str(doc.get("wikipedia_id") or "").strip()
        if not wid or wid in seen:
            continue
        seen.add(wid)
        provenance.append({"wikipedia_id": wid})
        if len(provenance) >= limit:
            break
    return provenance


def extract_metrics_from_stdout(text: str) -> Dict[str, Any]:
    text = (text or "").strip()
    if not text:
        return {}
    try:
        obj = ast.literal_eval(text)
        if isinstance(obj, dict):
            return obj
    except Exception:
        pass
    m = re.match(r"^OrderedDict\((.*)\)$", text, flags=re.DOTALL)
    if m:
        try:
            items = ast.literal_eval(m.group(1))
            return dict(items)
        except Exception:
            pass
    pairs = re.findall(r"\('([^']+)',\s*([0-9.eE+-]+)\)", text)
    if pairs:
        return {key: float(value) for key, value in pairs}
    return {}


def run_cmd(cmd: List[str], *, cwd: Optional[Path] = None) -> Dict[str, Any]:
    started = time.time()
    proc = subprocess.run(
        [str(x) for x in cmd],
        cwd=str(cwd) if cwd is not None else None,
        capture_output=True,
        text=True,
    )
    out = {
        "cmd": " ".join(str(x) for x in cmd),
        "returncode": proc.returncode,
        "elapsed_s": round(time.time() - started, 2),
        "stdout": proc.stdout[-20000:],
        "stderr": proc.stderr[-20000:],
    }
    with open(LOG_PATH, "a", encoding="utf-8") as logf:
        logf.write("\n$ " + out["cmd"] + "\n")
        if proc.stdout:
            logf.write(proc.stdout + "\n")
        if proc.stderr:
            logf.write("[stderr]\n" + proc.stderr + "\n")
    return out


def upload_file(client: Minio, bucket_name: str, local_path: Path, object_name: str, content_type: str) -> Dict[str, Any]:
    stat = client.fput_object(bucket_name, object_name, str(local_path), content_type=content_type)
    return {
        "object_name": object_name,
        "etag": getattr(stat, "etag", None),
        "size_bytes": int(local_path.stat().st_size),
    }


def upload_status(stage: str, payload: Dict[str, Any]) -> None:
    tmp = OUTPUT_DIR / f"__status_{stage}.json"
    write_json_file(tmp, payload)
    object_name = f"{MINIO_OUTPUT_PREFIX}/status/{stage}.json"
    try:
        meta = upload_file(client, MINIO_BUCKET, tmp, object_name, "application/json")
        result["minio"]["status_uploads"].append({"stage": stage, "ok": True, **meta})
    except Exception as exc:
        result["minio"]["status_uploads"].append(
            {"stage": stage, "ok": False, "object_name": object_name, "error": repr(exc)}
        )


def download_object(object_name: str, local_path: Path, compressed: bool = False) -> None:
    local_path.parent.mkdir(parents=True, exist_ok=True)
    client.fget_object(MINIO_BUCKET, object_name, str(local_path))
    result["minio"]["downloads"].append(
        {
            "object_name": object_name,
            "local_path": str(local_path),
            "size_bytes": int(local_path.stat().st_size),
            "compressed": bool(compressed),
        }
    )


TOKEN = env_str("RAG_SEQUENCE_EVAL_TOKEN")
INSTANCE_LABEL = env_str("INSTANCE_LABEL")
CONTAINER_IMAGE = env_str("CONTAINER_IMAGE")

RESULT_PATH = Path(env_str("RESULT_PATH", "/workspace/rag_sequence_eval_result.json"))
STATUS_PATH = Path(env_str("STATUS_PATH", "/workspace/rag_sequence_eval_status.txt"))

MINIO_ENDPOINT = env_str("MINIO_ENDPOINT")
MINIO_ACCESS_KEY = env_str("MINIO_ACCESS_KEY")
MINIO_SECRET_KEY = env_str("MINIO_SECRET_KEY")
MINIO_BUCKET = env_str("MINIO_BUCKET")
MINIO_INPUT_PREFIX = env_str("MINIO_INPUT_PREFIX").rstrip("/")
MINIO_OUTPUT_PREFIX = env_str("MINIO_OUTPUT_PREFIX").rstrip("/")

RETRIEVER_ARCHIVE_OBJECT = env_str("RETRIEVER_ARCHIVE_OBJECT")
RAG_MODEL_ARCHIVE_OBJECT = env_str("RAG_MODEL_ARCHIVE_OBJECT")
DPR_QUESTION_MODEL = env_str("DPR_QUESTION_MODEL", "facebook/dpr-question_encoder-single-nq-base")
RAG_RETRIEVER_BASE_MODEL = env_str("RAG_RETRIEVER_BASE_MODEL", "facebook/rag-sequence-nq")

N_DOCS = env_int("RAG_SEQUENCE_EVAL_N_DOCS", 5)
K_PAGES = env_int("RAG_SEQUENCE_EVAL_K_PAGES", 100)
MAX_QUERY_LENGTH = env_int("RAG_SEQUENCE_EVAL_MAX_QUERY_LENGTH", 128)
MAX_NEW_TOKENS = env_int("RAG_SEQUENCE_EVAL_MAX_NEW_TOKENS", 32)
NUM_BEAMS = env_int("RAG_SEQUENCE_EVAL_NUM_BEAMS", 4)
NO_REPEAT_NGRAM = env_int("RAG_SEQUENCE_EVAL_NO_REPEAT_NGRAM", 3)
BATCH_SIZE = env_int("RAG_SEQUENCE_EVAL_BATCH_SIZE", 4)
KS_FOR_EVAL = env_str("RAG_SEQUENCE_EVAL_KS_VALUES", "1,20,100")
MAX_TEST_SAMPLES = env_int("RAG_SEQUENCE_EVAL_MAX_TEST_SAMPLES", 0)

WORKDIR = Path("/workspace/rag_sequence_eval_job")
INPUT_DIR = WORKDIR / "input"
OUTPUT_DIR = WORKDIR / "output"
RETRIEVER_DIR = WORKDIR / "retriever"
RAG_MODEL_DIR_ROOT = WORKDIR / "rag_model"

for path in [INPUT_DIR, OUTPUT_DIR, RETRIEVER_DIR, RAG_MODEL_DIR_ROOT]:
    path.mkdir(parents=True, exist_ok=True)

TEST_PATH = INPUT_DIR / "test.jsonl"
RETRIEVER_ARCHIVE_PATH = INPUT_DIR / "rag_retriever_artifacts.tar.gz"
RAG_MODEL_ARCHIVE_PATH = INPUT_DIR / "rag_sequence_model.tar.gz"

PREDICTIONS_PATH = OUTPUT_DIR / "rag_sequence.test.jsonl"
DOWNSTREAM_METRICS_PATH = OUTPUT_DIR / "rag_sequence.test.downstream.metrics.txt"
RETRIEVAL_METRICS_PATH = OUTPUT_DIR / "rag_sequence.test.retrieval.metrics.txt"
LOG_PATH = OUTPUT_DIR / "rag_sequence_eval.log"

client = Minio(
    MINIO_ENDPOINT,
    access_key=MINIO_ACCESS_KEY,
    secret_key=MINIO_SECRET_KEY,
    secure=False,
)

result: Dict[str, Any] = {
    "test": "rag-sequence-kilt-eval",
    "ok": False,
    "token": TOKEN,
    "instance_label": INSTANCE_LABEL,
    "container_image": CONTAINER_IMAGE,
    "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    "hostname": socket.gethostname(),
    "gpu": {},
    "models": {
        "rag_sequence_archive_object": RAG_MODEL_ARCHIVE_OBJECT,
        "retriever_archive_object": RETRIEVER_ARCHIVE_OBJECT,
        "dpr_question": DPR_QUESTION_MODEL,
        "rag_retriever_base": RAG_RETRIEVER_BASE_MODEL,
    },
    "minio": {
        "endpoint": MINIO_ENDPOINT,
        "bucket": MINIO_BUCKET,
        "input_prefix": MINIO_INPUT_PREFIX,
        "output_prefix": MINIO_OUTPUT_PREFIX,
        "downloads": [],
        "uploads": [],
        "status_uploads": [],
        "all_uploads_ok": False,
    },
    "retriever": {},
    "model_load": {},
    "generation": {},
    "metrics": {
        "downstream": {},
        "retrieval": {},
    },
    "commands": {},
    "timings_s": {},
}


def persist_result() -> None:
    write_json_file(RESULT_PATH, result)


try:
    STATUS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULT_PATH.parent.mkdir(parents=True, exist_ok=True)
    STATUS_PATH.write_text("RUNNING\n", encoding="utf-8")

    log("start")
    upload_status("started", {"phase": "started", "token": TOKEN, "hostname": socket.gethostname()})

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    result["gpu"] = {
        "cuda_available": torch.cuda.is_available(),
        "device": str(device),
        "device_count": int(torch.cuda.device_count()) if torch.cuda.is_available() else 0,
        "device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "torch_version": getattr(torch, "__version__", None),
        "torch_cuda_version": getattr(torch.version, "cuda", None),
    }
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA nie jest dostępna w kontenerze inferencyjnym.")

    x = torch.randn(32, 32, device=device)
    result["gpu"]["smoke_test"] = {"ok": True, "value": float((x @ x.T).mean().item())}
    upload_status("gpu-smoke-ok", {"phase": "gpu-smoke-ok", "token": TOKEN, "device_name": result["gpu"].get("device_name")})

    log("download inputs and model artifacts")
    download_object(f"{MINIO_INPUT_PREFIX}/test.jsonl", TEST_PATH)
    download_object(RETRIEVER_ARCHIVE_OBJECT, RETRIEVER_ARCHIVE_PATH, compressed=True)
    download_object(RAG_MODEL_ARCHIVE_OBJECT, RAG_MODEL_ARCHIVE_PATH, compressed=True)

    upload_status("downloaded-inputs", {"phase": "downloaded-inputs", "token": TOKEN, "downloads": len(result["minio"]["downloads"])})

    log("extract artifacts")
    safe_extract_tar(RETRIEVER_ARCHIVE_PATH, RETRIEVER_DIR)
    safe_extract_tar(RAG_MODEL_ARCHIVE_PATH, RAG_MODEL_DIR_ROOT)

    hf_dataset_dir = find_hf_dataset_dir(RETRIEVER_DIR)
    faiss_index_path = first_file(RETRIEVER_DIR, ".faiss")
    rag_model_dir = find_rag_model_dir(RAG_MODEL_DIR_ROOT)

    if not hf_dataset_dir or not faiss_index_path:
        raise FileNotFoundError(f"Brak hf_dataset albo indeksu FAISS: dataset={hf_dataset_dir}, faiss={faiss_index_path}")
    if not rag_model_dir:
        raise FileNotFoundError("Brak katalogu modelu RAG-Sequence w archiwum z sekcji 3.3.")

    log("load fixed RagRetriever")
    t_retriever = time.time()
    indexed_dataset = load_from_disk(str(hf_dataset_dir))
    indexed_dataset.load_faiss_index("embeddings", str(faiss_index_path))
    retriever = RagRetriever.from_pretrained(
        RAG_RETRIEVER_BASE_MODEL,
        index_name="custom",
        indexed_dataset=indexed_dataset,
    )
    retriever.config.n_docs = N_DOCS
    retriever.init_retrieval()
    result["timings_s"]["load_retriever"] = round(time.time() - t_retriever, 2)
    result["retriever"] = {
        "loaded_ok": True,
        "hf_dataset_dir": str(hf_dataset_dir),
        "faiss_index_path": str(faiss_index_path),
        "dataset_num_rows": int(indexed_dataset.num_rows),
        "faiss_ntotal": int(indexed_dataset.get_index("embeddings").faiss_index.ntotal),
        "n_docs_for_generation": N_DOCS,
        "k_pages_for_provenance": K_PAGES,
    }

    log("load fine-tuned RagSequenceForGeneration")
    t_model = time.time()
    model = RagSequenceForGeneration.from_pretrained(str(rag_model_dir), retriever=retriever).to(device).eval()
    try:
        model.config.use_cache = False
    except Exception:
        pass

    question_tokenizer_dir = rag_model_dir / "question_encoder_tokenizer"
    generator_tokenizer_dir = rag_model_dir / "generator_tokenizer"

    if question_tokenizer_dir.exists():
        question_tokenizer = DPRQuestionEncoderTokenizerFast.from_pretrained(str(question_tokenizer_dir))
    else:
        question_tokenizer = DPRQuestionEncoderTokenizerFast.from_pretrained(DPR_QUESTION_MODEL)

    if generator_tokenizer_dir.exists():
        generator_tokenizer = AutoTokenizer.from_pretrained(str(generator_tokenizer_dir))
    else:
        generator_tokenizer = AutoTokenizer.from_pretrained(str(rag_model_dir))

    rag_module = getattr(model, "rag", model)
    question_encoder = getattr(rag_module, "question_encoder", None)
    if question_encoder is None:
        raise RuntimeError("Nie udało się uzyskać question_encoder z RagSequenceForGeneration.")
    question_encoder = question_encoder.to(device).eval()

    result["timings_s"]["load_model"] = round(time.time() - t_model, 2)
    result["model_load"] = {
        "loaded_ok": True,
        "rag_model_dir": str(rag_model_dir),
        "question_tokenizer_dir": str(question_tokenizer_dir) if question_tokenizer_dir.exists() else None,
        "generator_tokenizer_dir": str(generator_tokenizer_dir) if generator_tokenizer_dir.exists() else None,
        "class": "transformers.RagSequenceForGeneration",
    }

    upload_status("model-loaded", {"phase": "model-loaded", "token": TOKEN})

    log("generate KILT predictions")
    t_gen = time.time()
    total_rows = count_jsonl(TEST_PATH)
    predictions: List[Dict[str, Any]] = []
    preview: List[Dict[str, Any]] = []
    batch_rows: List[Dict[str, str]] = []

    def flush_batch() -> None:
        if not batch_rows:
            return

        questions = [row["input"] for row in batch_rows]

        q_inputs = question_tokenizer(
            questions,
            truncation=True,
            padding=True,
            max_length=MAX_QUERY_LENGTH,
            return_tensors="pt",
        )
        q_inputs = {key: value.to(device) for key, value in q_inputs.items()}

        with torch.no_grad():
            q_embeds = question_encoder(**q_inputs).pooler_output.detach().cpu().numpy().astype("float32")

        _doc_embeds, _doc_ids, doc_dicts = retriever.retrieve(
            q_embeds,
            n_docs=max(N_DOCS, min(K_PAGES, 100)),
        )

        with torch.no_grad():
            generated_ids = model.generate(
                input_ids=q_inputs["input_ids"],
                attention_mask=q_inputs.get("attention_mask"),
                n_docs=N_DOCS,
                max_new_tokens=MAX_NEW_TOKENS,
                num_beams=NUM_BEAMS,
                no_repeat_ngram_size=NO_REPEAT_NGRAM,
                num_return_sequences=1,
            )

        answers = generator_tokenizer.batch_decode(
            generated_ids,
            skip_special_tokens=True,
        )

        for row, answer, doc_dict in zip(batch_rows, answers, doc_dicts):
            docs = docs_from_doc_dict(doc_dict, n_docs=max(N_DOCS, min(K_PAGES, 100)))
            provenance = provenance_from_docs(docs, limit=K_PAGES)
            answer = str(answer or "").strip()

            pred = {
                "id": row["id"],
                "input": row["input"],
                "output": [
                    {
                        "answer": answer,
                        "provenance": provenance,
                    }
                ],
            }
            predictions.append(pred)

            if len(preview) < 5:
                preview.append(
                    {
                        "id": row["id"],
                        "input": row["input"],
                        "answer": answer,
                        "provenance_preview": provenance[:5],
                    }
                )

        batch_rows.clear()

    seen = 0
    for ex in tqdm(read_jsonl(TEST_PATH), total=total_rows, desc="RAG-Sequence test generation", unit="q"):
        qid = str(ex.get("id") or "").strip()
        question = str(ex.get("input") or "").strip()
        if not qid or not question:
            continue

        batch_rows.append({"id": qid, "input": question})
        seen += 1

        if len(batch_rows) >= BATCH_SIZE:
            flush_batch()

        if MAX_TEST_SAMPLES > 0 and seen >= MAX_TEST_SAMPLES:
            break

    flush_batch()

    predictions_written = write_jsonl(PREDICTIONS_PATH, predictions)
    result["generation"] = {
        "predictions_path": str(PREDICTIONS_PATH),
        "predictions_written": predictions_written,
        "test_rows_total": total_rows,
        "max_test_samples": MAX_TEST_SAMPLES,
        "batch_size": BATCH_SIZE,
        "n_docs": N_DOCS,
        "k_pages": K_PAGES,
        "max_query_length": MAX_QUERY_LENGTH,
        "max_new_tokens": MAX_NEW_TOKENS,
        "num_beams": NUM_BEAMS,
        "no_repeat_ngram_size": NO_REPEAT_NGRAM,
        "preview": preview,
    }
    result["timings_s"]["generation"] = round(time.time() - t_gen, 2)

    if predictions_written <= 0:
        raise RuntimeError("Nie zapisano żadnych predykcji KILT.")

    upload_status("predictions-written", {"phase": "predictions-written", "token": TOKEN, "predictions_written": predictions_written})

    log("run KILT downstream evaluation")
    downstream_cmd = [
        sys.executable,
        "/opt/KILT/kilt/eval_downstream.py",
        str(PREDICTIONS_PATH),
        str(TEST_PATH),
    ]
    downstream_res = run_cmd(downstream_cmd, cwd=WORKDIR)
    result["commands"]["eval_downstream"] = {
        "cmd": downstream_res["cmd"],
        "returncode": downstream_res["returncode"],
        "elapsed_s": downstream_res["elapsed_s"],
        "stdout_tail": downstream_res.get("stdout", "")[-4000:],
        "stderr_tail": downstream_res.get("stderr", "")[-4000:],
    }
    if downstream_res["returncode"] != 0:
        raise RuntimeError(f"kilt.eval_downstream zakończył się kodem {downstream_res['returncode']}")

    DOWNSTREAM_METRICS_PATH.write_text(downstream_res["stdout"], encoding="utf-8")
    result["metrics"]["downstream"] = extract_metrics_from_stdout(downstream_res["stdout"])

    log("run KILT retrieval evaluation")
    retrieval_cmd = [
        sys.executable,
        "/opt/KILT/kilt/eval_retrieval.py",
        str(PREDICTIONS_PATH),
        str(TEST_PATH),
        "--ks",
        KS_FOR_EVAL,
    ]
    retrieval_res = run_cmd(retrieval_cmd, cwd=WORKDIR)
    result["commands"]["eval_retrieval"] = {
        "cmd": retrieval_res["cmd"],
        "returncode": retrieval_res["returncode"],
        "elapsed_s": retrieval_res["elapsed_s"],
        "stdout_tail": retrieval_res.get("stdout", "")[-4000:],
        "stderr_tail": retrieval_res.get("stderr", "")[-4000:],
    }
    if retrieval_res["returncode"] != 0:
        raise RuntimeError(f"kilt.eval_retrieval zakończył się kodem {retrieval_res['returncode']}")

    RETRIEVAL_METRICS_PATH.write_text(retrieval_res["stdout"], encoding="utf-8")
    result["metrics"]["retrieval"] = extract_metrics_from_stdout(retrieval_res["stdout"])

    result["ok"] = True
    STATUS_PATH.write_text("OK\n", encoding="utf-8")
    persist_result()

    upload_status("uploading-artifacts", {"phase": "uploading-artifacts", "token": TOKEN})

    log("upload artifacts to MinIO")
    uploads = []
    uploads.append(upload_file(client, MINIO_BUCKET, PREDICTIONS_PATH, f"{MINIO_OUTPUT_PREFIX}/predictions/rag_sequence.test.jsonl", "application/json"))
    uploads.append(upload_file(client, MINIO_BUCKET, DOWNSTREAM_METRICS_PATH, f"{MINIO_OUTPUT_PREFIX}/metrics/rag_sequence.test.downstream.metrics.txt", "text/plain"))
    uploads.append(upload_file(client, MINIO_BUCKET, RETRIEVAL_METRICS_PATH, f"{MINIO_OUTPUT_PREFIX}/metrics/rag_sequence.test.retrieval.metrics.txt", "text/plain"))
    uploads.append(upload_file(client, MINIO_BUCKET, LOG_PATH, f"{MINIO_OUTPUT_PREFIX}/logs/rag_sequence_eval.log", "text/plain"))
    uploads.append(upload_file(client, MINIO_BUCKET, RESULT_PATH, f"{MINIO_OUTPUT_PREFIX}/reports/rag_sequence_eval_result.json", "application/json"))

    result["minio"]["uploads"] = uploads
    result["minio"]["all_uploads_ok"] = True
    persist_result()

    upload_file(client, MINIO_BUCKET, RESULT_PATH, f"{MINIO_OUTPUT_PREFIX}/reports/rag_sequence_eval_result.json", "application/json")

    upload_status(
        "finished",
        {
            "phase": "finished",
            "ok": True,
            "token": TOKEN,
            "predictions_written": predictions_written,
            "downstream_metric_keys": sorted(result["metrics"]["downstream"].keys()),
            "retrieval_metric_keys": sorted(result["metrics"]["retrieval"].keys()),
        },
    )
    log("done")

except Exception as exc:
    result["ok"] = False
    result["error"] = repr(exc)
    result["traceback"] = traceback.format_exc()

    try:
        persist_result()
    except Exception:
        pass

    try:
        STATUS_PATH.parent.mkdir(parents=True, exist_ok=True)
        STATUS_PATH.write_text("ERROR\n", encoding="utf-8")
    except Exception:
        pass

    try:
        upload_status("error", {"phase": "error", "token": TOKEN, "error": repr(exc)})
    except Exception:
        pass

    try:
        upload_file(client, MINIO_BUCKET, RESULT_PATH, f"{MINIO_OUTPUT_PREFIX}/reports/rag_sequence_eval_result.json", "application/json")
    except Exception:
        pass

    try:
        if LOG_PATH.exists():
            upload_file(client, MINIO_BUCKET, LOG_PATH, f"{MINIO_OUTPUT_PREFIX}/logs/rag_sequence_eval.log", "text/plain")
    except Exception:
        pass

    raise
