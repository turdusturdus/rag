
import gzip
import inspect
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
from typing import Any, Dict, List, Tuple

import faiss
import torch
import torch.nn.functional as F
from datasets import load_dataset
from minio import Minio
from tqdm.auto import tqdm
from transformers import (
    AutoModelForSeq2SeqLM,
    AutoTokenizer,
    DPRQuestionEncoder,
    DataCollatorForSeq2Seq,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
)


def env_str(name: str, default: str = "") -> str:
    value = os.environ.get(name)
    return value.strip() if isinstance(value, str) and value.strip() else default


def env_int(name: str, default: int) -> int:
    try:
        return int(env_str(name, str(default)))
    except Exception:
        return int(default)


def env_float(name: str, default: float) -> float:
    try:
        return float(env_str(name, str(default)))
    except Exception:
        return float(default)


def env_bool(name: str, default: bool = False) -> bool:
    raw = env_str(name, "true" if default else "false").lower()
    return raw in {"1", "true", "yes", "y", "on"}


def open_text_auto(path: Path):
    if str(path).lower().endswith(".gz"):
        return gzip.open(path, "rt", encoding="utf-8", errors="replace")
    return open(path, "r", encoding="utf-8", errors="replace")


def read_jsonl(path: Path):
    with open_text_auto(path) as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def count_lines(path: Path) -> int:
    with open_text_auto(path) as f:
        return sum(1 for line in f if line.strip())


def write_json_file(path: Path, payload: dict) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return path


def write_jsonl(path: Path, rows) -> int:
    written = 0
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            written += 1
    return written


def find_first(root: Path, filename: str):
    for cand in root.rglob(filename):
        if cand.is_file():
            return cand
    return None


def extract_gold_answers(ex: Dict[str, Any]) -> List[str]:
    answers: List[str] = []
    for out in ex.get("output", []) or []:
        a = out.get("answer")
        if a is None:
            continue
        if isinstance(a, str) and a.strip():
            answers.append(a.strip())
        elif isinstance(a, list):
            for x in a:
                if isinstance(x, str) and x.strip():
                    answers.append(x.strip())

    seen = set()
    uniq = []
    for a in answers:
        key = a.lower()
        if key not in seen:
            seen.add(key)
            uniq.append(a)
    return uniq


def extract_metrics_from_stdout(text: str) -> dict:
    import ast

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


def run_cmd(cmd, *, env=None, cwd=None, log_path=None):
    started = time.time()
    proc = subprocess.run(
        [str(x) for x in cmd],
        cwd=str(cwd) if cwd is not None else None,
        env=env,
        capture_output=True,
        text=True,
    )
    result = {
        "cmd": " ".join(str(x) for x in cmd),
        "returncode": proc.returncode,
        "elapsed_s": round(time.time() - started, 2),
        "stdout": proc.stdout[-20000:],
        "stderr": proc.stderr[-20000:],
    }
    if log_path is not None:
        with open(log_path, "a", encoding="utf-8") as logf:
            logf.write("\n$ " + result["cmd"] + "\n")
            if proc.stdout:
                logf.write(proc.stdout + "\n")
            if proc.stderr:
                logf.write("[stderr]\n" + proc.stderr + "\n")
    return result


def step(msg: str, log_path: Path):
    stamp = time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime())
    line = f"[BART-TRAIN] {stamp} UTC | {msg}"
    print(line, flush=True)
    with open(log_path, "a", encoding="utf-8") as logf:
        logf.write(line + "\n")


def upload_file(client: Minio, bucket_name: str, local_path: Path, object_name: str, content_type: str):
    stat = client.fput_object(bucket_name, object_name, str(local_path), content_type=content_type)
    return {
        "object_name": object_name,
        "etag": getattr(stat, "etag", None),
        "version_id": getattr(stat, "version_id", None),
        "size_bytes": int(local_path.stat().st_size),
    }


def upload_json_status_safe(client: Minio, bucket_name: str, output_prefix: str, output_dir: Path, stage: str, payload: dict, result: dict):
    tmp = output_dir / f"__status_{stage}.json"
    write_json_file(tmp, payload)
    object_name = f"{output_prefix}/status/{stage}.json"
    try:
        meta = upload_file(client, bucket_name, tmp, object_name, "application/json")
        result["minio"]["status_uploads"].append({"stage": stage, "ok": True, **meta})
    except Exception as e:
        result["minio"]["status_uploads"].append({"stage": stage, "ok": False, "object_name": object_name, "error": repr(e)})


def gpu_smoke_test(device: torch.device):
    x = torch.randn(64, 64, device=device)
    y = x @ x.T
    return {"ok": True, "value": float(y.mean().item())}


def build_concat_input(question: str, passages: List[Tuple[str, str]], sep: str) -> str:
    parts = [question]
    for title, text in passages:
        if title:
            parts.append(f"{title}: {text}")
        else:
            parts.append(text)
    return f" {sep} ".join(parts)


def freeze_encoder(model) -> None:
    enc = getattr(model, "model", None)
    if enc is None:
        return
    enc = getattr(enc, "encoder", None)
    if enc is None:
        return
    for p in enc.parameters():
        p.requires_grad = False


def freeze_embeddings(model) -> None:
    m = getattr(model, "model", None)
    if m is None:
        return
    for emb_name in ["shared", "encoder", "decoder"]:
        obj = getattr(m, emb_name, None)
        if obj is None:
            continue
        if hasattr(obj, "embed_tokens"):
            for p in obj.embed_tokens.parameters():
                p.requires_grad = False
        elif hasattr(obj, "weight"):
            obj.weight.requires_grad = False


def _filter_kwargs_for_callable(callable_obj, kwargs: Dict[str, Any]) -> Dict[str, Any]:
    sig = inspect.signature(callable_obj)
    allowed = set(sig.parameters.keys())
    return {k: v for k, v in kwargs.items() if k in allowed}


def tar_directory(src_dir: Path, out_tar_gz: Path) -> Path:
    with tarfile.open(out_tar_gz, "w:gz") as tf:
        tf.add(src_dir, arcname=src_dir.name)
    return out_tar_gz


TOKEN = env_str("BART_TRAIN_TEST_TOKEN")
INSTANCE_LABEL = env_str("INSTANCE_LABEL")
CONTAINER_IMAGE = env_str("CONTAINER_IMAGE")
RESULT_PATH = Path(env_str("RESULT_PATH", "/workspace/bart_train_probe_result.json"))
STATUS_PATH = Path(env_str("STATUS_PATH", "/workspace/bart_train_probe_status.txt"))

MINIO_ENDPOINT = env_str("MINIO_ENDPOINT")
MINIO_ACCESS_KEY = env_str("MINIO_ACCESS_KEY")
MINIO_SECRET_KEY = env_str("MINIO_SECRET_KEY")
MINIO_BUCKET = env_str("MINIO_BUCKET")
MINIO_INPUT_PREFIX = env_str("MINIO_INPUT_PREFIX").rstrip("/")
MINIO_OUTPUT_PREFIX = env_str("MINIO_OUTPUT_PREFIX").rstrip("/")
DPR_INDEX_OBJECT = env_str("DPR_INDEX_OBJECT")

BART_MODEL_ID = env_str("BART_MODEL_ID", "facebook/bart-base")
DPR_QUESTION_MODEL = env_str("DPR_QUESTION_MODEL")

K_PASSAGES = env_int("BART_K_PASSAGES", 3)
K_PAGES = env_int("BART_K_PAGES", 100)
MAX_INPUT_LEN = env_int("BART_MAX_INPUT_LEN", 1024)
MAX_NEW_TOKENS = env_int("BART_MAX_NEW_TOKENS", 24)
NUM_BEAMS = env_int("BART_NUM_BEAMS", 4)
NO_REPEAT_NGRAM = env_int("BART_NO_REPEAT_NGRAM", 3)
QUERY_BATCH_SIZE = env_int("BART_QUERY_BATCH_SIZE", 16)
MAX_QUERY_LENGTH = env_int("BART_MAX_QUERY_LENGTH", 128)
MAX_SOURCE_LEN = env_int("BART_MAX_SOURCE_LEN", 512)
MAX_TARGET_LEN = env_int("BART_MAX_TARGET_LEN", 64)
KS_FOR_EVAL = env_str("BART_KS_VALUES", "1,20,100")

TRAIN_EPOCHS = env_float("BART_TRAIN_EPOCHS", 1.0)
TRAIN_LR = env_float("BART_TRAIN_LR", 5e-5)
TRAIN_WARMUP_RATIO = env_float("BART_TRAIN_WARMUP_RATIO", 0.1)
TRAIN_WEIGHT_DECAY = env_float("BART_TRAIN_WEIGHT_DECAY", 0.01)
TRAIN_BATCH_SIZE = env_int("BART_TRAIN_PER_DEVICE_TRAIN_BATCH_SIZE", 2)
EVAL_BATCH_SIZE = env_int("BART_TRAIN_PER_DEVICE_EVAL_BATCH_SIZE", 2)
GRAD_ACCUM = env_int("BART_TRAIN_GRAD_ACCUM", 8)
TRAIN_SEED = env_int("BART_TRAIN_SEED", 42)
TRAIN_FP16 = env_bool("BART_TRAIN_FP16", False)
TRAIN_BF16 = env_bool("BART_TRAIN_BF16", True)
TRAIN_SAVE_STEPS = env_int("BART_TRAIN_SAVE_STEPS", 1000)
TRAIN_EVAL_STEPS = env_int("BART_TRAIN_EVAL_STEPS", 1000)
TRAIN_LOGGING_STEPS = env_int("BART_TRAIN_LOGGING_STEPS", 50)
TRAIN_SAVE_TOTAL_LIMIT = env_int("BART_TRAIN_SAVE_TOTAL_LIMIT", 2)
TRAIN_FREEZE_ENCODER = env_bool("BART_TRAIN_FREEZE_ENCODER", False)
TRAIN_FREEZE_EMBEDDINGS = env_bool("BART_TRAIN_FREEZE_EMBEDDINGS", False)
TRAIN_MAX_TRAIN_SAMPLES = env_int("BART_TRAIN_MAX_TRAIN_SAMPLES", 0)
TRAIN_MAX_VALID_SAMPLES = env_int("BART_TRAIN_MAX_VALID_SAMPLES", 0)

WORKDIR = Path("/workspace/bart_train_job")
INPUT_DIR = WORKDIR / "input"
OUTPUT_DIR = WORKDIR / "output"
INDEX_UNPACK_DIR = WORKDIR / "index_unpack"
DATASET_DIR = WORKDIR / "retrieved_seq2seq"
MODEL_DIR = WORKDIR / "trained_model"

PREDICTIONS_PATH = OUTPUT_DIR / "bart_train.test.jsonl"
DOWNSTREAM_METRICS_PATH = OUTPUT_DIR / "bart_train.test.downstream.metrics.txt"
RETRIEVAL_METRICS_PATH = OUTPUT_DIR / "bart_train.test.retrieval.metrics.txt"
TRAIN_DATASET_PATH = DATASET_DIR / "train.retrieved.jsonl"
VALID_DATASET_PATH = DATASET_DIR / "dev.retrieved.jsonl"
MODEL_ARCHIVE_PATH = OUTPUT_DIR / "bart_train.model.tar.gz"
LOG_PATH = OUTPUT_DIR / "bart_train_probe.log"

for path in [WORKDIR, INPUT_DIR, OUTPUT_DIR, INDEX_UNPACK_DIR, DATASET_DIR, MODEL_DIR]:
    path.mkdir(parents=True, exist_ok=True)

client = Minio(
    MINIO_ENDPOINT,
    access_key=MINIO_ACCESS_KEY,
    secret_key=MINIO_SECRET_KEY,
    secure=False,
)

result = {
    "test": "bart-train-kilt",
    "ok": False,
    "token": TOKEN,
    "instance_label": INSTANCE_LABEL,
    "container_image": CONTAINER_IMAGE,
    "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    "hostname": socket.gethostname(),
    "gpu": {},
    "models": {
        "bart": BART_MODEL_ID,
        "dpr_question": DPR_QUESTION_MODEL,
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
    "dataset_build": {},
    "training": {},
    "generation": {},
    "dpr_index": {},
    "metrics": {
        "downstream": {},
        "retrieval": {},
    },
    "commands": {},
    "timings_s": {},
}


def persist_result():
    write_json_file(RESULT_PATH, result)


def download_required_object(client: Minio, object_name: str, local_path: Path, *, compressed: bool = False):
    client.fget_object(MINIO_BUCKET, object_name, str(local_path))
    result["minio"]["downloads"].append(
        {
            "object_name": object_name,
            "local_path": str(local_path),
            "size_bytes": int(local_path.stat().st_size),
            "compressed": bool(compressed),
        }
    )


try:
    with open(LOG_PATH, "a", encoding="utf-8") as logf:
        logf.write(f"BART train probe started: {time.strftime('%Y-%m-%d %H:%M:%S', time.gmtime())} UTC\n")

    STATUS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULT_PATH.parent.mkdir(parents=True, exist_ok=True)
    STATUS_PATH.write_text("RUNNING\n", encoding="utf-8")

    step("start", LOG_PATH)
    upload_json_status_safe(
        client,
        MINIO_BUCKET,
        MINIO_OUTPUT_PREFIX,
        OUTPUT_DIR,
        "started",
        {
            "phase": "started",
            "token": TOKEN,
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "hostname": socket.gethostname(),
        },
        result,
    )

    nvidia_smi = run_cmd(["bash", "-lc", "nvidia-smi || true"], log_path=LOG_PATH)
    result["commands"]["nvidia_smi"] = {
        "cmd": nvidia_smi["cmd"],
        "returncode": nvidia_smi["returncode"],
        "stdout_tail": nvidia_smi.get("stdout", "")[-4000:],
        "stderr_tail": nvidia_smi.get("stderr", "")[-4000:],
    }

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
        raise RuntimeError(
            "CUDA nie jest dostępna w kontenerze. "
            f"torch.version.cuda={getattr(torch.version, 'cuda', None)!r}"
        )

    result["gpu"]["smoke_test"] = gpu_smoke_test(device)
    upload_json_status_safe(
        client,
        MINIO_BUCKET,
        MINIO_OUTPUT_PREFIX,
        OUTPUT_DIR,
        "gpu-smoke-ok",
        {
            "phase": "gpu-smoke-ok",
            "token": TOKEN,
            "device_name": result["gpu"].get("device_name"),
            "torch_version": result["gpu"].get("torch_version"),
        },
        result,
    )

    passages_candidates = [
        ("passages.jsonl.gz", INPUT_DIR / "passages.jsonl.gz", True),
        ("passages.jsonl", INPUT_DIR / "passages.jsonl", False),
    ]
    passages_path = None
    passages_download_errors = []
    for object_basename, local_path, is_gzip in passages_candidates:
        object_name = f"{MINIO_INPUT_PREFIX}/{object_basename}"
        try:
            step(f"download {object_name}", LOG_PATH)
            download_required_object(client, object_name, local_path, compressed=is_gzip)
            passages_path = local_path
            break
        except Exception as e:
            passages_download_errors.append({"object_name": object_name, "error": repr(e)})

    if passages_path is None:
        raise FileNotFoundError(
            f"Nie udało się pobrać passages.jsonl ani passages.jsonl.gz z prefixu {MINIO_INPUT_PREFIX}: "
            f"{passages_download_errors}"
        )

    train_path = INPUT_DIR / "train.jsonl"
    dev_path = INPUT_DIR / "dev.jsonl"
    test_path = INPUT_DIR / "test.jsonl"
    download_required_object(client, f"{MINIO_INPUT_PREFIX}/train.jsonl", train_path)
    download_required_object(client, f"{MINIO_INPUT_PREFIX}/dev.jsonl", dev_path)
    download_required_object(client, f"{MINIO_INPUT_PREFIX}/test.jsonl", test_path)

    stats_path = INPUT_DIR / "statistics.json"
    try:
        download_required_object(client, f"{MINIO_INPUT_PREFIX}/statistics.json", stats_path)
    except Exception:
        pass

    dpr_index_archive = INPUT_DIR / "dpr.index.tar.gz"
    download_required_object(client, DPR_INDEX_OBJECT, dpr_index_archive, compressed=True)

    upload_json_status_safe(
        client,
        MINIO_BUCKET,
        MINIO_OUTPUT_PREFIX,
        OUTPUT_DIR,
        "downloaded-inputs",
        {
            "phase": "downloaded-inputs",
            "token": TOKEN,
            "downloads_count": len(result["minio"]["downloads"]),
        },
        result,
    )

    step("extract DPR index archive", LOG_PATH)
    with tarfile.open(dpr_index_archive, "r:gz") as tf:
        tf.extractall(INDEX_UNPACK_DIR)

    faiss_path = find_first(INDEX_UNPACK_DIR, "faiss.index")
    passage_ids_path = find_first(INDEX_UNPACK_DIR, "passage_ids.txt")
    wikipedia_ids_path = find_first(INDEX_UNPACK_DIR, "wikipedia_ids.txt")

    if not faiss_path or not passage_ids_path:
        raise FileNotFoundError(
            f"Archiwum indeksu DPR nie zawiera wymaganych plików. "
            f"faiss_path={faiss_path}, passage_ids_path={passage_ids_path}"
        )

    step("load passages map", LOG_PATH)
    passages_map = {}
    for obj in tqdm(read_jsonl(passages_path), desc="BART-TRAIN passages map", unit="psg", mininterval=10.0):
        pid = str(obj.get("id") or "").strip()
        if not pid:
            continue
        passages_map[pid] = {
            "title": str(obj.get("title") or obj.get("wikipedia_title") or "").strip(),
            "text": str(obj.get("text") or obj.get("contents") or "").strip(),
            "wikipedia_id": str(obj.get("wikipedia_id") or pid.split("_", 1)[0]).strip(),
        }

    step("load FAISS index + row mapping", LOG_PATH)
    faiss_index = faiss.read_index(str(faiss_path))
    with open(passage_ids_path, "r", encoding="utf-8") as f:
        row_to_docid = [line.strip() for line in f if line.strip()]

    if faiss_index.ntotal != len(row_to_docid):
        raise RuntimeError(
            f"Niezgodność FAISS i mapowania passage_ids: ntotal={faiss_index.ntotal}, ids={len(row_to_docid)}"
        )

    step("load DPR question encoder and base BART", LOG_PATH)
    t_models = time.time()
    q_tok = AutoTokenizer.from_pretrained(DPR_QUESTION_MODEL)
    q_encoder = DPRQuestionEncoder.from_pretrained(DPR_QUESTION_MODEL).to(device).eval()

    bart_tok = AutoTokenizer.from_pretrained(BART_MODEL_ID)
    bart_tok.padding_side = "right"
    bart_sep = bart_tok.sep_token or "</s>"
    base_model = AutoModelForSeq2SeqLM.from_pretrained(BART_MODEL_ID).to(device)

    result["timings_s"]["load_models"] = round(time.time() - t_models, 2)

    def retrieve_for_questions(questions: List[str]):
        q_inputs = q_tok(
            questions,
            padding=True,
            truncation=True,
            max_length=MAX_QUERY_LENGTH,
            return_tensors="pt",
        )
        q_inputs = {k: v.to(device) for k, v in q_inputs.items()}
        with torch.inference_mode():
            q_embeds = q_encoder(**q_inputs).pooler_output
            q_embeds = F.normalize(q_embeds, p=2, dim=1)
        _dist, inds = faiss_index.search(q_embeds.detach().cpu().float().numpy(), max(K_PASSAGES, K_PAGES))

        batch_top_docids = []
        batch_passages = []
        batch_wids = []

        for idxs in inds:
            top_docids = []
            passages = []
            wiki_ids = []
            for idx in idxs:
                idx = int(idx)
                if idx < 0 or idx >= len(row_to_docid):
                    continue
                docid = row_to_docid[idx]
                meta = passages_map.get(docid, {})
                if docid not in top_docids and len(top_docids) < K_PASSAGES:
                    top_docids.append(docid)
                    passages.append((meta.get("title", ""), meta.get("text", "")))
                wid = str(meta.get("wikipedia_id") or docid.split("_", 1)[0]).strip()
                if wid and wid not in wiki_ids:
                    wiki_ids.append(wid)
                if len(top_docids) >= K_PASSAGES and len(wiki_ids) >= K_PAGES:
                    break
            batch_top_docids.append(top_docids)
            batch_passages.append(passages)
            batch_wids.append(wiki_ids[:K_PAGES])

        return batch_top_docids, batch_passages, batch_wids

    def build_retrieved_dataset(src_path: Path, dst_path: Path, *, split_name: str, max_samples: int = 0):
        written = 0
        skipped_no_answer = 0
        seen = 0
        batch_examples = []
        preview_records = []

        with open(dst_path, "w", encoding="utf-8") as fout:
            iterator = read_jsonl(src_path)
            for ex in tqdm(iterator, desc=f"build {split_name}", unit="q", mininterval=2.0):
                qid = str(ex.get("id") or "").strip()
                question = str(ex.get("input") or "").strip()
                if not qid or not question:
                    continue

                answers = extract_gold_answers(ex)
                if not answers:
                    skipped_no_answer += 1
                    continue

                batch_examples.append(
                    {
                        "id": qid,
                        "question": question,
                        "target": answers[0],
                    }
                )
                seen += 1

                if len(batch_examples) >= QUERY_BATCH_SIZE or (max_samples > 0 and seen >= max_samples):
                    questions = [row["question"] for row in batch_examples]
                    top_docids_batch, passages_batch, wids_batch = retrieve_for_questions(questions)
                    for row, top_docids, passages, wids in zip(batch_examples, top_docids_batch, passages_batch, wids_batch):
                        record = {
                            "id": row["id"],
                            "source": build_concat_input(row["question"], passages, sep=bart_sep),
                            "target": row["target"],
                            "question": row["question"],
                            "meta": {
                                "k_passages": K_PASSAGES,
                                "k_pages": K_PAGES,
                                "docids": top_docids,
                                "wids": wids,
                            },
                        }
                        fout.write(json.dumps(record, ensure_ascii=False) + "\n")
                        written += 1
                        if len(preview_records) < 2:
                            preview_records.append(
                                {
                                    "id": record["id"],
                                    "question": record["question"],
                                    "target": record["target"],
                                    "source_preview": record["source"][:300],
                                }
                            )
                    batch_examples.clear()

                if max_samples > 0 and seen >= max_samples:
                    break

            if batch_examples:
                questions = [row["question"] for row in batch_examples]
                top_docids_batch, passages_batch, wids_batch = retrieve_for_questions(questions)
                for row, top_docids, passages, wids in zip(batch_examples, top_docids_batch, passages_batch, wids_batch):
                    record = {
                        "id": row["id"],
                        "source": build_concat_input(row["question"], passages, sep=bart_sep),
                        "target": row["target"],
                        "question": row["question"],
                        "meta": {
                            "k_passages": K_PASSAGES,
                            "k_pages": K_PAGES,
                            "docids": top_docids,
                            "wids": wids,
                        },
                    }
                    fout.write(json.dumps(record, ensure_ascii=False) + "\n")
                    written += 1
                    if len(preview_records) < 2:
                        preview_records.append(
                            {
                                "id": record["id"],
                                "question": record["question"],
                                "target": record["target"],
                                "source_preview": record["source"][:300],
                            }
                        )

        return {
            "split_name": split_name,
            "source_path": str(src_path),
            "output_path": str(dst_path),
            "written": written,
            "skipped_no_answer": skipped_no_answer,
            "preview_records": preview_records,
        }

    train_build_meta = build_retrieved_dataset(
        train_path,
        TRAIN_DATASET_PATH,
        split_name="train",
        max_samples=TRAIN_MAX_TRAIN_SAMPLES,
    )
    dev_build_meta = build_retrieved_dataset(
        dev_path,
        VALID_DATASET_PATH,
        split_name="dev",
        max_samples=TRAIN_MAX_VALID_SAMPLES,
    )
    result["dataset_build"] = {
        "train": train_build_meta,
        "dev": dev_build_meta,
        "train_path": str(TRAIN_DATASET_PATH),
        "dev_path": str(VALID_DATASET_PATH),
    }

    upload_json_status_safe(
        client,
        MINIO_BUCKET,
        MINIO_OUTPUT_PREFIX,
        OUTPUT_DIR,
        "retrieved-datasets-built",
        {
            "phase": "retrieved-datasets-built",
            "token": TOKEN,
            "train_written": train_build_meta["written"],
            "dev_written": dev_build_meta["written"],
        },
        result,
    )

    if train_build_meta["written"] <= 0 or dev_build_meta["written"] <= 0:
        raise RuntimeError(
            f"Zbudowany dataset retrieved seq2seq jest pusty. "
            f"train={train_build_meta['written']}, dev={dev_build_meta['written']}"
        )

    step("train fine-tuned BART", LOG_PATH)
    t_train = time.time()

    if TRAIN_FREEZE_ENCODER:
        freeze_encoder(base_model)
    if TRAIN_FREEZE_EMBEDDINGS:
        freeze_embeddings(base_model)

    ds = load_dataset("json", data_files={"train": str(TRAIN_DATASET_PATH), "validation": str(VALID_DATASET_PATH)})

    def tokenize_fn(batch: Dict[str, Any]) -> Dict[str, Any]:
        model_inputs = bart_tok(
            batch["source"],
            max_length=MAX_SOURCE_LEN,
            truncation=True,
        )
        labels = bart_tok(
            text_target=batch["target"],
            max_length=MAX_TARGET_LEN,
            truncation=True,
        )
        model_inputs["labels"] = labels["input_ids"]
        return model_inputs

    keep_cols = {"id", "source", "target", "question", "meta"}
    remove_cols = [c for c in ds["train"].column_names if c not in keep_cols]

    ds_tok = ds.map(
        tokenize_fn,
        batched=True,
        remove_columns=remove_cols,
        desc="Tokenizing retrieved dataset",
    )

    collator = DataCollatorForSeq2Seq(
        tokenizer=bart_tok,
        model=base_model,
        label_pad_token_id=-100,
        pad_to_multiple_of=8 if (TRAIN_FP16 or TRAIN_BF16) else None,
    )

    use_fp16 = bool(TRAIN_FP16 and torch.cuda.is_available() and not TRAIN_BF16)
    use_bf16 = bool(TRAIN_BF16 and torch.cuda.is_available())

    train_kwargs: Dict[str, Any] = {
        "output_dir": str(MODEL_DIR),
        "seed": TRAIN_SEED,
        "learning_rate": TRAIN_LR,
        "warmup_ratio": TRAIN_WARMUP_RATIO,
        "weight_decay": TRAIN_WEIGHT_DECAY,
        "num_train_epochs": TRAIN_EPOCHS,
        "per_device_train_batch_size": TRAIN_BATCH_SIZE,
        "per_device_eval_batch_size": EVAL_BATCH_SIZE,
        "gradient_accumulation_steps": GRAD_ACCUM,
        "evaluation_strategy": "steps",
        "eval_strategy": "steps",
        "save_strategy": "steps",
        "save_steps": TRAIN_SAVE_STEPS,
        "eval_steps": TRAIN_EVAL_STEPS,
        "logging_steps": TRAIN_LOGGING_STEPS,
        "save_total_limit": TRAIN_SAVE_TOTAL_LIMIT,
        "predict_with_generate": False,
        "fp16": use_fp16,
        "bf16": use_bf16,
        "report_to": [],
    }
    train_kwargs = _filter_kwargs_for_callable(Seq2SeqTrainingArguments.__init__, train_kwargs)
    train_args = Seq2SeqTrainingArguments(**train_kwargs)

    try:
        base_model.config.use_cache = False
    except Exception:
        pass

    trainer_kwargs: Dict[str, Any] = {
        "model": base_model,
        "args": train_args,
        "tokenizer": bart_tok,
        "data_collator": collator,
        "train_dataset": ds_tok["train"],
        "eval_dataset": ds_tok["validation"],
    }
    trainer_kwargs = _filter_kwargs_for_callable(Seq2SeqTrainer.__init__, trainer_kwargs)

    trainer = Seq2SeqTrainer(**trainer_kwargs)
    trainer.train()
    trainer.save_model(str(MODEL_DIR))
    bart_tok.save_pretrained(str(MODEL_DIR))

    run_config = {
        "model": BART_MODEL_ID,
        "epochs": TRAIN_EPOCHS,
        "lr": TRAIN_LR,
        "warmup_ratio": TRAIN_WARMUP_RATIO,
        "weight_decay": TRAIN_WEIGHT_DECAY,
        "per_device_train_batch_size": TRAIN_BATCH_SIZE,
        "per_device_eval_batch_size": EVAL_BATCH_SIZE,
        "grad_accum": GRAD_ACCUM,
        "seed": TRAIN_SEED,
        "fp16": use_fp16,
        "bf16": use_bf16,
        "freeze_encoder": TRAIN_FREEZE_ENCODER,
        "freeze_embeddings": TRAIN_FREEZE_EMBEDDINGS,
        "max_source_len": MAX_SOURCE_LEN,
        "max_target_len": MAX_TARGET_LEN,
        "train_examples": train_build_meta["written"],
        "dev_examples": dev_build_meta["written"],
    }
    write_json_file(MODEL_DIR / "run_config.json", run_config)

    train_runtime = None
    train_loss = None
    state_path = MODEL_DIR / "trainer_state.json"
    if state_path.exists():
        try:
            trainer_state = json.loads(state_path.read_text(encoding="utf-8"))
            if trainer_state.get("log_history"):
                for item in reversed(trainer_state["log_history"]):
                    if "train_runtime" in item or "train_loss" in item:
                        train_runtime = item.get("train_runtime", train_runtime)
                        train_loss = item.get("train_loss", train_loss)
                        break
        except Exception:
            pass

    result["training"] = {
        "model_dir": str(MODEL_DIR),
        "run_config_path": str(MODEL_DIR / "run_config.json"),
        "trainer_state_path": str(state_path) if state_path.exists() else None,
        "epochs": TRAIN_EPOCHS,
        "learning_rate": TRAIN_LR,
        "warmup_ratio": TRAIN_WARMUP_RATIO,
        "weight_decay": TRAIN_WEIGHT_DECAY,
        "per_device_train_batch_size": TRAIN_BATCH_SIZE,
        "per_device_eval_batch_size": EVAL_BATCH_SIZE,
        "grad_accum": GRAD_ACCUM,
        "seed": TRAIN_SEED,
        "fp16": use_fp16,
        "bf16": use_bf16,
        "freeze_encoder": TRAIN_FREEZE_ENCODER,
        "freeze_embeddings": TRAIN_FREEZE_EMBEDDINGS,
        "train_examples": train_build_meta["written"],
        "dev_examples": dev_build_meta["written"],
        "train_runtime": train_runtime,
        "train_loss": train_loss,
        "model_dir_exists": MODEL_DIR.exists(),
    }
    result["timings_s"]["training"] = round(time.time() - t_train, 2)

    upload_json_status_safe(
        client,
        MINIO_BUCKET,
        MINIO_OUTPUT_PREFIX,
        OUTPUT_DIR,
        "training-finished",
        {
            "phase": "training-finished",
            "token": TOKEN,
            "train_examples": train_build_meta["written"],
            "dev_examples": dev_build_meta["written"],
            "train_runtime": train_runtime,
            "train_loss": train_loss,
        },
        result,
    )

    step("load fine-tuned model for generation", LOG_PATH)
    t_generation = time.time()
    gen_tok = AutoTokenizer.from_pretrained(str(MODEL_DIR))
    gen_tok.padding_side = "right"
    gen_sep = gen_tok.sep_token or "</s>"
    gen_model = AutoModelForSeq2SeqLM.from_pretrained(str(MODEL_DIR)).to(device).eval()

    predictions = []
    batch_examples = []
    total_questions = count_lines(test_path)

    def flush_generation_batch():
        if not batch_examples:
            return
        questions = [ex["question"] for ex in batch_examples]
        top_docids_batch, passages_batch, wids_batch = retrieve_for_questions(questions)
        for row, top_docids, passages, wids in zip(batch_examples, top_docids_batch, passages_batch, wids_batch):
            gen_in = build_concat_input(row["question"], passages, sep=gen_sep)
            batch = gen_tok(
                gen_in,
                return_tensors="pt",
                truncation=True,
                max_length=MAX_INPUT_LEN,
            ).to(device)

            with torch.inference_mode():
                gen_ids = gen_model.generate(
                    **batch,
                    max_new_tokens=MAX_NEW_TOKENS,
                    num_beams=NUM_BEAMS,
                    no_repeat_ngram_size=NO_REPEAT_NGRAM,
                )

            answer = gen_tok.decode(gen_ids[0], skip_special_tokens=True).strip()
            predictions.append(
                {
                    "id": row["id"],
                    "input": row["question"],
                    "output": [
                        {
                            "answer": answer,
                            "provenance": [{"wikipedia_id": wid} for wid in wids[:K_PAGES]],
                        }
                    ],
                }
            )
        batch_examples.clear()

    for ex in tqdm(read_jsonl(test_path), total=total_questions, desc="BART-TRAIN questions", unit="q", mininterval=1.0):
        qid = str(ex.get("id") or "").strip()
        question = str(ex.get("input") or "").strip()
        if not qid or not question:
            continue
        batch_examples.append({"id": qid, "question": question})
        if len(batch_examples) >= QUERY_BATCH_SIZE:
            flush_generation_batch()
    flush_generation_batch()

    predictions_written = write_jsonl(PREDICTIONS_PATH, predictions)
    result["generation"] = {
        "predictions_written": predictions_written,
        "predictions_path": str(PREDICTIONS_PATH),
        "k_passages": K_PASSAGES,
        "k_pages": K_PAGES,
        "max_input_len": MAX_INPUT_LEN,
        "max_new_tokens": MAX_NEW_TOKENS,
        "num_beams": NUM_BEAMS,
        "no_repeat_ngram_size": NO_REPEAT_NGRAM,
        "query_batch_size": QUERY_BATCH_SIZE,
    }
    result["dpr_index"] = {
        "source_object": DPR_INDEX_OBJECT,
        "archive_path": str(dpr_index_archive),
        "faiss_index_path": str(faiss_path),
        "passage_ids_path": str(passage_ids_path),
        "wikipedia_ids_path": str(wikipedia_ids_path) if wikipedia_ids_path else None,
        "faiss_ntotal": int(faiss_index.ntotal),
    }
    result["timings_s"]["generation"] = round(time.time() - t_generation, 2)

    upload_json_status_safe(
        client,
        MINIO_BUCKET,
        MINIO_OUTPUT_PREFIX,
        OUTPUT_DIR,
        "predictions-written",
        {
            "phase": "predictions-written",
            "token": TOKEN,
            "predictions_written": predictions_written,
        },
        result,
    )

    step("run KILT downstream eval", LOG_PATH)
    eval_downstream_cmd = [
        sys.executable,
        "/opt/KILT/kilt/eval_downstream.py",
        str(PREDICTIONS_PATH),
        str(test_path),
    ]
    eval_downstream_res = run_cmd(eval_downstream_cmd, cwd=WORKDIR, log_path=LOG_PATH)
    result["commands"]["eval_downstream"] = {
        "cmd": eval_downstream_res["cmd"],
        "returncode": eval_downstream_res["returncode"],
        "elapsed_s": eval_downstream_res["elapsed_s"],
        "stdout_tail": eval_downstream_res.get("stdout", "")[-4000:],
        "stderr_tail": eval_downstream_res.get("stderr", "")[-4000:],
    }
    if eval_downstream_res["returncode"] != 0:
        raise RuntimeError(f"kilt.eval_downstream zakończył się kodem {eval_downstream_res['returncode']}")
    DOWNSTREAM_METRICS_PATH.write_text(eval_downstream_res["stdout"], encoding="utf-8")
    result["metrics"]["downstream"] = extract_metrics_from_stdout(eval_downstream_res["stdout"])

    step("run KILT retrieval eval", LOG_PATH)
    eval_retrieval_cmd = [
        sys.executable,
        "/opt/KILT/kilt/eval_retrieval.py",
        str(PREDICTIONS_PATH),
        str(test_path),
        "--ks",
        KS_FOR_EVAL,
    ]
    eval_retrieval_res = run_cmd(eval_retrieval_cmd, cwd=WORKDIR, log_path=LOG_PATH)
    result["commands"]["eval_retrieval"] = {
        "cmd": eval_retrieval_res["cmd"],
        "returncode": eval_retrieval_res["returncode"],
        "elapsed_s": eval_retrieval_res["elapsed_s"],
        "stdout_tail": eval_retrieval_res.get("stdout", "")[-4000:],
        "stderr_tail": eval_retrieval_res.get("stderr", "")[-4000:],
    }
    if eval_retrieval_res["returncode"] != 0:
        raise RuntimeError(f"kilt.eval_retrieval zakończył się kodem {eval_retrieval_res['returncode']}")
    RETRIEVAL_METRICS_PATH.write_text(eval_retrieval_res["stdout"], encoding="utf-8")
    result["metrics"]["retrieval"] = extract_metrics_from_stdout(eval_retrieval_res["stdout"])

    tar_directory(MODEL_DIR, MODEL_ARCHIVE_PATH)
    result["training"]["model_archive_path"] = str(MODEL_ARCHIVE_PATH)
    result["training"]["model_archive_size_bytes"] = int(MODEL_ARCHIVE_PATH.stat().st_size)

    result["ok"] = True
    STATUS_PATH.write_text("OK\n", encoding="utf-8")
    persist_result()

    upload_json_status_safe(
        client,
        MINIO_BUCKET,
        MINIO_OUTPUT_PREFIX,
        OUTPUT_DIR,
        "uploading-artifacts",
        {
            "phase": "uploading-artifacts",
            "token": TOKEN,
        },
        result,
    )

    step("start uploads", LOG_PATH)
    uploads = []
    uploads.append(upload_file(client, MINIO_BUCKET, PREDICTIONS_PATH, f"{MINIO_OUTPUT_PREFIX}/predictions/bart_train.test.jsonl", "application/json"))
    uploads.append(upload_file(client, MINIO_BUCKET, DOWNSTREAM_METRICS_PATH, f"{MINIO_OUTPUT_PREFIX}/metrics/bart_train.test.downstream.metrics.txt", "text/plain"))
    uploads.append(upload_file(client, MINIO_BUCKET, RETRIEVAL_METRICS_PATH, f"{MINIO_OUTPUT_PREFIX}/metrics/bart_train.test.retrieval.metrics.txt", "text/plain"))
    uploads.append(upload_file(client, MINIO_BUCKET, TRAIN_DATASET_PATH, f"{MINIO_OUTPUT_PREFIX}/datasets/train.retrieved.jsonl", "application/json"))
    uploads.append(upload_file(client, MINIO_BUCKET, VALID_DATASET_PATH, f"{MINIO_OUTPUT_PREFIX}/datasets/dev.retrieved.jsonl", "application/json"))
    uploads.append(upload_file(client, MINIO_BUCKET, MODEL_ARCHIVE_PATH, f"{MINIO_OUTPUT_PREFIX}/models/bart_train.model.tar.gz", "application/gzip"))
    uploads.append(upload_file(client, MINIO_BUCKET, LOG_PATH, f"{MINIO_OUTPUT_PREFIX}/logs/bart_train_probe.log", "text/plain"))
    uploads.append(upload_file(client, MINIO_BUCKET, RESULT_PATH, f"{MINIO_OUTPUT_PREFIX}/reports/bart_train_probe_result.json", "application/json"))

    result["minio"]["uploads"] = uploads
    result["minio"]["all_uploads_ok"] = True

    persist_result()
    upload_file(client, MINIO_BUCKET, RESULT_PATH, f"{MINIO_OUTPUT_PREFIX}/reports/bart_train_probe_result.json", "application/json")

    upload_json_status_safe(
        client,
        MINIO_BUCKET,
        MINIO_OUTPUT_PREFIX,
        OUTPUT_DIR,
        "finished",
        {
            "phase": "finished",
            "token": TOKEN,
            "ok": True,
            "downstream_metric_keys": sorted(result["metrics"]["downstream"].keys()),
            "retrieval_metric_keys": sorted(result["metrics"]["retrieval"].keys()),
        },
        result,
    )

    step("done", LOG_PATH)

except Exception as exc:
    result["ok"] = False
    result["error"] = repr(exc)
    result["traceback"] = traceback.format_exc()

    RESULT_PATH.parent.mkdir(parents=True, exist_ok=True)
    STATUS_PATH.parent.mkdir(parents=True, exist_ok=True)
    persist_result()
    STATUS_PATH.write_text("ERROR\n", encoding="utf-8")

    try:
        upload_json_status_safe(
            client,
            MINIO_BUCKET,
            MINIO_OUTPUT_PREFIX,
            OUTPUT_DIR,
            "error",
            {
                "phase": "error",
                "token": TOKEN,
                "error": repr(exc),
                "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            },
            result,
        )
    except Exception:
        pass

    try:
        upload_file(client, MINIO_BUCKET, RESULT_PATH, f"{MINIO_OUTPUT_PREFIX}/reports/bart_train_probe_result.json", "application/json")
    except Exception:
        pass

    try:
        if LOG_PATH.exists():
            upload_file(client, MINIO_BUCKET, LOG_PATH, f"{MINIO_OUTPUT_PREFIX}/logs/bart_train_probe.log", "text/plain")
    except Exception:
        pass

    raise
