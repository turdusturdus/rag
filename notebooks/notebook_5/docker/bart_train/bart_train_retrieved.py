
import json
import os
import socket
import sys
import tarfile
import time
import traceback
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np
import torch
from datasets import load_dataset, load_from_disk
from minio import Minio
from tqdm.auto import tqdm
from transformers import (
    AutoModelForSeq2SeqLM,
    AutoTokenizer,
    DPRQuestionEncoder,
    DPRQuestionEncoderTokenizerFast,
    DataCollatorForSeq2Seq,
    RagRetriever,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
)
import inspect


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


def write_json_file(path: Path, payload: dict) -> Path:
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


def step(msg: str, log_path: Path) -> None:
    line = f"[BART-TRAIN] {time.strftime('%Y-%m-%d %H:%M:%S', time.gmtime())} UTC | {msg}"
    print(line, flush=True)
    with open(log_path, "a", encoding="utf-8") as logf:
        logf.write(line + "\n")


def upload_file(client: Minio, bucket_name: str, local_path: Path, object_name: str, content_type: str) -> dict:
    stat = client.fput_object(bucket_name, object_name, str(local_path), content_type=content_type)
    return {
        "object_name": object_name,
        "etag": getattr(stat, "etag", None),
        "version_id": getattr(stat, "version_id", None),
        "size_bytes": int(local_path.stat().st_size),
    }


def upload_json_status_safe(client: Minio, bucket_name: str, output_prefix: str, output_dir: Path, stage: str, payload: dict, result: dict) -> None:
    tmp = output_dir / f"__status_{stage}.json"
    write_json_file(tmp, payload)
    object_name = f"{output_prefix}/status/{stage}.json"
    try:
        meta = upload_file(client, bucket_name, tmp, object_name, "application/json")
        result["minio"]["status_uploads"].append({"stage": stage, "ok": True, **meta})
    except Exception as exc:
        result["minio"]["status_uploads"].append({"stage": stage, "ok": False, "object_name": object_name, "error": repr(exc)})


def gpu_smoke_test(device: torch.device) -> dict:
    x = torch.randn(64, 64, device=device)
    y = x @ x.T
    return {"ok": True, "value": float(y.mean().item())}


def extract_gold_answers(ex: Dict[str, Any]) -> List[str]:
    answers: List[str] = []
    for out in ex.get("output", []) or []:
        if not isinstance(out, dict):
            continue
        a = out.get("answer")
        if isinstance(a, str) and a.strip():
            answers.append(a.strip())
        elif isinstance(a, list):
            for x in a:
                if isinstance(x, str) and x.strip():
                    answers.append(x.strip())
    seen = set()
    uniq: List[str] = []
    for a in answers:
        key = a.lower()
        if key not in seen:
            seen.add(key)
            uniq.append(a)
    return uniq


def find_first_file(root: Path, suffix: str) -> Optional[Path]:
    for cand in root.rglob(f"*{suffix}"):
        if cand.is_file():
            return cand
    return None


def find_hf_dataset_dir(root: Path) -> Optional[Path]:
    preferred = root / "rag_retriever_artifacts" / "hf_dataset"
    if (preferred / "dataset_info.json").exists() or (preferred / "state.json").exists():
        return preferred
    for cand in root.rglob("dataset_info.json"):
        parent = cand.parent
        if any(parent.glob("*.arrow")) or (parent / "state.json").exists():
            return parent
    for cand in root.rglob("state.json"):
        parent = cand.parent
        if any(parent.glob("*.arrow")) or (parent / "dataset_info.json").exists():
            return parent
    return None


def value_at(values: Any, idx: int, default: Any = "") -> Any:
    try:
        return values[idx]
    except Exception:
        return default


def records_from_doc_dict(doc_dict: Dict[str, Any], n_docs: int) -> List[Dict[str, str]]:
    titles = doc_dict.get("title", [])
    texts = doc_dict.get("text", [])
    ids = doc_dict.get("id", [])
    wikipedia_ids = doc_dict.get("wikipedia_id", [])
    rows: List[Dict[str, str]] = []
    for i in range(n_docs):
        pid = str(value_at(ids, i, "")).strip()
        title = str(value_at(titles, i, "") or "").strip()
        text = str(value_at(texts, i, "") or "").strip()
        wid = str(value_at(wikipedia_ids, i, "") or "").strip()
        if not wid and pid:
            wid = pid.split("_", 1)[0]
        if text:
            rows.append({"id": pid, "title": title, "text": text, "wikipedia_id": wid})
    return rows


def build_concat_input(question: str, docs: List[Dict[str, str]], sep: str) -> str:
    pieces = [f"question: {question}"]
    for doc in docs:
        title = doc.get("title") or ""
        text = doc.get("text") or ""
        if title:
            pieces.append(f"context: {title}: {text}")
        else:
            pieces.append(f"context: {text}")
    return f" {sep} ".join(pieces)


def filter_kwargs(callable_obj, kwargs: Dict[str, Any]) -> Dict[str, Any]:
    params = set(inspect.signature(callable_obj).parameters.keys())
    return {k: v for k, v in kwargs.items() if k in params}


def make_training_args(output_dir: Path, use_fp16: bool, use_bf16: bool):
    params = set(inspect.signature(Seq2SeqTrainingArguments.__init__).parameters.keys())
    kwargs: Dict[str, Any] = {
        "output_dir": str(output_dir),
        "seed": TRAIN_SEED,
        "learning_rate": TRAIN_LR,
        "warmup_ratio": TRAIN_WARMUP_RATIO,
        "weight_decay": TRAIN_WEIGHT_DECAY,
        "num_train_epochs": TRAIN_EPOCHS,
        "per_device_train_batch_size": TRAIN_BATCH_SIZE,
        "per_device_eval_batch_size": EVAL_BATCH_SIZE,
        "gradient_accumulation_steps": GRAD_ACCUM,
        "save_strategy": "steps",
        "save_steps": TRAIN_SAVE_STEPS,
        "eval_steps": TRAIN_EVAL_STEPS,
        "logging_steps": TRAIN_LOGGING_STEPS,
        "save_total_limit": TRAIN_SAVE_TOTAL_LIMIT,
        "predict_with_generate": False,
        "fp16": use_fp16,
        "bf16": use_bf16,
        "report_to": [],
        "remove_unused_columns": True,
    }
    if "eval_strategy" in params:
        kwargs["eval_strategy"] = "steps"
    elif "evaluation_strategy" in params:
        kwargs["evaluation_strategy"] = "steps"
    return Seq2SeqTrainingArguments(**filter_kwargs(Seq2SeqTrainingArguments.__init__, kwargs))


def tar_directory(src_dir: Path, out_tar_gz: Path) -> Path:
    out_tar_gz.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(out_tar_gz, "w:gz") as tf:
        tf.add(src_dir, arcname=src_dir.name)
    return out_tar_gz


TOKEN = env_str("BART_TRAIN_TOKEN")
INSTANCE_LABEL = env_str("INSTANCE_LABEL")
CONTAINER_IMAGE = env_str("CONTAINER_IMAGE")
RESULT_PATH = Path(env_str("RESULT_PATH", "/workspace/bart_train_result.json"))
STATUS_PATH = Path(env_str("STATUS_PATH", "/workspace/bart_train_status.txt"))

MINIO_ENDPOINT = env_str("MINIO_ENDPOINT")
MINIO_ACCESS_KEY = env_str("MINIO_ACCESS_KEY")
MINIO_SECRET_KEY = env_str("MINIO_SECRET_KEY")
MINIO_BUCKET = env_str("MINIO_BUCKET")
MINIO_INPUT_PREFIX = env_str("MINIO_INPUT_PREFIX").rstrip("/")
MINIO_OUTPUT_PREFIX = env_str("MINIO_OUTPUT_PREFIX").rstrip("/")
RETRIEVER_ARCHIVE_OBJECT = env_str("RETRIEVER_ARCHIVE_OBJECT")

BART_MODEL_ID = env_str("BART_MODEL_ID", "facebook/bart-base")
DPR_QUESTION_MODEL = env_str("DPR_QUESTION_MODEL", "facebook/dpr-question_encoder-single-nq-base")
RAG_RETRIEVER_BASE_MODEL = env_str("RAG_RETRIEVER_BASE_MODEL", "facebook/rag-sequence-nq")

N_DOCS = env_int("BART_TRAIN_N_DOCS", 5)
QUERY_BATCH_SIZE = env_int("BART_TRAIN_QUERY_BATCH_SIZE", 16)
MAX_QUERY_LENGTH = env_int("BART_TRAIN_MAX_QUERY_LENGTH", 128)
MAX_SOURCE_LENGTH = env_int("BART_TRAIN_MAX_SOURCE_LENGTH", 512)
MAX_TARGET_LENGTH = env_int("BART_TRAIN_MAX_TARGET_LENGTH", 64)
MAX_TRAIN_SAMPLES = env_int("BART_TRAIN_MAX_TRAIN_SAMPLES", 0)
MAX_DEV_SAMPLES = env_int("BART_TRAIN_MAX_DEV_SAMPLES", 0)

TRAIN_EPOCHS = env_float("BART_TRAIN_EPOCHS", 1.0)
TRAIN_LR = env_float("BART_TRAIN_LR", 5e-5)
TRAIN_WARMUP_RATIO = env_float("BART_TRAIN_WARMUP_RATIO", 0.1)
TRAIN_WEIGHT_DECAY = env_float("BART_TRAIN_WEIGHT_DECAY", 0.01)
TRAIN_BATCH_SIZE = env_int("BART_TRAIN_PER_DEVICE_TRAIN_BATCH_SIZE", 4)
EVAL_BATCH_SIZE = env_int("BART_TRAIN_PER_DEVICE_EVAL_BATCH_SIZE", 4)
GRAD_ACCUM = env_int("BART_TRAIN_GRAD_ACCUM", 4)
TRAIN_SEED = env_int("BART_TRAIN_SEED", 42)
TRAIN_FP16 = env_bool("BART_TRAIN_FP16", False)
TRAIN_BF16 = env_bool("BART_TRAIN_BF16", True)
TRAIN_SAVE_STEPS = env_int("BART_TRAIN_SAVE_STEPS", 1000)
TRAIN_EVAL_STEPS = env_int("BART_TRAIN_EVAL_STEPS", 1000)
TRAIN_LOGGING_STEPS = env_int("BART_TRAIN_LOGGING_STEPS", 50)
TRAIN_SAVE_TOTAL_LIMIT = env_int("BART_TRAIN_SAVE_TOTAL_LIMIT", 2)

WORKDIR = Path("/workspace/bart_train_job")
INPUT_DIR = WORKDIR / "input"
OUTPUT_DIR = WORKDIR / "output"
RETRIEVER_UNPACK_DIR = WORKDIR / "retriever_unpack"
DATASET_DIR = WORKDIR / "retrieved_seq2seq"
MODEL_DIR = WORKDIR / "bart_finetuned_model"

TRAIN_RETRIEVED_PATH = DATASET_DIR / "train.retrieved.jsonl"
DEV_RETRIEVED_PATH = DATASET_DIR / "dev.retrieved.jsonl"
MODEL_ARCHIVE_PATH = OUTPUT_DIR / "bart_finetuned_model.tar.gz"
LOG_PATH = OUTPUT_DIR / "bart_train.log"
REPORT_COPY_PATH = OUTPUT_DIR / "bart_train_result.copy.json"

for path in [WORKDIR, INPUT_DIR, OUTPUT_DIR, RETRIEVER_UNPACK_DIR, DATASET_DIR, MODEL_DIR]:
    path.mkdir(parents=True, exist_ok=True)

client = Minio(MINIO_ENDPOINT, access_key=MINIO_ACCESS_KEY, secret_key=MINIO_SECRET_KEY, secure=False)

result: Dict[str, Any] = {
    "test": "bart-finetuning-with-retrieved-contexts",
    "ok": False,
    "token": TOKEN,
    "instance_label": INSTANCE_LABEL,
    "container_image": CONTAINER_IMAGE,
    "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    "hostname": socket.gethostname(),
    "gpu": {},
    "models": {
        "bart_base": BART_MODEL_ID,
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
    "dataset_build": {},
    "training": {},
    "smoke_generation": {},
    "timings_s": {},
}


def persist_result() -> None:
    write_json_file(RESULT_PATH, result)


def download_object(object_name: str, local_path: Path, compressed: bool = False) -> None:
    client.fget_object(MINIO_BUCKET, object_name, str(local_path))
    result["minio"]["downloads"].append({
        "object_name": object_name,
        "local_path": str(local_path),
        "size_bytes": int(local_path.stat().st_size),
        "compressed": bool(compressed),
    })

try:
    with open(LOG_PATH, "a", encoding="utf-8") as logf:
        logf.write(f"BART fine-tuning started: {time.strftime('%Y-%m-%d %H:%M:%S', time.gmtime())} UTC\n")

    STATUS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULT_PATH.parent.mkdir(parents=True, exist_ok=True)
    STATUS_PATH.write_text("RUNNING\n", encoding="utf-8")

    step("start", LOG_PATH)
    upload_json_status_safe(client, MINIO_BUCKET, MINIO_OUTPUT_PREFIX, OUTPUT_DIR, "started", {"phase": "started", "token": TOKEN}, result)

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
        raise RuntimeError("CUDA nie jest dostępna w kontenerze — fine-tuning BART powinien działać na GPU.")
    result["gpu"]["smoke_test"] = gpu_smoke_test(device)
    upload_json_status_safe(client, MINIO_BUCKET, MINIO_OUTPUT_PREFIX, OUTPUT_DIR, "gpu-smoke-ok", {"phase": "gpu-smoke-ok", "token": TOKEN, "device_name": result["gpu"].get("device_name")}, result)

    step("download KILT train/dev and RagRetriever archive", LOG_PATH)
    train_path = INPUT_DIR / "train.jsonl"
    dev_path = INPUT_DIR / "dev.jsonl"
    retriever_archive_path = INPUT_DIR / "rag_retriever_artifacts.tar.gz"
    download_object(f"{MINIO_INPUT_PREFIX}/train.jsonl", train_path)
    download_object(f"{MINIO_INPUT_PREFIX}/dev.jsonl", dev_path)
    download_object(RETRIEVER_ARCHIVE_OBJECT, retriever_archive_path, compressed=True)

    upload_json_status_safe(client, MINIO_BUCKET, MINIO_OUTPUT_PREFIX, OUTPUT_DIR, "downloaded-inputs", {"phase": "downloaded-inputs", "token": TOKEN, "downloads_count": len(result["minio"]["downloads"])}, result)

    step("extract RagRetriever artifacts", LOG_PATH)
    with tarfile.open(retriever_archive_path, "r:gz") as tf:
        tf.extractall(RETRIEVER_UNPACK_DIR)

    hf_dataset_dir = find_hf_dataset_dir(RETRIEVER_UNPACK_DIR)
    faiss_index_path = find_first_file(RETRIEVER_UNPACK_DIR, ".faiss")
    if hf_dataset_dir is None or faiss_index_path is None:
        raise FileNotFoundError(f"Nie znaleziono hf_dataset albo pliku .faiss w archiwum: dataset={hf_dataset_dir}, faiss={faiss_index_path}")

    step("load custom RagRetriever", LOG_PATH)
    t_retriever = time.time()
    indexed_dataset = load_from_disk(str(hf_dataset_dir))
    indexed_dataset.load_faiss_index("embeddings", str(faiss_index_path))
    retriever = RagRetriever.from_pretrained(
        RAG_RETRIEVER_BASE_MODEL,
        index_name="custom",
        indexed_dataset=indexed_dataset,
    )
    retriever.init_retrieval()

    q_tokenizer = DPRQuestionEncoderTokenizerFast.from_pretrained(DPR_QUESTION_MODEL)
    q_encoder = DPRQuestionEncoder.from_pretrained(DPR_QUESTION_MODEL).to(device).eval()

    result["retriever"] = {
        "archive_object": RETRIEVER_ARCHIVE_OBJECT,
        "archive_path": str(retriever_archive_path),
        "hf_dataset_dir": str(hf_dataset_dir),
        "faiss_index_path": str(faiss_index_path),
        "dataset_num_rows": int(indexed_dataset.num_rows),
        "dataset_columns": list(indexed_dataset.column_names),
        "n_docs": N_DOCS,
        "loaded_ok": True,
    }
    result["timings_s"]["load_retriever"] = round(time.time() - t_retriever, 2)

    bart_tokenizer = AutoTokenizer.from_pretrained(BART_MODEL_ID)
    bart_tokenizer.padding_side = "right"
    bart_sep = bart_tokenizer.sep_token or "</s>"

    def retrieve_docs_for_questions(questions: List[str]) -> List[List[Dict[str, str]]]:
        q_inputs = q_tokenizer(
            questions,
            truncation=True,
            padding=True,
            max_length=MAX_QUERY_LENGTH,
            return_tensors="pt",
        )
        q_inputs = {k: v.to(device) for k, v in q_inputs.items()}
        with torch.inference_mode():
            q_emb = q_encoder(**q_inputs).pooler_output.detach().cpu().numpy().astype("float32")
        _doc_embeds, _doc_ids, doc_dicts = retriever.retrieve(q_emb, n_docs=N_DOCS)
        out: List[List[Dict[str, str]]] = []
        for doc_dict in doc_dicts:
            out.append(records_from_doc_dict(doc_dict, N_DOCS))
        return out

    def flush_examples(buffer: List[Dict[str, str]], fout, preview: List[Dict[str, str]]) -> int:
        if not buffer:
            return 0
        questions = [x["question"] for x in buffer]
        docs_batch = retrieve_docs_for_questions(questions)
        written = 0
        for row, docs in zip(buffer, docs_batch):
            wids = []
            docids = []
            for doc in docs:
                if doc.get("id"):
                    docids.append(doc["id"])
                if doc.get("wikipedia_id") and doc["wikipedia_id"] not in wids:
                    wids.append(doc["wikipedia_id"])
            record = {
                "id": row["id"],
                "question": row["question"],
                "source": build_concat_input(row["question"], docs, sep=bart_sep),
                "target": row["target"],
                "meta": {
                    "docids": docids,
                    "wikipedia_ids": wids,
                    "n_docs_requested": N_DOCS,
                    "n_docs_returned": len(docs),
                },
            }
            fout.write(json.dumps(record, ensure_ascii=False) + "\n")
            written += 1
            if len(preview) < 3:
                preview.append({
                    "id": record["id"],
                    "question": record["question"],
                    "target": record["target"],
                    "source_preview": record["source"][:400],
                    "wikipedia_ids": wids[:5],
                })
        buffer.clear()
        return written

    def build_retrieved_split(src_path: Path, dst_path: Path, split_name: str, max_samples: int) -> Dict[str, Any]:
        step(f"build retrieved seq2seq split: {split_name}", LOG_PATH)
        total = count_jsonl(src_path)
        buffer: List[Dict[str, str]] = []
        preview: List[Dict[str, str]] = []
        written = 0
        skipped_no_answer = 0
        seen_with_answer = 0
        with open(dst_path, "w", encoding="utf-8") as fout:
            for ex in tqdm(read_jsonl(src_path), total=total, desc=f"retrieval {split_name}", unit="q", mininterval=2.0):
                qid = str(ex.get("id") or "").strip()
                question = str(ex.get("input") or "").strip()
                answers = extract_gold_answers(ex)
                if not qid or not question or not answers:
                    skipped_no_answer += 1
                    continue
                buffer.append({"id": qid, "question": question, "target": answers[0]})
                seen_with_answer += 1
                if len(buffer) >= QUERY_BATCH_SIZE:
                    written += flush_examples(buffer, fout, preview)
                if max_samples > 0 and seen_with_answer >= max_samples:
                    break
            written += flush_examples(buffer, fout, preview)
        return {
            "split_name": split_name,
            "source_path": str(src_path),
            "output_path": str(dst_path),
            "source_rows": total,
            "written": written,
            "skipped_no_answer_or_invalid": skipped_no_answer,
            "max_samples": max_samples,
            "preview": preview,
        }

    t_dataset = time.time()
    train_meta = build_retrieved_split(train_path, TRAIN_RETRIEVED_PATH, "train", MAX_TRAIN_SAMPLES)
    dev_meta = build_retrieved_split(dev_path, DEV_RETRIEVED_PATH, "dev", MAX_DEV_SAMPLES)
    result["dataset_build"] = {
        "train": train_meta,
        "dev": dev_meta,
        "query_batch_size": QUERY_BATCH_SIZE,
        "max_query_length": MAX_QUERY_LENGTH,
        "max_source_length": MAX_SOURCE_LENGTH,
        "max_target_length": MAX_TARGET_LENGTH,
    }
    result["timings_s"]["build_retrieved_dataset"] = round(time.time() - t_dataset, 2)

    if int(train_meta["written"]) <= 0 or int(dev_meta["written"]) <= 0:
        raise RuntimeError(f"Dataset retrieved seq2seq jest pusty: train={train_meta['written']}, dev={dev_meta['written']}")

    upload_json_status_safe(client, MINIO_BUCKET, MINIO_OUTPUT_PREFIX, OUTPUT_DIR, "retrieved-datasets-built", {"phase": "retrieved-datasets-built", "token": TOKEN, "train_written": train_meta["written"], "dev_written": dev_meta["written"]}, result)

    step("fine-tune BART", LOG_PATH)
    t_train = time.time()
    model = AutoModelForSeq2SeqLM.from_pretrained(BART_MODEL_ID).to(device)
    try:
        model.config.use_cache = False
    except Exception:
        pass

    ds = load_dataset("json", data_files={"train": str(TRAIN_RETRIEVED_PATH), "validation": str(DEV_RETRIEVED_PATH)})

    def tokenize_fn(batch: Dict[str, Any]) -> Dict[str, Any]:
        model_inputs = bart_tokenizer(
            batch["source"],
            max_length=MAX_SOURCE_LENGTH,
            truncation=True,
        )
        labels = bart_tokenizer(
            text_target=batch["target"],
            max_length=MAX_TARGET_LENGTH,
            truncation=True,
        )
        model_inputs["labels"] = labels["input_ids"]
        return model_inputs

    ds_tok = ds.map(
        tokenize_fn,
        batched=True,
        remove_columns=ds["train"].column_names,
        desc="tokenize retrieved seq2seq dataset",
    )

    use_bf16 = bool(TRAIN_BF16 and torch.cuda.is_available())
    use_fp16 = bool(TRAIN_FP16 and torch.cuda.is_available() and not use_bf16)

    collator = DataCollatorForSeq2Seq(
        tokenizer=bart_tokenizer,
        model=model,
        label_pad_token_id=-100,
        pad_to_multiple_of=8 if (use_fp16 or use_bf16) else None,
    )

    train_args = make_training_args(MODEL_DIR, use_fp16=use_fp16, use_bf16=use_bf16)

    trainer_kwargs: Dict[str, Any] = {
        "model": model,
        "args": train_args,
        "data_collator": collator,
        "train_dataset": ds_tok["train"],
        "eval_dataset": ds_tok["validation"],
    }
    trainer_params = set(inspect.signature(Seq2SeqTrainer.__init__).parameters.keys())
    if "processing_class" in trainer_params:
        trainer_kwargs["processing_class"] = bart_tokenizer
    elif "tokenizer" in trainer_params:
        trainer_kwargs["tokenizer"] = bart_tokenizer

    trainer = Seq2SeqTrainer(**filter_kwargs(Seq2SeqTrainer.__init__, trainer_kwargs))
    train_output = trainer.train()
    eval_metrics = trainer.evaluate()
    trainer.save_model(str(MODEL_DIR))
    bart_tokenizer.save_pretrained(str(MODEL_DIR))

    run_config = {
        "base_model": BART_MODEL_ID,
        "dpr_question_model": DPR_QUESTION_MODEL,
        "rag_retriever_base_model": RAG_RETRIEVER_BASE_MODEL,
        "n_docs": N_DOCS,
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
        "max_source_length": MAX_SOURCE_LENGTH,
        "max_target_length": MAX_TARGET_LENGTH,
        "train_examples": train_meta["written"],
        "dev_examples": dev_meta["written"],
    }
    write_json_file(MODEL_DIR / "run_config.json", run_config)

    result["training"] = {
        "model_dir": str(MODEL_DIR),
        "model_dir_exists": MODEL_DIR.exists(),
        "run_config": run_config,
        "train_output": train_output.metrics if hasattr(train_output, "metrics") else {},
        "eval_metrics": eval_metrics,
    }
    result["timings_s"]["training"] = round(time.time() - t_train, 2)

    upload_json_status_safe(client, MINIO_BUCKET, MINIO_OUTPUT_PREFIX, OUTPUT_DIR, "training-finished", {"phase": "training-finished", "token": TOKEN, "eval_loss": eval_metrics.get("eval_loss")}, result)

    step("smoke generation with fine-tuned BART", LOG_PATH)
    gen_model = AutoModelForSeq2SeqLM.from_pretrained(str(MODEL_DIR)).to(device).eval()
    gen_tokenizer = AutoTokenizer.from_pretrained(str(MODEL_DIR))
    smoke_row = next(read_jsonl(DEV_RETRIEVED_PATH))
    batch = gen_tokenizer(
        smoke_row["source"],
        return_tensors="pt",
        truncation=True,
        max_length=MAX_SOURCE_LENGTH,
    ).to(device)
    with torch.inference_mode():
        gen_ids = gen_model.generate(**batch, max_new_tokens=32, num_beams=4)
    smoke_answer = gen_tokenizer.decode(gen_ids[0], skip_special_tokens=True).strip()
    result["smoke_generation"] = {
        "question": smoke_row.get("question"),
        "target": smoke_row.get("target"),
        "generated": smoke_answer,
        "generated_nonempty": bool(smoke_answer),
    }

    step("archive fine-tuned BART model", LOG_PATH)
    tar_directory(MODEL_DIR, MODEL_ARCHIVE_PATH)
    result["training"]["model_archive_path"] = str(MODEL_ARCHIVE_PATH)
    result["training"]["model_archive_size_bytes"] = int(MODEL_ARCHIVE_PATH.stat().st_size)

    result["ok"] = True
    STATUS_PATH.write_text("OK\n", encoding="utf-8")
    persist_result()
    write_json_file(REPORT_COPY_PATH, result)

    upload_json_status_safe(client, MINIO_BUCKET, MINIO_OUTPUT_PREFIX, OUTPUT_DIR, "uploading-artifacts", {"phase": "uploading-artifacts", "token": TOKEN}, result)

    step("upload artifacts", LOG_PATH)
    uploads = []
    uploads.append(upload_file(client, MINIO_BUCKET, MODEL_ARCHIVE_PATH, f"{MINIO_OUTPUT_PREFIX}/model/bart_finetuned_model.tar.gz", "application/gzip"))
    uploads.append(upload_file(client, MINIO_BUCKET, TRAIN_RETRIEVED_PATH, f"{MINIO_OUTPUT_PREFIX}/datasets/train.retrieved.jsonl", "application/json"))
    uploads.append(upload_file(client, MINIO_BUCKET, DEV_RETRIEVED_PATH, f"{MINIO_OUTPUT_PREFIX}/datasets/dev.retrieved.jsonl", "application/json"))
    uploads.append(upload_file(client, MINIO_BUCKET, LOG_PATH, f"{MINIO_OUTPUT_PREFIX}/logs/bart_train.log", "text/plain"))
    uploads.append(upload_file(client, MINIO_BUCKET, RESULT_PATH, f"{MINIO_OUTPUT_PREFIX}/reports/bart_train_result.json", "application/json"))
    result["minio"]["uploads"] = uploads
    result["minio"]["all_uploads_ok"] = True

    persist_result()
    write_json_file(REPORT_COPY_PATH, result)
    upload_file(client, MINIO_BUCKET, RESULT_PATH, f"{MINIO_OUTPUT_PREFIX}/reports/bart_train_result.json", "application/json")

    upload_json_status_safe(client, MINIO_BUCKET, MINIO_OUTPUT_PREFIX, OUTPUT_DIR, "finished", {"phase": "finished", "token": TOKEN, "ok": True, "model_archive_size_bytes": result["training"]["model_archive_size_bytes"]}, result)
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
        upload_json_status_safe(client, MINIO_BUCKET, MINIO_OUTPUT_PREFIX, OUTPUT_DIR, "error", {"phase": "error", "token": TOKEN, "error": repr(exc)}, result)
    except Exception:
        pass
    try:
        upload_file(client, MINIO_BUCKET, RESULT_PATH, f"{MINIO_OUTPUT_PREFIX}/reports/bart_train_result.json", "application/json")
    except Exception:
        pass
    try:
        if LOG_PATH.exists():
            upload_file(client, MINIO_BUCKET, LOG_PATH, f"{MINIO_OUTPUT_PREFIX}/logs/bart_train.log", "text/plain")
    except Exception:
        pass
    raise
