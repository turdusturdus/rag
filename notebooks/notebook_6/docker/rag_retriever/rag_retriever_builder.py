
import gzip
import json
import os
import shutil
import socket
import tarfile
import time
import traceback
from pathlib import Path
from typing import Any, Dict, List, Optional

import faiss
import numpy as np
import torch
from datasets import Dataset, Features, Sequence, Value, load_from_disk
from minio import Minio
from tqdm.auto import tqdm
from transformers import (
    DPRContextEncoder,
    DPRContextEncoderTokenizerFast,
    DPRQuestionEncoder,
    DPRQuestionEncoderTokenizerFast,
    RagRetriever,
)


def env_str(name: str, default: str = "") -> str:
    value = os.environ.get(name)
    return value.strip() if isinstance(value, str) and value.strip() else default


def env_int(name: str, default: int) -> int:
    try:
        return int(env_str(name, str(default)))
    except Exception:
        return int(default)


def write_json_file(path: Path, payload: dict) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return path


def step(message: str, log_path: Path) -> None:
    line = f"[RAG6-RETRIEVER] {time.strftime('%Y-%m-%d %H:%M:%S', time.gmtime())} UTC | {message}"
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


def upload_json_status_safe(
    client: Minio,
    bucket_name: str,
    output_prefix: str,
    output_dir: Path,
    stage: str,
    payload: dict,
    result: dict,
) -> None:
    tmp = output_dir / f"__status_{stage}.json"
    write_json_file(tmp, payload)
    object_name = f"{output_prefix}/status/{stage}.json"
    try:
        meta = upload_file(client, bucket_name, tmp, object_name, "application/json")
        result["minio"]["status_uploads"].append({"stage": stage, "ok": True, **meta})
    except Exception as exc:
        result["minio"]["status_uploads"].append(
            {"stage": stage, "ok": False, "object_name": object_name, "error": repr(exc)}
        )


def decompress_gzip_if_needed(src_path: Path, dst_path: Path) -> Path:
    if str(src_path).lower().endswith(".gz"):
        dst_path.parent.mkdir(parents=True, exist_ok=True)
        with gzip.open(src_path, "rb") as fin, open(dst_path, "wb") as fout:
            shutil.copyfileobj(fin, fout, length=8 * 1024 * 1024)
        return dst_path
    return src_path


def tar_directory(src_dir: Path, out_tar_gz: Path) -> Path:
    out_tar_gz.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(out_tar_gz, "w:gz") as tf:
        tf.add(src_dir, arcname=src_dir.name)
    return out_tar_gz


def sha256sum(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    import hashlib
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def gpu_smoke_test(device: torch.device) -> dict:
    x = torch.randn(64, 64, device=device)
    y = x @ x.T
    return {"ok": True, "value": float(y.mean().item())}


def value_at(values: Optional[List[Any]], idx: int, default: Any = "") -> Any:
    if values is None:
        return default
    try:
        return values[idx]
    except Exception:
        return default


def normalize_batch(batch: Dict[str, Any], indices: List[int]) -> Dict[str, List[str]]:
    n = len(indices)
    ids_src = batch.get("id")
    title_src = batch.get("title") if batch.get("title") is not None else batch.get("wikipedia_title")
    text_src = batch.get("text") if batch.get("text") is not None else batch.get("contents")
    wikipedia_src = batch.get("wikipedia_id")
    out = {"id": [], "title": [], "text": [], "wikipedia_id": []}
    for local_i in range(n):
        fallback_no = indices[local_i] + 1
        passage_id = str(value_at(ids_src, local_i, f"passage_{fallback_no}") or f"passage_{fallback_no}").strip()
        title = str(value_at(title_src, local_i, "") or "").strip()
        text = str(value_at(text_src, local_i, "") or "").strip()
        wikipedia_id = str(value_at(wikipedia_src, local_i, "") or "").strip()
        if not wikipedia_id:
            wikipedia_id = passage_id.split("_", 1)[0]
        out["id"].append(passage_id)
        out["title"].append(title)
        out["text"].append(text)
        out["wikipedia_id"].append(wikipedia_id)
    return out


def safe_doc_preview(doc_dicts: Any, max_docs: int = 3) -> List[Dict[str, str]]:
    previews: List[Dict[str, str]] = []
    if not doc_dicts:
        return previews
    docs0 = doc_dicts[0] if isinstance(doc_dicts, list) else doc_dicts
    if isinstance(docs0, dict):
        titles = docs0.get("title", [])
        texts = docs0.get("text", [])
        ids = docs0.get("id", [])
        wikipedia_ids = docs0.get("wikipedia_id", [])
        for i in range(min(max_docs, len(texts))):
            previews.append(
                {
                    "id": str(value_at(ids, i, "")),
                    "wikipedia_id": str(value_at(wikipedia_ids, i, "")),
                    "title": str(value_at(titles, i, ""))[:120],
                    "text_preview": str(value_at(texts, i, ""))[:220],
                }
            )
    return previews


TOKEN = env_str("RAG_RETRIEVER_TOKEN")
INSTANCE_LABEL = env_str("INSTANCE_LABEL")
CONTAINER_IMAGE = env_str("CONTAINER_IMAGE")
RESULT_PATH = Path(env_str("RESULT_PATH", "/workspace/rag_retriever_result.json"))
STATUS_PATH = Path(env_str("STATUS_PATH", "/workspace/rag_retriever_status.txt"))

MINIO_ENDPOINT = env_str("MINIO_ENDPOINT")
MINIO_ACCESS_KEY = env_str("MINIO_ACCESS_KEY")
MINIO_SECRET_KEY = env_str("MINIO_SECRET_KEY")
MINIO_BUCKET = env_str("MINIO_BUCKET")
MINIO_INPUT_PREFIX = env_str("MINIO_INPUT_PREFIX").rstrip("/")
MINIO_OUTPUT_PREFIX = env_str("MINIO_OUTPUT_PREFIX").rstrip("/")

DPR_CTX_MODEL = env_str("DPR_CTX_MODEL", "facebook/dpr-ctx_encoder-single-nq-base")
DPR_QUESTION_MODEL = env_str("DPR_QUESTION_MODEL", "facebook/dpr-question_encoder-single-nq-base")
RAG_RETRIEVER_BASE_MODEL = env_str("RAG_RETRIEVER_BASE_MODEL", "facebook/rag-sequence-nq")

PASSAGE_BATCH_SIZE = env_int("RAG_RETRIEVER_PASSAGE_BATCH_SIZE", 64)
MAX_PASSAGE_LENGTH = env_int("RAG_RETRIEVER_MAX_PASSAGE_LENGTH", 256)
MAX_QUERY_LENGTH = env_int("RAG_RETRIEVER_MAX_QUERY_LENGTH", 128)
VECTOR_SIZE = env_int("RAG_RETRIEVER_VECTOR_SIZE", 768)
N_DOCS = env_int("RAG_RETRIEVER_N_DOCS", 10)
MAX_PASSAGES = env_int("RAG_RETRIEVER_MAX_PASSAGES", 0)
INDEX_KIND = env_str("RAG_RETRIEVER_INDEX_KIND", "hnsw").lower()
HNSW_M = env_int("RAG_RETRIEVER_HNSW_M", 128)
HNSW_EF_CONSTRUCTION = env_int("RAG_RETRIEVER_HNSW_EF_CONSTRUCTION", 200)

WORKDIR = Path("/workspace/rag_retriever_job")
INPUT_DIR = WORKDIR / "input"
OUTPUT_DIR = WORKDIR / "output"
ARTIFACT_DIR = OUTPUT_DIR / "rag_retriever_artifacts"
DATASET_DIR = ARTIFACT_DIR / "hf_dataset"
FAISS_INDEX_PATH = ARTIFACT_DIR / "hf_passages.faiss"
PREPARED_JSONL_PATH = ARTIFACT_DIR / "passages.rag_format.preview.jsonl"
MANIFEST_PATH = ARTIFACT_DIR / "manifest.json"
REPORT_COPY_PATH = ARTIFACT_DIR / "retriever_report.json"
ARCHIVE_PATH = OUTPUT_DIR / "rag_retriever_artifacts.tar.gz"
LOG_PATH = OUTPUT_DIR / "rag_retriever_builder.log"

for path in [WORKDIR, INPUT_DIR, OUTPUT_DIR, ARTIFACT_DIR]:
    path.mkdir(parents=True, exist_ok=True)

client = Minio(MINIO_ENDPOINT, access_key=MINIO_ACCESS_KEY, secret_key=MINIO_SECRET_KEY, secure=False)

result = {
    "test": "rag6-retriever-build",
    "ok": False,
    "token": TOKEN,
    "instance_label": INSTANCE_LABEL,
    "container_image": CONTAINER_IMAGE,
    "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    "hostname": socket.gethostname(),
    "gpu": {},
    "models": {
        "dpr_ctx": DPR_CTX_MODEL,
        "dpr_question": DPR_QUESTION_MODEL,
        "rag_retriever_base": RAG_RETRIEVER_BASE_MODEL,
    },
    "fixed_nonparametric_memory": {
        "faiss_index_fixed_for_all_experiments": True,
        "document_embeddings_fixed_for_all_experiments": True,
        "dpr_context_encoder_representations_fixed_for_all_experiments": True,
        "dpr_context_encoder_trained_later": False,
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
    "dataset": {},
    "index": {},
    "retriever_validation": {},
    "timings_s": {},
}


def persist_result() -> None:
    write_json_file(RESULT_PATH, result)


try:
    with open(LOG_PATH, "a", encoding="utf-8") as logf:
        logf.write(f"RagRetriever build started: {time.strftime('%Y-%m-%d %H:%M:%S', time.gmtime())} UTC\n")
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
        raise RuntimeError("CUDA nie jest dostępna w kontenerze — sekcja 3.1 wymaga GPU.")
    result["gpu"]["smoke_test"] = gpu_smoke_test(device)
    upload_json_status_safe(client, MINIO_BUCKET, MINIO_OUTPUT_PREFIX, OUTPUT_DIR, "gpu-smoke-ok", {"phase": "gpu-smoke-ok", "token": TOKEN, "device_name": result["gpu"].get("device_name")}, result)

    passages_download_errors = []
    passages_src = None
    for object_basename, local_path, compressed in [
        ("passages.jsonl.gz", INPUT_DIR / "passages.jsonl.gz", True),
        ("passages.jsonl", INPUT_DIR / "passages.jsonl", False),
    ]:
        object_name = f"{MINIO_INPUT_PREFIX}/{object_basename}"
        try:
            step(f"download {object_name}", LOG_PATH)
            client.fget_object(MINIO_BUCKET, object_name, str(local_path))
            passages_src = local_path
            result["minio"]["downloads"].append({"object_name": object_name, "local_path": str(local_path), "size_bytes": int(local_path.stat().st_size), "compressed": compressed})
            break
        except Exception as exc:
            passages_download_errors.append({"object_name": object_name, "error": repr(exc)})
    if passages_src is None:
        raise FileNotFoundError(f"Nie udało się pobrać passages.jsonl(.gz): {passages_download_errors}")

    passages_jsonl = decompress_gzip_if_needed(passages_src, INPUT_DIR / "passages.jsonl")
    result["dataset"]["source_passages_path"] = str(passages_jsonl)
    result["dataset"]["source_passages_size_bytes"] = int(passages_jsonl.stat().st_size)

    step("load passages as datasets.Dataset", LOG_PATH)
    t_load = time.time()
    dataset = Dataset.from_json(str(passages_jsonl))
    result["timings_s"]["load_dataset"] = round(time.time() - t_load, 2)
    result["dataset"]["raw_columns"] = list(dataset.column_names)
    result["dataset"]["raw_num_rows"] = int(dataset.num_rows)

    if MAX_PASSAGES > 0:
        dataset = dataset.select(range(min(MAX_PASSAGES, dataset.num_rows)))
        result["dataset"]["debug_max_passages"] = int(MAX_PASSAGES)

    step("normalize passage columns for RagRetriever", LOG_PATH)
    t_norm = time.time()
    dataset = dataset.map(normalize_batch, batched=True, with_indices=True, desc="Normalize passages")
    remove_cols = [c for c in dataset.column_names if c not in {"id", "title", "text", "wikipedia_id"}]
    if remove_cols:
        dataset = dataset.remove_columns(remove_cols)
    dataset = dataset.filter(lambda row: bool(str(row.get("text") or "").strip()), desc="Drop empty passages")
    result["timings_s"]["normalize"] = round(time.time() - t_norm, 2)
    result["dataset"]["normalized_columns"] = list(dataset.column_names)
    result["dataset"]["normalized_num_rows"] = int(dataset.num_rows)

    step("load DPR context encoder", LOG_PATH)
    ctx_tokenizer = DPRContextEncoderTokenizerFast.from_pretrained(DPR_CTX_MODEL)
    ctx_encoder = DPRContextEncoder.from_pretrained(DPR_CTX_MODEL).to(device).eval()
    hidden_size = int(getattr(ctx_encoder.config, "projection_dim", 0) or ctx_encoder.config.hidden_size)
    result["index"]["hidden_size"] = hidden_size
    if hidden_size != VECTOR_SIZE:
        result["index"]["vector_size_warning"] = f"Konfiguracja VECTOR_SIZE={VECTOR_SIZE}, model zwraca {hidden_size}."

    def embed_batch(batch: Dict[str, List[str]]) -> Dict[str, Any]:
        inputs = ctx_tokenizer(
            batch["title"],
            batch["text"],
            truncation=True,
            padding="longest",
            max_length=MAX_PASSAGE_LENGTH,
            return_tensors="pt",
        )
        inputs = {k: v.to(device) for k, v in inputs.items()}
        with torch.inference_mode():
            embeddings = ctx_encoder(**inputs).pooler_output
        return {"embeddings": embeddings.detach().cpu().numpy().astype("float32")}

    features = Features(
        {
            "id": Value("string"),
            "title": Value("string"),
            "text": Value("string"),
            "wikipedia_id": Value("string"),
            "embeddings": Sequence(Value("float32")),
        }
    )

    step("encode passages with DPR context encoder", LOG_PATH)
    t_embed = time.time()
    dataset = dataset.map(
        embed_batch,
        batched=True,
        batch_size=PASSAGE_BATCH_SIZE,
        features=features,
        desc="DPR context embeddings",
    )
    result["timings_s"]["embedding"] = round(time.time() - t_embed, 2)
    result["dataset"]["features"] = str(dataset.features)
    result["dataset"]["num_rows_with_embeddings"] = int(dataset.num_rows)

    step("save normalized JSONL preview for audit", LOG_PATH)
    with open(PREPARED_JSONL_PATH, "w", encoding="utf-8") as fout:
        for row in dataset.select(range(min(1000, dataset.num_rows))):
            payload = {k: row[k] for k in ["id", "title", "text", "wikipedia_id"]}
            fout.write(json.dumps(payload, ensure_ascii=False) + "\n")
    result["dataset"]["prepared_jsonl_preview_path"] = str(PREPARED_JSONL_PATH)
    result["dataset"]["prepared_jsonl_preview_rows"] = min(1000, dataset.num_rows)

    step("save Hugging Face dataset to disk", LOG_PATH)
    DATASET_DIR.parent.mkdir(parents=True, exist_ok=True)
    t_save_dataset = time.time()
    dataset.save_to_disk(str(DATASET_DIR))
    result["timings_s"]["save_dataset"] = round(time.time() - t_save_dataset, 2)
    result["dataset"]["hf_dataset_dir"] = str(DATASET_DIR)
    result["dataset"]["hf_dataset_dir_exists"] = DATASET_DIR.exists()

    step("build FAISS index", LOG_PATH)
    t_index = time.time()
    metric_type = faiss.METRIC_INNER_PRODUCT
    if INDEX_KIND == "hnsw":
        custom_index = faiss.IndexHNSWFlat(hidden_size, HNSW_M, metric_type)
        custom_index.hnsw.efConstruction = HNSW_EF_CONSTRUCTION
        dataset.add_faiss_index(column="embeddings", custom_index=custom_index)
        index_type = f"IndexHNSWFlat(m={HNSW_M}, efConstruction={HNSW_EF_CONSTRUCTION})"
    elif INDEX_KIND == "exact":
        dataset.add_faiss_index(column="embeddings", metric_type=metric_type)
        index_type = "IndexFlatIP"
    else:
        raise ValueError(f"Nieobsługiwany RAG_RETRIEVER_INDEX_KIND={INDEX_KIND!r}; użyj 'hnsw' albo 'exact'.")
    dataset.save_faiss_index("embeddings", str(FAISS_INDEX_PATH))
    result["timings_s"]["faiss_index"] = round(time.time() - t_index, 2)
    result["index"].update(
        {
            "index_kind": INDEX_KIND,
            "index_type": index_type,
            "metric": "inner_product",
            "faiss_index_path": str(FAISS_INDEX_PATH),
            "faiss_index_exists": FAISS_INDEX_PATH.exists(),
            "faiss_index_size_bytes": int(FAISS_INDEX_PATH.stat().st_size) if FAISS_INDEX_PATH.exists() else 0,
            "faiss_index_sha256": sha256sum(FAISS_INDEX_PATH) if FAISS_INDEX_PATH.exists() else None,
            "ntotal": int(dataset.get_index("embeddings").faiss_index.ntotal),
        }
    )

    upload_json_status_safe(client, MINIO_BUCKET, MINIO_OUTPUT_PREFIX, OUTPUT_DIR, "indexed", {"phase": "indexed", "token": TOKEN, "rows": int(dataset.num_rows), "ntotal": result["index"]["ntotal"]}, result)

    step("validate saved dataset + FAISS with RagRetriever", LOG_PATH)
    t_validate = time.time()
    indexed_dataset = load_from_disk(str(DATASET_DIR))
    indexed_dataset.load_faiss_index("embeddings", str(FAISS_INDEX_PATH))
    retriever = RagRetriever.from_pretrained(
        RAG_RETRIEVER_BASE_MODEL,
        index_name="custom",
        indexed_dataset=indexed_dataset,
    )
    retriever.config.n_docs = N_DOCS
    retriever.init_retrieval()

    q_tokenizer = DPRQuestionEncoderTokenizerFast.from_pretrained(DPR_QUESTION_MODEL)
    q_encoder = DPRQuestionEncoder.from_pretrained(DPR_QUESTION_MODEL).to(device).eval()
    smoke_question = env_str("RAG_RETRIEVER_SMOKE_QUESTION", "What is the capital of Poland?")
    q_inputs = q_tokenizer(smoke_question, truncation=True, padding=True, max_length=MAX_QUERY_LENGTH, return_tensors="pt")
    q_inputs = {k: v.to(device) for k, v in q_inputs.items()}
    with torch.inference_mode():
        q_emb = q_encoder(**q_inputs).pooler_output.detach().cpu().numpy().astype("float32")
    retrieved_doc_embeds, doc_ids, doc_dicts = retriever.retrieve(q_emb, n_docs=N_DOCS)
    result["timings_s"]["retriever_validation"] = round(time.time() - t_validate, 2)
    result["retriever_validation"] = {
        "base_model": RAG_RETRIEVER_BASE_MODEL,
        "smoke_question": smoke_question,
        "n_docs": N_DOCS,
        "doc_ids_shape": list(doc_ids.shape),
        "retrieved_doc_embeds_shape": list(retrieved_doc_embeds.shape),
        "doc_ids": doc_ids.tolist(),
        "doc_previews": safe_doc_preview(doc_dicts, max_docs=min(5, N_DOCS)),
        "ok": bool(doc_ids.shape == (1, N_DOCS) and retrieved_doc_embeds.shape[1] == N_DOCS),
    }
    if not result["retriever_validation"]["ok"]:
        raise RuntimeError("Walidacja RagRetriever nie zwróciła oczekiwanych dokumentów.")

    manifest = {
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "bundle": env_str("BUNDLE_NAME", "dataset_ks_100MB__tasks_3pct"),
        "models": result["models"],
        "fixed_nonparametric_memory": result["fixed_nonparametric_memory"],
        "dataset": result["dataset"],
        "index": result["index"],
        "retriever_validation": result["retriever_validation"],
    }
    write_json_file(MANIFEST_PATH, manifest)

    result["ok"] = True
    STATUS_PATH.write_text("OK\n", encoding="utf-8")
    persist_result()
    write_json_file(REPORT_COPY_PATH, result)

    step("archive RagRetriever artifacts", LOG_PATH)
    tar_directory(ARTIFACT_DIR, ARCHIVE_PATH)
    result["archive"] = {
        "path": str(ARCHIVE_PATH),
        "size_bytes": int(ARCHIVE_PATH.stat().st_size),
        "sha256": sha256sum(ARCHIVE_PATH),
    }
    persist_result()
    write_json_file(REPORT_COPY_PATH, result)

    upload_json_status_safe(client, MINIO_BUCKET, MINIO_OUTPUT_PREFIX, OUTPUT_DIR, "uploading-artifacts", {"phase": "uploading-artifacts", "token": TOKEN}, result)

    step("upload artifacts to MinIO", LOG_PATH)
    uploads = []
    uploads.append(upload_file(client, MINIO_BUCKET, ARCHIVE_PATH, f"{MINIO_OUTPUT_PREFIX}/retriever/rag_retriever_artifacts.tar.gz", "application/gzip"))
    uploads.append(upload_file(client, MINIO_BUCKET, LOG_PATH, f"{MINIO_OUTPUT_PREFIX}/logs/rag_retriever_builder.log", "text/plain"))
    uploads.append(upload_file(client, MINIO_BUCKET, RESULT_PATH, f"{MINIO_OUTPUT_PREFIX}/reports/rag_retriever_result.json", "application/json"))
    result["minio"]["uploads"] = uploads
    result["minio"]["all_uploads_ok"] = True
    persist_result()
    upload_file(client, MINIO_BUCKET, RESULT_PATH, f"{MINIO_OUTPUT_PREFIX}/reports/rag_retriever_result.json", "application/json")
    upload_json_status_safe(
        client,
        MINIO_BUCKET,
        MINIO_OUTPUT_PREFIX,
        OUTPUT_DIR,
        "finished",
        {"phase": "finished", "token": TOKEN, "ok": True, "rows": int(dataset.num_rows), "ntotal": result["index"]["ntotal"], "archive_size_bytes": result["archive"]["size_bytes"]},
        result,
    )
    step("done", LOG_PATH)

except Exception as exc:
    result["ok"] = False
    result["error"] = repr(exc)
    result["traceback"] = traceback.format_exc()
    try:
        RESULT_PATH.parent.mkdir(parents=True, exist_ok=True)
        STATUS_PATH.parent.mkdir(parents=True, exist_ok=True)
        persist_result()
        STATUS_PATH.write_text("ERROR\n", encoding="utf-8")
    except Exception:
        pass
    try:
        upload_json_status_safe(client, MINIO_BUCKET, MINIO_OUTPUT_PREFIX, OUTPUT_DIR, "error", {"phase": "error", "token": TOKEN, "error": repr(exc), "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}, result)
    except Exception:
        pass
    try:
        upload_file(client, MINIO_BUCKET, RESULT_PATH, f"{MINIO_OUTPUT_PREFIX}/reports/rag_retriever_result.json", "application/json")
    except Exception:
        pass
    try:
        if LOG_PATH.exists():
            upload_file(client, MINIO_BUCKET, LOG_PATH, f"{MINIO_OUTPUT_PREFIX}/logs/rag_retriever_builder.log", "text/plain")
    except Exception:
        pass
    raise
