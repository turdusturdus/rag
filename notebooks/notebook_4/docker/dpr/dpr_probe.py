
import gzip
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

import faiss
import torch
import torch.nn.functional as F
from minio import Minio
from tqdm.auto import tqdm
from transformers import AutoTokenizer, DPRContextEncoder, DPRQuestionEncoder


def env_str(name: str, default: str = "") -> str:
    value = os.environ.get(name)
    return value.strip() if isinstance(value, str) and value.strip() else default


def env_int(name: str, default: int) -> int:
    try:
        return int(env_str(name, str(default)))
    except Exception:
        return int(default)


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


def write_jsonl(path: Path, rows) -> int:
    written = 0
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            written += 1
    return written


def count_lines(path: Path) -> int:
    with open_text_auto(path) as f:
        return sum(1 for line in f if line.strip())


def write_json_file(path: Path, payload: dict) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return path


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


def extract_metrics_from_kilt_stdout(text: str) -> dict:
    pairs = re.findall(r"\('([^']+)',\s*([0-9.]+)\)", text or "")
    return {key: float(value) for key, value in pairs}


def tar_directory(src_dir: Path, out_tar_gz: Path) -> Path:
    with tarfile.open(out_tar_gz, "w:gz") as tf:
        tf.add(src_dir, arcname=src_dir.name)
    return out_tar_gz


def step(msg: str, log_path: Path):
    stamp = time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime())
    line = f"[DPR] {stamp} UTC | {msg}"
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
    emb = torch.nn.Embedding(512, 64).to(device)
    idx = torch.randint(0, 512, (256,), device=device)
    z = emb(idx).sum()
    value = (y.mean() + z).item()
    return {"ok": True, "value": float(value)}


TOKEN = env_str("DPR_TEST_TOKEN")
INSTANCE_LABEL = env_str("INSTANCE_LABEL")
CONTAINER_IMAGE = env_str("CONTAINER_IMAGE")
RESULT_PATH = Path(env_str("RESULT_PATH", "/workspace/dpr_probe_result.json"))
STATUS_PATH = Path(env_str("STATUS_PATH", "/workspace/dpr_probe_status.txt"))

MINIO_ENDPOINT = env_str("MINIO_ENDPOINT")
MINIO_ACCESS_KEY = env_str("MINIO_ACCESS_KEY")
MINIO_SECRET_KEY = env_str("MINIO_SECRET_KEY")
MINIO_BUCKET = env_str("MINIO_BUCKET")
MINIO_INPUT_PREFIX = env_str("MINIO_INPUT_PREFIX").rstrip("/")
MINIO_OUTPUT_PREFIX = env_str("MINIO_OUTPUT_PREFIX").rstrip("/")

DPR_CTX_MODEL = env_str("DPR_CTX_MODEL")
DPR_QUESTION_MODEL = env_str("DPR_QUESTION_MODEL")
PASSAGE_BATCH_SIZE = env_int("DPR_PASSAGE_BATCH_SIZE", 64)
QUERY_BATCH_SIZE = env_int("DPR_QUERY_BATCH_SIZE", 32)
TOPK_PASSAGES = env_int("DPR_TOPK_PASSAGES", 1000)
TOPK_PAGES = env_int("DPR_TOPK_PAGES", 100)
MAX_PASSAGE_LENGTH = env_int("DPR_MAX_PASSAGE_LENGTH", 256)
MAX_QUERY_LENGTH = env_int("DPR_MAX_QUERY_LENGTH", 128)
KS_FOR_EVAL = env_str("DPR_KS_VALUES", "1,20,100")

WORKDIR = Path("/workspace/dpr_job")
INPUT_DIR = WORKDIR / "input"
OUTPUT_DIR = WORKDIR / "output"
INDEX_DIR = WORKDIR / "dpr_index"
PREDICTIONS_PATH = OUTPUT_DIR / "dpr.test.jsonl"
METRICS_PATH = OUTPUT_DIR / "dpr.test.metrics.txt"
LOG_PATH = OUTPUT_DIR / "dpr_probe.log"
INDEX_ARCHIVE_PATH = OUTPUT_DIR / "dpr.index.tar.gz"

PASSAGE_IDS_PATH = INDEX_DIR / "passage_ids.txt"
WIKIPEDIA_IDS_PATH = INDEX_DIR / "wikipedia_ids.txt"
INDEX_FAISS_PATH = INDEX_DIR / "faiss.index"
INDEX_META_PATH = INDEX_DIR / "index_meta.json"

for path in [WORKDIR, INPUT_DIR, OUTPUT_DIR, INDEX_DIR]:
    path.mkdir(parents=True, exist_ok=True)

client = Minio(
    MINIO_ENDPOINT,
    access_key=MINIO_ACCESS_KEY,
    secret_key=MINIO_SECRET_KEY,
    secure=False,
)

result = {
    "test": "dpr-kilt",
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
    "bundle": {},
    "index": {},
    "retrieval": {},
    "metrics": {},
    "commands": {},
    "timings_s": {},
}


def persist_result():
    write_json_file(RESULT_PATH, result)


try:
    with open(LOG_PATH, "a", encoding="utf-8") as logf:
        logf.write(f"DPR probe started: {time.strftime('%Y-%m-%d %H:%M:%S', time.gmtime())} UTC\n")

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

    step("probe nvidia-smi", LOG_PATH)
    nvidia_smi = run_cmd(["bash", "-lc", "nvidia-smi || true"], log_path=LOG_PATH)
    result["commands"]["nvidia_smi"] = {
        "cmd": nvidia_smi["cmd"],
        "returncode": nvidia_smi["returncode"],
        "stdout_tail": nvidia_smi.get("stdout", "")[-4000:],
        "stderr_tail": nvidia_smi.get("stderr", "")[-4000:],
    }
    driver_match = re.search(r"Driver Version:\s*([0-9.]+)", nvidia_smi.get("stdout") or "")
    if driver_match:
        result["gpu"]["nvidia_driver_version"] = driver_match.group(1)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    result["gpu"] = {
        **result.get("gpu", {}),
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
            f"torch.version.cuda={getattr(torch.version, 'cuda', None)!r}; "
            f"nvidia_driver_version={result['gpu'].get('nvidia_driver_version')!r}."
        )

    step("gpu smoke test", LOG_PATH)
    smoke = gpu_smoke_test(device)
    result["gpu"]["smoke_test"] = smoke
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
            "torch_cuda_version": result["gpu"].get("torch_cuda_version"),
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
            client.fget_object(MINIO_BUCKET, object_name, str(local_path))
            passages_path = local_path
            result["minio"]["downloads"].append(
                {
                    "object_name": object_name,
                    "local_path": str(local_path),
                    "size_bytes": int(local_path.stat().st_size),
                    "compressed": bool(is_gzip),
                }
            )
            break
        except Exception as e:
            passages_download_errors.append({"object_name": object_name, "error": repr(e)})

    if passages_path is None:
        raise FileNotFoundError(
            f"Nie udało się pobrać passages.jsonl ani passages.jsonl.gz z prefixu {MINIO_INPUT_PREFIX}: "
            f"{passages_download_errors}"
        )

    required_objects = [
        ("test.jsonl", INPUT_DIR / "test.jsonl"),
    ]
    optional_objects = [
        ("statistics.json", INPUT_DIR / "statistics.json"),
    ]

    for object_basename, local_path in required_objects:
        object_name = f"{MINIO_INPUT_PREFIX}/{object_basename}"
        step(f"download {object_name}", LOG_PATH)
        client.fget_object(MINIO_BUCKET, object_name, str(local_path))
        result["minio"]["downloads"].append(
            {
                "object_name": object_name,
                "local_path": str(local_path),
                "size_bytes": int(local_path.stat().st_size),
                "compressed": False,
            }
        )

    for object_basename, local_path in optional_objects:
        object_name = f"{MINIO_INPUT_PREFIX}/{object_basename}"
        try:
            step(f"download optional {object_name}", LOG_PATH)
            client.fget_object(MINIO_BUCKET, object_name, str(local_path))
            result["minio"]["downloads"].append(
                {
                    "object_name": object_name,
                    "local_path": str(local_path),
                    "size_bytes": int(local_path.stat().st_size),
                    "compressed": False,
                }
            )
        except Exception:
            step(f"optional object missing or skipped: {object_name}", LOG_PATH)

    test_path = INPUT_DIR / "test.jsonl"
    stats_path = INPUT_DIR / "statistics.json"

    result["bundle"] = {
        "passages_path": str(passages_path),
        "passages_compressed": str(passages_path).lower().endswith(".gz"),
        "passages_size_bytes": int(passages_path.stat().st_size),
        "test_path": str(test_path),
        "statistics_path": str(stats_path) if stats_path.exists() else None,
        "test_size_bytes": int(test_path.stat().st_size),
        "test_questions": int(count_lines(test_path)),
    }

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
            "test_questions": result["bundle"]["test_questions"],
        },
        result,
    )

    step("load DPR tokenizers and encoders", LOG_PATH)
    t_models = time.time()
    ctx_tokenizer = AutoTokenizer.from_pretrained(DPR_CTX_MODEL)
    q_tokenizer = AutoTokenizer.from_pretrained(DPR_QUESTION_MODEL)
    ctx_encoder = DPRContextEncoder.from_pretrained(DPR_CTX_MODEL).to(device).eval()
    q_encoder = DPRQuestionEncoder.from_pretrained(DPR_QUESTION_MODEL).to(device).eval()
    hidden_size = int(getattr(ctx_encoder.config, "projection_dim", 0) or ctx_encoder.config.hidden_size)
    result["timings_s"]["load_models"] = round(time.time() - t_models, 2)

    upload_json_status_safe(
        client,
        MINIO_BUCKET,
        MINIO_OUTPUT_PREFIX,
        OUTPUT_DIR,
        "models-loaded",
        {
            "phase": "models-loaded",
            "token": TOKEN,
            "hidden_size": hidden_size,
        },
        result,
    )

    step("build passage index", LOG_PATH)
    t_index = time.time()
    index = faiss.IndexFlatIP(hidden_size)

    total_passages = 0
    indexed_passages_box = [0]
    batch_titles = []
    batch_texts = []
    batch_pids = []
    batch_wids = []

    pid_f = open(PASSAGE_IDS_PATH, "w", encoding="utf-8")
    wid_f = open(WIKIPEDIA_IDS_PATH, "w", encoding="utf-8")

    def flush_passage_batch():
        if not batch_texts:
            return
        inputs = ctx_tokenizer(
            batch_titles,
            batch_texts,
            padding=True,
            truncation=True,
            max_length=MAX_PASSAGE_LENGTH,
            return_tensors="pt",
        )
        inputs = {k: v.to(device) for k, v in inputs.items()}
        with torch.inference_mode():
            embeds = ctx_encoder(**inputs).pooler_output
            embeds = F.normalize(embeds, p=2, dim=1)
        embeds_np = embeds.detach().cpu().float().numpy()
        index.add(embeds_np)
        for pid, wid in zip(batch_pids, batch_wids):
            pid_f.write(str(pid).strip() + "\n")
            wid_f.write(str(wid).strip() + "\n")
        indexed_passages_box[0] += len(batch_pids)
        batch_titles.clear()
        batch_texts.clear()
        batch_pids.clear()
        batch_wids.clear()

    for obj in tqdm(read_jsonl(passages_path), desc="DPR passages", unit="psg", mininterval=10.0):
        total_passages += 1
        pid = str(obj.get("id") or "").strip() or f"passage_{total_passages}"
        wid = str(obj.get("wikipedia_id") or pid.split("_", 1)[0]).strip()
        title = str(obj.get("title") or obj.get("wikipedia_title") or "").strip()
        text = str(obj.get("text") or obj.get("contents") or "").strip()
        if not text:
            continue
        batch_titles.append(title)
        batch_texts.append(text)
        batch_pids.append(pid)
        batch_wids.append(wid)
        if len(batch_texts) >= PASSAGE_BATCH_SIZE:
            flush_passage_batch()
            if indexed_passages_box[0] and indexed_passages_box[0] % 50000 == 0:
                upload_json_status_safe(
                    client,
                    MINIO_BUCKET,
                    MINIO_OUTPUT_PREFIX,
                    OUTPUT_DIR,
                    "index-progress",
                    {
                        "phase": "index-progress",
                        "token": TOKEN,
                        "passages_indexed": indexed_passages_box[0],
                    },
                    result,
                )

    flush_passage_batch()
    pid_f.close()
    wid_f.close()

    faiss.write_index(index, str(INDEX_FAISS_PATH))
    index_meta = {
        "hidden_size": hidden_size,
        "passages_seen": total_passages,
        "passages_indexed": indexed_passages_box[0],
        "faiss_type": type(index).__name__,
    }
    INDEX_META_PATH.write_text(json.dumps(index_meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    result["index"] = {
        "index_dir": str(INDEX_DIR),
        "exists": INDEX_FAISS_PATH.exists(),
        "passages_seen": total_passages,
        "passages_indexed": indexed_passages_box[0],
        "faiss_index_path": str(INDEX_FAISS_PATH),
        "metadata_path": str(INDEX_META_PATH),
        "hidden_size": hidden_size,
    }
    result["timings_s"]["build_index"] = round(time.time() - t_index, 2)

    upload_json_status_safe(
        client,
        MINIO_BUCKET,
        MINIO_OUTPUT_PREFIX,
        OUTPUT_DIR,
        "indexed",
        {
            "phase": "indexed",
            "token": TOKEN,
            "passages_seen": total_passages,
            "passages_indexed": indexed_passages_box[0],
        },
        result,
    )

    step("load row to wikipedia id mapping", LOG_PATH)
    with open(WIKIPEDIA_IDS_PATH, "r", encoding="utf-8") as f:
        row_to_wid = [line.strip() for line in f if line.strip()]

    step("run query encoding and retrieval", LOG_PATH)
    t_retrieval = time.time()
    predictions = []
    batch_qids = []
    batch_questions = []

    def flush_query_batch():
        if not batch_questions:
            return
        inputs = q_tokenizer(
            batch_questions,
            padding=True,
            truncation=True,
            max_length=MAX_QUERY_LENGTH,
            return_tensors="pt",
        )
        inputs = {k: v.to(device) for k, v in inputs.items()}
        with torch.inference_mode():
            q_embeds = q_encoder(**inputs).pooler_output
            q_embeds = F.normalize(q_embeds, p=2, dim=1)
        q_embeds_np = q_embeds.detach().cpu().float().numpy()
        _dist, inds = index.search(q_embeds_np, TOPK_PASSAGES)
        for qid, question, idxs in zip(batch_qids, batch_questions, inds):
            wid_candidates = []
            for idx in idxs:
                idx = int(idx)
                if idx < 0 or idx >= len(row_to_wid):
                    continue
                wid = row_to_wid[idx]
                if wid and wid not in wid_candidates:
                    wid_candidates.append(wid)
                if len(wid_candidates) >= TOPK_PAGES:
                    break
            predictions.append(
                {
                    "id": qid,
                    "input": question,
                    "output": [
                        {
                            "answer": "",
                            "provenance": [{"wikipedia_id": str(w), "title": ""} for w in wid_candidates],
                        }
                    ],
                }
            )
        batch_qids.clear()
        batch_questions.clear()

    for ex in tqdm(read_jsonl(test_path), total=result["bundle"]["test_questions"], desc="DPR queries", unit="q", mininterval=1.0):
        qid = str(ex.get("id") or "").strip()
        question = str(ex.get("input") or "").strip()
        if not qid or not question:
            continue
        batch_qids.append(qid)
        batch_questions.append(question)
        if len(batch_questions) >= QUERY_BATCH_SIZE:
            flush_query_batch()
    flush_query_batch()

    predictions_written = write_jsonl(PREDICTIONS_PATH, predictions)
    result["retrieval"] = {
        "topk_pages": TOPK_PAGES,
        "topk_passages": TOPK_PASSAGES,
        "predictions_written": predictions_written,
        "predictions_path": str(PREDICTIONS_PATH),
    }
    result["timings_s"]["retrieval"] = round(time.time() - t_retrieval, 2)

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

    step("start kilt eval retrieval", LOG_PATH)
    eval_cmd = [sys.executable, "/opt/KILT/kilt/eval_retrieval.py", str(PREDICTIONS_PATH), str(test_path), "--ks", KS_FOR_EVAL]
    eval_res = run_cmd(eval_cmd, cwd=WORKDIR, log_path=LOG_PATH)
    result["commands"]["eval"] = {
        "cmd": eval_res["cmd"],
        "returncode": eval_res["returncode"],
        "elapsed_s": eval_res["elapsed_s"],
        "stdout_tail": eval_res.get("stdout", "")[-4000:],
        "stderr_tail": eval_res.get("stderr", "")[-4000:],
    }
    if eval_res["returncode"] != 0:
        raise RuntimeError(f"kilt.eval_retrieval zakończył się kodem {eval_res['returncode']}")

    METRICS_PATH.write_text(eval_res["stdout"], encoding="utf-8")
    metrics = extract_metrics_from_kilt_stdout(eval_res["stdout"])
    result["metrics"] = metrics

    tar_directory(INDEX_DIR, INDEX_ARCHIVE_PATH)
    result["index"]["archive_path"] = str(INDEX_ARCHIVE_PATH)
    result["index"]["archive_size_bytes"] = int(INDEX_ARCHIVE_PATH.stat().st_size)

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
    uploads.append(upload_file(client, MINIO_BUCKET, PREDICTIONS_PATH, f"{MINIO_OUTPUT_PREFIX}/predictions/dpr.test.jsonl", "application/json"))
    uploads.append(upload_file(client, MINIO_BUCKET, METRICS_PATH, f"{MINIO_OUTPUT_PREFIX}/metrics/dpr.test.metrics.txt", "text/plain"))
    uploads.append(upload_file(client, MINIO_BUCKET, INDEX_ARCHIVE_PATH, f"{MINIO_OUTPUT_PREFIX}/index/dpr.index.tar.gz", "application/gzip"))
    uploads.append(upload_file(client, MINIO_BUCKET, LOG_PATH, f"{MINIO_OUTPUT_PREFIX}/logs/dpr_probe.log", "text/plain"))
    uploads.append(upload_file(client, MINIO_BUCKET, RESULT_PATH, f"{MINIO_OUTPUT_PREFIX}/reports/dpr_probe_result.json", "application/json"))

    result["minio"]["uploads"] = uploads
    result["minio"]["all_uploads_ok"] = True

    persist_result()
    upload_file(client, MINIO_BUCKET, RESULT_PATH, f"{MINIO_OUTPUT_PREFIX}/reports/dpr_probe_result.json", "application/json")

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
            "metrics_keys": sorted(metrics.keys()),
            "uploads_count": len(result["minio"]["uploads"]),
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
        upload_file(client, MINIO_BUCKET, RESULT_PATH, f"{MINIO_OUTPUT_PREFIX}/reports/dpr_probe_result.json", "application/json")
    except Exception:
        pass

    try:
        if LOG_PATH.exists():
            upload_file(client, MINIO_BUCKET, LOG_PATH, f"{MINIO_OUTPUT_PREFIX}/logs/dpr_probe.log", "text/plain")
    except Exception:
        pass

    raise
