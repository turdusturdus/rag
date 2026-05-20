
import ast
import csv
import json
import math
import os
import random
import re
import socket
import subprocess
import sys
import tarfile
import time
import traceback
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
from datasets import load_from_disk
from minio import Minio
from torch.utils.data import DataLoader, Dataset as TorchDataset
from tqdm.auto import tqdm
from transformers import (
    AutoModelForSeq2SeqLM,
    AutoTokenizer,
    DPRQuestionEncoder,
    DPRQuestionEncoderTokenizerFast,
    GenerationConfig,
    RagConfig,
    RagRetriever,
    RagSequenceForGeneration,
    get_linear_schedule_with_warmup,
)


def env_str(name, default=""):
    value = os.environ.get(name)
    return value.strip() if isinstance(value, str) and value.strip() else default


def env_int(name, default):
    try:
        return int(env_str(name, str(default)))
    except Exception:
        return int(default)


def env_float(name, default):
    try:
        return float(env_str(name, str(default)))
    except Exception:
        return float(default)


def env_bool(name, default=False):
    return env_str(name, "true" if default else "false").lower() in {"1", "true", "yes", "y", "on"}


def now_iso():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def write_json(path: Path, obj: Dict[str, Any]):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return path


def read_jsonl(path: Path):
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def count_jsonl(path: Path):
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        return sum(1 for line in f if line.strip())


def extract_answers(example):
    answers = []
    for out in example.get("output", []) or []:
        if not isinstance(out, dict):
            continue
        answer = out.get("answer")
        if isinstance(answer, str) and answer.strip():
            answers.append(answer.strip())
        elif isinstance(answer, list):
            answers.extend([x.strip() for x in answer if isinstance(x, str) and x.strip()])

    seen = set()
    unique = []
    for answer in answers:
        key = answer.lower()
        if key not in seen:
            seen.add(key)
            unique.append(answer)
    return unique


def build_qa(src: Path, dst: Path, max_samples: int, split: str):
    total = count_jsonl(src)
    written = 0
    skipped = 0
    preview = []

    dst.parent.mkdir(parents=True, exist_ok=True)

    with open(dst, "w", encoding="utf-8") as f:
        for example in tqdm(read_jsonl(src), total=total, desc=f"prepare {split}", unit="ex"):
            qid = str(example.get("id") or "").strip()
            question = str(example.get("input") or "").strip()
            answers = extract_answers(example)

            if not qid or not question or not answers:
                skipped += 1
                continue

            row = {
                "id": qid,
                "question": question,
                "target": answers[0],
                "answers": answers,
            }

            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            written += 1

            if len(preview) < 3:
                preview.append(row)

            if max_samples > 0 and written >= max_samples:
                break

    return {
        "source_path": str(src),
        "output_path": str(dst),
        "split_name": split,
        "source_rows": total,
        "written": written,
        "skipped_no_answer_or_invalid": skipped,
        "max_samples": max_samples,
        "preview": preview,
    }


class JsonlQADataset(TorchDataset):
    def __init__(self, path):
        self.rows = list(read_jsonl(path))

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        return self.rows[idx]


class RagCollator:
    def __init__(self, qtok, gtok):
        self.qtok = qtok
        self.gtok = gtok

    def __call__(self, batch):
        questions = [row["question"] for row in batch]
        targets = [row["target"] for row in batch]

        q_inputs = self.qtok(
            questions,
            truncation=True,
            padding=True,
            max_length=MAX_QUERY_LENGTH,
            return_tensors="pt",
        )

        try:
            t_inputs = self.gtok(
                text_target=targets,
                truncation=True,
                padding=True,
                max_length=MAX_TARGET_LENGTH,
                return_tensors="pt",
            )
        except TypeError:
            with self.gtok.as_target_tokenizer():
                t_inputs = self.gtok(
                    targets,
                    truncation=True,
                    padding=True,
                    max_length=MAX_TARGET_LENGTH,
                    return_tensors="pt",
                )

        labels = t_inputs["input_ids"]

        # KLUCZOWA POPRAWKA:
        # Nie zamieniamy paddingu labeli na -100.
        # W RagSequenceForGeneration labels bywają użyte jako wejście dekodera.
        # -100 jako token dekodera kończy się CUDA device-side assert.
        if int(labels.min().item()) < 0:
            raise ValueError(f"labels contain negative token ids: min={int(labels.min().item())}")

        if int(labels.max().item()) >= len(self.gtok):
            raise ValueError(
                f"labels out of generator vocab: max={int(labels.max().item())}, vocab={len(self.gtok)}"
            )

        return {
            "input_ids": q_inputs["input_ids"],
            "attention_mask": q_inputs.get("attention_mask", torch.ones_like(q_inputs["input_ids"])),
            "labels": labels,
        }


def to_device(batch):
    return {key: value.to(DEVICE) for key, value in batch.items()}


def safe_extract_tar(tar_path, target_dir):
    target_dir = Path(target_dir).resolve()
    with tarfile.open(tar_path, "r:gz") as tf:
        for member in tf.getmembers():
            member_path = (target_dir / member.name).resolve()
            if not str(member_path).startswith(str(target_dir)):
                raise RuntimeError(f"unsafe tar path: {member.name}")
        tf.extractall(target_dir)


def tar_dir(src, dst):
    dst.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(dst, "w:gz") as tf:
        tf.add(src, arcname=src.name)
    return dst


def first_file(root, suffix):
    for path in Path(root).rglob(f"*{suffix}"):
        if path.is_file():
            return path
    return None


def find_dataset_dir(root):
    preferred = Path(root) / "rag_retriever_artifacts" / "hf_dataset"
    if (preferred / "state.json").exists() or (preferred / "dataset_info.json").exists():
        return preferred

    for marker in list(Path(root).rglob("state.json")) + list(Path(root).rglob("dataset_info.json")):
        if marker.parent.is_dir():
            return marker.parent

    return None


def upload_file(local_path, object_name, content_type):
    stat = CLIENT.fput_object(MINIO_BUCKET, object_name, str(local_path), content_type=content_type)
    return {
        "object_name": object_name,
        "etag": getattr(stat, "etag", None),
        "size_bytes": int(Path(local_path).stat().st_size),
    }


def upload_status(stage, payload):
    tmp = OUTPUT_DIR / f"__status_{stage}.json"
    write_json(tmp, payload)
    object_name = f"{MINIO_OUTPUT_PREFIX}/status/{stage}.json"

    try:
        STAGE_REPORT["minio"]["status_uploads"].append(
            {"stage": stage, "ok": True, **upload_file(tmp, object_name, "application/json")}
        )
    except Exception as exc:
        STAGE_REPORT["minio"]["status_uploads"].append(
            {"stage": stage, "ok": False, "object_name": object_name, "error": repr(exc)}
        )


def download_object(object_name, local_path, compressed=False):
    local_path = Path(local_path)
    local_path.parent.mkdir(parents=True, exist_ok=True)
    CLIENT.fget_object(MINIO_BUCKET, object_name, str(local_path))

    return {
        "object_name": object_name,
        "local_path": str(local_path),
        "size_bytes": int(local_path.stat().st_size),
        "compressed": bool(compressed),
    }


def log(message):
    line = f"[RAG6-H1] {now_iso()} | {message}"
    print(line, flush=True)
    with open(LOG_PATH, "a", encoding="utf-8") as logf:
        logf.write(line + "\n")


def run_cmd(cmd, cwd=None):
    started = time.time()
    proc = subprocess.run(
        [str(x) for x in cmd],
        cwd=str(cwd) if cwd else None,
        capture_output=True,
        text=True,
    )

    result = {
        "cmd": " ".join(str(x) for x in cmd),
        "returncode": proc.returncode,
        "elapsed_s": round(time.time() - started, 2),
        "stdout": (proc.stdout or "")[-20000:],
        "stderr": (proc.stderr or "")[-20000:],
    }

    with open(LOG_PATH, "a", encoding="utf-8") as logf:
        logf.write("\n$ " + result["cmd"] + "\n")
        logf.write(result["stdout"])
        if result["stderr"]:
            logf.write("\n[stderr]\n" + result["stderr"])

    return result


def parse_metrics(text):
    text = (text or "").strip()
    if not text:
        return {}

    try:
        obj = ast.literal_eval(text)
        if isinstance(obj, dict):
            return obj
    except Exception:
        pass

    pairs = re.findall(r"\('([^']+)',\s*([0-9.eE+-]+)\)", text)
    return {key: float(value) for key, value in pairs} if pairs else {}


def flatten(prefix, obj):
    out = {}
    if not isinstance(obj, dict):
        return out

    for key, value in obj.items():
        name = f"{prefix}.{key}" if prefix else str(key)
        if isinstance(value, dict):
            out.update(flatten(name, value))
        elif isinstance(value, (int, float)):
            out[name] = float(value)

    return out


def mget(metrics, *keys):
    flat = flatten("", metrics)
    for key in keys:
        if key in flat:
            return flat[key]
    return None


def param_counts(model):
    counts = {
        "total": 0,
        "trainable": 0,
        "question_encoder_trainable": 0,
        "generator_trainable": 0,
        "context_encoder_trainable": 0,
    }

    for name, param in model.named_parameters():
        num = int(param.numel())
        lname = name.lower()

        counts["total"] += num

        if param.requires_grad:
            counts["trainable"] += num
            if "question_encoder" in lname:
                counts["question_encoder_trainable"] += num
            if "generator" in lname:
                counts["generator_trainable"] += num
            if "context_encoder" in lname or "ctx_encoder" in lname or ".ctx." in lname:
                counts["context_encoder_trainable"] += num

    return counts


def grad_norm(model, prefix):
    total = 0.0
    prefix = prefix.lower()

    for name, param in model.named_parameters():
        if prefix in name.lower() and param.grad is not None:
            total += float(param.grad.detach().float().norm().cpu())

    return total


def configure_cuda_runtime():
    if not torch.cuda.is_available():
        return

    try:
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_mem_efficient_sdp(False)
        torch.backends.cuda.enable_math_sdp(True)
    except Exception as exc:
        log(f"CUDA SDP backend config warning: {repr(exc)}")


def make_model(n_docs):
    configure_cuda_runtime()

    qtok = DPRQuestionEncoderTokenizerFast.from_pretrained(DPR_QUESTION_MODEL)
    qenc = DPRQuestionEncoder.from_pretrained(DPR_QUESTION_MODEL)

    gtok = AutoTokenizer.from_pretrained(GENERATOR_MODEL)

    gen = AutoModelForSeq2SeqLM.from_pretrained(
        GENERATOR_MODEL,
        attn_implementation="eager",
    )
    gen.config.use_cache = False

    cfg = RagConfig.from_question_encoder_generator_configs(
        qenc.config,
        gen.config,
        n_docs=n_docs,
        retrieval_vector_size=VECTOR_SIZE,
        max_combined_length=MAX_COMBINED_LENGTH,
        index_name="custom",
        do_marginalize=True,
        reduce_loss=False,
        use_cache=False,
    )

    model = RagSequenceForGeneration(
        config=cfg,
        question_encoder=qenc,
        generator=gen,
        retriever=RETRIEVER,
    ).to(DEVICE)

    model.config.use_cache = False
    model.generation_config = GenerationConfig.from_model_config(model.config)
    model.generation_config.use_cache = False

    for param in model.parameters():
        param.requires_grad = True

    return model, qtok, gtok


def eval_loss(model, loader, n_docs):
    model.eval()
    losses = []

    with torch.no_grad():
        for batch_no, batch in enumerate(tqdm(loader, desc="eval loss", unit="batch"), 1):
            if EVAL_MAX_BATCHES > 0 and batch_no > EVAL_MAX_BATCHES:
                break

            out = model(**to_device(batch), n_docs=n_docs, exclude_bos_score=True, reduce_loss=False)

            if out.loss is not None:
                losses.append(float(out.loss.detach().mean().cpu()))

    return {
        "loss": float(np.mean(losses)) if losses else None,
        "batches": len(losses),
    }


def value_at(values, idx, default=""):
    try:
        return values[idx]
    except Exception:
        return default


def provenance(doc_dict, limit):
    ids = doc_dict.get("id", [])
    wids = doc_dict.get("wikipedia_id", [])

    out = []
    seen = set()

    for idx in range(limit):
        pid = str(value_at(ids, idx, "") or "").strip()
        wid = str(value_at(wids, idx, "") or "").strip() or (pid.split("_", 1)[0] if pid else "")

        if wid and wid not in seen:
            seen.add(wid)
            out.append({"wikipedia_id": wid})

    return out


def generate_predictions(model, qtok, gtok, rows, pred_path, n_docs):
    model.eval()

    qenc = getattr(getattr(model, "rag", model), "question_encoder").to(DEVICE).eval()

    preds = []
    preview = []
    started = time.time()

    for start in tqdm(range(0, len(rows), GEN_BATCH_SIZE), desc="generate eval", unit="batch"):
        batch = rows[start:start + GEN_BATCH_SIZE]
        questions = [row["question"] for row in batch]

        q_inputs = qtok(
            questions,
            truncation=True,
            padding=True,
            max_length=MAX_QUERY_LENGTH,
            return_tensors="pt",
        )

        q_inputs = {
            key: value.to(DEVICE)
            for key, value in q_inputs.items()
            if key in {"input_ids", "attention_mask"}
        }

        with torch.no_grad():
            q_emb = qenc(**q_inputs).pooler_output.detach().cpu().numpy().astype("float32")
            _, _, doc_dicts = RETRIEVER.retrieve(q_emb, n_docs=max(n_docs, min(K_PAGES, 100)))

            generated = model.generate(
                input_ids=q_inputs["input_ids"],
                attention_mask=q_inputs.get("attention_mask"),
                n_docs=n_docs,
                max_new_tokens=GEN_MAX_NEW_TOKENS,
                num_beams=GEN_NUM_BEAMS,
                no_repeat_ngram_size=GEN_NO_REPEAT_NGRAM_SIZE,
                num_return_sequences=1,
            )

        answers = gtok.batch_decode(generated, skip_special_tokens=True)

        for row, answer, docs in zip(batch, answers, doc_dicts):
            prov = provenance(docs, K_PAGES)
            pred = {
                "id": row["id"],
                "input": row["question"],
                "output": [{"answer": str(answer or "").strip(), "provenance": prov}],
            }
            preds.append(pred)

            if len(preview) < 5:
                preview.append({
                    "id": row["id"],
                    "answer": pred["output"][0]["answer"],
                    "provenance_preview": prov[:5],
                })

    pred_path.parent.mkdir(parents=True, exist_ok=True)

    with open(pred_path, "w", encoding="utf-8") as f:
        for pred in preds:
            f.write(json.dumps(pred, ensure_ascii=False) + "\n")

    return {
        "predictions_path": str(pred_path),
        "predictions_written": len(preds),
        "elapsed_s": round(time.time() - started, 2),
        "preview": preview,
    }


def run_kilt(predictions_path, gold_path, exp_dir):
    downstream_path = exp_dir / "downstream.metrics.txt"
    retrieval_path = exp_dir / "retrieval.metrics.txt"

    downstream_cmd = run_cmd(
        [sys.executable, "/opt/KILT/kilt/eval_downstream.py", str(predictions_path), str(gold_path)],
        cwd=WORKDIR,
    )

    if downstream_cmd["returncode"] != 0:
        raise RuntimeError(f"eval_downstream rc={downstream_cmd['returncode']}")

    downstream_path.write_text(downstream_cmd["stdout"], encoding="utf-8")

    retrieval_cmd = run_cmd(
        [sys.executable, "/opt/KILT/kilt/eval_retrieval.py", str(predictions_path), str(gold_path), "--ks", KS_VALUES],
        cwd=WORKDIR,
    )

    if retrieval_cmd["returncode"] != 0:
        raise RuntimeError(f"eval_retrieval rc={retrieval_cmd['returncode']}")

    retrieval_path.write_text(retrieval_cmd["stdout"], encoding="utf-8")

    return {
        "downstream": parse_metrics(downstream_cmd["stdout"]),
        "retrieval": parse_metrics(retrieval_cmd["stdout"]),
        "downstream_metrics_path": str(downstream_path),
        "retrieval_metrics_path": str(retrieval_path),
        "commands": {
            "downstream": downstream_cmd,
            "retrieval": retrieval_cmd,
        },
    }


def result_row(report):
    down = report["metrics"]["downstream"]
    ret = report["metrics"]["retrieval"]
    merged = {"downstream": down, "retrieval": ret}
    artifacts = report["artifact_paths"]
    train = report["training"]
    gen = report["generation"]
    offer = STAGE_REPORT.get("vast_offer_documentation_only") or {}

    return {
        "experiment_id": report["experiment_id"],
        "stage": 1,
        "hypothesis": "H1",
        "tested_parameter": "epochs",
        "tested_value": report["epochs"],
        "epochs": report["epochs"],
        "n_docs": report["n_docs"],
        "learning_rate": report["learning_rate"],
        "stable_epochs_used": None,
        "stable_n_docs_used": None,
        "eval_loss": train["eval_metrics"].get("loss"),
        "kilt_downstream_metrics": down,
        "retrieval_metrics": ret,
        "downstream_accuracy": mget(merged, "downstream.downstream.accuracy", "downstream.accuracy", "accuracy"),
        "downstream_em": mget(merged, "downstream.downstream.em", "downstream.em", "em"),
        "downstream_f1": mget(merged, "downstream.downstream.f1", "downstream.f1", "f1"),
        "downstream_rougel": mget(merged, "downstream.downstream.rougel", "downstream.rougel", "rougel"),
        "kilt_accuracy": mget(merged, "downstream.kilt.KILT-accuracy", "kilt.KILT-accuracy"),
        "kilt_em": mget(merged, "downstream.kilt.KILT-em", "kilt.KILT-em"),
        "kilt_f1": mget(merged, "downstream.kilt.KILT-f1", "kilt.KILT-f1"),
        "kilt_rougel": mget(merged, "downstream.kilt.KILT-rougel", "kilt.KILT-rougel"),
        "retrieval_recall_at_1": mget(merged, "retrieval.recall@1", "recall@1"),
        "retrieval_recall_at_20": mget(merged, "retrieval.recall@20", "recall@20"),
        "retrieval_recall_at_100": mget(merged, "retrieval.recall@100", "recall@100"),
        "retrieval_rprec": mget(merged, "retrieval.Rprec", "Rprec"),
        "training_time_s": train["training_time_s"],
        "inference_time_s": gen["elapsed_s"],
        "train_steps": train["update_steps"],
        "eval_predictions_count": gen["predictions_written"],
        "input_artifact_bytes": report["input_artifact_bytes"],
        "output_artifact_bytes": report["output_artifact_bytes"],
        "gpu_memory_peak_mb": report.get("gpu_memory_peak_mb"),
        "status": report["status"],
        "gpu_session_id": "gpu_session_stage_1_H1_epochs_continuous",
        "vast_instance_id": STAGE_REPORT.get("vast_instance_id"),
        "vast_offer_id_documentation_only": offer.get("id"),
        "vast_country_documentation_only": offer.get("country") or offer.get("country_code"),
        "vast_dph_total_documentation_only": offer.get("dph_total"),
        "vast_dlperf_per_dphtotal_documentation_only": offer.get("dlperf_per_dphtotal"),
        "vast_inet_down_cost_documentation_only": offer.get("inet_down_cost_per_gb") or offer.get("inet_down_cost"),
        "artifact_paths": artifacts,
        "report_object": artifacts["report_object"],
        "model_object": artifacts["model_object"],
        "predictions_object": artifacts["predictions_object"],
        "downstream_metrics_object": artifacts["downstream_metrics_object"],
        "retrieval_metrics_object": artifacts["retrieval_metrics_object"],
        "logs_object": artifacts["logs_object"],
        "notes": "H1 checkpoint jednego ciągłego treningu. Pola Vast tylko dokumentacyjne.",
    }


def save_checkpoint_result(
    exp,
    model,
    qtok,
    gtok,
    eval_loader,
    eval_rows,
    eval_gold_path,
    current_epoch,
    n_docs,
    lr,
    counts,
    losses,
    updates,
    stage_train_start_s,
    last_checkpoint_s,
    first_grad,
):
    exp_id = str(exp["experiment_id"])
    exp_dir = OUTPUT_DIR / "experiments" / exp_id
    exp_dir.mkdir(parents=True, exist_ok=True)

    log(f"eval checkpoint {exp_id}: cumulative_epoch={current_epoch}")

    eval_started = time.time()
    eval_metrics = eval_loss(model, eval_loader, n_docs)
    eval_time_s = round(time.time() - eval_started, 2)

    gen = generate_predictions(model, qtok, gtok, eval_rows, exp_dir / "predictions.kilt.jsonl", n_docs)
    kilt = run_kilt(Path(gen["predictions_path"]), eval_gold_path, exp_dir)

    model_dir = exp_dir / "model"
    model.save_pretrained(str(model_dir))
    qtok.save_pretrained(str(model_dir / "question_encoder_tokenizer"))
    gtok.save_pretrained(str(model_dir / "generator_tokenizer"))

    write_json(
        model_dir / "run_config.json",
        {
            "experiment_id": exp_id,
            "epochs": current_epoch,
            "n_docs": n_docs,
            "learning_rate": lr,
            "training_mode": "continuous_single_run_with_epoch_checkpoints",
            "generator_start": GENERATOR_MODEL,
            "retriever_archive_object": RETRIEVER_ARCHIVE_OBJECT,
            "bundle_name": BUNDLE_NAME,
            "rag_labels_padding_policy": "pad_token_id_not_minus_100",
        },
    )

    model_archive = exp_dir / "rag_sequence_model.tar.gz"
    tar_dir(model_dir, model_archive)

    exp_log_path = exp_dir / "experiment.log"
    exp_log_path.write_text(LOG_PATH.read_text(encoding="utf-8", errors="replace"), encoding="utf-8")

    prefix = f"{MINIO_OUTPUT_PREFIX}/experiments/{exp_id}"
    artifacts = {
        "report_object": f"{prefix}/reports/experiment_report.json",
        "model_object": f"{prefix}/model/rag_sequence_model.tar.gz",
        "predictions_object": f"{prefix}/predictions/predictions.kilt.jsonl",
        "downstream_metrics_object": f"{prefix}/metrics/downstream.metrics.txt",
        "retrieval_metrics_object": f"{prefix}/metrics/retrieval.metrics.txt",
        "logs_object": f"{prefix}/logs/experiment.log",
    }

    output_bytes = sum(
        path.stat().st_size
        for path in [
            model_archive,
            Path(gen["predictions_path"]),
            Path(kilt["downstream_metrics_path"]),
            Path(kilt["retrieval_metrics_path"]),
            exp_log_path,
        ]
        if path.exists()
    )

    gpu_peak = round(float(torch.cuda.max_memory_allocated()) / (1024 ** 2), 2) if torch.cuda.is_available() else None

    train_time_cumulative = round(time.time() - stage_train_start_s, 2)
    train_time_since_previous = round(time.time() - last_checkpoint_s, 2)

    report = {
        "experiment_id": exp_id,
        "stage": 1,
        "hypothesis": "H1",
        "tested_parameter": "epochs",
        "status": "completed",
        "epochs": current_epoch,
        "n_docs": n_docs,
        "learning_rate": lr,
        "seed": SEED,
        "eval_split": EVAL_SPLIT,
        "training_mode": "continuous_single_run_with_epoch_checkpoints",
        "continued_from_previous_checkpoint": current_epoch != min(CHECKPOINT_EPOCHS),
        "fixed_nonparametric_memory": {
            "faiss_index_fixed": True,
            "document_embeddings_fixed": True,
            "dpr_context_encoder_representations_fixed": True,
            "dpr_context_encoder_trained": False,
        },
        "model": {
            "class": "transformers.RagSequenceForGeneration",
            "dpr_question": DPR_QUESTION_MODEL,
            "generator_start": GENERATOR_MODEL,
            "retriever_base": RAG_RETRIEVER_BASE_MODEL,
            "trainable_parameter_counts": counts,
            "train_question_encoder": True,
            "train_generator": True,
            "train_context_encoder": False,
            "rag_labels_padding_policy": "pad_token_id_not_minus_100",
        },
        "training": {
            "epochs_requested": current_epoch,
            "epochs_completed_cumulative": current_epoch,
            "update_steps": updates,
            "train_loss_mean_cumulative": float(np.mean(losses)) if losses else None,
            "train_loss_last": float(losses[-1]) if losses else None,
            "eval_metrics": eval_metrics,
            "eval_loss_time_s": eval_time_s,
            "training_time_s": train_time_cumulative,
            "incremental_time_since_previous_checkpoint_s": train_time_since_previous,
            "first_backward_grad_check": first_grad,
            "bf16": bool(BF16 and torch.cuda.is_available()),
            "fp16": bool(FP16 and torch.cuda.is_available() and not BF16),
        },
        "generation": gen,
        "metrics": {
            "downstream": kilt["downstream"],
            "retrieval": kilt["retrieval"],
        },
        "commands": kilt["commands"],
        "input_artifact_bytes": INPUT_ARTIFACT_BYTES,
        "output_artifact_bytes": int(output_bytes),
        "gpu_memory_peak_mb": gpu_peak,
        "artifact_paths": artifacts,
    }

    report_path = exp_dir / "experiment_report.json"
    write_json(report_path, report)

    upload_file(report_path, artifacts["report_object"], "application/json")
    upload_file(model_archive, artifacts["model_object"], "application/gzip")
    upload_file(Path(gen["predictions_path"]), artifacts["predictions_object"], "application/json")
    upload_file(Path(kilt["downstream_metrics_path"]), artifacts["downstream_metrics_object"], "text/plain")
    upload_file(Path(kilt["retrieval_metrics_path"]), artifacts["retrieval_metrics_object"], "text/plain")
    upload_file(exp_log_path, artifacts["logs_object"], "text/plain")

    log(f"finish checkpoint {exp_id}: eval_loss={eval_metrics.get('loss')} predictions={gen.get('predictions_written')}")

    return report


def run_h1_continuous(train_path, eval_path, gold_path):
    n_docs = N_DOCS
    lr = LEARNING_RATE

    checkpoint_map = {int(exp["epochs"]): exp for exp in EXPERIMENTS}
    max_epoch = max(checkpoint_map)

    log(f"H1 continuous training started: checkpoints={sorted(checkpoint_map)} max_epoch={max_epoch}")

    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    model, qtok, gtok = make_model(n_docs)
    counts = param_counts(model)

    if counts["question_encoder_trainable"] <= 0:
        raise RuntimeError(f"Question encoder is not trainable: {counts}")

    if counts["generator_trainable"] <= 0:
        raise RuntimeError(f"Generator is not trainable: {counts}")

    if counts["context_encoder_trainable"] > 0:
        raise RuntimeError(f"Context encoder should not be trained in H1: {counts}")

    collator = RagCollator(qtok, gtok)

    train_loader = DataLoader(
        JsonlQADataset(train_path),
        batch_size=TRAIN_BS,
        shuffle=True,
        collate_fn=collator,
    )

    eval_dataset = JsonlQADataset(eval_path)

    eval_loader = DataLoader(
        eval_dataset,
        batch_size=EVAL_BS,
        shuffle=False,
        collate_fn=collator,
    )

    eval_rows = list(read_jsonl(eval_path))

    total_micro = max(1, len(train_loader) * max_epoch)
    total_updates = max(1, math.ceil(total_micro / max(1, GRAD_ACCUM)))
    warmup = int(total_updates * WARMUP_RATIO)

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=lr,
        weight_decay=WEIGHT_DECAY,
    )

    scheduler = get_linear_schedule_with_warmup(optimizer, warmup, total_updates)

    use_bf16 = bool(BF16 and torch.cuda.is_available())
    use_fp16 = bool(FP16 and torch.cuda.is_available() and not use_bf16)

    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    scaler = torch.cuda.amp.GradScaler(enabled=use_fp16)

    losses = []
    micro = 0
    updates = 0
    first_grad = None
    reports = []
    rows = []

    optimizer.zero_grad(set_to_none=True)

    stage_train_start_s = time.time()
    last_checkpoint_s = stage_train_start_s

    for epoch in range(1, max_epoch + 1):
        log(f"continuous train epoch {epoch}/{max_epoch} started")

        for batch in tqdm(train_loader, desc=f"H1 continuous train epoch {epoch}/{max_epoch}", unit="batch"):
            model.train()
            batch = to_device(batch)

            with torch.autocast(device_type="cuda", dtype=amp_dtype, enabled=(use_bf16 or use_fp16)):
                out = model(**batch, n_docs=n_docs, exclude_bos_score=True, reduce_loss=False)
                loss = out.loss.mean()
                scaled_loss = loss / max(1, GRAD_ACCUM)

            if use_fp16:
                scaler.scale(scaled_loss).backward()
            else:
                scaled_loss.backward()

            if first_grad is None:
                first_grad = {
                    "question_encoder_grad_norm": grad_norm(model, "question_encoder"),
                    "generator_grad_norm": grad_norm(model, "generator"),
                    "context_encoder_trainable_params": counts["context_encoder_trainable"],
                    "rag_labels_padding_policy": "pad_token_id_not_minus_100",
                }

            losses.append(float(loss.detach().cpu()))
            micro += 1

            if micro % max(1, GRAD_ACCUM) == 0 or micro >= total_micro:
                params = [p for p in model.parameters() if p.requires_grad]

                if use_fp16:
                    scaler.unscale_(optimizer)

                torch.nn.utils.clip_grad_norm_(params, MAX_GRAD_NORM)

                if use_fp16:
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()

                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                updates += 1

                if LOGGING_STEPS and updates % LOGGING_STEPS == 0:
                    recent = float(np.mean(losses[-LOGGING_STEPS:])) if losses else None
                    log(
                        f"H1 continuous update={updates}/{total_updates} "
                        f"epoch={epoch}/{max_epoch} recent_loss={recent:.6f}"
                    )

        log(f"continuous train epoch {epoch}/{max_epoch} finished")

        if epoch in checkpoint_map:
            report = save_checkpoint_result(
                exp=checkpoint_map[epoch],
                model=model,
                qtok=qtok,
                gtok=gtok,
                eval_loader=eval_loader,
                eval_rows=eval_rows,
                eval_gold_path=gold_path,
                current_epoch=epoch,
                n_docs=n_docs,
                lr=lr,
                counts=counts,
                losses=losses,
                updates=updates,
                stage_train_start_s=stage_train_start_s,
                last_checkpoint_s=last_checkpoint_s,
                first_grad=first_grad,
            )

            row = result_row(report)

            reports.append(report)
            rows.append(row)

            STAGE_REPORT["experiments"] = reports
            STAGE_REPORT["result_rows"] = rows
            persist()

            upload_status(
                f"experiment-{report['experiment_id']}-finished",
                {
                    "phase": "experiment-finished",
                    "token": TOKEN,
                    "experiment_id": report["experiment_id"],
                    "epochs": epoch,
                    "eval_loss": row.get("eval_loss"),
                },
            )

            last_checkpoint_s = time.time()

    del model, qtok, gtok

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return reports, rows


def write_tables(rows):
    json_path = OUTPUT_DIR / "experiment_results.h1.json"
    csv_path = OUTPUT_DIR / "experiment_results.h1.csv"

    write_json(
        json_path,
        {
            "created_at": now_iso(),
            "stage": 1,
            "hypothesis": "H1",
            "training_mode": "continuous_single_run_with_epoch_checkpoints",
            "rag_labels_padding_policy": "pad_token_id_not_minus_100",
            "rows": rows,
        },
    )

    fields = sorted({key for row in rows for key in row.keys()})

    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()

        for row in rows:
            writer.writerow({
                key: json.dumps(value, ensure_ascii=False) if isinstance(value, (dict, list)) else value
                for key, value in row.items()
            })

    return json_path, csv_path


TOKEN = env_str("SECTION_3_3_TOKEN")
INSTANCE_LABEL = env_str("INSTANCE_LABEL")
CONTAINER_IMAGE = env_str("CONTAINER_IMAGE")
BUNDLE_NAME = env_str("BUNDLE_NAME", "dataset_ks_100MB__tasks_3pct")

MINIO_ENDPOINT = env_str("MINIO_ENDPOINT")
MINIO_ACCESS_KEY = env_str("MINIO_ACCESS_KEY")
MINIO_SECRET_KEY = env_str("MINIO_SECRET_KEY")
MINIO_BUCKET = env_str("MINIO_BUCKET")
MINIO_INPUT_PREFIX = env_str("MINIO_INPUT_PREFIX").rstrip("/")
MINIO_OUTPUT_PREFIX = env_str("MINIO_OUTPUT_PREFIX").rstrip("/")

RETRIEVER_ARCHIVE_OBJECT = env_str("RETRIEVER_ARCHIVE_OBJECT")
EXPERIMENTS = json.loads(env_str("H1_EXPERIMENTS_JSON", "[]"))

VAST_INSTANCE_ID = env_str("VAST_INSTANCE_ID", "")
VAST_OFFER_JSON = json.loads(env_str("VAST_OFFER_JSON", "{}") or "{}")

SEED = env_int("SEED", 42)
N_DOCS = env_int("H1_N_DOCS", 10)
LEARNING_RATE = env_float("H1_LEARNING_RATE", 3e-5)

DPR_QUESTION_MODEL = env_str("DPR_QUESTION_MODEL", "facebook/dpr-question_encoder-single-nq-base")
GENERATOR_MODEL = env_str("GENERATOR_MODEL", "facebook/bart-base")
RAG_RETRIEVER_BASE_MODEL = env_str("RAG_RETRIEVER_BASE_MODEL", "facebook/rag-sequence-nq")

VECTOR_SIZE = env_int("VECTOR_SIZE", 768)
MAX_QUERY_LENGTH = env_int("MAX_QUERY_LENGTH", 128)
MAX_TARGET_LENGTH = env_int("MAX_TARGET_LENGTH", 64)
MAX_COMBINED_LENGTH = env_int("MAX_COMBINED_LENGTH", 512)

TRAIN_BS = env_int("TRAIN_BS", 1)
EVAL_BS = env_int("EVAL_BS", 1)
GRAD_ACCUM = env_int("GRAD_ACCUM", 8)

WEIGHT_DECAY = env_float("WEIGHT_DECAY", 0.01)
WARMUP_RATIO = env_float("WARMUP_RATIO", 0.06)
MAX_GRAD_NORM = env_float("MAX_GRAD_NORM", 1.0)

BF16 = env_bool("BF16", False)
FP16 = env_bool("FP16", False)

LOGGING_STEPS = env_int("LOGGING_STEPS", 20)
EVAL_MAX_BATCHES = env_int("EVAL_MAX_BATCHES", 0)

MAX_TRAIN_SAMPLES = env_int("MAX_TRAIN_SAMPLES", 0)
MAX_EVAL_SAMPLES = env_int("MAX_EVAL_SAMPLES", 0)

GEN_BATCH_SIZE = env_int("GEN_BATCH_SIZE", 2)
GEN_MAX_NEW_TOKENS = env_int("GEN_MAX_NEW_TOKENS", 32)
GEN_NUM_BEAMS = env_int("GEN_NUM_BEAMS", 4)
GEN_NO_REPEAT_NGRAM_SIZE = env_int("GEN_NO_REPEAT_NGRAM_SIZE", 3)

K_PAGES = env_int("K_PAGES", 100)
KS_VALUES = env_str("KS_VALUES", "1,20,100")
EVAL_SPLIT = env_str("EVAL_SPLIT", "dev")

CHECKPOINT_EPOCHS = sorted({int(exp["epochs"]) for exp in EXPERIMENTS})
CONTINUOUS_TRAINING = env_bool("H1_CONTINUOUS_TRAINING", True)

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

WORKDIR = Path("/workspace/rag6_h1_job")
INPUT_DIR = WORKDIR / "input"
OUTPUT_DIR = WORKDIR / "output"
RETRIEVER_DIR = WORKDIR / "retriever"
DATASET_DIR = WORKDIR / "dataset"

for path in [INPUT_DIR, OUTPUT_DIR, RETRIEVER_DIR, DATASET_DIR]:
    path.mkdir(parents=True, exist_ok=True)

LOG_PATH = OUTPUT_DIR / "h1_stage.log"
RESULT_PATH = Path(env_str("RESULT_PATH", "/workspace/h1_stage_report.json"))
STATUS_PATH = Path(env_str("STATUS_PATH", "/workspace/h1_status.txt"))

CLIENT = Minio(
    MINIO_ENDPOINT,
    access_key=MINIO_ACCESS_KEY,
    secret_key=MINIO_SECRET_KEY,
    secure=False,
)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

STAGE_REPORT = {
    "test": "rag6-h1-epochs-experiments",
    "ok": False,
    "token": TOKEN,
    "bundle_name": BUNDLE_NAME,
    "instance_label": INSTANCE_LABEL,
    "container_image": CONTAINER_IMAGE,
    "created_at": now_iso(),
    "hostname": socket.gethostname(),
    "vast_instance_id": VAST_INSTANCE_ID,
    "vast_offer_documentation_only": VAST_OFFER_JSON,
    "training_mode": "continuous_single_run_with_epoch_checkpoints",
    "checkpoint_epochs": CHECKPOINT_EPOCHS,
    "rag_labels_padding_policy": "pad_token_id_not_minus_100",
    "financial_cost_policy": {
        "vast_offer_fields_are_documentation_only": True,
        "not_used_for_stabilization": [
            "dph_total",
            "dlperf_per_dphtotal",
            "inet_down_cost",
            "real_gpu_rental_cost",
        ],
    },
    "gpu": {},
    "fixed_nonparametric_memory": {
        "retriever_archive_object": RETRIEVER_ARCHIVE_OBJECT,
        "faiss_index_fixed": True,
        "document_embeddings_fixed": True,
        "dpr_context_encoder_representations_fixed": True,
        "dpr_context_encoder_trained_in_h1": False,
    },
    "dataset": {},
    "retriever": {},
    "experiments_requested": EXPERIMENTS,
    "experiments": [],
    "result_rows": [],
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
}


def persist():
    write_json(RESULT_PATH, STAGE_REPORT)


try:
    STATUS_PATH.parent.mkdir(parents=True, exist_ok=True)
    STATUS_PATH.write_text("RUNNING\n", encoding="utf-8")

    log("stage H1 continuous started")

    upload_status(
        "started",
        {
            "phase": "started",
            "token": TOKEN,
            "bundle_name": BUNDLE_NAME,
            "training_mode": "continuous_single_run_with_epoch_checkpoints",
            "checkpoint_epochs": CHECKPOINT_EPOCHS,
            "experiments": [exp.get("experiment_id") for exp in EXPERIMENTS],
            "rag_labels_padding_policy": "pad_token_id_not_minus_100",
            "bf16": BF16,
            "fp16": FP16,
        },
    )

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available")

    configure_cuda_runtime()

    x = torch.randn(32, 32, device=DEVICE)
    STAGE_REPORT["gpu"] = {
        "cuda_available": True,
        "device": str(DEVICE),
        "device_count": int(torch.cuda.device_count()),
        "device_name": torch.cuda.get_device_name(0),
        "torch_version": torch.__version__,
        "torch_cuda_version": getattr(torch.version, "cuda", None),
        "smoke_test": {
            "ok": True,
            "value": float((x @ x.T).mean().detach().cpu()),
        },
    }

    upload_status(
        "gpu-smoke-ok",
        {
            "phase": "gpu-smoke-ok",
            "token": TOKEN,
            "device_name": STAGE_REPORT["gpu"].get("device_name"),
        },
    )

    train_json = INPUT_DIR / "train.jsonl"
    eval_json = INPUT_DIR / f"{EVAL_SPLIT}.jsonl"
    retriever_archive = INPUT_DIR / "retriever_artifacts.tar.gz"

    STAGE_REPORT["minio"]["downloads"].append(
        download_object(f"{MINIO_INPUT_PREFIX}/train.jsonl", train_json)
    )
    STAGE_REPORT["minio"]["downloads"].append(
        download_object(f"{MINIO_INPUT_PREFIX}/{EVAL_SPLIT}.jsonl", eval_json)
    )
    STAGE_REPORT["minio"]["downloads"].append(
        download_object(RETRIEVER_ARCHIVE_OBJECT, retriever_archive, compressed=True)
    )

    safe_extract_tar(retriever_archive, RETRIEVER_DIR)

    INPUT_ARTIFACT_BYTES = sum(
        int(item.get("size_bytes") or 0)
        for item in STAGE_REPORT["minio"]["downloads"]
    )

    train_rows = DATASET_DIR / "train.rag_sequence.jsonl"
    eval_rows = DATASET_DIR / f"{EVAL_SPLIT}.rag_sequence.jsonl"

    train_meta = build_qa(train_json, train_rows, MAX_TRAIN_SAMPLES, "train")
    eval_meta = build_qa(eval_json, eval_rows, MAX_EVAL_SAMPLES, EVAL_SPLIT)

    STAGE_REPORT["dataset"] = {
        "train": train_meta,
        "eval": eval_meta,
        "eval_split": EVAL_SPLIT,
    }

    if train_meta["written"] <= 0 or eval_meta["written"] <= 0:
        raise RuntimeError("empty train/eval split")

    upload_status(
        "datasets-built",
        {
            "phase": "datasets-built",
            "token": TOKEN,
            "train": train_meta["written"],
            "eval": eval_meta["written"],
        },
    )

    hf_dataset_dir = find_dataset_dir(RETRIEVER_DIR)
    faiss_path = first_file(RETRIEVER_DIR, ".faiss")

    if not hf_dataset_dir or not faiss_path:
        raise FileNotFoundError(f"missing hf_dataset/faiss: {hf_dataset_dir}, {faiss_path}")

    indexed = load_from_disk(str(hf_dataset_dir))
    indexed.load_faiss_index("embeddings", str(faiss_path))

    RETRIEVER = RagRetriever.from_pretrained(
        RAG_RETRIEVER_BASE_MODEL,
        index_name="custom",
        indexed_dataset=indexed,
    )
    RETRIEVER.config.n_docs = N_DOCS
    RETRIEVER.config.retrieval_vector_size = VECTOR_SIZE
    RETRIEVER.config.max_combined_length = MAX_COMBINED_LENGTH
    RETRIEVER.init_retrieval()

    STAGE_REPORT["retriever"] = {
        "loaded_ok": True,
        "hf_dataset_dir": str(hf_dataset_dir),
        "faiss_index_path": str(faiss_path),
        "dataset_num_rows": int(indexed.num_rows),
        "faiss_ntotal": int(indexed.get_index("embeddings").faiss_index.ntotal),
        "n_docs": N_DOCS,
    }

    upload_status(
        "retriever-loaded",
        {
            "phase": "retriever-loaded",
            "token": TOKEN,
            "faiss_ntotal": STAGE_REPORT["retriever"]["faiss_ntotal"],
        },
    )

    if not CONTINUOUS_TRAINING:
        raise RuntimeError("H1_CONTINUOUS_TRAINING must be true for this notebook version.")

    reports, rows = run_h1_continuous(train_rows, eval_rows, eval_json)

    STAGE_REPORT["experiments"] = reports
    STAGE_REPORT["result_rows"] = rows

    json_table, csv_table = write_tables(STAGE_REPORT["result_rows"])

    STAGE_REPORT["stage_tables"] = {
        "json_path": str(json_table),
        "csv_path": str(csv_table),
    }
    STAGE_REPORT["ok"] = True
    STAGE_REPORT["status"] = "completed"

    STATUS_PATH.write_text("OK\n", encoding="utf-8")
    persist()

    uploads = [
        upload_file(RESULT_PATH, f"{MINIO_OUTPUT_PREFIX}/reports/h1_stage_report.json", "application/json"),
        upload_file(json_table, f"{MINIO_OUTPUT_PREFIX}/tables/experiment_results.h1.json", "application/json"),
        upload_file(csv_table, f"{MINIO_OUTPUT_PREFIX}/tables/experiment_results.h1.csv", "text/csv"),
        upload_file(LOG_PATH, f"{MINIO_OUTPUT_PREFIX}/logs/h1_stage.log", "text/plain"),
    ]

    STAGE_REPORT["minio"]["uploads"] = uploads
    STAGE_REPORT["minio"]["all_uploads_ok"] = True
    persist()

    upload_file(RESULT_PATH, f"{MINIO_OUTPUT_PREFIX}/reports/h1_stage_report.json", "application/json")

    upload_status(
        "finished",
        {
            "phase": "finished",
            "ok": True,
            "token": TOKEN,
            "training_mode": "continuous_single_run_with_epoch_checkpoints",
            "experiments_completed": len(STAGE_REPORT["experiments"]),
            "rag_labels_padding_policy": "pad_token_id_not_minus_100",
        },
    )

    log("stage H1 continuous completed")

except Exception as exc:
    STAGE_REPORT["ok"] = False
    STAGE_REPORT["status"] = "error"
    STAGE_REPORT["error"] = repr(exc)
    STAGE_REPORT["traceback"] = traceback.format_exc()

    try:
        STATUS_PATH.write_text("ERROR\n", encoding="utf-8")
    except Exception:
        pass

    try:
        persist()
        upload_file(RESULT_PATH, f"{MINIO_OUTPUT_PREFIX}/reports/h1_stage_report.json", "application/json")
    except Exception:
        pass

    try:
        if LOG_PATH.exists():
            upload_file(LOG_PATH, f"{MINIO_OUTPUT_PREFIX}/logs/h1_stage.log", "text/plain")
    except Exception:
        pass

    try:
        upload_status(
            "error",
            {
                "phase": "error",
                "token": TOKEN,
                "error": repr(exc),
                "rag_labels_padding_policy": "pad_token_id_not_minus_100",
            },
        )
    except Exception:
        pass

    raise
