
import json
import math
import os
import random
import socket
import tarfile
import time
import traceback
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

import numpy as np
import torch
from datasets import load_from_disk
from minio import Minio
from torch.utils.data import DataLoader
from torch.utils.data import Dataset as TorchDataset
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


# ---------------------------------------------------------------------
# Helpery środowiskowe i plikowe
# ---------------------------------------------------------------------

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


def write_json_file(path: Path, payload: Dict[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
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


def log(message: str) -> None:
    line = f"[RAG-SEQUENCE-PREBART] {time.strftime('%Y-%m-%d %H:%M:%S', time.gmtime())} UTC | {message}"
    print(line, flush=True)
    with open(LOG_PATH, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def tar_dir(src_dir: Path, dst_tar_gz: Path) -> Path:
    dst_tar_gz.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(dst_tar_gz, "w:gz") as tf:
        tf.add(src_dir, arcname=src_dir.name)
    return dst_tar_gz


def safe_extract_tar(tar_path: Path, target_dir: Path) -> None:
    target_dir = target_dir.resolve()
    with tarfile.open(tar_path, "r:gz") as tf:
        for member in tf.getmembers():
            member_path = (target_dir / member.name).resolve()
            if not str(member_path).startswith(str(target_dir)):
                raise RuntimeError(f"Niebezpieczna ścieżka w archiwum tar: {member.name}")
        tf.extractall(target_dir)


def find_hf_model_dir(root: Path) -> Optional[Path]:
    """Znajdź katalog modelu HuggingFace po rozpakowaniu archiwum z notebook_4."""
    root = Path(root)
    candidates = [root] + [p for p in root.rglob("*") if p.is_dir()]
    for p in candidates:
        has_config = (p / "config.json").exists()
        has_weights = (
            (p / "pytorch_model.bin").exists()
            or (p / "model.safetensors").exists()
            or any(p.glob("pytorch_model-*.bin"))
            or any(p.glob("model-*.safetensors"))
        )
        if has_config and has_weights:
            return p
    return None


# ---------------------------------------------------------------------
# Helpery MinIO
# ---------------------------------------------------------------------

def upload_file(
    client: Minio,
    bucket_name: str,
    local_path: Path,
    object_name: str,
    content_type: str,
) -> Dict[str, Any]:
    stat = client.fput_object(
        bucket_name,
        object_name,
        str(local_path),
        content_type=content_type,
    )
    return {
        "object_name": object_name,
        "etag": getattr(stat, "etag", None),
        "size_bytes": int(local_path.stat().st_size),
    }


def upload_status(stage: str, payload: Dict[str, Any]) -> None:
    tmp_path = OUTPUT_DIR / f"__status_{stage}.json"
    write_json_file(tmp_path, payload)

    object_name = f"{MINIO_OUTPUT_PREFIX}/status/{stage}.json"

    try:
        meta = upload_file(
            client=client,
            bucket_name=MINIO_BUCKET,
            local_path=tmp_path,
            object_name=object_name,
            content_type="application/json",
        )
        result["minio"]["status_uploads"].append(
            {
                "stage": stage,
                "ok": True,
                **meta,
            }
        )
    except Exception as exc:
        result["minio"]["status_uploads"].append(
            {
                "stage": stage,
                "ok": False,
                "object_name": object_name,
                "error": repr(exc),
            }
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


# ---------------------------------------------------------------------
# Helpery danych KILT / RAG
# ---------------------------------------------------------------------

def extract_answers(example: Dict[str, Any]) -> List[str]:
    values: List[str] = []

    for output in example.get("output", []) or []:
        if not isinstance(output, dict):
            continue

        answer = output.get("answer")

        if isinstance(answer, str) and answer.strip():
            values.append(answer.strip())
        elif isinstance(answer, list):
            for item in answer:
                if isinstance(item, str) and item.strip():
                    values.append(item.strip())

    seen = set()
    unique_values = []

    for answer in values:
        key = answer.lower()
        if key not in seen:
            seen.add(key)
            unique_values.append(answer)

    return unique_values


def first_file(root: Path, suffix: str) -> Optional[Path]:
    for path in root.rglob(f"*{suffix}"):
        if path.is_file():
            return path
    return None


def find_dataset_dir(root: Path) -> Optional[Path]:
    preferred = root / "rag_retriever_artifacts" / "hf_dataset"
    if (preferred / "state.json").exists() or (preferred / "dataset_info.json").exists():
        return preferred

    candidates = list(root.rglob("state.json")) + list(root.rglob("dataset_info.json"))
    for candidate in candidates:
        if candidate.parent.is_dir():
            return candidate.parent

    return None


def find_model_dir(root: Path) -> Optional[Path]:
    preferred = root / "bart_finetuned_model"
    if (preferred / "config.json").exists():
        return preferred

    for config_path in root.rglob("config.json"):
        parent = config_path.parent
        has_pytorch_model = (parent / "pytorch_model.bin").exists()
        has_safetensors = bool(list(parent.glob("*.safetensors")))
        if has_pytorch_model or has_safetensors:
            return parent

    return None


def build_split(
    src_path: Path,
    dst_path: Path,
    split_name: str,
    max_samples: int,
) -> Dict[str, Any]:
    total = count_jsonl(src_path)
    written = 0
    skipped = 0
    preview = []

    dst_path.parent.mkdir(parents=True, exist_ok=True)

    with open(dst_path, "w", encoding="utf-8") as f:
        for example in tqdm(
            read_jsonl(src_path),
            total=total,
            desc=f"prepare {split_name}",
            unit="ex",
        ):
            question_id = str(example.get("id") or "").strip()
            question = str(example.get("input") or "").strip()
            answers = extract_answers(example)

            if not question_id or not question or not answers:
                skipped += 1
                continue

            row = {
                "id": question_id,
                "question": question,
                "target": answers[0],
                "answers": answers,
            }

            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            written += 1

            if len(preview) < 3:
                preview.append(
                    {
                        "id": question_id,
                        "question": question,
                        "target": answers[0],
                    }
                )

            if max_samples > 0 and written >= max_samples:
                break

    return {
        "split_name": split_name,
        "source_path": str(src_path),
        "source_rows": total,
        "written": written,
        "skipped_no_answer_or_invalid": skipped,
        "max_samples": max_samples,
        "output_path": str(dst_path),
        "preview": preview,
    }


class JsonlDataset(TorchDataset):
    def __init__(self, path: Path):
        self.rows = list(read_jsonl(path))

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> Dict[str, Any]:
        return self.rows[index]


class RagCollator:
    def __init__(self, question_tokenizer, generator_tokenizer):
        self.question_tokenizer = question_tokenizer
        self.generator_tokenizer = generator_tokenizer

    def __call__(self, batch: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        questions = [row["question"] for row in batch]
        targets = [row["target"] for row in batch]

        question_inputs = self.question_tokenizer(
            questions,
            truncation=True,
            padding=True,
            max_length=MAX_QUERY_LENGTH,
            return_tensors="pt",
        )

        try:
            target_inputs = self.generator_tokenizer(
                text_target=targets,
                truncation=True,
                padding=True,
                max_length=MAX_TARGET_LENGTH,
                return_tensors="pt",
            )
        except TypeError:
            with self.generator_tokenizer.as_target_tokenizer():
                target_inputs = self.generator_tokenizer(
                    targets,
                    truncation=True,
                    padding=True,
                    max_length=MAX_TARGET_LENGTH,
                    return_tensors="pt",
                )

        # UWAGA:
        # Dla RagSequenceForGeneration NIE zamieniamy paddingu w labels na -100.
        # RAG używa labels również do utworzenia wejścia dekodera.
        # Gdy labels zawiera -100, BART dostaje ujemny token id i CUDA kończy się
        # błędem "device-side assert triggered".
        labels = target_inputs["input_ids"]

        vocab_size = int(getattr(self.generator_tokenizer, "vocab_size", 0) or 0)
        if vocab_size > 0:
            min_label_id = int(labels.min().item())
            max_label_id = int(labels.max().item())
            if min_label_id < 0 or max_label_id >= vocab_size:
                raise ValueError(
                    f"Niepoprawne token id w labels: min={min_label_id}, "
                    f"max={max_label_id}, vocab_size={vocab_size}. "
                    "W labels dla RAG nie wolno używać -100."
                )

        return {
            "input_ids": question_inputs["input_ids"],
            "attention_mask": question_inputs.get(
                "attention_mask",
                torch.ones_like(question_inputs["input_ids"]),
            ),
            "labels": labels,
        }


def to_device(batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    return {key: value.to(device) for key, value in batch.items()}


# ---------------------------------------------------------------------
# Diagnostyka treningu
# ---------------------------------------------------------------------

def param_counts(model) -> Dict[str, int]:
    counts = {
        "total": 0,
        "trainable": 0,
        "question_encoder_trainable": 0,
        "generator_trainable": 0,
        "context_encoder_trainable": 0,
    }

    for name, param in model.named_parameters():
        n_params = param.numel()
        lname = name.lower()

        counts["total"] += n_params

        if param.requires_grad:
            counts["trainable"] += n_params

            if "question_encoder" in lname:
                counts["question_encoder_trainable"] += n_params

            if "generator" in lname:
                counts["generator_trainable"] += n_params

            if "context_encoder" in lname or "ctx_encoder" in lname or ".ctx." in lname:
                counts["context_encoder_trainable"] += n_params

    return {key: int(value) for key, value in counts.items()}


def grad_norm_for_prefix(model, prefix: str) -> float:
    total = 0.0
    prefix = prefix.lower()

    for name, param in model.named_parameters():
        if prefix in name.lower() and param.grad is not None:
            total += float(param.grad.detach().float().norm().cpu())

    return total


def context_encoder_param_names(model) -> List[str]:
    names = []

    for name, _param in model.named_parameters():
        lname = name.lower()
        if "context_encoder" in lname or "ctx_encoder" in lname or ".ctx." in lname:
            names.append(name)

    return names


def eval_loss(model, loader: DataLoader) -> Dict[str, Any]:
    model.eval()
    losses = []

    with torch.no_grad():
        for batch_no, batch in enumerate(tqdm(loader, desc="eval", unit="batch"), 1):
            if EVAL_MAX_BATCHES > 0 and batch_no > EVAL_MAX_BATCHES:
                break

            output = model(
                **to_device(batch),
                n_docs=N_DOCS,
                exclude_bos_score=True,
                reduce_loss=False,
            )

            if output.loss is not None:
                losses.append(float(output.loss.detach().mean().cpu()))

    return {
        "loss": float(np.mean(losses)) if losses else None,
        "batches": len(losses),
    }


# ---------------------------------------------------------------------
# Konfiguracja z ENV
# ---------------------------------------------------------------------

TOKEN = env_str("RAG_SEQUENCE_TOKEN")
INSTANCE_LABEL = env_str("INSTANCE_LABEL")
CONTAINER_IMAGE = env_str("CONTAINER_IMAGE")

RESULT_PATH = Path(env_str("RESULT_PATH", "/workspace/rag_sequence_result.json"))
STATUS_PATH = Path(env_str("STATUS_PATH", "/workspace/rag_sequence_status.txt"))

MINIO_ENDPOINT = env_str("MINIO_ENDPOINT")
MINIO_ACCESS_KEY = env_str("MINIO_ACCESS_KEY")
MINIO_SECRET_KEY = env_str("MINIO_SECRET_KEY")
MINIO_BUCKET = env_str("MINIO_BUCKET")
MINIO_INPUT_PREFIX = env_str("MINIO_INPUT_PREFIX").rstrip("/")
MINIO_OUTPUT_PREFIX = env_str("MINIO_OUTPUT_PREFIX").rstrip("/")

RETRIEVER_ARCHIVE_OBJECT = env_str("RETRIEVER_ARCHIVE_OBJECT")
GENERATOR_MODEL_ID = env_str("GENERATOR_MODEL_ID", "facebook/bart-base")
GENERATOR_ARCHIVE_OBJECT = env_str("GENERATOR_ARCHIVE_OBJECT", "").strip()

DPR_QUESTION_MODEL = env_str(
    "DPR_QUESTION_MODEL",
    "facebook/dpr-question_encoder-single-nq-base",
)
RAG_RETRIEVER_BASE_MODEL = env_str(
    "RAG_RETRIEVER_BASE_MODEL",
    "facebook/rag-sequence-nq",
)

N_DOCS = env_int("RAG_SEQUENCE_N_DOCS", 5)
VECTOR_SIZE = env_int("RAG_SEQUENCE_VECTOR_SIZE", 768)
MAX_QUERY_LENGTH = env_int("RAG_SEQUENCE_MAX_QUERY_LENGTH", 128)
MAX_TARGET_LENGTH = env_int("RAG_SEQUENCE_MAX_TARGET_LENGTH", 64)
MAX_COMBINED_LENGTH = env_int("RAG_SEQUENCE_MAX_COMBINED_LENGTH", 512)

MAX_TRAIN_SAMPLES = env_int("RAG_SEQUENCE_MAX_TRAIN_SAMPLES", 0)
MAX_DEV_SAMPLES = env_int("RAG_SEQUENCE_MAX_DEV_SAMPLES", 0)

EPOCHS = env_float("RAG_SEQUENCE_EPOCHS", 1.0)
LR = env_float("RAG_SEQUENCE_LR", 2e-5)
WARMUP_RATIO = env_float("RAG_SEQUENCE_WARMUP_RATIO", 0.06)
WEIGHT_DECAY = env_float("RAG_SEQUENCE_WEIGHT_DECAY", 0.01)

TRAIN_BS = env_int("RAG_SEQUENCE_PER_DEVICE_TRAIN_BATCH_SIZE", 1)
EVAL_BS = env_int("RAG_SEQUENCE_PER_DEVICE_EVAL_BATCH_SIZE", 1)
GRAD_ACCUM = env_int("RAG_SEQUENCE_GRAD_ACCUM", 8)
MAX_GRAD_NORM = env_float("RAG_SEQUENCE_MAX_GRAD_NORM", 1.0)

SEED = env_int("RAG_SEQUENCE_SEED", 42)
FP16 = env_bool("RAG_SEQUENCE_FP16", False)
BF16 = env_bool("RAG_SEQUENCE_BF16", True)

LOGGING_STEPS = env_int("RAG_SEQUENCE_LOGGING_STEPS", 20)
EVAL_MAX_BATCHES = env_int("RAG_SEQUENCE_EVAL_MAX_BATCHES", 0)

GEN_MAX_NEW = env_int("RAG_SEQUENCE_GENERATION_MAX_NEW_TOKENS", 32)
GEN_BEAMS = env_int("RAG_SEQUENCE_GENERATION_NUM_BEAMS", 4)


# ---------------------------------------------------------------------
# Ścieżki robocze
# ---------------------------------------------------------------------

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

WORKDIR = Path("/workspace/rag_sequence_job")
INPUT_DIR = WORKDIR / "input"
OUTPUT_DIR = WORKDIR / "output"
RETRIEVER_DIR = WORKDIR / "retriever"
DATASET_DIR = WORKDIR / "dataset"
MODEL_DIR = WORKDIR / "rag_sequence_model"

for path in [
    INPUT_DIR,
    OUTPUT_DIR,
    RETRIEVER_DIR,
    DATASET_DIR,
    MODEL_DIR,
]:
    path.mkdir(parents=True, exist_ok=True)

TRAIN_PATH = DATASET_DIR / "train.rag_sequence.jsonl"
DEV_PATH = DATASET_DIR / "dev.rag_sequence.jsonl"
LOG_PATH = OUTPUT_DIR / "rag_sequence_train.log"
MODEL_ARCHIVE = OUTPUT_DIR / "rag_sequence_model.tar.gz"

client = Minio(
    MINIO_ENDPOINT,
    access_key=MINIO_ACCESS_KEY,
    secret_key=MINIO_SECRET_KEY,
    secure=False,
)

result: Dict[str, Any] = {
    "test": "rag-sequence-finetuning-with-pretrained-bart-generator",
    "ok": False,
    "token": TOKEN,
    "instance_label": INSTANCE_LABEL,
    "container_image": CONTAINER_IMAGE,
    "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    "hostname": socket.gethostname(),
    "gpu": {},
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
    "fixed_nonparametric_memory": {
        "faiss_index_fixed": True,
        "document_embeddings_fixed": True,
        "dpr_context_encoder_loaded_for_training": False,
        "dpr_context_encoder_trained_in_3_3": False,
    },
    "retriever": {},
    "dataset_build": {},
    "rag_model": {},
    "training": {},
    "smoke_generation": {},
}


def persist_result() -> None:
    write_json_file(RESULT_PATH, result)


# ---------------------------------------------------------------------
# Główny pipeline
# ---------------------------------------------------------------------

try:
    STATUS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULT_PATH.parent.mkdir(parents=True, exist_ok=True)
    STATUS_PATH.write_text("RUNNING\n", encoding="utf-8")

    log("start")
    upload_status(
        "started",
        {
            "phase": "started",
            "token": TOKEN,
        },
    )

    # -----------------------------------------------------------------
    # GPU check
    # -----------------------------------------------------------------

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    result["gpu"] = {
        "cuda_available": torch.cuda.is_available(),
        "device": str(device),
        "device_count": int(torch.cuda.device_count()) if torch.cuda.is_available() else 0,
        "device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "torch_version": torch.__version__,
        "torch_cuda_version": getattr(torch.version, "cuda", None),
    }

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA nie jest dostępna.")

    x = torch.randn(16, 16, device=device)
    result["gpu"]["smoke_test"] = {
        "ok": True,
        "value": float((x @ x.T).mean()),
    }

    upload_status(
        "gpu-smoke-ok",
        {
            "phase": "gpu-smoke-ok",
            "token": TOKEN,
            "device_name": result["gpu"].get("device_name"),
        },
    )

    # -----------------------------------------------------------------
    # Pobranie wejść
    # -----------------------------------------------------------------

    train_json = INPUT_DIR / "train.jsonl"
    dev_json = INPUT_DIR / "dev.jsonl"
    retriever_archive = INPUT_DIR / "retriever.tgz"
    generator_archive = INPUT_DIR / "bart_generator.model.tar.gz"
    generator_unpack_dir = INPUT_DIR / "bart_generator_unpack"
    log("download inputs")

    download_object(
        f"{MINIO_INPUT_PREFIX}/train.jsonl",
        train_json,
    )
    download_object(
        f"{MINIO_INPUT_PREFIX}/dev.jsonl",
        dev_json,
    )
    download_object(
        RETRIEVER_ARCHIVE_OBJECT,
        retriever_archive,
        compressed=True,
    )
    safe_extract_tar(retriever_archive, RETRIEVER_DIR)

    generator_model_source = GENERATOR_MODEL_ID
    generator_prefinetuned_before_rag = False
    generator_hf_dir = None

    if GENERATOR_ARCHIVE_OBJECT:
        log(f"download pretrained BART generator from notebook_4: {GENERATOR_ARCHIVE_OBJECT}")
        download_object(
            GENERATOR_ARCHIVE_OBJECT,
            generator_archive,
            compressed=True,
        )
        safe_extract_tar(generator_archive, generator_unpack_dir)
        generator_hf_dir = find_hf_model_dir(generator_unpack_dir)
        if generator_hf_dir is None:
            raise FileNotFoundError(
                f"Nie znaleziono katalogu HuggingFace modelu w archiwum: {GENERATOR_ARCHIVE_OBJECT}"
            )
        generator_model_source = str(generator_hf_dir)
        generator_prefinetuned_before_rag = True
        log(f"using pre-finetuned BART generator: {generator_model_source}")
    else:
        log(f"using fallback generator from HuggingFace: {GENERATOR_MODEL_ID}")

    hf_dataset_dir = find_dataset_dir(RETRIEVER_DIR)
    faiss_index_path = first_file(RETRIEVER_DIR, ".faiss")

    if not hf_dataset_dir or not faiss_index_path:
        raise FileNotFoundError(
            "Brak hf_dataset albo indeksu FAISS w archiwum retrievera."
        )

    # -----------------------------------------------------------------
    # Ładowanie stałej pamięci nieparametrycznej
    # -----------------------------------------------------------------

    log("load fixed retriever")

    hf_dataset = load_from_disk(str(hf_dataset_dir))
    hf_dataset.load_faiss_index("embeddings", str(faiss_index_path))

    retriever = RagRetriever.from_pretrained(
        RAG_RETRIEVER_BASE_MODEL,
        index_name="custom",
        indexed_dataset=hf_dataset,
    )
    retriever.config.n_docs = N_DOCS
    retriever.config.retrieval_vector_size = VECTOR_SIZE
    retriever.config.max_combined_length = MAX_COMBINED_LENGTH
    retriever.init_retrieval()

    result["retriever"] = {
        "loaded_ok": True,
        "hf_dataset_dir": str(hf_dataset_dir),
        "faiss_index_path": str(faiss_index_path),
        "dataset_num_rows": int(hf_dataset.num_rows),
        "faiss_ntotal": int(hf_dataset.get_index("embeddings").faiss_index.ntotal),
        "n_docs": N_DOCS,
    }

    # -----------------------------------------------------------------
    # Przygotowanie splitów QA
    # -----------------------------------------------------------------

    log("prepare QA splits")

    train_meta = build_split(
        src_path=train_json,
        dst_path=TRAIN_PATH,
        split_name="train",
        max_samples=MAX_TRAIN_SAMPLES,
    )
    dev_meta = build_split(
        src_path=dev_json,
        dst_path=DEV_PATH,
        split_name="dev",
        max_samples=MAX_DEV_SAMPLES,
    )

    result["dataset_build"] = {
        "train": train_meta,
        "dev": dev_meta,
        "max_query_length": MAX_QUERY_LENGTH,
        "max_target_length": MAX_TARGET_LENGTH,
        "max_combined_length": MAX_COMBINED_LENGTH,
    }

    if train_meta["written"] <= 0 or dev_meta["written"] <= 0:
        raise RuntimeError("Pusty dataset treningowy albo walidacyjny.")

    upload_status(
        "datasets-built",
        {
            "phase": "datasets-built",
            "token": TOKEN,
            "train": train_meta["written"],
            "dev": dev_meta["written"],
        },
    )

    # -----------------------------------------------------------------
    # Inicjalizacja RAG-Sequence
    # -----------------------------------------------------------------

    log("init RAG model")

    question_tokenizer = DPRQuestionEncoderTokenizerFast.from_pretrained(
        DPR_QUESTION_MODEL
    )
    question_encoder = DPRQuestionEncoder.from_pretrained(DPR_QUESTION_MODEL)

    generator_tokenizer = AutoTokenizer.from_pretrained(generator_model_source)
    generator = AutoModelForSeq2SeqLM.from_pretrained(generator_model_source)
    generator.config.use_cache = False

    rag_config = RagConfig.from_question_encoder_generator_configs(
        question_encoder.config,
        generator.config,
        n_docs=N_DOCS,
        retrieval_vector_size=VECTOR_SIZE,
        max_combined_length=MAX_COMBINED_LENGTH,
        index_name="custom",
        do_marginalize=True,
        reduce_loss=False,
        use_cache=False,
    )

    # RagConfig przechowuje konfigurację architektury RAG.
    # Parametry generowania ustawiamy niżej w model.generation_config,
    # bo transformers 5.x nie pozwala zapisywać ich bezpośrednio w model.config.
    rag_config.use_cache = False

    model = RagSequenceForGeneration(
        config=rag_config,
        question_encoder=question_encoder,
        generator=generator,
        retriever=retriever,
    ).to(device)

    model.config.use_cache = False
    model.generation_config = GenerationConfig.from_model_config(model.config)
    model.generation_config.num_return_sequences = 1
    model.generation_config.num_beams = GEN_BEAMS
    model.generation_config.do_sample = False
    model.generation_config.early_stopping = True
    model.generation_config.max_new_tokens = GEN_MAX_NEW
    model.generation_config.use_cache = False

    for param in model.parameters():
        param.requires_grad = True

    counts = param_counts(model)
    context_param_names = context_encoder_param_names(model)

    result["rag_model"] = {
        "initialized_ok": True,
        "class": "transformers.RagSequenceForGeneration",
        "generator_initialized_from": generator_model_source,
        "generator_model_id_fallback": GENERATOR_MODEL_ID,
        "generator_archive_object": GENERATOR_ARCHIVE_OBJECT,
        "generator_hf_dir": str(generator_hf_dir) if generator_hf_dir else None,
        "generator_prefinetuned_before_rag": generator_prefinetuned_before_rag,
        "trainable_parameter_counts": counts,
        "trains_question_encoder": counts["question_encoder_trainable"] > 0,
        "trains_generator": counts["generator_trainable"] > 0,
        "trains_context_encoder": counts["context_encoder_trainable"] > 0,
        "context_encoder_param_count": len(context_param_names),
        "context_encoder_param_names_preview": context_param_names[:20],
    }

    if counts["question_encoder_trainable"] <= 0:
        raise RuntimeError(
            f"Brak trenowalnych parametrów DPR question encodera: {counts}"
        )

    if counts["generator_trainable"] <= 0:
        raise RuntimeError(
            f"Brak trenowalnych parametrów generatora BART: {counts}"
        )

    if counts["context_encoder_trainable"] > 0:
        raise RuntimeError(
            "W modelu RAG-Sequence pojawiły się trenowalne parametry context encodera, "
            f"a powinien być stały/nieobecny. Parametry: {context_param_names[:20]}"
        )

    # -----------------------------------------------------------------
    # DataLoadery
    # -----------------------------------------------------------------

    collator = RagCollator(
        question_tokenizer=question_tokenizer,
        generator_tokenizer=generator_tokenizer,
    )

    train_loader = DataLoader(
        JsonlDataset(TRAIN_PATH),
        batch_size=TRAIN_BS,
        shuffle=True,
        collate_fn=collator,
    )

    dev_loader = DataLoader(
        JsonlDataset(DEV_PATH),
        batch_size=EVAL_BS,
        shuffle=False,
        collate_fn=collator,
    )

    # -----------------------------------------------------------------
    # Trening
    # -----------------------------------------------------------------

    optimizer = torch.optim.AdamW(
        [param for param in model.parameters() if param.requires_grad],
        lr=LR,
        weight_decay=WEIGHT_DECAY,
    )

    total_micro_steps = max(1, int(math.ceil(len(train_loader) * EPOCHS)))
    total_update_steps = max(
        1,
        int(math.ceil(total_micro_steps / max(1, GRAD_ACCUM))),
    )
    warmup_steps = int(total_update_steps * WARMUP_RATIO)

    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_update_steps,
    )

    use_bf16 = bool(BF16 and torch.cuda.is_available())
    use_fp16 = bool(FP16 and torch.cuda.is_available() and not use_bf16)
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16

    scaler = torch.cuda.amp.GradScaler(enabled=use_fp16)

    losses = []
    micro_step = 0
    update_step = 0
    first_backward_grad_check = None

    optimizer.zero_grad(set_to_none=True)

    log("train")

    for epoch in range(int(math.ceil(EPOCHS))):
        for batch in tqdm(
            train_loader,
            desc=f"train epoch {epoch + 1}",
            unit="batch",
        ):
            if micro_step >= total_micro_steps:
                break

            model.train()
            batch = to_device(batch)

            with torch.autocast(
                device_type="cuda",
                dtype=amp_dtype,
                enabled=(use_bf16 or use_fp16),
            ):
                output = model(
                    **batch,
                    n_docs=N_DOCS,
                    exclude_bos_score=True,
                    reduce_loss=False,
                )

                if output.loss is None:
                    raise RuntimeError("RagSequenceForGeneration zwrócił loss=None.")

                loss = output.loss.mean()
                scaled_loss = loss / max(1, GRAD_ACCUM)

            if use_fp16:
                scaler.scale(scaled_loss).backward()
            else:
                scaled_loss.backward()

            if first_backward_grad_check is None:
                first_backward_grad_check = {
                    "after_micro_step": int(micro_step + 1),
                    "question_encoder_grad_norm": grad_norm_for_prefix(
                        model,
                        "question_encoder",
                    ),
                    "generator_grad_norm": grad_norm_for_prefix(
                        model,
                        "generator",
                    ),
                    "context_encoder_param_count": len(
                        context_encoder_param_names(model)
                    ),
                    "context_encoder_param_names_preview": context_encoder_param_names(model)[:20],
                }

                first_backward_grad_check["question_encoder_grad_flow_ok"] = (
                    first_backward_grad_check["question_encoder_grad_norm"] > 0.0
                )
                first_backward_grad_check["generator_grad_flow_ok"] = (
                    first_backward_grad_check["generator_grad_norm"] > 0.0
                )
                first_backward_grad_check["context_encoder_absent_ok"] = (
                    first_backward_grad_check["context_encoder_param_count"] == 0
                )

                log(
                    "gradient check after first backward: "
                    f"question_encoder_grad_norm={first_backward_grad_check['question_encoder_grad_norm']}, "
                    f"generator_grad_norm={first_backward_grad_check['generator_grad_norm']}, "
                    f"context_encoder_param_count={first_backward_grad_check['context_encoder_param_count']}"
                )

            losses.append(float(loss.detach().cpu()))
            micro_step += 1

            should_update = (
                micro_step % max(1, GRAD_ACCUM) == 0
                or micro_step >= total_micro_steps
            )

            if should_update:
                trainable_params = [
                    param for param in model.parameters() if param.requires_grad
                ]

                if use_fp16:
                    scaler.unscale_(optimizer)

                torch.nn.utils.clip_grad_norm_(
                    trainable_params,
                    MAX_GRAD_NORM,
                )

                if use_fp16:
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()

                scheduler.step()
                optimizer.zero_grad(set_to_none=True)

                update_step += 1

                if LOGGING_STEPS and update_step % LOGGING_STEPS == 0:
                    recent_loss = float(np.mean(losses[-LOGGING_STEPS:]))
                    log(
                        f"update={update_step}/{total_update_steps}, "
                        f"recent_loss={recent_loss}"
                    )

        if micro_step >= total_micro_steps:
            break

    eval_metrics = eval_loss(model, dev_loader)

    result["training"] = {
        "epochs_requested": EPOCHS,
        "micro_steps": micro_step,
        "update_steps": update_step,
        "total_micro_steps_planned": total_micro_steps,
        "total_update_steps_planned": total_update_steps,
        "train_loss_mean": float(np.mean(losses)) if losses else None,
        "train_loss_last": float(losses[-1]) if losses else None,
        "eval_metrics": eval_metrics,
        "fp16": use_fp16,
        "bf16": use_bf16,
        "learning_rate": LR,
        "warmup_steps": warmup_steps,
        "grad_accum": GRAD_ACCUM,
        "first_backward_grad_check": first_backward_grad_check,
    }

    upload_status(
        "training-finished",
        {
            "phase": "training-finished",
            "token": TOKEN,
            "eval_loss": eval_metrics.get("loss"),
            "update_steps": update_step,
        },
    )

    # -----------------------------------------------------------------
    # Smoke generation
    # -----------------------------------------------------------------

    log("smoke generation on 10 dev questions")

    smoke_rows = []
    for row in read_jsonl(DEV_PATH):
        smoke_rows.append(row)
        if len(smoke_rows) >= 10:
            break

    if not smoke_rows:
        raise RuntimeError("Brak przykładów DEV do smoke generation.")

    model.eval()

    smoke_samples = []

    for idx, smoke_row in enumerate(tqdm(smoke_rows, desc="smoke generation", unit="q")):
        question_inputs = question_tokenizer(
            smoke_row["question"],
            truncation=True,
            padding=True,
            max_length=MAX_QUERY_LENGTH,
            return_tensors="pt",
        )
        question_inputs = {
            key: value.to(device)
            for key, value in question_inputs.items()
            if key in {"input_ids", "attention_mask"}
        }

        with torch.no_grad():
            generated_ids = model.generate(
                input_ids=question_inputs["input_ids"],
                attention_mask=question_inputs.get("attention_mask"),
                n_docs=N_DOCS,
                max_new_tokens=GEN_MAX_NEW,
                num_beams=GEN_BEAMS,
                num_return_sequences=1,
            )

        generated_text = generator_tokenizer.batch_decode(
            generated_ids,
            skip_special_tokens=True,
        )[0].strip()

        decoded_with_special = generator_tokenizer.batch_decode(
            generated_ids,
            skip_special_tokens=False,
        )[0]

        token_ids = generated_ids[0].detach().cpu().tolist()

        smoke_samples.append(
            {
                "idx": idx,
                "question": smoke_row["question"],
                "target": smoke_row["target"],
                "generated": generated_text,
                "generated_nonempty": bool(generated_text),
                "token_ids": token_ids,
                "decoded_with_special": decoded_with_special,
            }
        )

    nonempty_count = sum(1 for sample in smoke_samples if sample["generated_nonempty"])

    result["smoke_generation"] = {
        "samples_count": len(smoke_samples),
        "nonempty_count": nonempty_count,
        "generated_nonempty": nonempty_count > 0,
        "pass_rule": "passed if at least one of 10 smoke generations is non-empty",
        "samples": smoke_samples,
    }

    log(
        "smoke generation summary: "
        f"nonempty_count={nonempty_count}/{len(smoke_samples)}, "
        f"passed={nonempty_count > 0}"
    )
    
    # -----------------------------------------------------------------
    # Zapis modelu i artefaktów
    # -----------------------------------------------------------------

    log("save model")

    model.save_pretrained(str(MODEL_DIR))
    question_tokenizer.save_pretrained(str(MODEL_DIR / "question_encoder_tokenizer"))
    generator_tokenizer.save_pretrained(str(MODEL_DIR / "generator_tokenizer"))

    write_json_file(
        MODEL_DIR / "run_config.json",
        {
            "question_encoder_model": DPR_QUESTION_MODEL,
            "retriever_archive_object": RETRIEVER_ARCHIVE_OBJECT,
            "generator_initialization": generator_model_source,
            "generator_model_id_fallback": GENERATOR_MODEL_ID,
            "generator_archive_object": GENERATOR_ARCHIVE_OBJECT,
            "generator_hf_dir": str(generator_hf_dir) if generator_hf_dir else None,
            "generator_prefinetuned_before_rag": generator_prefinetuned_before_rag,
            "fixed_nonparametric_memory": result["fixed_nonparametric_memory"],
            "rag_model": result["rag_model"],
            "training": result["training"],
        },
    )

    write_json_file(
        MODEL_DIR / "retriever_dependency.json",
        {
            "retriever_archive_object": RETRIEVER_ARCHIVE_OBJECT,
            "note": "Do inferencji należy ponownie podłączyć retriever z sekcji 3.1.",
        },
    )

    tar_dir(MODEL_DIR, MODEL_ARCHIVE)

    result["rag_model"].update(
        {
            "model_dir": str(MODEL_DIR),
            "model_dir_exists": MODEL_DIR.exists(),
            "model_archive_path": str(MODEL_ARCHIVE),
            "model_archive_size_bytes": int(MODEL_ARCHIVE.stat().st_size),
        }
    )

    result["ok"] = True
    STATUS_PATH.write_text("OK\n", encoding="utf-8")
    persist_result()

    # -----------------------------------------------------------------
    # Upload artefaktów do MinIO
    # -----------------------------------------------------------------

    log("upload artifacts")

    uploads = []

    uploads.append(
        upload_file(
            client,
            MINIO_BUCKET,
            MODEL_ARCHIVE,
            f"{MINIO_OUTPUT_PREFIX}/model/rag_sequence_model.tar.gz",
            "application/gzip",
        )
    )
    uploads.append(
        upload_file(
            client,
            MINIO_BUCKET,
            TRAIN_PATH,
            f"{MINIO_OUTPUT_PREFIX}/datasets/train.rag_sequence.jsonl",
            "application/json",
        )
    )
    uploads.append(
        upload_file(
            client,
            MINIO_BUCKET,
            DEV_PATH,
            f"{MINIO_OUTPUT_PREFIX}/datasets/dev.rag_sequence.jsonl",
            "application/json",
        )
    )
    uploads.append(
        upload_file(
            client,
            MINIO_BUCKET,
            LOG_PATH,
            f"{MINIO_OUTPUT_PREFIX}/logs/rag_sequence_train.log",
            "text/plain",
        )
    )
    uploads.append(
        upload_file(
            client,
            MINIO_BUCKET,
            RESULT_PATH,
            f"{MINIO_OUTPUT_PREFIX}/reports/rag_sequence_result.json",
            "application/json",
        )
    )

    result["minio"]["uploads"] = uploads
    result["minio"]["all_uploads_ok"] = True

    persist_result()

    upload_file(
        client,
        MINIO_BUCKET,
        RESULT_PATH,
        f"{MINIO_OUTPUT_PREFIX}/reports/rag_sequence_result.json",
        "application/json",
    )

    upload_status(
        "finished",
        {
            "phase": "finished",
            "ok": True,
            "token": TOKEN,
            "model_archive_size_bytes": int(MODEL_ARCHIVE.stat().st_size),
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
        upload_status(
            "error",
            {
                "phase": "error",
                "token": TOKEN,
                "error": repr(exc),
            },
        )
    except Exception:
        pass

    try:
        upload_file(
            client,
            MINIO_BUCKET,
            RESULT_PATH,
            f"{MINIO_OUTPUT_PREFIX}/reports/rag_sequence_result.json",
            "application/json",
        )
    except Exception:
        pass

    try:
        if LOG_PATH.exists():
            upload_file(
                client,
                MINIO_BUCKET,
                LOG_PATH,
                f"{MINIO_OUTPUT_PREFIX}/logs/rag_sequence_train.log",
                "text/plain",
            )
    except Exception:
        pass

    raise
