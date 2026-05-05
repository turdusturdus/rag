# %% [markdown]
# \setcounter{secnumdepth}{0}

# %% [markdown]
# # Notebook 5
# Autor: Łukasz Kowalewski 

# %% [markdown]
# ## 1. TREŚCI ZADAŃ
# 
# Zaimplementuj system `RagSequenceForGeneration` z biblioteki `transformers` dla zestawu `dataset_ks_100MB__tasks_3pct`.
# 
# Wykorzystaj modele:
# 
# - `facebook/dpr-ctx_encoder-single-nq-base`,
# - `facebook/dpr-question_encoder-single-nq-base`,
# - `facebook/bart-base`.
# 
# Zadanie wykonujemy w kontenerze Docker na GPU w Vast.ai. Należy użyć oferty **RTX 5090** z `Internet Upload Speed >= 2000 Mbps` i `Internet Download Speed >= 2000 Mbps`, wybierając najlepszą według `dlperf_per_dphtotal` (`DLP/$/hr`). Po zakończeniu instancja musi zostać usunięta.
# 
# Realizację należy oprzeć na rozwiązaniach i strukturze kodu z `notebook_4`.
# 
# Zadania:
# 
# 1. Przygotuj `RagRetriever` z biblioteki `transformers` dla gotowego `passages.jsonl`: dostosuj format danych do wymagań RAG, zakoduj pasaże modelem `facebook/dpr-ctx_encoder-single-nq-base` i zbuduj indeks FAISS. Indeks FAISS oraz embeddingi dokumentów traktuj jako stałą pamięć nieparametryczną modelu RAG.
# 
# 2. Wstępnie dostrój generator `facebook/bart-base`, używając pytań, odpowiedzi oraz kontekstów pobranych przez przygotowany retriever. Celem tego etapu jest przygotowanie generatora BART do pracy z kontekstem zwracanym przez retriever przed właściwym użyciem go w architekturze RAG-Sequence.
# 
# 3. Skonfiguruj i dostrój `RagSequenceForGeneration` z DPR question encoderem, wstępnie dostrojonym generatorem BART oraz własnym `RagRetriever`. W trakcie tego etapu trenuj parametry `facebook/dpr-question_encoder-single-nq-base` oraz generatora BART, natomiast indeks FAISS, embeddingi dokumentów oraz reprezentacje przygotowane przez DPR context encoder pozostaw stałe.
# 
# 4. Wygeneruj odpowiedzi dostrojonym modelem RAG-Sequence, zapisz predykcje w formacie KILT, uruchom ewaluację i porównaj wyniki z `notebook_4`.

# %% [markdown]
# ## 2. PRZYGOTOWANIE

# %% [markdown]
# W tej części przygotowujemy wspólne środowisko dla wszystkich dalszych zadań notebooka 5.
# 
# Celem sekcji jest:
# 
# - ustalenie ścieżek projektu, datasetu i katalogów roboczych,
# - wczytanie konfiguracji z `.env`,
# - przygotowanie konfiguracji modeli DPR, BART i RAG-Sequence,
# - przygotowanie helperów do pracy z plikami, Dockerem, Vast.ai, MinIO, SSH i diagnostyką,
# - sprawdzenie gotowości środowiska przed budową `RagRetriever`, treningiem BART i uruchomieniem `RagSequenceForGeneration`,
# - zapisanie podsumowania przygotowania do `notebooks/notebook_5/artifacts/preparation_summary.json`.
# 

# %% [markdown]
# ## 2.1 Środowisko i biblioteki
# 

# %%
import os
import sys
import json
import math
import time
import shlex
import shutil
import socket
import random
import hashlib
import platform
import datetime
import subprocess
import textwrap
import tarfile
import gzip
import re
import uuid
from pathlib import Path
from typing import Optional, Dict, Any, Iterable, List, Tuple

SEED = 42
random.seed(SEED)

print("Data uruchomienia:", datetime.datetime.now().isoformat(timespec="seconds"))
print("Python          :", sys.version.split()[0])
print("Platform        :", platform.platform())


def _ver(modname: str) -> str:
    try:
        m = __import__(modname)
        return getattr(m, "__version__", "unknown")
    except Exception:
        return "not-installed"


print("Biblioteki Python:")
for mod in [
    "numpy",
    "pandas",
    "requests",
    "tqdm",
    "docker",
    "minio",
    "boto3",
    "torch",
    "transformers",
    "datasets",
    "accelerate",
    "evaluate",
    "faiss",
    "pyserini",
    "kilt",
]:
    print(f"{mod:15s}: {_ver(mod)}")

print("\nNarzędzia CLI:")
for tool in [
    "docker",
    "python",
    "python3",
    "git",
    "curl",
    "mc",
    "vastai",
    "java",
    "ssh",
    "scp",
    "rsync",
]:
    print(f"{tool:15s}: {shutil.which(tool) or 'not-found'}")

try:
    import torch  # type: ignore

    print("\nPyTorch / CUDA:")
    print(" - torch.cuda.is_available():", torch.cuda.is_available())
    print(" - torch.version.cuda        :", getattr(torch.version, "cuda", None))
    if torch.cuda.is_available():
        try:
            print(" - torch.cuda.device_count():", torch.cuda.device_count())
            print(" - torch.cuda.get_device_name(0):", torch.cuda.get_device_name(0))
        except Exception as e:
            print(" - [warn] nie udało się odczytać nazwy GPU:", repr(e))
except Exception as e:
    print("\nPyTorch / CUDA: brak możliwości importu torch:", repr(e))


# %% [markdown]
# ## 2.2 Ścieżki projektu i katalogi robocze
# 

# %%
def find_project_root(start: Path, max_up: int = 8) -> Path:
    start = start.resolve()
    cur = start
    for _ in range(max_up + 1):
        if cur.name == "rag":
            return cur
        if (cur / "notebooks").is_dir() and ((cur / "data").is_dir() or (cur / ".git").exists()):
            return cur
        if (cur / "pyproject.toml").is_file() or (cur / ".git").exists():
            return cur
        if cur.parent == cur:
            break
        cur = cur.parent
    return start


PROJECT_ROOT = find_project_root(Path.cwd())
DATA_DIR = PROJECT_ROOT / "data"
NOTEBOOKS_DIR = PROJECT_ROOT / "notebooks"
NOTEBOOK_1_DIR = NOTEBOOKS_DIR / "notebook_1"
NOTEBOOK_2_DIR = NOTEBOOKS_DIR / "notebook_2"
NOTEBOOK_3_DIR = NOTEBOOKS_DIR / "notebook_3"
NOTEBOOK_4_DIR = NOTEBOOKS_DIR / "notebook_4"
NOTEBOOK_DIR = NOTEBOOKS_DIR / "notebook_5"

DOCKER_DIR = NOTEBOOK_DIR / "docker"
SCRIPTS_DIR = NOTEBOOK_DIR / "scripts"
ARTIFACTS_DIR = NOTEBOOK_DIR / "artifacts"
VAST_DIR = NOTEBOOK_DIR / "vast"

DOCKER_RETRIEVER_DIR = DOCKER_DIR / "rag_retriever"
DOCKER_BART_TRAIN_DIR = DOCKER_DIR / "bart_train"
DOCKER_RAG_DIR = DOCKER_DIR / "rag_sequence"

RETRIEVER_WORKDIR = NOTEBOOK_DIR / "retriever"
BART_WORKDIR = NOTEBOOK_DIR / "bart"
RAG_WORKDIR = NOTEBOOK_DIR / "rag"

RAG_INDEX_DIR = RETRIEVER_WORKDIR / "index"
RAG_DATASET_DIR = RETRIEVER_WORKDIR / "hf_dataset"
RAG_TRAIN_DATASET_DIR = BART_WORKDIR / "retrieved_seq2seq"
RAG_BART_MODEL_DIR = BART_WORKDIR / "model"
RAG_MODEL_DIR = RAG_WORKDIR / "model"
RAG_PREDICTIONS_DIR = RAG_WORKDIR / "predictions"

MINIO_DIR = PROJECT_ROOT / "minio"
MINIO_DATA_DIR = MINIO_DIR / "data"
MINIO_CONFIG_DIR = MINIO_DIR / "config"

PROJECT_VENV_DIR = PROJECT_ROOT / ".venv"
PROJECT_VENV_PYTHON = PROJECT_VENV_DIR / "bin" / "python"
PROJECT_VENV_KERNEL_DIR = PROJECT_VENV_DIR / "share" / "jupyter" / "kernels" / "python3"


def find_default_bundle(project_root: Path) -> Path:
    preferred = [
        project_root / "dataset_ks_100MB__tasks_3pct",
        project_root / "dataset_ks_300MB__tasks_1pct",
        project_root / "dataset_ks_100MB__tasks_1pct",
        project_root / "dataset_ks_100MB__tasks_0p3pct",
    ]
    for cand in preferred:
        if (cand / "passages.jsonl").exists() and (cand / "test.jsonl").exists():
            return cand
    for cand in sorted(project_root.glob("dataset_ks_*MB__tasks_*pct")):
        if (cand / "passages.jsonl").exists() and (cand / "test.jsonl").exists():
            return cand
    return project_root / "dataset_ks_100MB__tasks_3pct"


BUNDLE_DIR = find_default_bundle(PROJECT_ROOT)
BUNDLE_PASSAGES_PATH = BUNDLE_DIR / "passages.jsonl"
BUNDLE_TRAIN_PATH = BUNDLE_DIR / "train.jsonl"
BUNDLE_DEV_PATH = BUNDLE_DIR / "dev.jsonl"
BUNDLE_TEST_PATH = BUNDLE_DIR / "test.jsonl"
BUNDLE_STATS_PATH = BUNDLE_DIR / "statistics.json"

for p in [
    DATA_DIR,
    NOTEBOOK_DIR,
    DOCKER_DIR,
    SCRIPTS_DIR,
    ARTIFACTS_DIR,
    VAST_DIR,
    DOCKER_RETRIEVER_DIR,
    DOCKER_BART_TRAIN_DIR,
    DOCKER_RAG_DIR,
    RETRIEVER_WORKDIR,
    BART_WORKDIR,
    RAG_WORKDIR,
    RAG_INDEX_DIR,
    RAG_DATASET_DIR,
    RAG_TRAIN_DATASET_DIR,
    RAG_BART_MODEL_DIR,
    RAG_MODEL_DIR,
    RAG_PREDICTIONS_DIR,
]:
    p.mkdir(parents=True, exist_ok=True)

print("PROJECT_ROOT             :", PROJECT_ROOT)
print("DATA_DIR                 :", DATA_DIR)
print("NOTEBOOK_4_DIR           :", NOTEBOOK_4_DIR)
print("NOTEBOOK_DIR             :", NOTEBOOK_DIR)
print("DOCKER_DIR               :", DOCKER_DIR)
print("ARTIFACTS_DIR            :", ARTIFACTS_DIR)
print("VAST_DIR                 :", VAST_DIR)
print("DOCKER_RETRIEVER_DIR     :", DOCKER_RETRIEVER_DIR)
print("DOCKER_BART_TRAIN_DIR    :", DOCKER_BART_TRAIN_DIR)
print("DOCKER_RAG_DIR           :", DOCKER_RAG_DIR)
print("RETRIEVER_WORKDIR        :", RETRIEVER_WORKDIR)
print("BART_WORKDIR             :", BART_WORKDIR)
print("RAG_WORKDIR              :", RAG_WORKDIR)
print("RAG_INDEX_DIR            :", RAG_INDEX_DIR)
print("RAG_DATASET_DIR          :", RAG_DATASET_DIR)
print("RAG_TRAIN_DATASET_DIR    :", RAG_TRAIN_DATASET_DIR)
print("RAG_BART_MODEL_DIR       :", RAG_BART_MODEL_DIR)
print("RAG_MODEL_DIR            :", RAG_MODEL_DIR)
print("RAG_PREDICTIONS_DIR      :", RAG_PREDICTIONS_DIR)
print("MINIO_DIR                :", MINIO_DIR)
print("PROJECT_VENV_DIR         :", PROJECT_VENV_DIR)
print("BUNDLE_DIR               :", BUNDLE_DIR)
print("BUNDLE_PASSAGES_PATH     :", BUNDLE_PASSAGES_PATH)
print("BUNDLE_TRAIN_PATH        :", BUNDLE_TRAIN_PATH)
print("BUNDLE_DEV_PATH          :", BUNDLE_DEV_PATH)
print("BUNDLE_TEST_PATH         :", BUNDLE_TEST_PATH)
print("BUNDLE_STATS_PATH        :", BUNDLE_STATS_PATH)


# %% [markdown]
# ## 2.3 Konfiguracja eksperymentów i usług
# 

# %%
def env_str(name: str, default: str) -> str:
    v = os.environ.get(name)
    return v.strip() if isinstance(v, str) and v.strip() else default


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


def mask_secret(value: str, keep_start: int = 3, keep_end: int = 2) -> str:
    if not value:
        return ""
    if len(value) <= keep_start + keep_end:
        return "*" * len(value)
    return value[:keep_start] + "*" * (len(value) - keep_start - keep_end) + value[-keep_end:]


def read_simple_env(path: Path) -> Dict[str, str]:
    data: Dict[str, str] = {}
    path = Path(path)
    if not path.exists():
        return data
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
            value = value[1:-1]
        data[key] = value
    return data


PROJECT_DOTENV_PATH = PROJECT_ROOT / ".env"
PROJECT_DOTENV = read_simple_env(PROJECT_DOTENV_PATH)
for k, v in PROJECT_DOTENV.items():
    os.environ.setdefault(k, v)

HOST_PUBLIC_IP = env_str("HOST_PUBLIC_IP", "217.154.250.152")
REMOTE_TEST_HOST = env_str("REMOTE_TEST_HOST", "192.168.101.12")
REMOTE_TEST_SSH = env_str("REMOTE_TEST_SSH", "manjaro@192.168.101.12")

MINIO_BIND_HOST = env_str("MINIO_BIND_HOST", "0.0.0.0")
MINIO_LOCAL_HOST = env_str("MINIO_LOCAL_HOST", "127.0.0.1")
MINIO_PUBLIC_HOST = env_str("MINIO_PUBLIC_HOST", HOST_PUBLIC_IP)
MINIO_API_PORT = env_int("MINIO_API_PORT", 9010)
MINIO_CONSOLE_PORT = env_int("MINIO_CONSOLE_PORT", 9011)

VAST_API_BASE = env_str("VAST_API_BASE", "https://console.vast.ai/api/v0").rstrip("/")
VAST_API_KEY_ENV = env_str("VAST_API_KEY_ENV", "VAST_API_KEY")
VAST_API_KEY = os.environ.get(VAST_API_KEY_ENV, "").strip()
VAST_SEARCH_TYPES = [
    x.strip().lower()
    for x in env_str("VAST_SEARCH_TYPES", "ondemand").split(",")
    if x.strip()
]
if not VAST_SEARCH_TYPES:
    VAST_SEARCH_TYPES = ["ondemand"]

GEO_PREFERENCES = [
    x.strip()
    for x in env_str(
        "VAST_PREFERRED_GEOS",
        "Poland,PL,Germany,DE,Czechia,CZ,Slovakia,SK,Austria,AT,Netherlands,NL",
    ).split(",")
    if x.strip()
]

CONFIG: Dict[str, Any] = {
    "seed": SEED,
    "project": {
        "root_dir": str(PROJECT_ROOT),
        "dotenv_path": str(PROJECT_DOTENV_PATH),
        "dotenv_exists": PROJECT_DOTENV_PATH.exists(),
        "notebook_dir": str(NOTEBOOK_DIR),
        "artifacts_dir": str(ARTIFACTS_DIR),
    },
    "network": {
        "ubuntu_public_ip": HOST_PUBLIC_IP,
        "remote_test_host": REMOTE_TEST_HOST,
        "remote_test_ssh": REMOTE_TEST_SSH,
        "preferred_geos": GEO_PREFERENCES,
    },
    "dataset": {
        "bundle_dir": str(BUNDLE_DIR),
        "passages_path": str(BUNDLE_PASSAGES_PATH),
        "train_path": str(BUNDLE_TRAIN_PATH),
        "dev_path": str(BUNDLE_DEV_PATH),
        "test_path": str(BUNDLE_TEST_PATH),
        "statistics_path": str(BUNDLE_STATS_PATH),
    },
    "models": {
        "dpr_ctx": env_str("DPR_CTX_MODEL", "facebook/dpr-ctx_encoder-single-nq-base"),
        "dpr_question": env_str("DPR_QUESTION_MODEL", "facebook/dpr-question_encoder-single-nq-base"),
        "bart_base": env_str("BART_MODEL", "facebook/bart-base"),
        "rag_sequence_class": "transformers.RagSequenceForGeneration",
        "rag_retriever_class": "transformers.RagRetriever",
    },
    "retriever": {
        "n_docs": env_int("RAG_N_DOCS", 5),
        "passage_batch_size": env_int("RAG_PASSAGE_BATCH_SIZE", 64),
        "question_batch_size": env_int("RAG_QUESTION_BATCH_SIZE", 32),
        "max_passage_length": env_int("RAG_MAX_PASSAGE_LENGTH", 256),
        "max_query_length": env_int("RAG_MAX_QUERY_LENGTH", 128),
        "index_name": env_str("RAG_INDEX_NAME", "custom"),
        "vector_size": env_int("RAG_VECTOR_SIZE", 768),
        "hf_dataset_dir": str(RAG_DATASET_DIR),
        "faiss_index_path": str(RAG_INDEX_DIR / "hf_passages.faiss"),
        "passages_prepared_path": str(RAG_INDEX_DIR / "passages.rag_format.jsonl"),
    },
    "training": {
        "bart": {
            "epochs": env_float("BART_TRAIN_EPOCHS", 1.0),
            "batch_size": env_int("BART_TRAIN_BATCH_SIZE", 4),
            "learning_rate": env_float("BART_TRAIN_LR", 5e-5),
            "warmup_ratio": env_float("BART_TRAIN_WARMUP_RATIO", 0.1),
            "max_source_length": env_int("BART_MAX_SOURCE_LENGTH", 512),
            "max_target_length": env_int("BART_MAX_TARGET_LENGTH", 64),
            "retrieved_contexts_per_question": env_int("BART_RETRIEVED_CONTEXTS_PER_QUESTION", 5),
            "model_output_dir": str(RAG_BART_MODEL_DIR),
        },
    },
    "generation": {
        "max_new_tokens": env_int("RAG_MAX_NEW_TOKENS", 32),
        "num_beams": env_int("RAG_NUM_BEAMS", 4),
        "no_repeat_ngram_size": env_int("RAG_NO_REPEAT_NGRAM_SIZE", 3),
        "ks_values": env_str("RAG_KS_VALUES", "1,20,100"),
        "predictions_path": str(RAG_PREDICTIONS_DIR / "rag_sequence.test.jsonl"),
    },
    "minio": {
        "root_dir": str(MINIO_DIR),
        "data_dir": str(MINIO_DATA_DIR),
        "config_dir": str(MINIO_CONFIG_DIR),
        "bind_host": MINIO_BIND_HOST,
        "local_host": MINIO_LOCAL_HOST,
        "public_host": MINIO_PUBLIC_HOST,
        "api_port": MINIO_API_PORT,
        "console_port": MINIO_CONSOLE_PORT,
        "access_key": env_str("MINIO_ROOT_USER", "123"),
        "secret_key": env_str("MINIO_ROOT_PASSWORD", "123"),
        "bucket": env_str("MINIO_BUCKET", "rag-test"),
        "alias": env_str("MINIO_ALIAS", "ragminio"),
        "api_url_local": f"http://{MINIO_LOCAL_HOST}:{MINIO_API_PORT}",
        "api_url_public": f"http://{MINIO_PUBLIC_HOST}:{MINIO_API_PORT}",
        "console_url_local": f"http://{MINIO_LOCAL_HOST}:{MINIO_CONSOLE_PORT}",
        "console_url_public": f"http://{MINIO_PUBLIC_HOST}:{MINIO_CONSOLE_PORT}",
        "health_live_local": f"http://{MINIO_LOCAL_HOST}:{MINIO_API_PORT}/minio/health/live",
        "health_live_public": f"http://{MINIO_PUBLIC_HOST}:{MINIO_API_PORT}/minio/health/live",
    },
    "vast": {
        "api_base": VAST_API_BASE,
        "api_key_env": VAST_API_KEY_ENV,
        "search_types": VAST_SEARCH_TYPES,
        "disk_gb": env_int("VAST_DISK_GB", 120),
        "instance_label": env_str("VAST_INSTANCE_LABEL", "rag-notebook-5"),
        "min_reliability": env_float("VAST_RELIABILITY_MIN", 0.0),
        "min_gpu_ram_gb": env_float("VAST_MIN_GPU_RAM_GB", 16.0),
        "search_limit_per_type": env_int("VAST_SEARCH_LIMIT_PER_TYPE", 200),
        "max_candidates_to_try": env_int("VAST_MAX_CANDIDATES_TO_TRY", 12),
        "ssh_user": env_str("VAST_SSH_USER", "root"),
        "ssh_key_name": env_str("VAST_SSH_KEY_NAME", "id_ed25519_vast"),
        "target_gpu_regex": env_str("VAST_TARGET_GPU_REGEX", r"\brtx\s*5090\b"),
        "min_internet_up_mbps": env_float("VAST_MIN_INTERNET_UP_MBPS", 2000.0),
        "min_internet_down_mbps": env_float("VAST_MIN_INTERNET_DOWN_MBPS", 2000.0),
        "max_internet_down_cost_per_gb": env_float("VAST_MAX_INTERNET_DOWN_COST_PER_GB", 0.01),
        "selection_metric": "dlperf_per_dphtotal",
        "selection_goal": "highest-dlperf-per-dollar-among-compatible-rtx-5090-offers",
    },
    "docker": {
        "context_dir": str(DOCKER_DIR),
        "base_image": env_str("RAG_BASE_IMAGE", "nvidia/cuda:12.8.1-cudnn-runtime-ubuntu22.04"),
        "torch_version": env_str("RAG_TORCH_VERSION", "2.7.0"),
        "torch_channel": env_str("RAG_TORCH_CHANNEL", "cu128"),
        "images": {
            "retriever": env_str("DOCKER_IMAGE_RAG_RETRIEVER", "rag-retriever:latest"),
            "bart_train": env_str("DOCKER_IMAGE_BART_TRAIN", "rag-bart-train:latest"),
            "rag_sequence": env_str("DOCKER_IMAGE_RAG_SEQUENCE", "rag-sequence:latest"),
        },
        "remote_images": {
            "retriever": env_str("DOCKER_IMAGE_RAG_RETRIEVER_REMOTE", ""),
            "bart_train": env_str("DOCKER_IMAGE_BART_TRAIN_REMOTE", ""),
            "rag_sequence": env_str("DOCKER_IMAGE_RAG_SEQUENCE_REMOTE", ""),
        },
    },
    "artifacts_from_notebook_4": {
        "section_3_1_summary": str(NOTEBOOK_4_DIR / "artifacts" / "section_3_1_summary.json"),
        "section_3_2_summary": str(NOTEBOOK_4_DIR / "artifacts" / "section_3_2_summary.json"),
        "section_3_3_summary": str(NOTEBOOK_4_DIR / "artifacts" / "section_3_3_summary.json"),
        "section_3_3_vs_3_2_comparison": str(NOTEBOOK_4_DIR / "artifacts" / "section_3_3_vs_3_2_comparison.json"),
    },
}

VAST_SSH_DIR = Path.home() / ".ssh"
VAST_SSH_PRIVATE_KEY = Path(
    env_str("VAST_SSH_PRIVATE_KEY", str(VAST_SSH_DIR / CONFIG["vast"]["ssh_key_name"]))
)
VAST_SSH_PUBLIC_KEY = Path(str(VAST_SSH_PRIVATE_KEY) + ".pub")
CONFIG["vast"]["ssh_private_key"] = str(VAST_SSH_PRIVATE_KEY)
CONFIG["vast"]["ssh_public_key"] = str(VAST_SSH_PUBLIC_KEY)

CONFIG_PRINT = json.loads(json.dumps(CONFIG))
CONFIG_PRINT["minio"]["access_key"] = mask_secret(CONFIG_PRINT["minio"]["access_key"])
CONFIG_PRINT["minio"]["secret_key"] = mask_secret(CONFIG_PRINT["minio"]["secret_key"])

print("PROJECT_DOTENV_PATH   :", PROJECT_DOTENV_PATH)
print("PROJECT_DOTENV_EXISTS :", PROJECT_DOTENV_PATH.exists())
print(json.dumps(CONFIG_PRINT, ensure_ascii=False, indent=2))


# %% [markdown]
# ## 2.4 Funkcje pomocnicze: pliki, CLI, Docker, SSH, Vast.ai i MinIO
# 

# %%
try:
    import requests
except Exception:
    requests = None


# TWARDY FILTR GEOGRAFICZNY DLA VAST.AI:
# Instancja może powstać tylko w Europie.
# Nie ma żadnych krajów preferowanych. Po filtrze europejskim wybierana jest
# najbardziej opłacalna oferta według dlperf_per_dphtotal.
#
# DODATKOWO:
# Odrzucamy oferty z drogim pobieraniem danych:
# inet_down_cost <= VAST_MAX_INTERNET_DOWN_COST_PER_GB, domyślnie 0.01 USD/GB.
CONFIG["vast"]["eu_only"] = True

try:
    _default_max_down_cost = float(
        CONFIG.get("vast", {}).get("max_internet_down_cost_per_gb", 0.01)
    )
except Exception:
    _default_max_down_cost = 0.01

CONFIG["vast"]["max_internet_down_cost_per_gb"] = env_float(
    "VAST_MAX_INTERNET_DOWN_COST_PER_GB",
    _default_max_down_cost,
)

CONFIG["vast"]["selection_goal"] = (
    "highest-dlperf-per-dollar-among-compatible-european-rtx-5090-offers"
    "-with-cheap-download"
)

EU_COUNTRY_CODES = {
    "AL", "AD", "AT", "BY", "BE", "BA", "BG", "HR", "CY", "CZ", "DK", "EE",
    "FI", "FR", "DE", "GR", "HU", "IS", "IE", "IT", "XK", "LV", "LI", "LT",
    "LU", "MT", "MD", "MC", "ME", "NL", "MK", "NO", "PL", "PT", "RO", "RU",
    "SM", "RS", "SK", "SI", "ES", "SE", "CH", "UA", "GB", "UK", "VA",
}

EU_COUNTRY_NAMES = {
    "albania",
    "andorra",
    "austria",
    "belarus",
    "belgium",
    "bosnia",
    "bosnia and herzegovina",
    "bulgaria",
    "croatia",
    "cyprus",
    "czechia",
    "czech republic",
    "denmark",
    "estonia",
    "finland",
    "france",
    "germany",
    "greece",
    "hungary",
    "iceland",
    "ireland",
    "italy",
    "kosovo",
    "latvia",
    "liechtenstein",
    "lithuania",
    "luxembourg",
    "malta",
    "moldova",
    "monaco",
    "montenegro",
    "netherlands",
    "north macedonia",
    "norway",
    "poland",
    "portugal",
    "romania",
    "russia",
    "san marino",
    "serbia",
    "slovakia",
    "slovenia",
    "spain",
    "sweden",
    "switzerland",
    "ukraine",
    "united kingdom",
    "great britain",
    "england",
    "scotland",
    "wales",
    "vatican",
    "vatican city",
}


def human_bytes(n: Optional[int]) -> str:
    if n is None:
        return "n/a"
    units = ["B", "KiB", "MiB", "GiB", "TiB"]
    x = float(n)
    for u in units:
        if x < 1024.0 or u == units[-1]:
            return f"{x:.2f} {u}"
        x /= 1024.0
    return f"{x:.2f} B"


def sha256sum(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(chunk_size), b""):
            h.update(chunk)
    return h.hexdigest()


def write_text(path: Path, text: str, encoding: str = "utf-8") -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding=encoding)
    return path


def write_json(path: Path, obj: Dict[str, Any]) -> Path:
    return write_text(path, json.dumps(obj, ensure_ascii=False, indent=2) + "\n")


def load_json_if_exists(path: Path) -> Optional[Dict[str, Any]]:
    try:
        path = Path(path)
        if not path.exists():
            return None
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def read_json_file_safe(path: Path) -> Dict[str, Any]:
    path = Path(path)
    result = {
        "path": str(path),
        "exists": path.exists(),
        "ok": False,
        "json": None,
        "error": None,
        "text_preview": None,
        "warning": None,
        "trailing_data_bytes": 0,
        "trailing_data_preview": None,
    }
    if not path.exists():
        result["error"] = "Plik nie istnieje."
        return result

    try:
        raw = path.read_text(encoding="utf-8", errors="replace")
        result["text_preview"] = raw[:500]
        stripped = raw.lstrip("\ufeff \t\r\n")
        if not stripped:
            result["error"] = "Plik jest pusty."
            return result
        if not (stripped.startswith("{") or stripped.startswith("[")):
            result["error"] = f"Plik nie zawiera JSON. Początek: {raw[:200]!r}"
            return result

        decoder = json.JSONDecoder()
        obj, end = decoder.raw_decode(stripped)
        trailing = stripped[end:].strip()

        result["json"] = obj
        result["ok"] = True

        if trailing:
            result["warning"] = (
                "W pliku wykryto dodatkowe dane po pierwszym poprawnym obiekcie JSON. "
                "Do walidacji użyto pierwszego obiektu."
            )
            result["trailing_data_bytes"] = len(trailing.encode("utf-8", errors="replace"))
            result["trailing_data_preview"] = trailing[:300]

        return result
    except Exception as e:
        result["error"] = repr(e)
        return result


def make_executable(path: Path) -> Path:
    path = Path(path)
    path.chmod(path.stat().st_mode | 0o111)
    return path


def preview_text(path: Path, n: int = 20) -> None:
    path = Path(path)
    print(f"--- preview: {path} ---")
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for i, line in enumerate(f, 1):
            print(line.rstrip())
            if i >= n:
                break
    print("---")


def run(
    cmd: Iterable[str],
    *,
    cwd: Optional[Path] = None,
    env: Optional[Dict[str, str]] = None,
    check: bool = True,
    capture_output: bool = True,
    text: bool = True,
) -> subprocess.CompletedProcess:
    cmd = [str(x) for x in cmd]
    print("$", " ".join(shlex.quote(x) for x in cmd))
    full_env = os.environ.copy()
    if env:
        full_env.update({str(k): str(v) for k, v in env.items()})
    res = subprocess.run(
        cmd,
        cwd=str(cwd) if cwd is not None else None,
        env=full_env,
        check=False,
        capture_output=capture_output,
        text=text,
    )
    if capture_output:
        if res.stdout:
            print(res.stdout)
        if res.stderr:
            print(res.stderr)
    if check and res.returncode != 0:
        raise RuntimeError(f"Polecenie zakończyło się kodem {res.returncode}: {' '.join(cmd)}")
    return res


def run_quiet_external(
    cmd: Iterable[str],
    *,
    timeout: Optional[int] = None,
    cwd: Optional[Path] = None,
    env: Optional[Dict[str, str]] = None,
) -> Dict[str, Any]:
    full_env = os.environ.copy()
    if env:
        full_env.update({str(k): str(v) for k, v in env.items()})
    try:
        proc = subprocess.run(
            [str(x) for x in cmd],
            capture_output=True,
            text=True,
            timeout=timeout,
            cwd=str(cwd) if cwd is not None else None,
            env=full_env,
        )
        return {
            "cmd": " ".join(str(x) for x in cmd),
            "returncode": proc.returncode,
            "stdout": (proc.stdout or "")[-12000:],
            "stderr": (proc.stderr or "")[-12000:],
        }
    except Exception as e:
        return {
            "cmd": " ".join(str(x) for x in cmd),
            "returncode": -1,
            "stdout": "",
            "stderr": repr(e),
        }


def port_open(host: str, port: int, timeout: float = 2.0) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(timeout)
        return sock.connect_ex((host, int(port))) == 0


def command_exists(name: str) -> bool:
    return shutil.which(name) is not None


def print_kv(title: str, data: Dict[str, Any]) -> None:
    print(title)
    for k, v in data.items():
        print(f" - {k}: {v}")


def disk_usage_summary(path: Path) -> Dict[str, Any]:
    total, used, free = shutil.disk_usage(path)
    return {
        "path": str(path),
        "total_bytes": total,
        "used_bytes": used,
        "free_bytes": free,
        "total_human": human_bytes(total),
        "used_human": human_bytes(used),
        "free_human": human_bytes(free),
        "free_pct": round((free / total) * 100.0, 2) if total else None,
    }


def docker_daemon_status() -> Dict[str, Any]:
    if not command_exists("docker"):
        return {
            "cli_found": False,
            "daemon_ok": False,
            "server_version": None,
            "detail": "Brak polecenia docker w PATH.",
        }
    res = run(
        ["docker", "info", "--format", "{{json .ServerVersion}}"],
        check=False,
        capture_output=True,
    )
    server_version = None
    if res.returncode == 0 and res.stdout:
        server_version = res.stdout.strip().strip('"')
    detail = (res.stderr or res.stdout or "").strip()
    return {
        "cli_found": True,
        "daemon_ok": res.returncode == 0,
        "server_version": server_version,
        "detail": detail,
    }


def safe_float(value: Any, default: float = math.inf) -> float:
    try:
        if value is None or value == "":
            return float(default)
        return float(value)
    except Exception:
        return float(default)


def safe_int(value: Any, default: Optional[int] = None) -> Optional[int]:
    try:
        if value is None or value == "":
            return default
        return int(value)
    except Exception:
        return default


def docker_image_ref_looks_remote(image_ref: str) -> bool:
    image_ref = str(image_ref or "").strip()
    if not image_ref:
        return False
    return "/" in image_ref or image_ref.startswith("ghcr.io/") or image_ref.startswith("docker.io/")


def detect_dockerhub_username() -> str:
    for name in ["DOCKER_IMAGE_NAMESPACE", "DOCKERHUB_USERNAME", "DOCKER_USERNAME"]:
        value = os.environ.get(name, "").strip()
        if value:
            return value
    if command_exists("docker"):
        probe = run_quiet_external(["docker", "info"], timeout=30)
        combined = (probe.get("stdout") or "") + "\n" + (probe.get("stderr") or "")
        for line in combined.splitlines():
            if "Username:" in line:
                return line.split("Username:", 1)[1].strip()
    return ""


def split_repo_tag(image_ref: str) -> Tuple[str, str]:
    image_ref = str(image_ref).strip()
    if ":" in image_ref and "/" in image_ref.rsplit(":", 1)[0]:
        repo, tag = image_ref.rsplit(":", 1)
        return repo, tag
    if ":" in image_ref and image_ref.count(":") == 1 and "/" not in image_ref.split(":")[1]:
        repo, tag = image_ref.rsplit(":", 1)
        return repo, tag
    return image_ref, "latest"


def vast_api_request(
    method: str,
    endpoint: str,
    *,
    json_body: Optional[Dict[str, Any]] = None,
    timeout: int = 60,
) -> Dict[str, Any]:
    if requests is None:
        return {
            "method": method.upper(),
            "url": VAST_API_BASE.rstrip("/") + "/" + endpoint.lstrip("/"),
            "ok": False,
            "status_code": None,
            "error": "Biblioteka requests nie jest zainstalowana.",
            "json": None,
            "text": "",
        }

    url = VAST_API_BASE.rstrip("/") + "/" + endpoint.lstrip("/")
    headers = {}
    if VAST_API_KEY:
        headers["Authorization"] = f"Bearer {VAST_API_KEY}"
    if json_body is not None:
        headers["Content-Type"] = "application/json"

    result: Dict[str, Any] = {
        "method": method.upper(),
        "url": url,
        "json_body": json_body,
        "headers_present": {
            "authorization": "Authorization" in headers,
            "content_type": "Content-Type" in headers,
        },
    }
    try:
        response = requests.request(
            method=method.upper(),
            url=url,
            headers=headers,
            json=json_body,
            timeout=timeout,
        )
        result["status_code"] = response.status_code
        result["ok"] = response.ok
        result["text"] = (response.text or "")[:6000]
        try:
            result["json"] = response.json()
        except Exception:
            result["json"] = None
    except Exception as e:
        result["ok"] = False
        result["status_code"] = None
        result["error"] = repr(e)
        result["json"] = None
        result["text"] = ""
    return result


def normalize_offers(payload: Optional[Any]) -> List[Dict[str, Any]]:
    if payload is None:
        return []
    if isinstance(payload, list):
        return [x for x in payload if isinstance(x, dict)]
    if isinstance(payload, dict):
        for key in ["offers", "results", "data"]:
            value = payload.get(key)
            if isinstance(value, list):
                return [x for x in value if isinstance(x, dict)]
        if "id" in payload:
            return [payload]
    return []


def normalize_instances(payload: Optional[Any]) -> List[Dict[str, Any]]:
    if payload is None:
        return []
    if isinstance(payload, list):
        return [x for x in payload if isinstance(x, dict)]
    if isinstance(payload, dict):
        for key in ["instances", "instance", "data", "results"]:
            value = payload.get(key)
            if isinstance(value, list):
                return [x for x in value if isinstance(x, dict)]
            if isinstance(value, dict):
                return [value]
        if "id" in payload:
            return [payload]
    return []


def get_offer_bandwidth_mbps(offer: Dict[str, Any], direction: str) -> float:
    direction = str(direction).strip().lower()
    candidates = {
        "up": [
            "inet_up",
            "internet_up",
            "upload",
            "upload_speed",
            "net_up",
            "network_upload",
            "internet_upload_speed",
        ],
        "down": [
            "inet_down",
            "internet_down",
            "download",
            "download_speed",
            "net_down",
            "network_download",
            "internet_download_speed",
        ],
    }
    for key in candidates.get(direction, []):
        value = offer.get(key)
        num = safe_float(value, default=math.nan)
        if not math.isnan(num):
            return float(num)
    return 0.0


def get_offer_internet_cost_per_gb(offer: Dict[str, Any], direction: str) -> float:
    """
    Zwraca koszt transferu w USD/GB.

    Dla downloadu najważniejsze pole Vast.ai to inet_down_cost.
    Dla uploadu analogiczne pole to inet_up_cost.

    Jeżeli oferta nie ma pola kosztu, zwracamy math.inf,
    żeby twardy filtr ceny mógł ją bezpiecznie odrzucić.
    """
    direction = str(direction).strip().lower()

    per_gb_candidates = {
        "down": [
            "inet_down_cost",
            "internet_down_cost",
            "download_cost",
            "download_bandwidth_cost",
            "price_inetd",
        ],
        "up": [
            "inet_up_cost",
            "internet_up_cost",
            "upload_cost",
            "upload_bandwidth_cost",
            "price_inetu",
        ],
    }

    per_tb_candidates = {
        "down": [
            "internet_down_cost_per_tb",
            "inet_down_cost_per_tb",
        ],
        "up": [
            "internet_up_cost_per_tb",
            "inet_up_cost_per_tb",
        ],
    }

    for key in per_gb_candidates.get(direction, []):
        value = offer.get(key)
        num = safe_float(value, default=math.nan)
        if not math.isnan(num):
            return float(num)

    for key in per_tb_candidates.get(direction, []):
        value = offer.get(key)
        num = safe_float(value, default=math.nan)
        if not math.isnan(num):
            return float(num) / 1024.0

    return math.inf


def offer_geolocation_text(offer: Dict[str, Any]) -> str:
    parts = []
    for key in [
        "geolocation",
        "country",
        "country_code",
        "location",
        "region",
        "city",
        "state",
        "continent",
        "hosting_type",
    ]:
        value = offer.get(key)
        if value is not None:
            parts.append(str(value))
    return " ".join(parts).strip().lower()


def offer_is_europe(offer: Dict[str, Any]) -> Tuple[bool, Optional[str]]:
    """
    Twardy filtr Europy.

    Zasada bezpieczeństwa:
    - jeżeli oferta nie ma żadnej geolokalizacji, odrzucamy ją,
    - jeżeli geolokalizacja mówi wprost o kontynencie Europe, akceptujemy,
    - jeżeli country_code/kraj pasuje do europejskiego zbioru, akceptujemy,
    - w pozostałych przypadkach odrzucamy.
    """
    geo_text = offer_geolocation_text(offer)

    if not geo_text:
        return False, "brak geolokalizacji oferty — twardy filtr Europy odrzuca ofertę"

    continent = str(offer.get("continent") or "").strip().lower()
    if continent in {"europe", "eu"}:
        return True, None

    country_code = str(offer.get("country_code") or "").strip().upper()
    if country_code in EU_COUNTRY_CODES:
        return True, None

    country = str(offer.get("country") or "").strip().lower()
    if country in EU_COUNTRY_NAMES:
        return True, None

    for code in EU_COUNTRY_CODES:
        if re.search(rf"(^|[^A-Z0-9]){re.escape(code)}([^A-Z0-9]|$)", geo_text.upper()):
            return True, None

    for name in EU_COUNTRY_NAMES:
        if name in geo_text:
            return True, None

    return False, f"oferta poza Europą albo niejednoznaczna geolokalizacja: {geo_text!r}"


def summarize_offer(offer: Dict[str, Any]) -> Dict[str, Any]:
    eu_ok, eu_reason = offer_is_europe(offer)
    return {
        "id": offer.get("id"),
        "market_type": offer.get("_market_type", offer.get("type")),
        "gpu_name": offer.get("gpu_name"),
        "num_gpus": offer.get("num_gpus"),
        "gpu_ram": offer.get("gpu_ram"),
        "dph_total": offer.get("dph_total"),
        "dlperf_per_dphtotal": offer.get("dlperf_per_dphtotal"),
        "inet_up": get_offer_bandwidth_mbps(offer, "up"),
        "inet_down": get_offer_bandwidth_mbps(offer, "down"),
        "inet_up_cost_per_gb": get_offer_internet_cost_per_gb(offer, "up"),
        "inet_down_cost_per_gb": get_offer_internet_cost_per_gb(offer, "down"),
        "max_allowed_inet_down_cost_per_gb": CONFIG["vast"].get("max_internet_down_cost_per_gb"),
        "reliability": offer.get("reliability"),
        "cuda_max_good": offer.get("cuda_max_good"),
        "direct_port_count": offer.get("direct_port_count"),
        "geolocation": offer.get("geolocation"),
        "country": offer.get("country"),
        "country_code": offer.get("country_code"),
        "continent": offer.get("continent"),
        "geo_text": offer_geolocation_text(offer),
        "europe_allowed": eu_ok,
        "europe_reject_reason": eu_reason,
        "machine_id": offer.get("machine_id"),
    }


def build_rtx5090_search_bodies() -> Dict[str, Dict[str, Any]]:
    base = {
        "limit": int(CONFIG["vast"]["search_limit_per_type"]),
        "rentable": {"eq": True},
        "rented": {"eq": False},
        "verified": {"eq": True},
        "num_gpus": {"eq": 1},
        "direct_port_count": {"gte": 1},
    }

    if float(CONFIG["vast"]["min_reliability"]) > 0:
        base["reliability"] = {"gte": float(CONFIG["vast"]["min_reliability"])}

    if float(CONFIG["vast"]["min_gpu_ram_gb"]) > 0:
        base["gpu_ram"] = {"gte": float(CONFIG["vast"]["min_gpu_ram_gb"])}

    max_down_cost = safe_float(
        CONFIG["vast"].get("max_internet_down_cost_per_gb"),
        default=math.inf,
    )
    if math.isfinite(max_down_cost):
        base["inet_down_cost"] = {"lte": float(max_down_cost)}

    return {market_type: dict(base, type=market_type) for market_type in CONFIG["vast"]["search_types"]}


def rtx5090_offer_is_compatible(offer: Dict[str, Any]) -> Tuple[bool, Optional[str]]:
    name = str(offer.get("gpu_name") or "").strip().lower()
    market_type = str(offer.get("_market_type") or offer.get("type") or "").strip().lower()
    cuda_max_good = safe_float(offer.get("cuda_max_good"), default=0.0)
    inet_up = get_offer_bandwidth_mbps(offer, "up")
    inet_down = get_offer_bandwidth_mbps(offer, "down")
    inet_down_cost = get_offer_internet_cost_per_gb(offer, "down")
    max_down_cost = safe_float(
        CONFIG["vast"].get("max_internet_down_cost_per_gb"),
        default=math.inf,
    )
    gpu_ram = safe_float(offer.get("gpu_ram"), default=0.0)

    eu_ok, eu_reason = offer_is_europe(offer)
    if not eu_ok:
        return False, eu_reason

    if market_type != "ondemand":
        return False, f"wymagany market_type='ondemand', otrzymano {market_type!r}"

    if not re.search(str(CONFIG["vast"]["target_gpu_regex"]), name, flags=re.IGNORECASE):
        return False, f"GPU nie pasuje do wzorca {CONFIG['vast']['target_gpu_regex']!r}"

    if cuda_max_good < 12.8:
        return False, f"cuda_max_good={cuda_max_good} < 12.8"

    if inet_up < float(CONFIG["vast"]["min_internet_up_mbps"]):
        return False, f"upload={inet_up} Mbps < {CONFIG['vast']['min_internet_up_mbps']} Mbps"

    if inet_down < float(CONFIG["vast"]["min_internet_down_mbps"]):
        return False, f"download={inet_down} Mbps < {CONFIG['vast']['min_internet_down_mbps']} Mbps"

    if math.isfinite(max_down_cost):
        if math.isinf(inet_down_cost):
            return False, "brak pola inet_down_cost — twardy filtr ceny pobierania odrzuca ofertę"
        if inet_down_cost > max_down_cost:
            return False, f"inet_down_cost={inet_down_cost:.4f} $/GB > {max_down_cost:.4f} $/GB"

    if gpu_ram < float(CONFIG["vast"]["min_gpu_ram_gb"]):
        return False, f"gpu_ram={gpu_ram} GB < {CONFIG['vast']['min_gpu_ram_gb']} GB"

    return True, None


def rank_rtx5090_offers(offers: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Ranking bez preferencji krajów.

    Kolejność:
    1. twarda kompatybilność, w tym Europa i tani download,
    2. najwyższe dlperf_per_dphtotal,
    3. wyższy upload,
    4. wyższy download,
    5. niższy koszt downloadu USD/GB,
    6. wyższa reliability,
    7. niższa cena dph_total,
    8. niższe id jako stabilny tie-breaker.
    """
    compatible: List[Dict[str, Any]] = []

    for offer in offers:
        ok, reason = rtx5090_offer_is_compatible(offer)
        row = dict(offer)
        row["_compat_ok"] = ok
        row["_compat_reason"] = reason
        if ok:
            compatible.append(row)

    return sorted(
        compatible,
        key=lambda x: (
            -safe_float(x.get("dlperf_per_dphtotal"), default=0.0),
            -get_offer_bandwidth_mbps(x, "up"),
            -get_offer_bandwidth_mbps(x, "down"),
            get_offer_internet_cost_per_gb(x, "down"),
            -safe_float(x.get("reliability"), default=0.0),
            safe_float(x.get("dph_total"), default=math.inf),
            safe_int(x.get("id"), default=10**12) or 10**12,
        ),
    )


def search_rtx5090_offers_for_notebook_5() -> Dict[str, Any]:
    search_bodies = build_rtx5090_search_bodies()
    combined: List[Dict[str, Any]] = []
    per_type: Dict[str, Any] = {}

    for market_type, body in search_bodies.items():
        resp = vast_api_request("POST", "/bundles/", json_body=body, timeout=90)
        offers = normalize_offers(resp.get("json"))

        normalized = []
        for offer in offers:
            row = dict(offer)
            row["_market_type"] = market_type
            normalized.append(row)

        per_type[market_type] = {
            "search_body": body,
            "response_meta": {
                "ok": resp.get("ok"),
                "status_code": resp.get("status_code"),
                "body_preview": (resp.get("text") or "")[:1000],
            },
            "offers_found": len(normalized),
            "offers_preview": [summarize_offer(x) for x in normalized[:10]],
        }
        combined.extend(normalized)

    compatible_sorted = rank_rtx5090_offers(combined)

    rejected = []
    for offer in combined:
        ok, reason = rtx5090_offer_is_compatible(offer)
        if not ok:
            rejected.append(summarize_offer(offer) | {"reject_reason": reason})

    return {
        "search_bodies": search_bodies,
        "eu_only": True,
        "max_internet_down_cost_per_gb": CONFIG["vast"].get("max_internet_down_cost_per_gb"),
        "europe_filter_policy": (
            "hard-filter: offer must be identifiable as Europe; missing or ambiguous geolocation is rejected"
        ),
        "download_cost_filter_policy": (
            "hard-filter: inet_down_cost must be present and <= max_internet_down_cost_per_gb"
        ),
        "per_type": per_type,
        "offers_found_total": len(combined),
        "compatible_found": len(compatible_sorted),
        "selected_offer": summarize_offer(compatible_sorted[0]) if compatible_sorted else None,
        "candidate_offers": [
            summarize_offer(x)
            for x in compatible_sorted[: int(CONFIG["vast"]["max_candidates_to_try"])]
        ],
        "offers_rejected_preview": rejected[:80],
        "selection_policy": CONFIG["vast"]["selection_goal"],
        "ranking": [
            "filter: Europe only",
            "filter: market_type == ondemand",
            "filter: RTX 5090",
            "filter: upload >= min_internet_up_mbps",
            "filter: download >= min_internet_down_mbps",
            "filter: inet_down_cost <= max_internet_down_cost_per_gb",
            "sort desc: dlperf_per_dphtotal",
            "tie-break: upload desc, download desc, inet_down_cost asc, reliability desc, dph_total asc, id asc",
        ],
    }


def build_ssh_base_cmd(
    host: str,
    port: int,
    *,
    user: str = CONFIG["vast"]["ssh_user"],
    ssh_key_path: Path = VAST_SSH_PRIVATE_KEY,
) -> List[str]:
    return [
        "ssh",
        "-i", str(ssh_key_path),
        "-p", str(int(port)),
        "-o", "StrictHostKeyChecking=no",
        "-o", "UserKnownHostsFile=/dev/null",
        "-o", "BatchMode=yes",
        "-o", "ConnectTimeout=15",
        f"{user}@{host}",
    ]


def ssh_exec(
    ssh_host: str,
    ssh_port: int,
    remote_cmd: str,
    *,
    ssh_user: str = CONFIG["vast"]["ssh_user"],
    ssh_key_path: Path = VAST_SSH_PRIVATE_KEY,
    timeout: int = 120,
) -> Dict[str, Any]:
    cmd = build_ssh_base_cmd(
        ssh_host,
        int(ssh_port),
        user=ssh_user,
        ssh_key_path=ssh_key_path,
    ) + [remote_cmd]
    return run_quiet_external(cmd, timeout=timeout)


def minio_client_local():
    from minio import Minio  # type: ignore

    return Minio(
        f"{CONFIG['minio']['local_host']}:{CONFIG['minio']['api_port']}",
        access_key=CONFIG["minio"]["access_key"],
        secret_key=CONFIG["minio"]["secret_key"],
        secure=False,
    )


def minio_stat_safe(client, bucket_name: str, object_name: str) -> Dict[str, Any]:
    try:
        stat = client.stat_object(bucket_name, object_name)
        return {
            "exists": True,
            "object_name": object_name,
            "size_bytes": int(getattr(stat, "size", 0)),
            "etag": getattr(stat, "etag", None),
        }
    except Exception as e:
        return {
            "exists": False,
            "object_name": object_name,
            "error": repr(e),
        }


def minio_list_prefix_safe(client, bucket_name: str, prefix: str) -> Dict[str, Any]:
    try:
        objects = list(client.list_objects(bucket_name, prefix=prefix, recursive=True))
        return {
            "ok": True,
            "prefix": prefix,
            "objects_count": len(objects),
            "objects": [
                {
                    "object_name": obj.object_name,
                    "size_bytes": int(getattr(obj, "size", 0)),
                    "etag": getattr(obj, "etag", None),
                }
                for obj in objects[:100]
            ],
        }
    except Exception as e:
        return {
            "ok": False,
            "prefix": prefix,
            "error": repr(e),
        }


print("Helpery 2.4 gotowe.")
print("Vast.ai geografia: twardy filtr Europa = True")
print(
    "Vast.ai koszt downloadu: "
    f"inet_down_cost <= {CONFIG['vast']['max_internet_down_cost_per_gb']} USD/GB"
)
print(
    "Ranking ofert: najpierw twardy filtr Europy i ceny downloadu, "
    "potem najwyższe dlperf_per_dphtotal"
)

# %% [markdown]
# ## 2.5 Funkcje pomocnicze do kontroli formatu danych RAG/KILT
# 

# %%
def open_text_auto(path: Path):
    path = Path(path)
    if str(path).lower().endswith(".gz"):
        return gzip.open(path, "rt", encoding="utf-8", errors="replace")
    return open(path, "r", encoding="utf-8", errors="replace")


def iter_jsonl(path: Path):
    with open_text_auto(path) as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def count_jsonl(path: Path, limit: Optional[int] = None) -> int:
    n = 0
    with open_text_auto(path) as f:
        for line in f:
            if line.strip():
                n += 1
                if limit is not None and n >= limit:
                    break
    return n


def sample_jsonl(path: Path, n: int = 3) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for obj in iter_jsonl(path):
        rows.append(obj)
        if len(rows) >= n:
            break
    return rows


def inspect_passages_schema(path: Path, n: int = 3) -> Dict[str, Any]:
    samples = sample_jsonl(path, n=n) if Path(path).exists() else []
    keys = sorted({k for row in samples if isinstance(row, dict) for k in row.keys()})
    first = samples[0] if samples else {}
    return {
        "path": str(path),
        "exists": Path(path).exists(),
        "sample_count": len(samples),
        "keys": keys,
        "has_id": "id" in first,
        "has_text_or_contents": ("text" in first) or ("contents" in first),
        "has_title": ("title" in first) or ("wikipedia_title" in first),
        "has_wikipedia_id": "wikipedia_id" in first,
        "first_sample_preview": {
            k: (str(v)[:200] if not isinstance(v, (dict, list)) else type(v).__name__)
            for k, v in list(first.items())[:10]
        } if first else None,
    }


def inspect_kilt_schema(path: Path, n: int = 3) -> Dict[str, Any]:
    samples = sample_jsonl(path, n=n) if Path(path).exists() else []
    keys = sorted({k for row in samples if isinstance(row, dict) for k in row.keys()})
    first = samples[0] if samples else {}
    outputs = first.get("output", []) if isinstance(first, dict) else []
    first_output = outputs[0] if isinstance(outputs, list) and outputs else {}
    return {
        "path": str(path),
        "exists": Path(path).exists(),
        "sample_count": len(samples),
        "keys": keys,
        "has_id": "id" in first,
        "has_input": "input" in first,
        "has_output": "output" in first,
        "first_output_keys": sorted(first_output.keys()) if isinstance(first_output, dict) else [],
        "first_sample_preview": {
            k: (str(v)[:200] if not isinstance(v, (dict, list)) else type(v).__name__)
            for k, v in list(first.items())[:10]
        } if first else None,
    }


def extract_gold_answers(ex: Dict[str, Any]) -> List[str]:
    answers: List[str] = []
    for out in ex.get("output", []) or []:
        if not isinstance(out, dict):
            continue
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


def normalize_passage_for_rag(obj: Dict[str, Any], fallback_no: int) -> Dict[str, Any]:
    passage_id = str(obj.get("id") or f"passage_{fallback_no}").strip()
    title = str(obj.get("title") or obj.get("wikipedia_title") or "").strip()
    text = str(obj.get("text") or obj.get("contents") or "").strip()
    wikipedia_id = str(obj.get("wikipedia_id") or passage_id.split("_", 1)[0]).strip()
    return {
        "id": passage_id,
        "title": title,
        "text": text,
        "wikipedia_id": wikipedia_id,
    }


def build_kilt_prediction_row(
    qid: str,
    question: str,
    answer: str,
    wikipedia_ids: List[str],
) -> Dict[str, Any]:
    seen = set()
    provenance = []
    for wid in wikipedia_ids:
        wid = str(wid).strip()
        if not wid or wid in seen:
            continue
        seen.add(wid)
        provenance.append({"wikipedia_id": wid})
    return {
        "id": qid,
        "input": question,
        "output": [
            {
                "answer": answer,
                "provenance": provenance,
            }
        ],
    }


print("Helpery danych RAG/KILT gotowe.")


# %% [markdown]
# ## 2.6 Szybkie sanity checks przed realizacją zadań 3.1–3.4
# 

# %%
required_bundle_files = {
    "passages.jsonl": BUNDLE_PASSAGES_PATH,
    "train.jsonl": BUNDLE_TRAIN_PATH,
    "dev.jsonl": BUNDLE_DEV_PATH,
    "test.jsonl": BUNDLE_TEST_PATH,
    "statistics.json": BUNDLE_STATS_PATH,
}

notebook_4_artifacts = {
    "section_3_1_summary": Path(CONFIG["artifacts_from_notebook_4"]["section_3_1_summary"]),
    "section_3_2_summary": Path(CONFIG["artifacts_from_notebook_4"]["section_3_2_summary"]),
    "section_3_3_summary": Path(CONFIG["artifacts_from_notebook_4"]["section_3_3_summary"]),
    "section_3_3_vs_3_2_comparison": Path(CONFIG["artifacts_from_notebook_4"]["section_3_3_vs_3_2_comparison"]),
}

print("Pliki wejściowe bundla dataset_ks_100MB__tasks_3pct:")
for name, path in required_bundle_files.items():
    exists = path.exists()
    size = human_bytes(path.stat().st_size) if exists else "missing"
    print(f" - {name:20s}: {exists} | {size} | {path}")

print("\nArtefakty referencyjne z notebook_4:")
for name, path in notebook_4_artifacts.items():
    payload = load_json_if_exists(path)
    passed = None
    if isinstance(payload, dict) and "passed" in payload:
        passed = payload.get("passed")
    print(f" - {name:32s}: exists={path.exists()} | passed={passed} | {path}")

print("\nŚrodowisko venv projektu:")
venv_checks = {
    "venv_dir_exists": PROJECT_VENV_DIR.exists(),
    "venv_python_exists": PROJECT_VENV_PYTHON.exists(),
    "venv_kernel_dir_exists": PROJECT_VENV_KERNEL_DIR.exists(),
}
print_kv("venv_checks", venv_checks)

bundle_stats = load_json_if_exists(BUNDLE_STATS_PATH)
print("\nStatystyki bundla (wybrane pola):")
if isinstance(bundle_stats, dict):
    preview = {
        "bundle_dir": str(BUNDLE_DIR),
        "ks_size_mb": (((bundle_stats.get("ks") or {}).get("ks_size_mb")) if isinstance(bundle_stats.get("ks"), dict) else None),
        "tasks_pct": (((bundle_stats.get("tasks") or {}).get("perc_of_tasks")) if isinstance(bundle_stats.get("tasks"), dict) else None),
        "passages_bytes": (((bundle_stats.get("files") or {}).get("passages", {}).get("size_bytes")) if isinstance(bundle_stats.get("files"), dict) else None),
    }
    print(json.dumps(preview, ensure_ascii=False, indent=2))
else:
    print(" - Brak lub nie udało się odczytać statistics.json bundla.")

print("\nSchemat passages.jsonl:")
passages_schema = inspect_passages_schema(BUNDLE_PASSAGES_PATH, n=3)
print(json.dumps(passages_schema, ensure_ascii=False, indent=2))

print("\nSchemat train/dev/test KILT:")
kilt_schema = {
    "train": inspect_kilt_schema(BUNDLE_TRAIN_PATH, n=3),
    "dev": inspect_kilt_schema(BUNDLE_DEV_PATH, n=3),
    "test": inspect_kilt_schema(BUNDLE_TEST_PATH, n=3),
}
print(json.dumps(kilt_schema, ensure_ascii=False, indent=2))

print("\nModele planowane w notebooku 5:")
for name, value in CONFIG["models"].items():
    print(f" - {name:20s}: {value}")

print("\nKonfiguracja kluczowa RagRetriever / RagSequence:")
rag_config_preview = {
    "retriever": CONFIG["retriever"],
    "training_bart": CONFIG["training"]["bart"],
    "generation": CONFIG["generation"],
}
print(json.dumps(rag_config_preview, ensure_ascii=False, indent=2))

print("\nWolne miejsce na dysku:")
disk_info = disk_usage_summary(PROJECT_ROOT)
print_kv("PROJECT_ROOT disk usage", disk_info)

print("\nDocker daemon:")
docker_status = docker_daemon_status()
print_kv("docker_status", docker_status)

print("\nVast.ai:")
vast_env = {
    "api_key_env": VAST_API_KEY_ENV,
    "api_key_present": bool(VAST_API_KEY),
    "api_key_length": len(VAST_API_KEY) if VAST_API_KEY else 0,
    "ssh_private_key_exists": VAST_SSH_PRIVATE_KEY.exists(),
    "ssh_public_key_exists": VAST_SSH_PUBLIC_KEY.exists(),
    "target_gpu_regex": CONFIG["vast"]["target_gpu_regex"],
    "min_upload_mbps": CONFIG["vast"]["min_internet_up_mbps"],
    "min_download_mbps": CONFIG["vast"]["min_internet_down_mbps"],
    "selection_metric": CONFIG["vast"]["selection_metric"],
}
print_kv("vast_env", vast_env)

vast_cli_probe = None
if command_exists("vastai"):
    vast_cli_probe = run_quiet_external(["vastai", "show", "user"], timeout=60)
    print_kv(
        "vast_cli_probe",
        {
            "returncode": vast_cli_probe["returncode"],
            "stdout_preview": vast_cli_probe["stdout"][:400],
            "stderr_preview": vast_cli_probe["stderr"][:400],
        },
    )
else:
    print(" - vastai: BRAK w PATH")

print("\nMinIO:")
minio_info = {
    "local_api_url": CONFIG["minio"]["api_url_local"],
    "public_api_url": CONFIG["minio"]["api_url_public"],
    "api_port_open_local": port_open(CONFIG["minio"]["local_host"], CONFIG["minio"]["api_port"]),
    "console_port_open_local": port_open(CONFIG["minio"]["local_host"], CONFIG["minio"]["console_port"]),
}
try:
    if requests is None:
        raise RuntimeError("Brak biblioteki requests.")
    r = requests.get(CONFIG["minio"]["health_live_local"], timeout=3)
    minio_info["health_status_code"] = r.status_code
    minio_info["health_ok"] = r.status_code == 200
except Exception as e:
    minio_info["health_status_code"] = None
    minio_info["health_ok"] = False
    minio_info["health_error"] = repr(e)
print_kv("minio_info", minio_info)

ready_flags = {
    "ready_for_3_1_rag_retriever": all([
        required_bundle_files["passages.jsonl"].exists(),
        docker_status.get("daemon_ok") is True,
        minio_info.get("health_ok") is True,
        bool(VAST_API_KEY),
    ]),
    "ready_for_3_2_bart_finetuning": all([
        required_bundle_files["train.jsonl"].exists(),
        required_bundle_files["dev.jsonl"].exists(),
        required_bundle_files["passages.jsonl"].exists(),
        docker_status.get("daemon_ok") is True,
        minio_info.get("health_ok") is True,
        bool(VAST_API_KEY),
    ]),
    "ready_for_3_3_rag_sequence_config": all([
        required_bundle_files["passages.jsonl"].exists(),
        required_bundle_files["test.jsonl"].exists(),
        docker_status.get("daemon_ok") is True,
        minio_info.get("health_ok") is True,
        bool(VAST_API_KEY),
    ]),
    "ready_for_3_4_kilt_eval_and_comparison": all([
        required_bundle_files["test.jsonl"].exists(),
        notebook_4_artifacts["section_3_1_summary"].exists(),
        notebook_4_artifacts["section_3_2_summary"].exists(),
        notebook_4_artifacts["section_3_3_summary"].exists(),
        docker_status.get("daemon_ok") is True,
        minio_info.get("health_ok") is True,
        bool(VAST_API_KEY),
    ]),
}

prep_summary = {
    "created_at": datetime.datetime.now().isoformat(timespec="seconds"),
    "project_root": str(PROJECT_ROOT),
    "notebook_dir": str(NOTEBOOK_DIR),
    "bundle_dir": str(BUNDLE_DIR),
    "required_bundle_files": {
        name: {
            "exists": path.exists(),
            "size_bytes": path.stat().st_size if path.exists() else None,
            "path": str(path),
        }
        for name, path in required_bundle_files.items()
    },
    "passages_schema": passages_schema,
    "kilt_schema": kilt_schema,
    "notebook_4_artifacts": {
        name: {
            "exists": path.exists(),
            "passed": (load_json_if_exists(path) or {}).get("passed") if path.exists() else None,
            "path": str(path),
        }
        for name, path in notebook_4_artifacts.items()
    },
    "venv_checks": venv_checks,
    "disk_info": disk_info,
    "docker_status": docker_status,
    "vast_env": vast_env,
    "vast_cli_probe": None if vast_cli_probe is None else {
        "returncode": vast_cli_probe["returncode"],
        "stdout_preview": vast_cli_probe["stdout"][:1000],
        "stderr_preview": vast_cli_probe["stderr"][:1000],
    },
    "minio_info": minio_info,
    "config": CONFIG_PRINT,
    "ready_flags": ready_flags,
}

PREP_SUMMARY_PATH = ARTIFACTS_DIR / "preparation_summary.json"
write_json(PREP_SUMMARY_PATH, prep_summary)

print("\nArtefakt podsumowania sekcji przygotowanie:")
print(PREP_SUMMARY_PATH)

print("\nGotowość do kolejnych sekcji:")
for name, flag in prep_summary["ready_flags"].items():
    print(f" - {name:36s}: {flag}")


# %% [markdown]
# **Interpretacja wyniku sekcji 2**
# 
# Po uruchomieniu tej sekcji plik `preparation_summary.json` powinien zawierać komplet informacji o środowisku, datasetach, usługach i gotowości do zadań 3.1–3.4.
# 
# Najważniejsze flagi:
# 
# - `ready_for_3_1_rag_retriever` — środowisko jest gotowe do przygotowania `RagRetriever`, kodowania pasaży DPR context encoderem i budowy FAISS,
# - `ready_for_3_2_bart_finetuning` — dostępne są dane treningowe i walidacyjne do dostrojenia `facebook/bart-base`,
# - `ready_for_3_3_rag_sequence_config` — można składać `RagSequenceForGeneration` z DPR question encoderem, dostrojonym BART-em i własnym retrieverem,
# - `ready_for_3_4_kilt_eval_and_comparison` — dostępne są dane testowe oraz referencje z `notebook_4` potrzebne do porównania wyników.
# 

# %% [markdown]
# ## 3. REALIZACJA ZADAŃ

# %% [markdown]
# ### 3.1 - Przygotowanie RagRetriever

# %% [markdown]
# **Cel sekcji 3.1**
# 
# W tej sekcji przygotowujemy własną bazę dokumentów zgodną z `transformers.RagRetriever`:
# 
# 1. wczytujemy gotowy `passages.jsonl` z `dataset_ks_100MB__tasks_3pct`,
# 2. normalizujemy go do kolumn wymaganych przez RAG: `title`, `text`, `embeddings` oraz zostawiamy metadane `id` i `wikipedia_id`,
# 3. kodujemy pasaże modelem `facebook/dpr-ctx_encoder-single-nq-base`,
# 4. budujemy indeks FAISS dla kolumny `embeddings`,
# 5. zapisujemy dataset Hugging Face i plik `.faiss`, a następnie sprawdzamy, czy można z nich utworzyć `RagRetriever`.
# 
# Kod jest przygotowany do uruchomienia w kontenerze Docker na Vast.ai, na ofercie RTX 5090 spełniającej wymagania transferu. Artefakty końcowe tej sekcji są zapisywane w MinIO oraz lokalnie w katalogu `notebooks/notebook_5/artifacts`.
# 

# %%
# 3.1.1 Konfiguracja zadania 1: RagRetriever + DPR context encoder + FAISS

import gzip
import tarfile
import textwrap
import time
import uuid
from tqdm.auto import tqdm

try:
    from minio import Minio
except Exception as e:
    raise ImportError("Brak biblioteki 'minio'. Zainstaluj: pip install minio") from e


RAG_RETRIEVER_SECTION_DIR = VAST_DIR / "section_3_1_rag_retriever"
RAG_RETRIEVER_SECTION_DIR.mkdir(parents=True, exist_ok=True)

RAG_RETRIEVER_SOURCE_BUNDLE_DIR = Path(
    env_str("RAG_RETRIEVER_SOURCE_BUNDLE_DIR", str(BUNDLE_DIR))
).expanduser().resolve()

RAG_RETRIEVER_SOURCE_PASSAGES = RAG_RETRIEVER_SOURCE_BUNDLE_DIR / "passages.jsonl"
RAG_RETRIEVER_SOURCE_STATS = RAG_RETRIEVER_SOURCE_BUNDLE_DIR / "statistics.json"

assert RAG_RETRIEVER_SOURCE_PASSAGES.exists(), f"Brak pliku wejściowego passages.jsonl: {RAG_RETRIEVER_SOURCE_PASSAGES}"

RAG_RETRIEVER_TOKEN = env_str("RAG_RETRIEVER_TOKEN", f"RAGRET_OK_{uuid.uuid4().hex[:12]}")
RAG_RETRIEVER_INSTANCE_LABEL = env_str(
    "VAST_INSTANCE_LABEL_3_1",
    f"{CONFIG['vast']['instance_label']}-rag-retriever",
)
RAG_RETRIEVER_KEEP_INSTANCE = env_bool("VAST_KEEP_INSTANCE", False)
RAG_RETRIEVER_DISK_GB = env_int("VAST_SECTION_3_1_DISK_GB", int(CONFIG["vast"]["disk_gb"]))

RAG_RETRIEVER_BASE_MODEL = env_str("RAG_RETRIEVER_BASE_MODEL", "facebook/rag-sequence-nq")
RAG_RETRIEVER_CTX_MODEL = env_str("RAG_RETRIEVER_CTX_MODEL", str(CONFIG["models"]["dpr_ctx"]))
RAG_RETRIEVER_QUESTION_MODEL = env_str("RAG_RETRIEVER_QUESTION_MODEL", str(CONFIG["models"]["dpr_question"]))

RAG_RETRIEVER_PASSAGE_BATCH_SIZE = env_int(
    "RAG_RETRIEVER_PASSAGE_BATCH_SIZE",
    int(CONFIG["retriever"]["passage_batch_size"]),
)
RAG_RETRIEVER_MAX_PASSAGE_LENGTH = env_int(
    "RAG_RETRIEVER_MAX_PASSAGE_LENGTH",
    int(CONFIG["retriever"]["max_passage_length"]),
)
RAG_RETRIEVER_VECTOR_SIZE = env_int(
    "RAG_RETRIEVER_VECTOR_SIZE",
    int(CONFIG["retriever"]["vector_size"]),
)
RAG_RETRIEVER_N_DOCS = env_int("RAG_RETRIEVER_N_DOCS", int(CONFIG["retriever"]["n_docs"]))
RAG_RETRIEVER_INDEX_KIND = env_str("RAG_RETRIEVER_INDEX_KIND", "hnsw").lower()
RAG_RETRIEVER_HNSW_M = env_int("RAG_RETRIEVER_HNSW_M", 128)
RAG_RETRIEVER_HNSW_EF_CONSTRUCTION = env_int("RAG_RETRIEVER_HNSW_EF_CONSTRUCTION", 200)

# 0 oznacza pełny zbiór; wartość > 0 jest przydatna tylko do szybkiego debugowania.
RAG_RETRIEVER_MAX_PASSAGES = env_int("RAG_RETRIEVER_MAX_PASSAGES", 0)

RAG_RETRIEVER_RESULT_REMOTE_PATH = env_str(
    "RAG_RETRIEVER_RESULT_REMOTE_PATH",
    "/workspace/rag_retriever_result.json",
)
RAG_RETRIEVER_STATUS_REMOTE_PATH = env_str(
    "RAG_RETRIEVER_STATUS_REMOTE_PATH",
    "/workspace/rag_retriever_status.txt",
)

RAG_RETRIEVER_FETCH_DIR = ARTIFACTS_DIR / "rag_retriever_fetch"
RAG_RETRIEVER_FETCH_DIR.mkdir(parents=True, exist_ok=True)
RAG_RETRIEVER_RESULT_LOCAL_PATH = (
    RAG_RETRIEVER_FETCH_DIR / f"{RAG_RETRIEVER_TOKEN}__{Path(RAG_RETRIEVER_RESULT_REMOTE_PATH).name}"
)

RAG_RETRIEVER_CFG_PATH = ARTIFACTS_DIR / "section_3_1_rag_retriever_config.json"
RAG_RETRIEVER_INPUT_SYNC_PATH = ARTIFACTS_DIR / "section_3_1_rag_retriever_input_sync.json"
RAG_RETRIEVER_IMAGE_BUILD_PATH = ARTIFACTS_DIR / "section_3_1_rag_retriever_image_build.json"
RAG_RETRIEVER_OFFER_SEARCH_PATH = ARTIFACTS_DIR / "section_3_1_rag_retriever_offer_search.json"
RAG_RETRIEVER_INSTANCE_CREATE_PATH = ARTIFACTS_DIR / "section_3_1_rag_retriever_instance_create.json"
RAG_RETRIEVER_REMOTE_VALIDATION_PATH = ARTIFACTS_DIR / "section_3_1_rag_retriever_remote_validation.json"
RAG_RETRIEVER_CLEANUP_PATH = ARTIFACTS_DIR / "section_3_1_rag_retriever_cleanup.json"
RAG_RETRIEVER_SUMMARY_PATH = ARTIFACTS_DIR / "section_3_1_summary.json"
RAG_RETRIEVER_LOGS_PATH = ARTIFACTS_DIR / "section_3_1_rag_retriever_logs.txt"
RAG_RETRIEVER_CLI_HELPER_PATH = SCRIPTS_DIR / "section_3_1_rag_retriever_manual_cli.sh"

RAG_RETRIEVER_BUILD_LOG_PATH = ARTIFACTS_DIR / "section_3_1_rag_retriever_docker_build.log"
RAG_RETRIEVER_TAG_LOG_PATH = ARTIFACTS_DIR / "section_3_1_rag_retriever_docker_tag.log"
RAG_RETRIEVER_PUSH_LOG_PATH = ARTIFACTS_DIR / "section_3_1_rag_retriever_docker_push.log"

RAG_RETRIEVER_MINIO_BUCKET = env_str("RAG_RETRIEVER_MINIO_BUCKET", CONFIG["minio"]["bucket"])
RAG_RETRIEVER_MINIO_INPUT_PREFIX = env_str(
    "RAG_RETRIEVER_MINIO_INPUT_PREFIX",
    f"section-3-1/input/{RAG_RETRIEVER_SOURCE_BUNDLE_DIR.name}",
).strip("/")
RAG_RETRIEVER_MINIO_OUTPUT_PREFIX = env_str(
    "RAG_RETRIEVER_MINIO_OUTPUT_PREFIX",
    f"section-3-1/output/{RAG_RETRIEVER_TOKEN}",
).strip("/")

RAG_RETRIEVER_INPUT_CACHE_DIR = ARTIFACTS_DIR / "rag_retriever_input_cache"
RAG_RETRIEVER_INPUT_CACHE_DIR.mkdir(parents=True, exist_ok=True)
RAG_RETRIEVER_SOURCE_PASSAGES_GZ = (
    RAG_RETRIEVER_INPUT_CACHE_DIR / f"{RAG_RETRIEVER_SOURCE_BUNDLE_DIR.name}__passages.jsonl.gz"
)

RAG_RETRIEVER_IMAGE_LOCAL = env_str(
    "DOCKER_IMAGE_RAG_RETRIEVER",
    CONFIG["docker"]["images"].get("retriever") or "rag-retriever:latest",
)
RAG_RETRIEVER_IMAGE_REMOTE_CONFIGURED = env_str(
    "DOCKER_IMAGE_RAG_RETRIEVER_REMOTE",
    CONFIG["docker"]["remote_images"].get("retriever") or "",
).strip()

docker_username = detect_dockerhub_username()
local_repo, local_tag = split_repo_tag(RAG_RETRIEVER_IMAGE_LOCAL)
local_repo_name = local_repo.split("/")[-1]

if RAG_RETRIEVER_IMAGE_REMOTE_CONFIGURED:
    RAG_RETRIEVER_TEST_IMAGE = RAG_RETRIEVER_IMAGE_REMOTE_CONFIGURED
elif docker_username:
    RAG_RETRIEVER_TEST_IMAGE = f"{docker_username}/{local_repo_name}:{local_tag}"
else:
    RAG_RETRIEVER_TEST_IMAGE = ""

RAG_RETRIEVER_REPORT_OBJECT_NAME = f"{RAG_RETRIEVER_MINIO_OUTPUT_PREFIX}/reports/rag_retriever_result.json"
RAG_RETRIEVER_ARCHIVE_OBJECT_NAME = f"{RAG_RETRIEVER_MINIO_OUTPUT_PREFIX}/retriever/rag_retriever_artifacts.tar.gz"
RAG_RETRIEVER_LOG_OBJECT_NAME = f"{RAG_RETRIEVER_MINIO_OUTPUT_PREFIX}/logs/rag_retriever_builder.log"
RAG_RETRIEVER_STATUS_FINISHED_OBJECT_NAME = f"{RAG_RETRIEVER_MINIO_OUTPUT_PREFIX}/status/finished.json"
RAG_RETRIEVER_STATUS_ERROR_OBJECT_NAME = f"{RAG_RETRIEVER_MINIO_OUTPUT_PREFIX}/status/error.json"

print("RAG_RETRIEVER_SOURCE_PASSAGES :", RAG_RETRIEVER_SOURCE_PASSAGES)
print("RAG_RETRIEVER_TEST_IMAGE      :", RAG_RETRIEVER_TEST_IMAGE or "<brak zdalnego obrazu>")
print("RAG_RETRIEVER_MINIO_INPUT     :", f"{RAG_RETRIEVER_MINIO_BUCKET}/{RAG_RETRIEVER_MINIO_INPUT_PREFIX}")
print("RAG_RETRIEVER_MINIO_OUTPUT    :", f"{RAG_RETRIEVER_MINIO_BUCKET}/{RAG_RETRIEVER_MINIO_OUTPUT_PREFIX}")
print("RAG_RETRIEVER_CTX_MODEL       :", RAG_RETRIEVER_CTX_MODEL)
print("RAG_RETRIEVER_BASE_MODEL      :", RAG_RETRIEVER_BASE_MODEL)


# %%
# 3.1.2 Funkcje pomocnicze używane tylko w sekcji RagRetriever

def gzip_file_if_needed(src_path: Path, dst_path: Path, *, compresslevel: int = 6) -> Dict[str, Any]:
    src_path = Path(src_path)
    dst_path = Path(dst_path)
    dst_path.parent.mkdir(parents=True, exist_ok=True)

    src_stat = src_path.stat()
    up_to_date = (
        dst_path.exists()
        and dst_path.stat().st_size > 0
        and dst_path.stat().st_mtime >= src_stat.st_mtime
    )

    if not up_to_date:
        with open(src_path, "rb") as fin, gzip.open(dst_path, "wb", compresslevel=compresslevel) as fout:
            shutil.copyfileobj(fin, fout, length=8 * 1024 * 1024)

    gz_stat = dst_path.stat()
    return {
        "source_path": str(src_path),
        "gzip_path": str(dst_path),
        "source_size_bytes": int(src_stat.st_size),
        "gzip_size_bytes": int(gz_stat.st_size),
        "compression_ratio": round(gz_stat.st_size / src_stat.st_size, 4) if src_stat.st_size else None,
        "reused_existing_gzip": bool(up_to_date),
        "compresslevel": int(compresslevel),
    }


def minio_upload_file(
    client: Minio,
    bucket_name: str,
    object_name: str,
    local_path: Path,
    *,
    content_type: str = "application/octet-stream",
) -> Dict[str, Any]:
    local_path = Path(local_path)
    existed = False
    size_match = False
    etag_before = None

    try:
        stat = client.stat_object(bucket_name, object_name)
        existed = True
        size_match = int(getattr(stat, "size", -1)) == int(local_path.stat().st_size)
        etag_before = getattr(stat, "etag", None)
    except Exception:
        pass

    if not size_match:
        client.fput_object(bucket_name, object_name, str(local_path), content_type=content_type)

    stat_after = client.stat_object(bucket_name, object_name)
    return {
        "object_name": object_name,
        "local_path": str(local_path),
        "uploaded": not size_match,
        "already_present_same_size": bool(size_match),
        "existed_before": bool(existed),
        "etag_before": etag_before,
        "etag_after": getattr(stat_after, "etag", None),
        "size_bytes": int(getattr(stat_after, "size", local_path.stat().st_size)),
    }


def run_streaming_external(
    cmd: Iterable[str],
    *,
    log_path: Path,
    cwd: Optional[Path] = None,
    env: Optional[Dict[str, str]] = None,
    timeout: Optional[int] = None,
) -> Dict[str, Any]:
    cmd = [str(x) for x in cmd]
    full_env = os.environ.copy()
    if env:
        full_env.update({str(k): str(v) for k, v in env.items()})

    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)

    started = time.time()
    captured: List[str] = []

    with open(log_path, "w", encoding="utf-8") as logf:
        logf.write("$ " + " ".join(shlex.quote(x) for x in cmd) + "\n\n")
        proc = subprocess.Popen(
            cmd,
            cwd=str(cwd) if cwd is not None else None,
            env=full_env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        try:
            assert proc.stdout is not None
            for line in proc.stdout:
                print(line, end="")
                logf.write(line)
                captured.append(line)
                if len(captured) > 4000:
                    captured = captured[-4000:]
            rc = proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            proc.kill()
            rc = -9
            logf.write("\n[TIMEOUT]\n")
        except Exception:
            proc.kill()
            raise

    return {
        "cmd": " ".join(shlex.quote(x) for x in cmd),
        "returncode": rc,
        "elapsed_s": round(time.time() - started, 2),
        "stdout": "",
        "stderr": "".join(captured)[-20000:],
        "log_path": str(log_path),
    }


def sanitize_instance_create_json(payload: Optional[Any]) -> Optional[Any]:
    if not isinstance(payload, dict):
        return payload
    sanitized = json.loads(json.dumps(payload))
    if sanitized.get("instance_api_key"):
        sanitized["instance_api_key"] = mask_secret(str(sanitized["instance_api_key"]), keep_start=6, keep_end=4)
    return sanitized


def summarize_instance(inst: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "id": inst.get("id"),
        "label": inst.get("label"),
        "actual_status": inst.get("actual_status"),
        "cur_state": inst.get("cur_state"),
        "next_state": inst.get("next_state"),
        "intended_status": inst.get("intended_status"),
        "gpu_name": inst.get("gpu_name"),
        "dph_total": inst.get("dph_total"),
        "public_ipaddr": inst.get("public_ipaddr"),
        "ssh_host": inst.get("ssh_host"),
        "ssh_port": inst.get("ssh_port"),
        "status_msg": inst.get("status_msg"),
    }


def list_instances_3_1() -> Dict[str, Any]:
    resp = vast_api_request("GET", "/instances/", timeout=60)
    items = normalize_instances(resp.get("json"))
    return {
        "response_meta": {
            "ok": resp.get("ok"),
            "status_code": resp.get("status_code"),
            "body_preview": (resp.get("text") or "")[:1000],
        },
        "instances": items,
        "instances_summary": [summarize_instance(x) for x in items],
    }


def get_instance_details_3_1(instance_id: int) -> Dict[str, Any]:
    resp = vast_api_request("GET", f"/instances/{int(instance_id)}/", timeout=60)
    items = normalize_instances(resp.get("json"))
    inst = items[0] if items else {}

    # Niektóre wersje API nie zwracają szczegółu po /instances/{id}/; wtedy używamy listy instancji.
    if not inst:
        listing = list_instances_3_1()
        matches = [
            x for x in (listing.get("instances") or [])
            if safe_int(x.get("id")) == int(instance_id)
        ]
        if matches:
            inst = matches[0]

    return {
        "response_meta": {
            "ok": resp.get("ok"),
            "status_code": resp.get("status_code"),
            "body_preview": (resp.get("text") or "")[:1000],
        },
        "instance": inst,
        "instance_summary": summarize_instance(inst) if inst else {},
    }


def destroy_instance_3_1(instance_id: int) -> Dict[str, Any]:
    resp = vast_api_request("DELETE", f"/instances/{int(instance_id)}/", timeout=90)
    return {
        "ok": resp.get("ok"),
        "status_code": resp.get("status_code"),
        "body_preview": (resp.get("text") or "")[:1000],
        "json": resp.get("json"),
    }


def wait_for_instance_absent_3_1(instance_id: int, *, retries: int = 36, sleep_s: float = 5.0) -> Dict[str, Any]:
    history: List[Dict[str, Any]] = []
    for attempt in tqdm(range(1, retries + 1), desc="3.1 cleanup wait", unit="poll"):
        detail = get_instance_details_3_1(instance_id)
        listing = list_instances_3_1()
        listed_ids = {
            safe_int(x.get("id"))
            for x in (listing.get("instances") or [])
            if safe_int(x.get("id")) is not None
        }
        inst = detail.get("instance") or {}
        visible = int(instance_id) in listed_ids or bool(inst)
        row = {
            "attempt": attempt,
            "detail_status_code": detail.get("response_meta", {}).get("status_code"),
            "visible": visible,
            "actual_status": inst.get("actual_status"),
            "cur_state": inst.get("cur_state"),
        }
        history.append(row)
        if not visible or str(inst.get("actual_status") or "").lower() == "destroyed":
            return {"ok": True, "attempt": attempt, "history": history}
        time.sleep(sleep_s)
    return {"ok": False, "attempt": retries, "history": history}


def wait_for_minio_object_3_1(
    client: Minio,
    bucket_name: str,
    object_name: str,
    *,
    retries: int = 60,
    sleep_s: float = 10.0,
    desc: Optional[str] = None,
) -> Dict[str, Any]:
    history: List[Dict[str, Any]] = []
    iterator = tqdm(range(1, retries + 1), desc=desc or f"wait {Path(object_name).name}", unit="poll")
    for attempt in iterator:
        try:
            stat = client.stat_object(bucket_name, object_name)
            row = {
                "attempt": attempt,
                "ok": True,
                "size_bytes": int(getattr(stat, "size", 0)),
                "etag": getattr(stat, "etag", None),
            }
            history.append(row)
            iterator.set_postfix(found=True, attempt=attempt)
            return {
                "ok": True,
                "attempt": attempt,
                "history": history,
                "object_name": object_name,
                "size_bytes": row["size_bytes"],
                "etag": row["etag"],
            }
        except Exception as e:
            history.append({"attempt": attempt, "ok": False, "error": repr(e)})
            iterator.set_postfix(found=False, attempt=attempt)
            time.sleep(sleep_s)
    return {"ok": False, "attempt": retries, "history": history, "object_name": object_name}


def wait_for_retriever_terminal_signal_3_1(
    client: Minio,
    bucket_name: str,
    output_prefix: str,
    *,
    retries: int = 720,
    sleep_s: float = 10.0,
) -> Dict[str, Any]:
    finished_obj = f"{output_prefix}/status/finished.json"
    error_obj = f"{output_prefix}/status/error.json"
    report_obj = f"{output_prefix}/reports/rag_retriever_result.json"
    history: List[Dict[str, Any]] = []

    iterator = tqdm(range(1, retries + 1), desc="3.1 wait terminal signal", unit="poll")
    for attempt in iterator:
        snapshot = {
            "attempt": attempt,
            "finished_exists": False,
            "error_exists": False,
            "report_exists": False,
        }
        for key, object_name in [
            ("finished_exists", finished_obj),
            ("error_exists", error_obj),
            ("report_exists", report_obj),
        ]:
            try:
                stat = client.stat_object(bucket_name, object_name)
                snapshot[key] = True
                snapshot[f"{key}_size_bytes"] = int(getattr(stat, "size", 0))
            except Exception:
                pass

        history.append(snapshot)
        if snapshot["finished_exists"]:
            iterator.set_postfix(signal="finished", attempt=attempt)
            return {"ok": True, "signal": "finished", "attempt": attempt, "history": history}
        if snapshot["error_exists"]:
            iterator.set_postfix(signal="error", attempt=attempt)
            return {"ok": True, "signal": "error", "attempt": attempt, "history": history}

        iterator.set_postfix(signal="-", attempt=attempt)
        time.sleep(sleep_s)

    return {"ok": False, "signal": None, "attempt": retries, "history": history}


def minio_download_object_3_1(
    client: Minio,
    bucket_name: str,
    object_name: str,
    local_path: Path,
) -> Dict[str, Any]:
    local_path = Path(local_path)
    local_path.parent.mkdir(parents=True, exist_ok=True)
    client.fget_object(bucket_name, object_name, str(local_path))
    stat = client.stat_object(bucket_name, object_name)
    return {
        "ok": True,
        "bucket": bucket_name,
        "object_name": object_name,
        "local_path": str(local_path),
        "size_bytes": int(getattr(stat, "size", local_path.stat().st_size)),
        "etag": getattr(stat, "etag", None),
    }


def build_rag_retriever_onstart_cmd() -> str:
    return "\n".join(
        [
            "set -euo pipefail",
            "mkdir -p /workspace",
            "touch ~/.no_auto_tmux",
            "echo '[RAG-RETRIEVER onstart] started at '$(date -u +'%Y-%m-%dT%H:%M:%SZ') | tee -a /workspace/onstart.rag_retriever.log",
            "python /app/rag_retriever_builder.py 2>&1 | tee -a /workspace/onstart.rag_retriever.log",
            "rc=${PIPESTATUS[0]}",
            "echo '[RAG-RETRIEVER onstart] finished with rc='${rc} | tee -a /workspace/onstart.rag_retriever.log",
            "sync",
            "exit ${rc}",
        ]
    )


# %%
# 3.1.3 Przygotowanie wejścia w MinIO oraz obrazu Docker dla budowy RagRetriever

rag_retriever_builder_py = r'''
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


def env_bool(name: str, default: bool = False) -> bool:
    raw = env_str(name, "true" if default else "false").lower()
    return raw in {"1", "true", "yes", "y", "on"}


def write_json_file(path: Path, payload: dict) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return path


def step(msg: str, log_path: Path) -> None:
    line = f"[RAG-RETRIEVER] {time.strftime('%Y-%m-%d %H:%M:%S', time.gmtime())} UTC | {msg}"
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


def gpu_smoke_test(device: torch.device) -> dict:
    x = torch.randn(64, 64, device=device)
    y = x @ x.T
    return {"ok": True, "value": float(y.mean().item())}


def get_batch_len(batch: Dict[str, Any]) -> int:
    for value in batch.values():
        if isinstance(value, list):
            return len(value)
    return 0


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
        for i in range(min(max_docs, len(texts))):
            previews.append(
                {
                    "id": str(value_at(ids, i, "")),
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
VECTOR_SIZE = env_int("RAG_RETRIEVER_VECTOR_SIZE", 768)
N_DOCS = env_int("RAG_RETRIEVER_N_DOCS", 5)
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
PREPARED_JSONL_PATH = ARTIFACT_DIR / "passages.rag_format.jsonl"
REPORT_COPY_PATH = ARTIFACT_DIR / "retriever_report.json"
ARCHIVE_PATH = OUTPUT_DIR / "rag_retriever_artifacts.tar.gz"
LOG_PATH = OUTPUT_DIR / "rag_retriever_builder.log"

for path in [WORKDIR, INPUT_DIR, OUTPUT_DIR, ARTIFACT_DIR]:
    path.mkdir(parents=True, exist_ok=True)

client = Minio(
    MINIO_ENDPOINT,
    access_key=MINIO_ACCESS_KEY,
    secret_key=MINIO_SECRET_KEY,
    secure=False,
)

result = {
    "test": "rag-retriever-build",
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
    upload_json_status_safe(
        client,
        MINIO_BUCKET,
        MINIO_OUTPUT_PREFIX,
        OUTPUT_DIR,
        "started",
        {"phase": "started", "token": TOKEN, "hostname": socket.gethostname()},
        result,
    )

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
        raise RuntimeError("CUDA nie jest dostępna w kontenerze — zadanie 3.1 powinno działać na GPU.")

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
            "torch_cuda_version": result["gpu"].get("torch_cuda_version"),
        },
        result,
    )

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
            result["minio"]["downloads"].append(
                {
                    "object_name": object_name,
                    "local_path": str(local_path),
                    "size_bytes": int(local_path.stat().st_size),
                    "compressed": compressed,
                }
            )
            break
        except Exception as exc:
            passages_download_errors.append({"object_name": object_name, "error": repr(exc)})

    if passages_src is None:
        raise FileNotFoundError(f"Nie udało się pobrać passages.jsonl(.gz): {passages_download_errors}")

    passages_jsonl = decompress_gzip_if_needed(passages_src, INPUT_DIR / "passages.jsonl")
    result["dataset"]["source_passages_path"] = str(passages_jsonl)
    result["dataset"]["source_passages_size_bytes"] = int(passages_jsonl.stat().st_size)

    step("load passages as datasets.Dataset", LOG_PATH)
    t_dataset = time.time()
    dataset = Dataset.from_json(str(passages_jsonl))
    result["dataset"]["raw_columns"] = list(dataset.column_names)
    result["dataset"]["raw_num_rows"] = int(dataset.num_rows)

    if MAX_PASSAGES > 0:
        dataset = dataset.select(range(min(MAX_PASSAGES, dataset.num_rows)))
        result["dataset"]["debug_max_passages"] = int(MAX_PASSAGES)

    step("normalize passage columns for RagRetriever", LOG_PATH)
    dataset = dataset.map(
        normalize_batch,
        batched=True,
        with_indices=True,
        desc="Normalize passages",
    )
    remove_cols = [c for c in dataset.column_names if c not in {"id", "title", "text", "wikipedia_id"}]
    if remove_cols:
        dataset = dataset.remove_columns(remove_cols)
    dataset = dataset.filter(lambda row: bool(str(row.get("text") or "").strip()), desc="Drop empty passages")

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
    dataset.save_to_disk(str(DATASET_DIR))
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
            "ntotal": int(dataset.get_index("embeddings").faiss_index.ntotal),
        }
    )

    upload_json_status_safe(
        client,
        MINIO_BUCKET,
        MINIO_OUTPUT_PREFIX,
        OUTPUT_DIR,
        "indexed",
        {
            "phase": "indexed",
            "token": TOKEN,
            "rows": int(dataset.num_rows),
            "ntotal": result["index"]["ntotal"],
        },
        result,
    )

    step("validate saved dataset + FAISS with RagRetriever", LOG_PATH)
    t_validate = time.time()
    indexed_dataset = load_from_disk(str(DATASET_DIR))
    indexed_dataset.load_faiss_index("embeddings", str(FAISS_INDEX_PATH))

    retriever = RagRetriever.from_pretrained(
        RAG_RETRIEVER_BASE_MODEL,
        index_name="custom",
        indexed_dataset=indexed_dataset,
    )
    retriever.init_retrieval()

    q_tokenizer = DPRQuestionEncoderTokenizerFast.from_pretrained(DPR_QUESTION_MODEL)
    q_encoder = DPRQuestionEncoder.from_pretrained(DPR_QUESTION_MODEL).to(device).eval()
    smoke_question = env_str("RAG_RETRIEVER_SMOKE_QUESTION", "What is the capital of Poland?")
    q_inputs = q_tokenizer(
        smoke_question,
        truncation=True,
        padding=True,
        max_length=128,
        return_tensors="pt",
    )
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
        "doc_previews": safe_doc_preview(doc_dicts, max_docs=min(3, N_DOCS)),
        "ok": bool(doc_ids.shape == (1, N_DOCS) and retrieved_doc_embeds.shape[1] == N_DOCS),
    }

    if not result["retriever_validation"]["ok"]:
        raise RuntimeError("Walidacja RagRetriever nie zwróciła oczekiwanych dokumentów.")

    result["ok"] = True
    STATUS_PATH.write_text("OK\n", encoding="utf-8")
    persist_result()
    write_json_file(REPORT_COPY_PATH, result)

    step("archive RagRetriever artifacts", LOG_PATH)
    tar_directory(ARTIFACT_DIR, ARCHIVE_PATH)
    result["archive"] = {
        "path": str(ARCHIVE_PATH),
        "size_bytes": int(ARCHIVE_PATH.stat().st_size),
    }
    persist_result()
    write_json_file(REPORT_COPY_PATH, result)

    upload_json_status_safe(
        client,
        MINIO_BUCKET,
        MINIO_OUTPUT_PREFIX,
        OUTPUT_DIR,
        "uploading-artifacts",
        {"phase": "uploading-artifacts", "token": TOKEN},
        result,
    )

    step("upload artifacts to MinIO", LOG_PATH)
    uploads = []
    uploads.append(upload_file(client, MINIO_BUCKET, ARCHIVE_PATH, f"{MINIO_OUTPUT_PREFIX}/retriever/rag_retriever_artifacts.tar.gz", "application/gzip"))
    uploads.append(upload_file(client, MINIO_BUCKET, LOG_PATH, f"{MINIO_OUTPUT_PREFIX}/logs/rag_retriever_builder.log", "text/plain"))
    uploads.append(upload_file(client, MINIO_BUCKET, RESULT_PATH, f"{MINIO_OUTPUT_PREFIX}/reports/rag_retriever_result.json", "application/json"))
    result["minio"]["uploads"] = uploads
    result["minio"]["all_uploads_ok"] = True

    persist_result()
    write_json_file(REPORT_COPY_PATH, result)
    upload_file(client, MINIO_BUCKET, RESULT_PATH, f"{MINIO_OUTPUT_PREFIX}/reports/rag_retriever_result.json", "application/json")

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
            "rows": int(dataset.num_rows),
            "ntotal": result["index"]["ntotal"],
            "archive_size_bytes": result["archive"]["size_bytes"],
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
        upload_file(client, MINIO_BUCKET, RESULT_PATH, f"{MINIO_OUTPUT_PREFIX}/reports/rag_retriever_result.json", "application/json")
    except Exception:
        pass

    try:
        if LOG_PATH.exists():
            upload_file(client, MINIO_BUCKET, LOG_PATH, f"{MINIO_OUTPUT_PREFIX}/logs/rag_retriever_builder.log", "text/plain")
    except Exception:
        pass

    raise

'''

rag_retriever_dockerfile_text = textwrap.dedent(
    f'''
    FROM {CONFIG["docker"]["base_image"]}

    ENV DEBIAN_FRONTEND=noninteractive
    ENV PYTHONUNBUFFERED=1
    ENV TRANSFORMERS_NO_ADVISORY_WARNINGS=1
    ENV HF_HOME=/workspace/.cache/huggingface
    ENV PIP_DISABLE_PIP_VERSION_CHECK=1
    ENV VIRTUAL_ENV=/opt/venv
    ENV PATH=/opt/venv/bin:/usr/local/cuda/bin:$PATH
    ENV TOKENIZERS_PARALLELISM=false

    RUN apt-get update && apt-get install -y --no-install-recommends \
        bash \
        ca-certificates \
        curl \
        git \
        openssh-client \
        openssh-server \
        procps \
        python3 \
        python3-pip \
        python3-venv \
        tmux \
        && rm -rf /var/lib/apt/lists/*

    RUN python3 -m venv "$VIRTUAL_ENV" && \
        "$VIRTUAL_ENV/bin/python" -m pip install --no-cache-dir --upgrade pip setuptools wheel

    RUN "$VIRTUAL_ENV/bin/python" -m pip install --no-cache-dir \
        --index-url https://download.pytorch.org/whl/{CONFIG["docker"]["torch_channel"]} \
        --extra-index-url https://pypi.org/simple \
        torch=={CONFIG["docker"]["torch_version"]}

    RUN "$VIRTUAL_ENV/bin/python" -m pip install --no-cache-dir \
        faiss-cpu \
        minio \
        datasets \
        transformers \
        sentencepiece \
        accelerate \
        tqdm \
        numpy \
        pyarrow

    RUN "$VIRTUAL_ENV/bin/python" - <<'PY'
import torch
print("torch.__version__ =", torch.__version__)
print("torch.version.cuda =", getattr(torch.version, "cuda", None))
print("torch.cuda.is_available() at build time =", torch.cuda.is_available())
PY

    WORKDIR /app
    COPY rag_retriever_builder.py /app/rag_retriever_builder.py
    CMD ["python", "/app/rag_retriever_builder.py"]
    '''
).strip() + "\n"

rag_retriever_dockerignore_text = textwrap.dedent(
    '''
    __pycache__/
    *.pyc
    *.pyo
    *.pyd
    .pytest_cache/
    .ipynb_checkpoints/
    '''
).strip() + "\n"

write_text(DOCKER_RETRIEVER_DIR / "Dockerfile", rag_retriever_dockerfile_text)
write_text(DOCKER_RETRIEVER_DIR / "rag_retriever_builder.py", rag_retriever_builder_py)
write_text(DOCKER_RETRIEVER_DIR / ".dockerignore", rag_retriever_dockerignore_text)

RAG_RETRIEVER_CONTEXT_ARCHIVE = ARTIFACTS_DIR / "section_3_1_rag_retriever_context.tar.gz"
with tarfile.open(RAG_RETRIEVER_CONTEXT_ARCHIVE, "w:gz") as tf:
    for rel_name in ["Dockerfile", "rag_retriever_builder.py", ".dockerignore"]:
        tf.add(DOCKER_RETRIEVER_DIR / rel_name, arcname=rel_name)

helper_script = textwrap.dedent(
    f'''#!/usr/bin/env bash
set -euo pipefail

IMAGE_LOCAL={shlex.quote(RAG_RETRIEVER_IMAGE_LOCAL)}
IMAGE_REMOTE="${{1:-{RAG_RETRIEVER_TEST_IMAGE}}}"
CTX_DIR={shlex.quote(str(DOCKER_RETRIEVER_DIR))}

docker build --progress=plain -t "$IMAGE_LOCAL" "$CTX_DIR"
docker tag "$IMAGE_LOCAL" "$IMAGE_REMOTE"
docker push "$IMAGE_REMOTE"
'''
)
write_text(RAG_RETRIEVER_CLI_HELPER_PATH, helper_script)
make_executable(RAG_RETRIEVER_CLI_HELPER_PATH)

RAG_RETRIEVER_PASSAGES_GZ_INFO = gzip_file_if_needed(
    RAG_RETRIEVER_SOURCE_PASSAGES,
    RAG_RETRIEVER_SOURCE_PASSAGES_GZ,
    compresslevel=6,
)

minio_client = minio_client_local()
if not minio_client.bucket_exists(RAG_RETRIEVER_MINIO_BUCKET):
    minio_client.make_bucket(RAG_RETRIEVER_MINIO_BUCKET)

rag_retriever_input_sync = {
    "bucket": RAG_RETRIEVER_MINIO_BUCKET,
    "input_prefix": RAG_RETRIEVER_MINIO_INPUT_PREFIX,
    "source_bundle_dir": str(RAG_RETRIEVER_SOURCE_BUNDLE_DIR),
    "uploads": [],
    "passages_compression": RAG_RETRIEVER_PASSAGES_GZ_INFO,
}

with tqdm(total=5, desc="3.1 prepare/build", unit="step") as pbar:
    rag_retriever_input_sync["uploads"].append(
        minio_upload_file(
            minio_client,
            RAG_RETRIEVER_MINIO_BUCKET,
            f"{RAG_RETRIEVER_MINIO_INPUT_PREFIX}/passages.jsonl.gz",
            RAG_RETRIEVER_SOURCE_PASSAGES_GZ,
            content_type="application/gzip",
        )
    )
    pbar.update(1)

    if RAG_RETRIEVER_SOURCE_STATS.exists():
        rag_retriever_input_sync["uploads"].append(
            minio_upload_file(
                minio_client,
                RAG_RETRIEVER_MINIO_BUCKET,
                f"{RAG_RETRIEVER_MINIO_INPUT_PREFIX}/statistics.json",
                RAG_RETRIEVER_SOURCE_STATS,
                content_type="application/json",
            )
        )
    pbar.update(1)

    write_json(RAG_RETRIEVER_INPUT_SYNC_PATH, rag_retriever_input_sync)
    pbar.update(1)

    rag_retriever_image_build = {
        "docker_available": command_exists("docker"),
        "local_tag": RAG_RETRIEVER_IMAGE_LOCAL,
        "remote_image": RAG_RETRIEVER_TEST_IMAGE,
        "remote_image_ref_ok": docker_image_ref_looks_remote(RAG_RETRIEVER_TEST_IMAGE),
        "context_dir": str(DOCKER_RETRIEVER_DIR),
        "context_archive": str(RAG_RETRIEVER_CONTEXT_ARCHIVE),
        "base_image": CONFIG["docker"]["base_image"],
        "torch_version": CONFIG["docker"]["torch_version"],
        "torch_channel": CONFIG["docker"]["torch_channel"],
        "build": None,
        "tag": None,
        "push": None,
        "build_ok": False,
        "push_ok": False,
        "build_log_path": str(RAG_RETRIEVER_BUILD_LOG_PATH),
        "tag_log_path": str(RAG_RETRIEVER_TAG_LOG_PATH),
        "push_log_path": str(RAG_RETRIEVER_PUSH_LOG_PATH),
        "error": None,
    }

    if not rag_retriever_image_build["docker_available"]:
        rag_retriever_image_build["error"] = "Brak polecenia docker w PATH."
        pbar.update(2)
    elif not rag_retriever_image_build["remote_image_ref_ok"]:
        rag_retriever_image_build["error"] = (
            "Nie ustalono poprawnego zdalnego tagu obrazu. "
            "Ustaw DOCKER_IMAGE_RAG_RETRIEVER_REMOTE albo DOCKERHUB_USERNAME / DOCKER_IMAGE_NAMESPACE."
        )
        pbar.update(2)
    else:
        build_res = run_streaming_external(
            ["docker", "build", "--progress=plain", "-t", RAG_RETRIEVER_IMAGE_LOCAL, str(DOCKER_RETRIEVER_DIR)],
            log_path=RAG_RETRIEVER_BUILD_LOG_PATH,
            timeout=7200,
        )
        rag_retriever_image_build["build"] = build_res
        rag_retriever_image_build["build_ok"] = build_res["returncode"] == 0
        pbar.update(1)

        if rag_retriever_image_build["build_ok"]:
            tag_res = run_streaming_external(
                ["docker", "tag", RAG_RETRIEVER_IMAGE_LOCAL, RAG_RETRIEVER_TEST_IMAGE],
                log_path=RAG_RETRIEVER_TAG_LOG_PATH,
                timeout=300,
            )
            rag_retriever_image_build["tag"] = tag_res

            if tag_res["returncode"] == 0:
                push_res = run_streaming_external(
                    ["docker", "push", RAG_RETRIEVER_TEST_IMAGE],
                    log_path=RAG_RETRIEVER_PUSH_LOG_PATH,
                    timeout=10800,
                )
                rag_retriever_image_build["push"] = push_res
                rag_retriever_image_build["push_ok"] = push_res["returncode"] == 0
        pbar.update(1)

write_json(RAG_RETRIEVER_IMAGE_BUILD_PATH, rag_retriever_image_build)

RAG_RETRIEVER_ONSTART_ENV = {
    "RAG_RETRIEVER_TOKEN": str(RAG_RETRIEVER_TOKEN),
    "INSTANCE_LABEL": str(RAG_RETRIEVER_INSTANCE_LABEL),
    "CONTAINER_IMAGE": str(RAG_RETRIEVER_TEST_IMAGE),
    "RESULT_PATH": str(RAG_RETRIEVER_RESULT_REMOTE_PATH),
    "STATUS_PATH": str(RAG_RETRIEVER_STATUS_REMOTE_PATH),
    "MINIO_ENDPOINT": f"{CONFIG['minio']['public_host']}:{CONFIG['minio']['api_port']}",
    "MINIO_ACCESS_KEY": str(CONFIG["minio"]["access_key"]),
    "MINIO_SECRET_KEY": str(CONFIG["minio"]["secret_key"]),
    "MINIO_BUCKET": str(RAG_RETRIEVER_MINIO_BUCKET),
    "MINIO_INPUT_PREFIX": str(RAG_RETRIEVER_MINIO_INPUT_PREFIX),
    "MINIO_OUTPUT_PREFIX": str(RAG_RETRIEVER_MINIO_OUTPUT_PREFIX),
    "DPR_CTX_MODEL": str(RAG_RETRIEVER_CTX_MODEL),
    "DPR_QUESTION_MODEL": str(RAG_RETRIEVER_QUESTION_MODEL),
    "RAG_RETRIEVER_BASE_MODEL": str(RAG_RETRIEVER_BASE_MODEL),
    "RAG_RETRIEVER_PASSAGE_BATCH_SIZE": str(RAG_RETRIEVER_PASSAGE_BATCH_SIZE),
    "RAG_RETRIEVER_MAX_PASSAGE_LENGTH": str(RAG_RETRIEVER_MAX_PASSAGE_LENGTH),
    "RAG_RETRIEVER_VECTOR_SIZE": str(RAG_RETRIEVER_VECTOR_SIZE),
    "RAG_RETRIEVER_N_DOCS": str(RAG_RETRIEVER_N_DOCS),
    "RAG_RETRIEVER_MAX_PASSAGES": str(RAG_RETRIEVER_MAX_PASSAGES),
    "RAG_RETRIEVER_INDEX_KIND": str(RAG_RETRIEVER_INDEX_KIND),
    "RAG_RETRIEVER_HNSW_M": str(RAG_RETRIEVER_HNSW_M),
    "RAG_RETRIEVER_HNSW_EF_CONSTRUCTION": str(RAG_RETRIEVER_HNSW_EF_CONSTRUCTION),
}

RAG_RETRIEVER_ONSTART_CMD = build_rag_retriever_onstart_cmd()

rag_retriever_cfg = {
    "task": "3.1",
    "goal": "build-custom-RagRetriever-dataset-and-faiss-index",
    "bundle_dir": str(RAG_RETRIEVER_SOURCE_BUNDLE_DIR),
    "passages_source": str(RAG_RETRIEVER_SOURCE_PASSAGES),
    "passages_gzip": str(RAG_RETRIEVER_SOURCE_PASSAGES_GZ),
    "models": {
        "dpr_ctx": RAG_RETRIEVER_CTX_MODEL,
        "dpr_question": RAG_RETRIEVER_QUESTION_MODEL,
        "rag_retriever_base": RAG_RETRIEVER_BASE_MODEL,
    },
    "retriever": {
        "n_docs": RAG_RETRIEVER_N_DOCS,
        "passage_batch_size": RAG_RETRIEVER_PASSAGE_BATCH_SIZE,
        "max_passage_length": RAG_RETRIEVER_MAX_PASSAGE_LENGTH,
        "vector_size": RAG_RETRIEVER_VECTOR_SIZE,
        "index_kind": RAG_RETRIEVER_INDEX_KIND,
        "hnsw_m": RAG_RETRIEVER_HNSW_M,
        "hnsw_ef_construction": RAG_RETRIEVER_HNSW_EF_CONSTRUCTION,
        "max_passages_debug": RAG_RETRIEVER_MAX_PASSAGES,
    },
    "vast": {
        "instance_label": RAG_RETRIEVER_INSTANCE_LABEL,
        "disk_gb": RAG_RETRIEVER_DISK_GB,
        "keep_instance": RAG_RETRIEVER_KEEP_INSTANCE,
        "selection_goal": CONFIG["vast"]["selection_goal"],
        "target_gpu_regex": CONFIG["vast"]["target_gpu_regex"],
        "min_upload_mbps": CONFIG["vast"]["min_internet_up_mbps"],
        "min_download_mbps": CONFIG["vast"]["min_internet_down_mbps"],
    },
    "image": {
        "local": RAG_RETRIEVER_IMAGE_LOCAL,
        "remote": RAG_RETRIEVER_TEST_IMAGE,
    },
    "minio": {
        "bucket": RAG_RETRIEVER_MINIO_BUCKET,
        "input_prefix": RAG_RETRIEVER_MINIO_INPUT_PREFIX,
        "output_prefix": RAG_RETRIEVER_MINIO_OUTPUT_PREFIX,
        "endpoint_public": f"{CONFIG['minio']['public_host']}:{CONFIG['minio']['api_port']}",
        "access_key_masked": mask_secret(CONFIG["minio"]["access_key"]),
        "secret_key_masked": mask_secret(CONFIG["minio"]["secret_key"]),
    },
    "minio_objects": {
        "report": RAG_RETRIEVER_REPORT_OBJECT_NAME,
        "archive": RAG_RETRIEVER_ARCHIVE_OBJECT_NAME,
        "logs": RAG_RETRIEVER_LOG_OBJECT_NAME,
        "status_finished": RAG_RETRIEVER_STATUS_FINISHED_OBJECT_NAME,
        "status_error": RAG_RETRIEVER_STATUS_ERROR_OBJECT_NAME,
    },
    "artifacts": {
        "config": str(RAG_RETRIEVER_CFG_PATH),
        "input_sync": str(RAG_RETRIEVER_INPUT_SYNC_PATH),
        "image_build": str(RAG_RETRIEVER_IMAGE_BUILD_PATH),
        "context_archive": str(RAG_RETRIEVER_CONTEXT_ARCHIVE),
        "helper_script": str(RAG_RETRIEVER_CLI_HELPER_PATH),
        "result_json_local": str(RAG_RETRIEVER_RESULT_LOCAL_PATH),
        "summary": str(RAG_RETRIEVER_SUMMARY_PATH),
    },
}
write_json(RAG_RETRIEVER_CFG_PATH, rag_retriever_cfg)

print("=== section_3_1_rag_retriever_config ===")
print(json.dumps(rag_retriever_cfg, ensure_ascii=False, indent=2))
print("\n=== section_3_1_rag_retriever_input_sync ===")
print(json.dumps(rag_retriever_input_sync, ensure_ascii=False, indent=2))
print("\n=== section_3_1_rag_retriever_image_build ===")
print(json.dumps(rag_retriever_image_build, ensure_ascii=False, indent=2))

if rag_retriever_image_build.get("push_ok"):
    print("\n[OK] Obraz RagRetriever został zbudowany i wypchnięty do rejestru.")
else:
    print("\n[INFO] Obraz nie jest jeszcze gotowy. Sprawdź logi Docker build/tag/push.")


# %%
# 3.1.4 Wybór oferty RTX 5090 i uruchomienie kontenera na Vast.ai

rag_retriever_image_build = load_json_if_exists(RAG_RETRIEVER_IMAGE_BUILD_PATH) or {}
rag_retriever_input_sync = load_json_if_exists(RAG_RETRIEVER_INPUT_SYNC_PATH) or {}

rag_retriever_offer_search = {
    "search_ok": False,
    "selected_offer": None,
    "candidate_offers": [],
    "raw": None,
    "error": None,
}

rag_retriever_instance_create = {
    "instance_id": None,
    "create_ok": False,
    "label": RAG_RETRIEVER_INSTANCE_LABEL,
    "image": RAG_RETRIEVER_TEST_IMAGE,
    "remote_result_path": RAG_RETRIEVER_RESULT_REMOTE_PATH,
    "remote_status_path": RAG_RETRIEVER_STATUS_REMOTE_PATH,
    "create_attempts": [],
    "create_error": None,
}

api_probe_3_1 = vast_api_request("GET", "/users/current/", timeout=60)

if not api_probe_3_1.get("ok"):
    rag_retriever_instance_create["create_error"] = (
        "Brak poprawnej autoryzacji do API Vast.ai. Sprawdź zmienną VAST_API_KEY."
    )
elif not docker_image_ref_looks_remote(RAG_RETRIEVER_TEST_IMAGE):
    rag_retriever_instance_create["create_error"] = (
        "Obraz docelowy nie wygląda jak zdalny ref. "
        "Ustaw DOCKER_IMAGE_RAG_RETRIEVER_REMOTE albo DOCKERHUB_USERNAME / DOCKER_IMAGE_NAMESPACE."
    )
elif not rag_retriever_image_build.get("build_ok"):
    rag_retriever_instance_create["create_error"] = (
        f"Obraz Docker dla sekcji 3.1 nie został poprawnie zbudowany. Sprawdź: {RAG_RETRIEVER_IMAGE_BUILD_PATH}"
    )
elif not rag_retriever_image_build.get("push_ok"):
    rag_retriever_instance_create["create_error"] = (
        f"Obraz Docker dla sekcji 3.1 nie został wypchnięty do rejestru. Sprawdź: {RAG_RETRIEVER_IMAGE_BUILD_PATH}"
    )
elif not rag_retriever_input_sync.get("uploads"):
    rag_retriever_instance_create["create_error"] = (
        f"Nie potwierdzono wysłania wejścia do MinIO. Sprawdź: {RAG_RETRIEVER_INPUT_SYNC_PATH}"
    )
else:
    search_result = search_rtx5090_offers_for_notebook_5()
    rag_retriever_offer_search["raw"] = search_result
    rag_retriever_offer_search["candidate_offers"] = search_result.get("candidate_offers") or []
    rag_retriever_offer_search["selected_offer"] = search_result.get("selected_offer")
    rag_retriever_offer_search["search_ok"] = bool(search_result.get("selected_offer"))

    if not rag_retriever_offer_search["search_ok"]:
        rag_retriever_instance_create["create_error"] = (
            "Nie znaleziono kompatybilnej oferty Vast.ai: RTX 5090, upload/download >= 2000 Mbps, "
            "ranking według dlperf_per_dphtotal."
        )
    else:
        masked_env = {
            key: (
                mask_secret(value)
                if key in {"MINIO_ACCESS_KEY", "MINIO_SECRET_KEY"}
                else mask_secret(value, keep_start=9, keep_end=4)
                if key == "RAG_RETRIEVER_TOKEN"
                else value
            )
            for key, value in RAG_RETRIEVER_ONSTART_ENV.items()
        }

        for idx, offer in enumerate(
            tqdm(
                rag_retriever_offer_search["candidate_offers"][: int(CONFIG["vast"]["max_candidates_to_try"])],
                desc="3.1 create attempts",
                unit="offer",
            ),
            1,
        ):
            offer_id = safe_int(offer.get("id"))
            if offer_id is None:
                continue

            create_body = {
                "image": RAG_RETRIEVER_TEST_IMAGE,
                "label": RAG_RETRIEVER_INSTANCE_LABEL,
                "disk": RAG_RETRIEVER_DISK_GB,
                "runtype": "ssh_direct",
                "target_state": "running",
                "cancel_unavail": True,
                "onstart": RAG_RETRIEVER_ONSTART_CMD,
                "env": RAG_RETRIEVER_ONSTART_ENV,
            }

            create_resp = vast_api_request("PUT", f"/asks/{offer_id}/", json_body=create_body, timeout=120)
            create_json = create_resp.get("json") or {}
            instance_id = safe_int(create_json.get("new_contract"))

            attempt = {
                "attempt_no": idx,
                "offer": offer,
                "create_body": {
                    **create_body,
                    "env": masked_env,
                },
                "response": {
                    "ok": create_resp.get("ok"),
                    "status_code": create_resp.get("status_code"),
                    "body_preview": (create_resp.get("text") or "")[:1200],
                    "json": sanitize_instance_create_json(create_json),
                },
                "instance_id": instance_id,
            }
            rag_retriever_instance_create["create_attempts"].append(attempt)

            if create_resp.get("ok") and create_json.get("success") is True and instance_id is not None:
                rag_retriever_instance_create["instance_id"] = int(instance_id)
                rag_retriever_instance_create["create_ok"] = True
                rag_retriever_instance_create["created_from_offer"] = offer
                break

        if not rag_retriever_instance_create["create_ok"] and rag_retriever_instance_create["create_error"] is None:
            rag_retriever_instance_create["create_error"] = (
                "Nie udało się utworzyć instancji z żadnej analizowanej kompatybilnej oferty."
            )

write_json(RAG_RETRIEVER_OFFER_SEARCH_PATH, rag_retriever_offer_search)
write_json(RAG_RETRIEVER_INSTANCE_CREATE_PATH, rag_retriever_instance_create)

print("=== section_3_1_rag_retriever_offer_search ===")
print(json.dumps(rag_retriever_offer_search, ensure_ascii=False, indent=2))
print("\n=== section_3_1_rag_retriever_instance_create ===")
print(json.dumps(rag_retriever_instance_create, ensure_ascii=False, indent=2))

if rag_retriever_instance_create["create_ok"]:
    print("\n[OK] Instancja Vast.ai dla sekcji 3.1 została utworzona.")
else:
    print("\n[INFO] Instancja Vast.ai dla sekcji 3.1 nie została utworzona.")


# %%
# 3.1.5 Odbiór artefaktów RagRetriever z MinIO, walidacja i usunięcie instancji

minio_client = minio_client_local()

rag_retriever_remote_validation = {
    "instance_id": rag_retriever_instance_create.get("instance_id"),
    "bucket": RAG_RETRIEVER_MINIO_BUCKET,
    "output_prefix": RAG_RETRIEVER_MINIO_OUTPUT_PREFIX,
    "report_object_name": RAG_RETRIEVER_REPORT_OBJECT_NAME,
    "archive_object_name": RAG_RETRIEVER_ARCHIVE_OBJECT_NAME,
    "logs_object_name": RAG_RETRIEVER_LOG_OBJECT_NAME,
    "local_result_path": str(RAG_RETRIEVER_RESULT_LOCAL_PATH),
    "terminal_wait": None,
    "download_result": None,
    "result_file_present": False,
    "result_json_valid": False,
    "result_json": None,
    "validation": None,
    "retriever_pipeline_ok": False,
    "skip_reason": None,
    "output_objects_stat": None,
    "output_prefix_listing": None,
}

try:
    if RAG_RETRIEVER_RESULT_LOCAL_PATH.exists():
        RAG_RETRIEVER_RESULT_LOCAL_PATH.unlink()
except Exception:
    pass

instance_id = rag_retriever_instance_create.get("instance_id")

if instance_id is None:
    rag_retriever_remote_validation["skip_reason"] = (
        "Brak instance_id — poprzednia komórka nie utworzyła instancji, więc nie ma czego odbierać z Vast.ai."
    )
else:
    terminal_wait = wait_for_retriever_terminal_signal_3_1(
        minio_client,
        RAG_RETRIEVER_MINIO_BUCKET,
        RAG_RETRIEVER_MINIO_OUTPUT_PREFIX,
        retries=env_int("RAG_RETRIEVER_TERMINAL_RETRIES", 720),
        sleep_s=env_float("RAG_RETRIEVER_TERMINAL_SLEEP_S", 10.0),
    )
    rag_retriever_remote_validation["terminal_wait"] = terminal_wait

    report_wait = wait_for_minio_object_3_1(
        minio_client,
        RAG_RETRIEVER_MINIO_BUCKET,
        RAG_RETRIEVER_REPORT_OBJECT_NAME,
        retries=env_int("RAG_RETRIEVER_REPORT_RETRIES", 60),
        sleep_s=env_float("RAG_RETRIEVER_REPORT_SLEEP_S", 10.0),
        desc="3.1 wait report",
    )

    rag_retriever_remote_validation["report_wait"] = report_wait

    if report_wait.get("ok"):
        rag_retriever_remote_validation["download_result"] = minio_download_object_3_1(
            minio_client,
            RAG_RETRIEVER_MINIO_BUCKET,
            RAG_RETRIEVER_REPORT_OBJECT_NAME,
            RAG_RETRIEVER_RESULT_LOCAL_PATH,
        )

rag_retriever_remote_validation["output_objects_stat"] = {
    "report": minio_stat_safe(minio_client, RAG_RETRIEVER_MINIO_BUCKET, RAG_RETRIEVER_REPORT_OBJECT_NAME),
    "archive": minio_stat_safe(minio_client, RAG_RETRIEVER_MINIO_BUCKET, RAG_RETRIEVER_ARCHIVE_OBJECT_NAME),
    "logs": minio_stat_safe(minio_client, RAG_RETRIEVER_MINIO_BUCKET, RAG_RETRIEVER_LOG_OBJECT_NAME),
    "status_finished": minio_stat_safe(minio_client, RAG_RETRIEVER_MINIO_BUCKET, RAG_RETRIEVER_STATUS_FINISHED_OBJECT_NAME),
    "status_error": minio_stat_safe(minio_client, RAG_RETRIEVER_MINIO_BUCKET, RAG_RETRIEVER_STATUS_ERROR_OBJECT_NAME),
}

rag_retriever_remote_validation["output_prefix_listing"] = minio_list_prefix_safe(
    minio_client,
    RAG_RETRIEVER_MINIO_BUCKET,
    RAG_RETRIEVER_MINIO_OUTPUT_PREFIX,
)

local_result_path = Path(RAG_RETRIEVER_RESULT_LOCAL_PATH)
rag_retriever_remote_validation["result_file_present"] = local_result_path.exists()

parsed = read_json_file_safe(local_result_path) if local_result_path.exists() else {
    "path": str(local_result_path),
    "exists": False,
    "ok": False,
    "error": "Nie pobrano raportu result JSON z MinIO.",
    "json": None,
}
rag_retriever_remote_validation["result_json_read"] = {
    "path": parsed.get("path"),
    "exists": parsed.get("exists"),
    "ok": parsed.get("ok"),
    "error": parsed.get("error"),
    "warning": parsed.get("warning"),
}

if parsed.get("ok"):
    payload = parsed.get("json") or {}
    rag_retriever_remote_validation["result_json_valid"] = True
    rag_retriever_remote_validation["result_json"] = payload

    dataset_meta = payload.get("dataset") or {}
    index_meta = payload.get("index") or {}
    retriever_meta = payload.get("retriever_validation") or {}
    minio_meta = payload.get("minio") or {}
    gpu_meta = payload.get("gpu") or {}
    object_stats = rag_retriever_remote_validation["output_objects_stat"] or {}

    validation = {
        "ok_flag": payload.get("ok") is True,
        "test_ok": payload.get("test") == "rag-retriever-build",
        "token_ok": payload.get("token") == RAG_RETRIEVER_TOKEN,
        "instance_label_ok": payload.get("instance_label") == RAG_RETRIEVER_INSTANCE_LABEL,
        "gpu_cuda_ok": gpu_meta.get("cuda_available") is True,
        "gpu_device_name_present": bool(gpu_meta.get("device_name")),
        "gpu_smoke_ok": ((gpu_meta.get("smoke_test") or {}).get("ok") is True),
        "dataset_rows_ok": int(dataset_meta.get("num_rows_with_embeddings") or 0) > 0,
        "dataset_dir_exists_ok": dataset_meta.get("hf_dataset_dir_exists") is True,
        "faiss_index_exists_ok": index_meta.get("faiss_index_exists") is True,
        "faiss_index_nonempty_ok": int(index_meta.get("faiss_index_size_bytes") or 0) > 0,
        "faiss_ntotal_ok": int(index_meta.get("ntotal") or 0) == int(dataset_meta.get("num_rows_with_embeddings") or -1),
        "retriever_smoke_ok": retriever_meta.get("ok") is True,
        "retriever_doc_ids_shape_ok": retriever_meta.get("doc_ids_shape") == [1, RAG_RETRIEVER_N_DOCS],
        "payload_uploads_ok": minio_meta.get("all_uploads_ok") is True,
        "report_object_exists_ok": (object_stats.get("report") or {}).get("exists") is True,
        "archive_object_exists_ok": (object_stats.get("archive") or {}).get("exists") is True,
        "logs_object_exists_ok": (object_stats.get("logs") or {}).get("exists") is True,
        "status_finished_exists_ok": (object_stats.get("status_finished") or {}).get("exists") is True,
    }
    validation["all_required_output_objects_exist"] = all(
        [
            validation["report_object_exists_ok"],
            validation["archive_object_exists_ok"],
            validation["logs_object_exists_ok"],
        ]
    )
    rag_retriever_remote_validation["validation"] = validation
    rag_retriever_remote_validation["retriever_pipeline_ok"] = all(validation.values())

write_json(RAG_RETRIEVER_REMOTE_VALIDATION_PATH, rag_retriever_remote_validation)

rag_retriever_cleanup = {
    "instance_id": instance_id,
    "keep_instance": RAG_RETRIEVER_KEEP_INSTANCE,
    "destroy_response": None,
    "confirmed_gone": False,
}

if instance_id is not None and not RAG_RETRIEVER_KEEP_INSTANCE:
    destroy_response = destroy_instance_3_1(int(instance_id))
    rag_retriever_cleanup["destroy_response"] = destroy_response
    if destroy_response.get("ok"):
        absent = wait_for_instance_absent_3_1(int(instance_id), retries=36, sleep_s=5.0)
        rag_retriever_cleanup["confirmed_gone"] = absent.get("ok") is True
        rag_retriever_cleanup["wait_absent"] = absent
elif instance_id is not None and RAG_RETRIEVER_KEEP_INSTANCE:
    rag_retriever_cleanup["destroy_response"] = {
        "ok": False,
        "body_preview": "VAST_KEEP_INSTANCE=true — instancja celowo pozostawiona do debugowania.",
    }
else:
    rag_retriever_cleanup["destroy_response"] = {
        "ok": False,
        "body_preview": "Nie było instancji do usunięcia.",
    }

write_json(RAG_RETRIEVER_CLEANUP_PATH, rag_retriever_cleanup)

validation = rag_retriever_remote_validation.get("validation") or {}
section_3_1_summary = {
    "criterion_1_input_uploaded_to_minio": bool((load_json_if_exists(RAG_RETRIEVER_INPUT_SYNC_PATH) or {}).get("uploads")),
    "criterion_2_image_remote_ref_ok": docker_image_ref_looks_remote(RAG_RETRIEVER_TEST_IMAGE),
    "criterion_3_image_built": (load_json_if_exists(RAG_RETRIEVER_IMAGE_BUILD_PATH) or {}).get("build_ok") is True,
    "criterion_4_image_pushed": (load_json_if_exists(RAG_RETRIEVER_IMAGE_BUILD_PATH) or {}).get("push_ok") is True,
    "criterion_5_api_auth_ok": api_probe_3_1.get("ok") is True,
    "criterion_6_offer_selected": bool((load_json_if_exists(RAG_RETRIEVER_OFFER_SEARCH_PATH) or {}).get("selected_offer")),
    "criterion_7_instance_created": rag_retriever_instance_create.get("create_ok") is True,
    "criterion_8_report_downloaded": rag_retriever_remote_validation.get("result_file_present") is True,
    "criterion_9_result_json_valid": rag_retriever_remote_validation.get("result_json_valid") is True,
    "criterion_10_gpu_confirmed": validation.get("gpu_cuda_ok") is True,
    "criterion_11_dataset_built": validation.get("dataset_rows_ok") is True,
    "criterion_12_faiss_index_built": validation.get("faiss_index_exists_ok") is True and validation.get("faiss_index_nonempty_ok") is True,
    "criterion_13_rag_retriever_smoke_test": validation.get("retriever_smoke_ok") is True,
    "criterion_14_required_output_objects_exist": validation.get("all_required_output_objects_exist") is True,
    "criterion_15_pipeline_ok": rag_retriever_remote_validation.get("retriever_pipeline_ok") is True,
    "criterion_16_instance_destroyed_or_not_created": (
        rag_retriever_cleanup.get("confirmed_gone") is True
        or rag_retriever_cleanup.get("instance_id") is None
    ),
    "criterion_17_no_debug_keep_instance": RAG_RETRIEVER_KEEP_INSTANCE is False,
    "artifacts": {
        "config": str(RAG_RETRIEVER_CFG_PATH),
        "input_sync": str(RAG_RETRIEVER_INPUT_SYNC_PATH),
        "image_build": str(RAG_RETRIEVER_IMAGE_BUILD_PATH),
        "offer_search": str(RAG_RETRIEVER_OFFER_SEARCH_PATH),
        "instance_create": str(RAG_RETRIEVER_INSTANCE_CREATE_PATH),
        "remote_validation": str(RAG_RETRIEVER_REMOTE_VALIDATION_PATH),
        "cleanup": str(RAG_RETRIEVER_CLEANUP_PATH),
        "summary": str(RAG_RETRIEVER_SUMMARY_PATH),
        "result_json": str(RAG_RETRIEVER_RESULT_LOCAL_PATH),
    },
    "minio_objects": {
        "report": RAG_RETRIEVER_REPORT_OBJECT_NAME,
        "archive": RAG_RETRIEVER_ARCHIVE_OBJECT_NAME,
        "logs": RAG_RETRIEVER_LOG_OBJECT_NAME,
    },
}
section_3_1_summary["passed"] = all(
    value is True
    for key, value in section_3_1_summary.items()
    if key.startswith("criterion_")
)

write_json(RAG_RETRIEVER_SUMMARY_PATH, section_3_1_summary)

print("=== section_3_1_rag_retriever_remote_validation ===")
print(json.dumps(rag_retriever_remote_validation, ensure_ascii=False, indent=2))
print("\n=== section_3_1_rag_retriever_cleanup ===")
print(json.dumps(rag_retriever_cleanup, ensure_ascii=False, indent=2))
print("\n=== section_3_1_summary ===")
print(json.dumps(section_3_1_summary, ensure_ascii=False, indent=2))

if section_3_1_summary["passed"]:
    print("\n=== WYNIK 3.1: ZALICZONE ===")
else:
    print("\n=== WYNIK 3.1: DO WERYFIKACJI ===")
    if RAG_RETRIEVER_KEEP_INSTANCE:
        print("Uwaga: VAST_KEEP_INSTANCE=true — instancja nie została usunięta, więc sekcja nie może być w pełni zaliczona.")


# %% [markdown]
# ### 3.2 - Szkolenie modelu BART
# 

# %% [markdown]
# **Cel sekcji 3.2**
# 
# W tej sekcji realizujemy zadanie nr 2: dostrojenie `facebook/bart-base` na parach `pytanie → odpowiedź`, gdzie wejściem dla generatora jest pytanie uzupełnione o konteksty pobrane przez własny `RagRetriever` przygotowany w sekcji 3.1.
# 
# Pipeline jest celowo rozdzielony od właściwego `RagSequenceForGeneration` z sekcji 3.3:
# 
# 1. pobieramy z MinIO artefakty `RagRetriever` z sekcji 3.1,
# 2. ładujemy zapisany `datasets.Dataset` z kolumnami `title`, `text`, `wikipedia_id`, `embeddings` oraz indeks FAISS,
# 3. dla pytań z `train.jsonl` i `dev.jsonl` pobieramy top-k kontekstów przy użyciu DPR question encoder + `RagRetriever.retrieve`,
# 4. budujemy dataset seq2seq w formacie `source = pytanie + konteksty`, `target = odpowiedź`,
# 5. wykonujemy fine-tuning `facebook/bart-base`,
# 6. zapisujemy model, tokenizer, dataset pomocniczy, raport i logi do MinIO,
# 7. notebook waliduje wynik i usuwa instancję Vast.ai.
# 
# Efektem końcowym sekcji jest archiwum dostrojonego BART-a w MinIO. Ten artefakt będzie użyty w sekcji 3.3 jako generator dla `RagSequenceForGeneration`.
# 

# %%
# 3.2.1 Konfiguracja zadania 2: fine-tuning BART na kontekstach z własnego RagRetriever

import inspect
from tqdm.auto import tqdm

try:
    from minio import Minio
except Exception as e:
    6
    raise ImportError("Brak biblioteki 'minio'. Zainstaluj: pip install minio") from e


BART_TRAIN_SECTION_DIR = VAST_DIR / "section_3_2_bart_train"
BART_TRAIN_SECTION_DIR.mkdir(parents=True, exist_ok=True)

BART_TRAIN_SOURCE_BUNDLE_DIR = Path(
    env_str("BART_TRAIN_SOURCE_BUNDLE_DIR", str(BUNDLE_DIR))
).expanduser().resolve()

BART_TRAIN_SOURCE_TRAIN = BART_TRAIN_SOURCE_BUNDLE_DIR / "train.jsonl"
BART_TRAIN_SOURCE_DEV = BART_TRAIN_SOURCE_BUNDLE_DIR / "dev.jsonl"
BART_TRAIN_SOURCE_TEST = BART_TRAIN_SOURCE_BUNDLE_DIR / "test.jsonl"
BART_TRAIN_SOURCE_STATS = BART_TRAIN_SOURCE_BUNDLE_DIR / "statistics.json"

assert BART_TRAIN_SOURCE_TRAIN.exists(), f"Brak pliku train.jsonl: {BART_TRAIN_SOURCE_TRAIN}"
assert BART_TRAIN_SOURCE_DEV.exists(), f"Brak pliku dev.jsonl: {BART_TRAIN_SOURCE_DEV}"

BART_TRAIN_RETRIEVER_SUMMARY_PATH = Path(
    globals().get("RAG_RETRIEVER_SUMMARY_PATH", ARTIFACTS_DIR / "section_3_1_summary.json")
)
BART_TRAIN_RETRIEVER_CFG_PATH = Path(
    globals().get("RAG_RETRIEVER_CFG_PATH", ARTIFACTS_DIR / "section_3_1_rag_retriever_config.json")
)
BART_TRAIN_RETRIEVER_VALIDATION_PATH = Path(
    globals().get("RAG_RETRIEVER_REMOTE_VALIDATION_PATH", ARTIFACTS_DIR / "section_3_1_rag_retriever_remote_validation.json")
)

BART_TRAIN_RETRIEVER_SUMMARY = load_json_if_exists(BART_TRAIN_RETRIEVER_SUMMARY_PATH) or {}
BART_TRAIN_RETRIEVER_CFG = load_json_if_exists(BART_TRAIN_RETRIEVER_CFG_PATH) or {}
BART_TRAIN_RETRIEVER_VALIDATION = load_json_if_exists(BART_TRAIN_RETRIEVER_VALIDATION_PATH) or {}

assert BART_TRAIN_RETRIEVER_SUMMARY.get("passed") is True, (
    "Sekcja 3.2 wymaga poprawnie zakończonej sekcji 3.1, ponieważ korzysta z przygotowanego RagRetriever. "
    f"Sprawdź: {BART_TRAIN_RETRIEVER_SUMMARY_PATH}"
)

BART_TRAIN_RETRIEVER_ARCHIVE_OBJECT = env_str(
    "BART_TRAIN_RETRIEVER_ARCHIVE_OBJECT",
    (
        ((BART_TRAIN_RETRIEVER_CFG.get("minio_objects") or {}).get("archive"))
        or ((BART_TRAIN_RETRIEVER_SUMMARY.get("minio_objects") or {}).get("archive"))
        or ""
    ),
)
assert BART_TRAIN_RETRIEVER_ARCHIVE_OBJECT, (
    "Nie udało się ustalić obiektu MinIO z archiwum RagRetriever z sekcji 3.1. "
    f"Sprawdź: {BART_TRAIN_RETRIEVER_CFG_PATH}"
)

BART_TRAIN_TOKEN = env_str("BART_TRAIN_TOKEN", f"BARTTRAIN_OK_{uuid.uuid4().hex[:12]}")
BART_TRAIN_INSTANCE_LABEL = env_str(
    "VAST_INSTANCE_LABEL_3_2",
    f"{CONFIG['vast']['instance_label']}-bart-train",
)
BART_TRAIN_KEEP_INSTANCE = env_bool("VAST_KEEP_INSTANCE", False)
BART_TRAIN_DISK_GB = env_int("VAST_SECTION_3_2_DISK_GB", max(120, int(CONFIG["vast"]["disk_gb"])))

BART_TRAIN_MODEL_ID = env_str(
    "BART_TRAIN_MODEL_ID",
    str(CONFIG["models"].get("bart_base") or CONFIG["models"].get("bart") or "facebook/bart-base"),
)
BART_TRAIN_DPR_QUESTION_MODEL = env_str(
    "BART_TRAIN_DPR_QUESTION_MODEL",
    str(CONFIG["models"].get("dpr_question") or "facebook/dpr-question_encoder-single-nq-base"),
)
BART_TRAIN_RAG_RETRIEVER_BASE_MODEL = env_str("BART_TRAIN_RAG_RETRIEVER_BASE_MODEL", "facebook/rag-sequence-nq")

BART_TRAIN_N_DOCS = env_int(
    "BART_TRAIN_N_DOCS",
    int(CONFIG["training"]["bart"].get("retrieved_contexts_per_question") or CONFIG["retriever"].get("n_docs") or 5),
)
BART_TRAIN_QUERY_BATCH_SIZE = env_int("BART_TRAIN_QUERY_BATCH_SIZE", int(CONFIG["retriever"].get("question_batch_size") or 16))
BART_TRAIN_MAX_QUERY_LENGTH = env_int("BART_TRAIN_MAX_QUERY_LENGTH", int(CONFIG["retriever"].get("max_query_length") or 128))
BART_TRAIN_MAX_SOURCE_LENGTH = env_int("BART_TRAIN_MAX_SOURCE_LENGTH", int(CONFIG["training"]["bart"].get("max_source_length") or 512))
BART_TRAIN_MAX_TARGET_LENGTH = env_int("BART_TRAIN_MAX_TARGET_LENGTH", int(CONFIG["training"]["bart"].get("max_target_length") or 64))

BART_TRAIN_EPOCHS = env_float("BART_TRAIN_EPOCHS", float(CONFIG["training"]["bart"].get("epochs") or 1.0))
BART_TRAIN_LR = env_float("BART_TRAIN_LR", float(CONFIG["training"]["bart"].get("learning_rate") or 5e-5))
BART_TRAIN_WARMUP_RATIO = env_float("BART_TRAIN_WARMUP_RATIO", float(CONFIG["training"]["bart"].get("warmup_ratio") or 0.1))
BART_TRAIN_WEIGHT_DECAY = env_float("BART_TRAIN_WEIGHT_DECAY", 0.01)
BART_TRAIN_PER_DEVICE_TRAIN_BATCH_SIZE = env_int("BART_TRAIN_PER_DEVICE_TRAIN_BATCH_SIZE", int(CONFIG["training"]["bart"].get("batch_size") or 4))
BART_TRAIN_PER_DEVICE_EVAL_BATCH_SIZE = env_int("BART_TRAIN_PER_DEVICE_EVAL_BATCH_SIZE", int(CONFIG["training"]["bart"].get("batch_size") or 4))
BART_TRAIN_GRAD_ACCUM = env_int("BART_TRAIN_GRAD_ACCUM", 4)
BART_TRAIN_SEED = env_int("BART_TRAIN_SEED", SEED)
BART_TRAIN_FP16 = env_bool("BART_TRAIN_FP16", False)
BART_TRAIN_BF16 = env_bool("BART_TRAIN_BF16", True)
BART_TRAIN_SAVE_STEPS = env_int("BART_TRAIN_SAVE_STEPS", 1000)
BART_TRAIN_EVAL_STEPS = env_int("BART_TRAIN_EVAL_STEPS", 1000)
BART_TRAIN_LOGGING_STEPS = env_int("BART_TRAIN_LOGGING_STEPS", 50)
BART_TRAIN_SAVE_TOTAL_LIMIT = env_int("BART_TRAIN_SAVE_TOTAL_LIMIT", 2)
BART_TRAIN_MAX_TRAIN_SAMPLES = env_int("BART_TRAIN_MAX_TRAIN_SAMPLES", 0)
BART_TRAIN_MAX_DEV_SAMPLES = env_int("BART_TRAIN_MAX_DEV_SAMPLES", 0)

BART_TRAIN_RESULT_REMOTE_PATH = env_str("BART_TRAIN_RESULT_REMOTE_PATH", "/workspace/bart_train_result.json")
BART_TRAIN_STATUS_REMOTE_PATH = env_str("BART_TRAIN_STATUS_REMOTE_PATH", "/workspace/bart_train_status.txt")

BART_TRAIN_FETCH_DIR = ARTIFACTS_DIR / "bart_train_fetch"
BART_TRAIN_FETCH_DIR.mkdir(parents=True, exist_ok=True)
BART_TRAIN_RESULT_LOCAL_PATH = BART_TRAIN_FETCH_DIR / f"{BART_TRAIN_TOKEN}__{Path(BART_TRAIN_RESULT_REMOTE_PATH).name}"

BART_TRAIN_CFG_PATH = ARTIFACTS_DIR / "section_3_2_bart_train_config.json"
BART_TRAIN_INPUT_SYNC_PATH = ARTIFACTS_DIR / "section_3_2_bart_train_input_sync.json"
BART_TRAIN_IMAGE_BUILD_PATH = ARTIFACTS_DIR / "section_3_2_bart_train_image_build.json"
BART_TRAIN_OFFER_SEARCH_PATH = ARTIFACTS_DIR / "section_3_2_bart_train_offer_search.json"
BART_TRAIN_INSTANCE_CREATE_PATH = ARTIFACTS_DIR / "section_3_2_bart_train_instance_create.json"
BART_TRAIN_REMOTE_VALIDATION_PATH = ARTIFACTS_DIR / "section_3_2_bart_train_remote_validation.json"
BART_TRAIN_CLEANUP_PATH = ARTIFACTS_DIR / "section_3_2_bart_train_cleanup.json"
BART_TRAIN_SUMMARY_PATH = ARTIFACTS_DIR / "section_3_2_summary.json"
BART_TRAIN_LOGS_PATH = ARTIFACTS_DIR / "section_3_2_bart_train_logs.txt"
BART_TRAIN_CLI_HELPER_PATH = SCRIPTS_DIR / "section_3_2_bart_train_manual_cli.sh"

BART_TRAIN_BUILD_LOG_PATH = ARTIFACTS_DIR / "section_3_2_bart_train_docker_build.log"
BART_TRAIN_TAG_LOG_PATH = ARTIFACTS_DIR / "section_3_2_bart_train_docker_tag.log"
BART_TRAIN_PUSH_LOG_PATH = ARTIFACTS_DIR / "section_3_2_bart_train_docker_push.log"

BART_TRAIN_MINIO_BUCKET = env_str("BART_TRAIN_MINIO_BUCKET", CONFIG["minio"]["bucket"])
BART_TRAIN_MINIO_INPUT_PREFIX = env_str(
    "BART_TRAIN_MINIO_INPUT_PREFIX",
    f"section-3-2/input/{BART_TRAIN_SOURCE_BUNDLE_DIR.name}",
).strip("/")
BART_TRAIN_MINIO_OUTPUT_PREFIX = env_str(
    "BART_TRAIN_MINIO_OUTPUT_PREFIX",
    f"section-3-2/output/{BART_TRAIN_TOKEN}",
).strip("/")

BART_TRAIN_IMAGE_LOCAL = env_str(
    "DOCKER_IMAGE_BART_TRAIN",
    CONFIG["docker"]["images"].get("bart_train") or "rag-bart-train:latest",
)
BART_TRAIN_IMAGE_REMOTE_CONFIGURED = env_str(
    "DOCKER_IMAGE_BART_TRAIN_REMOTE",
    CONFIG["docker"]["remote_images"].get("bart_train") or "",
).strip()

docker_username = detect_dockerhub_username()
local_repo, local_tag = split_repo_tag(BART_TRAIN_IMAGE_LOCAL)
local_repo_name = local_repo.split("/")[-1]

if BART_TRAIN_IMAGE_REMOTE_CONFIGURED:
    BART_TRAIN_TEST_IMAGE = BART_TRAIN_IMAGE_REMOTE_CONFIGURED
elif docker_username:
    BART_TRAIN_TEST_IMAGE = f"{docker_username}/{local_repo_name}:{local_tag}"
else:
    BART_TRAIN_TEST_IMAGE = ""

BART_TRAIN_REPORT_OBJECT_NAME = f"{BART_TRAIN_MINIO_OUTPUT_PREFIX}/reports/bart_train_result.json"
BART_TRAIN_MODEL_ARCHIVE_OBJECT_NAME = f"{BART_TRAIN_MINIO_OUTPUT_PREFIX}/model/bart_finetuned_model.tar.gz"
BART_TRAIN_TRAIN_DATASET_OBJECT_NAME = f"{BART_TRAIN_MINIO_OUTPUT_PREFIX}/datasets/train.retrieved.jsonl"
BART_TRAIN_DEV_DATASET_OBJECT_NAME = f"{BART_TRAIN_MINIO_OUTPUT_PREFIX}/datasets/dev.retrieved.jsonl"
BART_TRAIN_LOG_OBJECT_NAME = f"{BART_TRAIN_MINIO_OUTPUT_PREFIX}/logs/bart_train.log"
BART_TRAIN_STATUS_FINISHED_OBJECT_NAME = f"{BART_TRAIN_MINIO_OUTPUT_PREFIX}/status/finished.json"
BART_TRAIN_STATUS_ERROR_OBJECT_NAME = f"{BART_TRAIN_MINIO_OUTPUT_PREFIX}/status/error.json"

print("BART_TRAIN_SOURCE_BUNDLE_DIR:", BART_TRAIN_SOURCE_BUNDLE_DIR)
print("BART_TRAIN_RETRIEVER_ARCHIVE_OBJECT:", BART_TRAIN_RETRIEVER_ARCHIVE_OBJECT)
print("BART_TRAIN_MODEL_ID:", BART_TRAIN_MODEL_ID)
print("BART_TRAIN_DPR_QUESTION_MODEL:", BART_TRAIN_DPR_QUESTION_MODEL)
print("BART_TRAIN_N_DOCS:", BART_TRAIN_N_DOCS)
print("BART_TRAIN_TEST_IMAGE:", BART_TRAIN_TEST_IMAGE or "<brak zdalnego obrazu>")
print("BART_TRAIN_MINIO_INPUT:", f"{BART_TRAIN_MINIO_BUCKET}/{BART_TRAIN_MINIO_INPUT_PREFIX}")
print("BART_TRAIN_MINIO_OUTPUT:", f"{BART_TRAIN_MINIO_BUCKET}/{BART_TRAIN_MINIO_OUTPUT_PREFIX}")


# %%
# 3.2.2 Przygotowanie wejścia w MinIO oraz obrazu Docker dla fine-tuningu BART

bart_train_retrieved_py = r'''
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
'''

bart_train_dockerfile_text = textwrap.dedent(
    f'''
    FROM {CONFIG["docker"]["base_image"]}

    ENV DEBIAN_FRONTEND=noninteractive
    ENV PYTHONUNBUFFERED=1
    ENV TRANSFORMERS_NO_ADVISORY_WARNINGS=1
    ENV HF_HOME=/workspace/.cache/huggingface
    ENV PIP_DISABLE_PIP_VERSION_CHECK=1
    ENV VIRTUAL_ENV=/opt/venv
    ENV PATH=/opt/venv/bin:/usr/local/cuda/bin:$PATH
    ENV TOKENIZERS_PARALLELISM=false

    RUN apt-get update && apt-get install -y --no-install-recommends \
        bash \
        ca-certificates \
        curl \
        git \
        openssh-client \
        openssh-server \
        procps \
        python3 \
        python3-pip \
        python3-venv \
        tmux \
        && rm -rf /var/lib/apt/lists/*

    RUN python3 -m venv "$VIRTUAL_ENV" && \
        "$VIRTUAL_ENV/bin/python" -m pip install --no-cache-dir --upgrade pip setuptools wheel

    RUN "$VIRTUAL_ENV/bin/python" -m pip install --no-cache-dir \
        --index-url https://download.pytorch.org/whl/{CONFIG["docker"]["torch_channel"]} \
        --extra-index-url https://pypi.org/simple \
        torch=={CONFIG["docker"]["torch_version"]}

    RUN "$VIRTUAL_ENV/bin/python" -m pip install --no-cache-dir \
        faiss-cpu \
        minio \
        datasets \
        transformers \
        sentencepiece \
        accelerate \
        tqdm \
        numpy \
        pyarrow

    RUN "$VIRTUAL_ENV/bin/python" - <<'PY'
    import torch
    print("torch.__version__ =", torch.__version__)
    print("torch.version.cuda =", getattr(torch.version, "cuda", None))
    print("torch.cuda.is_available() at build time =", torch.cuda.is_available())
    PY

    WORKDIR /app
    COPY bart_train_retrieved.py /app/bart_train_retrieved.py
    CMD ["python", "/app/bart_train_retrieved.py"]
    '''
).strip() + "\n"

bart_train_dockerignore_text = textwrap.dedent(
    '''
    __pycache__/
    *.pyc
    *.pyo
    *.pyd
    .pytest_cache/
    .ipynb_checkpoints/
    '''
).strip() + "\n"

write_text(DOCKER_BART_TRAIN_DIR / "Dockerfile", bart_train_dockerfile_text)
write_text(DOCKER_BART_TRAIN_DIR / "bart_train_retrieved.py", bart_train_retrieved_py)
write_text(DOCKER_BART_TRAIN_DIR / ".dockerignore", bart_train_dockerignore_text)

BART_TRAIN_CONTEXT_ARCHIVE = ARTIFACTS_DIR / "section_3_2_bart_train_context.tar.gz"
with tarfile.open(BART_TRAIN_CONTEXT_ARCHIVE, "w:gz") as tf:
    for rel_name in ["Dockerfile", "bart_train_retrieved.py", ".dockerignore"]:
        tf.add(DOCKER_BART_TRAIN_DIR / rel_name, arcname=rel_name)

BART_TRAIN_ONSTART_ENV = {
    "BART_TRAIN_TOKEN": str(BART_TRAIN_TOKEN),
    "INSTANCE_LABEL": str(BART_TRAIN_INSTANCE_LABEL),
    "CONTAINER_IMAGE": str(BART_TRAIN_TEST_IMAGE),
    "RESULT_PATH": str(BART_TRAIN_RESULT_REMOTE_PATH),
    "STATUS_PATH": str(BART_TRAIN_STATUS_REMOTE_PATH),
    "MINIO_ENDPOINT": f"{CONFIG['minio']['public_host']}:{CONFIG['minio']['api_port']}",
    "MINIO_ACCESS_KEY": str(CONFIG["minio"]["access_key"]),
    "MINIO_SECRET_KEY": str(CONFIG["minio"]["secret_key"]),
    "MINIO_BUCKET": str(BART_TRAIN_MINIO_BUCKET),
    "MINIO_INPUT_PREFIX": str(BART_TRAIN_MINIO_INPUT_PREFIX),
    "MINIO_OUTPUT_PREFIX": str(BART_TRAIN_MINIO_OUTPUT_PREFIX),
    "RETRIEVER_ARCHIVE_OBJECT": str(BART_TRAIN_RETRIEVER_ARCHIVE_OBJECT),
    "BART_MODEL_ID": str(BART_TRAIN_MODEL_ID),
    "DPR_QUESTION_MODEL": str(BART_TRAIN_DPR_QUESTION_MODEL),
    "RAG_RETRIEVER_BASE_MODEL": str(BART_TRAIN_RAG_RETRIEVER_BASE_MODEL),
    "BART_TRAIN_N_DOCS": str(BART_TRAIN_N_DOCS),
    "BART_TRAIN_QUERY_BATCH_SIZE": str(BART_TRAIN_QUERY_BATCH_SIZE),
    "BART_TRAIN_MAX_QUERY_LENGTH": str(BART_TRAIN_MAX_QUERY_LENGTH),
    "BART_TRAIN_MAX_SOURCE_LENGTH": str(BART_TRAIN_MAX_SOURCE_LENGTH),
    "BART_TRAIN_MAX_TARGET_LENGTH": str(BART_TRAIN_MAX_TARGET_LENGTH),
    "BART_TRAIN_MAX_TRAIN_SAMPLES": str(BART_TRAIN_MAX_TRAIN_SAMPLES),
    "BART_TRAIN_MAX_DEV_SAMPLES": str(BART_TRAIN_MAX_DEV_SAMPLES),
    "BART_TRAIN_EPOCHS": str(BART_TRAIN_EPOCHS),
    "BART_TRAIN_LR": str(BART_TRAIN_LR),
    "BART_TRAIN_WARMUP_RATIO": str(BART_TRAIN_WARMUP_RATIO),
    "BART_TRAIN_WEIGHT_DECAY": str(BART_TRAIN_WEIGHT_DECAY),
    "BART_TRAIN_PER_DEVICE_TRAIN_BATCH_SIZE": str(BART_TRAIN_PER_DEVICE_TRAIN_BATCH_SIZE),
    "BART_TRAIN_PER_DEVICE_EVAL_BATCH_SIZE": str(BART_TRAIN_PER_DEVICE_EVAL_BATCH_SIZE),
    "BART_TRAIN_GRAD_ACCUM": str(BART_TRAIN_GRAD_ACCUM),
    "BART_TRAIN_SEED": str(BART_TRAIN_SEED),
    "BART_TRAIN_FP16": str(BART_TRAIN_FP16).lower(),
    "BART_TRAIN_BF16": str(BART_TRAIN_BF16).lower(),
    "BART_TRAIN_SAVE_STEPS": str(BART_TRAIN_SAVE_STEPS),
    "BART_TRAIN_EVAL_STEPS": str(BART_TRAIN_EVAL_STEPS),
    "BART_TRAIN_LOGGING_STEPS": str(BART_TRAIN_LOGGING_STEPS),
    "BART_TRAIN_SAVE_TOTAL_LIMIT": str(BART_TRAIN_SAVE_TOTAL_LIMIT),
}


def build_bart_train_onstart_cmd() -> str:
    return "\n".join(
        [
            "set -euo pipefail",
            "mkdir -p /workspace",
            "touch ~/.no_auto_tmux",
            "echo '[BART-TRAIN onstart] started at '$(date -u +'%Y-%m-%dT%H:%M:%SZ') | tee -a /workspace/onstart.bart_train.log",
            "python /app/bart_train_retrieved.py 2>&1 | tee -a /workspace/onstart.bart_train.log",
            "rc=${PIPESTATUS[0]}",
            "echo '[BART-TRAIN onstart] finished with rc='${rc} | tee -a /workspace/onstart.bart_train.log",
            "sync",
            "exit ${rc}",
        ]
    )


BART_TRAIN_ONSTART_CMD = build_bart_train_onstart_cmd()

bart_train_helper_script = textwrap.dedent(
    f'''#!/usr/bin/env bash
    set -euo pipefail

    IMAGE_LOCAL={shlex.quote(BART_TRAIN_IMAGE_LOCAL)}
    IMAGE_REMOTE="${{1:-{BART_TRAIN_TEST_IMAGE}}}"
    CTX_DIR={shlex.quote(str(DOCKER_BART_TRAIN_DIR))}

    docker build --progress=plain -t "$IMAGE_LOCAL" "$CTX_DIR"
    docker tag "$IMAGE_LOCAL" "$IMAGE_REMOTE"
    docker push "$IMAGE_REMOTE"
    '''
)
write_text(BART_TRAIN_CLI_HELPER_PATH, bart_train_helper_script)
make_executable(BART_TRAIN_CLI_HELPER_PATH)

minio_client = minio_client_local()
if not minio_client.bucket_exists(BART_TRAIN_MINIO_BUCKET):
    minio_client.make_bucket(BART_TRAIN_MINIO_BUCKET)

bart_train_input_sync = {
    "bucket": BART_TRAIN_MINIO_BUCKET,
    "input_prefix": BART_TRAIN_MINIO_INPUT_PREFIX,
    "source_bundle_dir": str(BART_TRAIN_SOURCE_BUNDLE_DIR),
    "uploads": [],
    "retriever_archive_object": BART_TRAIN_RETRIEVER_ARCHIVE_OBJECT,
    "retriever_archive_stat": minio_stat_safe(minio_client, BART_TRAIN_MINIO_BUCKET, BART_TRAIN_RETRIEVER_ARCHIVE_OBJECT),
}

with tqdm(total=7, desc="3.2 prepare/build", unit="step") as pbar:
    bart_train_input_sync["uploads"].append(
        minio_upload_file(
            minio_client,
            BART_TRAIN_MINIO_BUCKET,
            f"{BART_TRAIN_MINIO_INPUT_PREFIX}/train.jsonl",
            BART_TRAIN_SOURCE_TRAIN,
            content_type="application/json",
        )
    )
    pbar.update(1)

    bart_train_input_sync["uploads"].append(
        minio_upload_file(
            minio_client,
            BART_TRAIN_MINIO_BUCKET,
            f"{BART_TRAIN_MINIO_INPUT_PREFIX}/dev.jsonl",
            BART_TRAIN_SOURCE_DEV,
            content_type="application/json",
        )
    )
    pbar.update(1)

    if BART_TRAIN_SOURCE_TEST.exists():
        bart_train_input_sync["uploads"].append(
            minio_upload_file(
                minio_client,
                BART_TRAIN_MINIO_BUCKET,
                f"{BART_TRAIN_MINIO_INPUT_PREFIX}/test.jsonl",
                BART_TRAIN_SOURCE_TEST,
                content_type="application/json",
            )
        )
    pbar.update(1)

    if BART_TRAIN_SOURCE_STATS.exists():
        bart_train_input_sync["uploads"].append(
            minio_upload_file(
                minio_client,
                BART_TRAIN_MINIO_BUCKET,
                f"{BART_TRAIN_MINIO_INPUT_PREFIX}/statistics.json",
                BART_TRAIN_SOURCE_STATS,
                content_type="application/json",
            )
        )
    pbar.update(1)

    write_json(BART_TRAIN_INPUT_SYNC_PATH, bart_train_input_sync)
    pbar.update(1)

    bart_train_image_build = {
        "docker_available": command_exists("docker"),
        "local_tag": BART_TRAIN_IMAGE_LOCAL,
        "remote_image": BART_TRAIN_TEST_IMAGE,
        "remote_image_ref_ok": docker_image_ref_looks_remote(BART_TRAIN_TEST_IMAGE),
        "context_dir": str(DOCKER_BART_TRAIN_DIR),
        "context_archive": str(BART_TRAIN_CONTEXT_ARCHIVE),
        "base_image": CONFIG["docker"]["base_image"],
        "torch_version": CONFIG["docker"]["torch_version"],
        "torch_channel": CONFIG["docker"]["torch_channel"],
        "build": None,
        "tag": None,
        "push": None,
        "build_ok": False,
        "push_ok": False,
        "build_log_path": str(BART_TRAIN_BUILD_LOG_PATH),
        "tag_log_path": str(BART_TRAIN_TAG_LOG_PATH),
        "push_log_path": str(BART_TRAIN_PUSH_LOG_PATH),
        "error": None,
    }

    if not bart_train_image_build["docker_available"]:
        bart_train_image_build["error"] = "Brak polecenia docker w PATH."
        pbar.update(2)
    elif not bart_train_image_build["remote_image_ref_ok"]:
        bart_train_image_build["error"] = (
            "Nie ustalono poprawnego zdalnego tagu obrazu. "
            "Ustaw DOCKER_IMAGE_BART_TRAIN_REMOTE albo DOCKERHUB_USERNAME / DOCKER_IMAGE_NAMESPACE."
        )
        pbar.update(2)
    else:
        build_res = run_streaming_external(
            ["docker", "build", "--progress=plain", "-t", BART_TRAIN_IMAGE_LOCAL, str(DOCKER_BART_TRAIN_DIR)],
            log_path=BART_TRAIN_BUILD_LOG_PATH,
            timeout=7200,
        )
        bart_train_image_build["build"] = build_res
        bart_train_image_build["build_ok"] = build_res["returncode"] == 0
        pbar.update(1)

        if bart_train_image_build["build_ok"]:
            tag_res = run_streaming_external(
                ["docker", "tag", BART_TRAIN_IMAGE_LOCAL, BART_TRAIN_TEST_IMAGE],
                log_path=BART_TRAIN_TAG_LOG_PATH,
                timeout=300,
            )
            bart_train_image_build["tag"] = tag_res

            if tag_res["returncode"] == 0:
                push_res = run_streaming_external(
                    ["docker", "push", BART_TRAIN_TEST_IMAGE],
                    log_path=BART_TRAIN_PUSH_LOG_PATH,
                    timeout=10800,
                )
                bart_train_image_build["push"] = push_res
                bart_train_image_build["push_ok"] = push_res["returncode"] == 0
        pbar.update(1)

write_json(BART_TRAIN_IMAGE_BUILD_PATH, bart_train_image_build)

bart_train_cfg = {
    "task": "3.2",
    "goal": "fine-tune-facebook-bart-base-on-questions-answers-and-rag-retrieved-contexts",
    "bundle_dir": str(BART_TRAIN_SOURCE_BUNDLE_DIR),
    "retriever_dependency": {
        "summary_path": str(BART_TRAIN_RETRIEVER_SUMMARY_PATH),
        "config_path": str(BART_TRAIN_RETRIEVER_CFG_PATH),
        "validation_path": str(BART_TRAIN_RETRIEVER_VALIDATION_PATH),
        "archive_object": BART_TRAIN_RETRIEVER_ARCHIVE_OBJECT,
        "summary_passed": BART_TRAIN_RETRIEVER_SUMMARY.get("passed"),
    },
    "models": {
        "bart_base": BART_TRAIN_MODEL_ID,
        "dpr_question": BART_TRAIN_DPR_QUESTION_MODEL,
        "rag_retriever_base": BART_TRAIN_RAG_RETRIEVER_BASE_MODEL,
    },
    "retrieval_for_training": {
        "n_docs": BART_TRAIN_N_DOCS,
        "query_batch_size": BART_TRAIN_QUERY_BATCH_SIZE,
        "max_query_length": BART_TRAIN_MAX_QUERY_LENGTH,
    },
    "training": {
        "epochs": BART_TRAIN_EPOCHS,
        "learning_rate": BART_TRAIN_LR,
        "warmup_ratio": BART_TRAIN_WARMUP_RATIO,
        "weight_decay": BART_TRAIN_WEIGHT_DECAY,
        "per_device_train_batch_size": BART_TRAIN_PER_DEVICE_TRAIN_BATCH_SIZE,
        "per_device_eval_batch_size": BART_TRAIN_PER_DEVICE_EVAL_BATCH_SIZE,
        "grad_accum": BART_TRAIN_GRAD_ACCUM,
        "seed": BART_TRAIN_SEED,
        "fp16": BART_TRAIN_FP16,
        "bf16": BART_TRAIN_BF16,
        "max_source_length": BART_TRAIN_MAX_SOURCE_LENGTH,
        "max_target_length": BART_TRAIN_MAX_TARGET_LENGTH,
        "max_train_samples": BART_TRAIN_MAX_TRAIN_SAMPLES,
        "max_dev_samples": BART_TRAIN_MAX_DEV_SAMPLES,
    },
    "vast": {
        "instance_label": BART_TRAIN_INSTANCE_LABEL,
        "disk_gb": BART_TRAIN_DISK_GB,
        "keep_instance": BART_TRAIN_KEEP_INSTANCE,
        "selection_goal": CONFIG["vast"]["selection_goal"],
        "target_gpu_regex": CONFIG["vast"]["target_gpu_regex"],
        "min_upload_mbps": CONFIG["vast"]["min_internet_up_mbps"],
        "min_download_mbps": CONFIG["vast"]["min_internet_down_mbps"],
    },
    "image": {
        "local": BART_TRAIN_IMAGE_LOCAL,
        "remote": BART_TRAIN_TEST_IMAGE,
    },
    "minio": {
        "bucket": BART_TRAIN_MINIO_BUCKET,
        "input_prefix": BART_TRAIN_MINIO_INPUT_PREFIX,
        "output_prefix": BART_TRAIN_MINIO_OUTPUT_PREFIX,
        "endpoint_public": f"{CONFIG['minio']['public_host']}:{CONFIG['minio']['api_port']}",
        "access_key_masked": mask_secret(CONFIG["minio"]["access_key"]),
        "secret_key_masked": mask_secret(CONFIG["minio"]["secret_key"]),
    },
    "minio_objects": {
        "report": BART_TRAIN_REPORT_OBJECT_NAME,
        "model_archive": BART_TRAIN_MODEL_ARCHIVE_OBJECT_NAME,
        "train_dataset": BART_TRAIN_TRAIN_DATASET_OBJECT_NAME,
        "dev_dataset": BART_TRAIN_DEV_DATASET_OBJECT_NAME,
        "logs": BART_TRAIN_LOG_OBJECT_NAME,
        "status_finished": BART_TRAIN_STATUS_FINISHED_OBJECT_NAME,
        "status_error": BART_TRAIN_STATUS_ERROR_OBJECT_NAME,
    },
    "artifacts": {
        "config": str(BART_TRAIN_CFG_PATH),
        "input_sync": str(BART_TRAIN_INPUT_SYNC_PATH),
        "image_build": str(BART_TRAIN_IMAGE_BUILD_PATH),
        "context_archive": str(BART_TRAIN_CONTEXT_ARCHIVE),
        "helper_script": str(BART_TRAIN_CLI_HELPER_PATH),
        "result_json_local": str(BART_TRAIN_RESULT_LOCAL_PATH),
        "summary": str(BART_TRAIN_SUMMARY_PATH),
    },
}
write_json(BART_TRAIN_CFG_PATH, bart_train_cfg)

print("=== section_3_2_bart_train_config ===")
print(json.dumps(bart_train_cfg, ensure_ascii=False, indent=2))
print("\n=== section_3_2_bart_train_input_sync ===")
print(json.dumps(bart_train_input_sync, ensure_ascii=False, indent=2))
print("\n=== section_3_2_bart_train_image_build ===")
print(json.dumps(bart_train_image_build, ensure_ascii=False, indent=2))

if bart_train_image_build.get("push_ok"):
    print("\n[OK] Obraz do fine-tuningu BART został zbudowany i wypchnięty do rejestru.")
else:
    print("\n[INFO] Obraz nie jest jeszcze gotowy. Sprawdź logi Docker build/tag/push.")


# %%
# 3.2.3 Wybór oferty RTX 5090 i uruchomienie fine-tuningu BART na Vast.ai

bart_train_image_build = load_json_if_exists(BART_TRAIN_IMAGE_BUILD_PATH) or {}
bart_train_input_sync = load_json_if_exists(BART_TRAIN_INPUT_SYNC_PATH) or {}

bart_train_offer_search = {
    "search_ok": False,
    "selected_offer": None,
    "candidate_offers": [],
    "raw": None,
    "error": None,
}

bart_train_instance_create = {
    "instance_id": None,
    "create_ok": False,
    "label": BART_TRAIN_INSTANCE_LABEL,
    "image": BART_TRAIN_TEST_IMAGE,
    "remote_result_path": BART_TRAIN_RESULT_REMOTE_PATH,
    "remote_status_path": BART_TRAIN_STATUS_REMOTE_PATH,
    "create_attempts": [],
    "create_error": None,
}

api_probe_3_2 = vast_api_request("GET", "/users/current/", timeout=60)

if not api_probe_3_2.get("ok"):
    bart_train_instance_create["create_error"] = (
        "Brak poprawnej autoryzacji do API Vast.ai. Sprawdź zmienną VAST_API_KEY."
    )
elif not docker_image_ref_looks_remote(BART_TRAIN_TEST_IMAGE):
    bart_train_instance_create["create_error"] = (
        "Obraz docelowy nie wygląda jak zdalny ref. "
        "Ustaw DOCKER_IMAGE_BART_TRAIN_REMOTE albo DOCKERHUB_USERNAME / DOCKER_IMAGE_NAMESPACE."
    )
elif not bart_train_image_build.get("build_ok"):
    bart_train_instance_create["create_error"] = (
        f"Obraz Docker dla sekcji 3.2 nie został poprawnie zbudowany. Sprawdź: {BART_TRAIN_IMAGE_BUILD_PATH}"
    )
elif not bart_train_image_build.get("push_ok"):
    bart_train_instance_create["create_error"] = (
        f"Obraz Docker dla sekcji 3.2 nie został wypchnięty do rejestru. Sprawdź: {BART_TRAIN_IMAGE_BUILD_PATH}"
    )
elif not bart_train_input_sync.get("uploads"):
    bart_train_instance_create["create_error"] = (
        f"Nie potwierdzono wysłania wejścia do MinIO. Sprawdź: {BART_TRAIN_INPUT_SYNC_PATH}"
    )
elif not (bart_train_input_sync.get("retriever_archive_stat") or {}).get("exists"):
    bart_train_instance_create["create_error"] = (
        "Nie potwierdzono obecności archiwum RagRetriever w MinIO. "
        f"Sprawdź: {BART_TRAIN_INPUT_SYNC_PATH}"
    )
else:
    search_result = search_rtx5090_offers_for_notebook_5()
    bart_train_offer_search["raw"] = search_result
    bart_train_offer_search["candidate_offers"] = search_result.get("candidate_offers") or []
    bart_train_offer_search["selected_offer"] = search_result.get("selected_offer")
    bart_train_offer_search["search_ok"] = bool(search_result.get("selected_offer"))

    if not bart_train_offer_search["search_ok"]:
        bart_train_instance_create["create_error"] = (
            "Nie znaleziono kompatybilnej oferty Vast.ai: RTX 5090, upload/download >= 2000 Mbps, "
            "ranking według dlperf_per_dphtotal."
        )
    else:
        masked_env = {
            key: (
                mask_secret(value)
                if key in {"MINIO_ACCESS_KEY", "MINIO_SECRET_KEY"}
                else mask_secret(value, keep_start=10, keep_end=4)
                if key == "BART_TRAIN_TOKEN"
                else value
            )
            for key, value in BART_TRAIN_ONSTART_ENV.items()
        }

        for idx, offer in enumerate(
            tqdm(
                bart_train_offer_search["candidate_offers"][: int(CONFIG["vast"]["max_candidates_to_try"])],
                desc="3.2 create attempts",
                unit="offer",
            ),
            1,
        ):
            offer_id = safe_int(offer.get("id"))
            if offer_id is None:
                continue

            create_body = {
                "image": BART_TRAIN_TEST_IMAGE,
                "label": BART_TRAIN_INSTANCE_LABEL,
                "disk": BART_TRAIN_DISK_GB,
                "runtype": "ssh_direct",
                "target_state": "running",
                "cancel_unavail": True,
                "onstart": BART_TRAIN_ONSTART_CMD,
                "env": BART_TRAIN_ONSTART_ENV,
            }

            create_resp = vast_api_request("PUT", f"/asks/{offer_id}/", json_body=create_body, timeout=120)
            create_json = create_resp.get("json") or {}
            instance_id = safe_int(create_json.get("new_contract"))

            attempt = {
                "attempt_no": idx,
                "offer": offer,
                "create_body": {
                    **create_body,
                    "env": masked_env,
                },
                "response": {
                    "ok": create_resp.get("ok"),
                    "status_code": create_resp.get("status_code"),
                    "body_preview": (create_resp.get("text") or "")[:1200],
                    "json": sanitize_instance_create_json(create_json),
                },
                "instance_id": instance_id,
            }
            bart_train_instance_create["create_attempts"].append(attempt)

            if create_resp.get("ok") and create_json.get("success") is True and instance_id is not None:
                bart_train_instance_create["instance_id"] = int(instance_id)
                bart_train_instance_create["create_ok"] = True
                bart_train_instance_create["created_from_offer"] = offer
                break

        if not bart_train_instance_create["create_ok"] and bart_train_instance_create["create_error"] is None:
            bart_train_instance_create["create_error"] = (
                "Nie udało się utworzyć instancji z żadnej analizowanej kompatybilnej oferty."
            )

write_json(BART_TRAIN_OFFER_SEARCH_PATH, bart_train_offer_search)
write_json(BART_TRAIN_INSTANCE_CREATE_PATH, bart_train_instance_create)

print("=== section_3_2_bart_train_offer_search ===")
print(json.dumps(bart_train_offer_search, ensure_ascii=False, indent=2))
print("\n=== section_3_2_bart_train_instance_create ===")
print(json.dumps(bart_train_instance_create, ensure_ascii=False, indent=2))

if bart_train_instance_create["create_ok"]:
    print("\n[OK] Instancja Vast.ai dla sekcji 3.2 została utworzona.")
else:
    print("\n[INFO] Instancja Vast.ai dla sekcji 3.2 nie została utworzona.")


# %%
# 3.2.4 Odbiór artefaktów fine-tuningu BART z MinIO, walidacja i usunięcie instancji

minio_client = minio_client_local()


def wait_for_bart_train_terminal_signal_3_2(
    client: Minio,
    bucket_name: str,
    output_prefix: str,
    *,
    retries: int = 720,
    sleep_s: float = 10.0,
) -> Dict[str, Any]:
    finished_obj = f"{output_prefix}/status/finished.json"
    error_obj = f"{output_prefix}/status/error.json"
    report_obj = f"{output_prefix}/reports/bart_train_result.json"
    history: List[Dict[str, Any]] = []

    iterator = tqdm(range(1, retries + 1), desc="3.2 wait terminal signal", unit="poll")
    for attempt in iterator:
        snapshot = {
            "attempt": attempt,
            "finished_exists": False,
            "error_exists": False,
            "report_exists": False,
        }
        for key, object_name in [
            ("finished_exists", finished_obj),
            ("error_exists", error_obj),
            ("report_exists", report_obj),
        ]:
            try:
                stat = client.stat_object(bucket_name, object_name)
                snapshot[key] = True
                snapshot[f"{key}_size_bytes"] = int(getattr(stat, "size", 0))
            except Exception:
                pass

        history.append(snapshot)
        if snapshot["finished_exists"]:
            iterator.set_postfix(signal="finished", attempt=attempt)
            return {"ok": True, "signal": "finished", "attempt": attempt, "history": history}
        if snapshot["error_exists"]:
            iterator.set_postfix(signal="error", attempt=attempt)
            return {"ok": True, "signal": "error", "attempt": attempt, "history": history}

        iterator.set_postfix(signal="-", attempt=attempt)
        time.sleep(sleep_s)

    return {"ok": False, "signal": None, "attempt": retries, "history": history}


def minio_download_object_3_2(client: Minio, bucket_name: str, object_name: str, local_path: Path) -> Dict[str, Any]:
    local_path = Path(local_path)
    local_path.parent.mkdir(parents=True, exist_ok=True)
    client.fget_object(bucket_name, object_name, str(local_path))
    stat = client.stat_object(bucket_name, object_name)
    return {
        "ok": True,
        "bucket": bucket_name,
        "object_name": object_name,
        "local_path": str(local_path),
        "size_bytes": int(getattr(stat, "size", local_path.stat().st_size)),
        "etag": getattr(stat, "etag", None),
    }


def list_instances_3_2() -> Dict[str, Any]:
    resp = vast_api_request("GET", "/instances/", timeout=60)
    items = normalize_instances(resp.get("json"))
    return {
        "response_meta": {
            "ok": resp.get("ok"),
            "status_code": resp.get("status_code"),
            "body_preview": (resp.get("text") or "")[:1000],
        },
        "instances": items,
        "instances_summary": [summarize_instance(x) for x in items],
    }


def get_instance_details_3_2(instance_id: int) -> Dict[str, Any]:
    resp = vast_api_request("GET", f"/instances/{int(instance_id)}/", timeout=60)
    items = normalize_instances(resp.get("json"))
    inst = items[0] if items else {}
    if not inst:
        listing = list_instances_3_2()
        matches = [
            x for x in (listing.get("instances") or [])
            if safe_int(x.get("id")) == int(instance_id)
        ]
        if matches:
            inst = matches[0]
    return {
        "response_meta": {
            "ok": resp.get("ok"),
            "status_code": resp.get("status_code"),
            "body_preview": (resp.get("text") or "")[:1000],
        },
        "instance": inst,
        "instance_summary": summarize_instance(inst) if inst else {},
    }


def destroy_instance_3_2(instance_id: int) -> Dict[str, Any]:
    resp = vast_api_request("DELETE", f"/instances/{int(instance_id)}/", timeout=90)
    return {
        "ok": resp.get("ok"),
        "status_code": resp.get("status_code"),
        "body_preview": (resp.get("text") or "")[:1000],
        "json": resp.get("json"),
    }


def wait_for_instance_absent_3_2(instance_id: int, *, retries: int = 36, sleep_s: float = 5.0) -> Dict[str, Any]:
    history: List[Dict[str, Any]] = []
    for attempt in tqdm(range(1, retries + 1), desc="3.2 cleanup wait", unit="poll"):
        detail = get_instance_details_3_2(instance_id)
        listing = list_instances_3_2()
        listed_ids = {
            safe_int(x.get("id"))
            for x in (listing.get("instances") or [])
            if safe_int(x.get("id")) is not None
        }
        inst = detail.get("instance") or {}
        visible = int(instance_id) in listed_ids or bool(inst)
        row = {
            "attempt": attempt,
            "detail_status_code": detail.get("response_meta", {}).get("status_code"),
            "visible": visible,
            "actual_status": inst.get("actual_status"),
            "cur_state": inst.get("cur_state"),
        }
        history.append(row)
        if not visible or str(inst.get("actual_status") or "").lower() == "destroyed":
            return {"ok": True, "attempt": attempt, "history": history}
        time.sleep(sleep_s)
    return {"ok": False, "attempt": retries, "history": history}


try:
    if BART_TRAIN_RESULT_LOCAL_PATH.exists():
        BART_TRAIN_RESULT_LOCAL_PATH.unlink()
except Exception:
    pass

bart_train_remote_validation = {
    "instance_id": bart_train_instance_create.get("instance_id"),
    "bucket": BART_TRAIN_MINIO_BUCKET,
    "output_prefix": BART_TRAIN_MINIO_OUTPUT_PREFIX,
    "report_object_name": BART_TRAIN_REPORT_OBJECT_NAME,
    "model_archive_object_name": BART_TRAIN_MODEL_ARCHIVE_OBJECT_NAME,
    "local_result_path": str(BART_TRAIN_RESULT_LOCAL_PATH),
    "terminal_wait": None,
    "download_result": None,
    "result_file_present": False,
    "result_json_valid": False,
    "result_json": None,
    "validation": None,
    "bart_train_pipeline_ok": False,
    "skip_reason": None,
    "output_objects_stat": None,
    "output_prefix_listing": None,
}

instance_id = bart_train_instance_create.get("instance_id")

if instance_id is None:
    bart_train_remote_validation["skip_reason"] = (
        "Brak instance_id — poprzednia komórka nie utworzyła instancji, więc nie ma czego odbierać z Vast.ai."
    )
else:
    terminal_wait = wait_for_bart_train_terminal_signal_3_2(
        minio_client,
        BART_TRAIN_MINIO_BUCKET,
        BART_TRAIN_MINIO_OUTPUT_PREFIX,
        retries=env_int("BART_TRAIN_TERMINAL_RETRIES", 720),
        sleep_s=env_float("BART_TRAIN_TERMINAL_SLEEP_S", 10.0),
    )
    bart_train_remote_validation["terminal_wait"] = terminal_wait

    report_wait = wait_for_minio_object_3_1(
        minio_client,
        BART_TRAIN_MINIO_BUCKET,
        BART_TRAIN_REPORT_OBJECT_NAME,
        retries=env_int("BART_TRAIN_REPORT_RETRIES", 60),
        sleep_s=env_float("BART_TRAIN_REPORT_SLEEP_S", 10.0),
        desc="3.2 wait report",
    )
    bart_train_remote_validation["report_wait"] = report_wait

    if report_wait.get("ok"):
        bart_train_remote_validation["download_result"] = minio_download_object_3_2(
            minio_client,
            BART_TRAIN_MINIO_BUCKET,
            BART_TRAIN_REPORT_OBJECT_NAME,
            BART_TRAIN_RESULT_LOCAL_PATH,
        )

bart_train_remote_validation["output_objects_stat"] = {
    "report": minio_stat_safe(minio_client, BART_TRAIN_MINIO_BUCKET, BART_TRAIN_REPORT_OBJECT_NAME),
    "model_archive": minio_stat_safe(minio_client, BART_TRAIN_MINIO_BUCKET, BART_TRAIN_MODEL_ARCHIVE_OBJECT_NAME),
    "train_dataset": minio_stat_safe(minio_client, BART_TRAIN_MINIO_BUCKET, BART_TRAIN_TRAIN_DATASET_OBJECT_NAME),
    "dev_dataset": minio_stat_safe(minio_client, BART_TRAIN_MINIO_BUCKET, BART_TRAIN_DEV_DATASET_OBJECT_NAME),
    "logs": minio_stat_safe(minio_client, BART_TRAIN_MINIO_BUCKET, BART_TRAIN_LOG_OBJECT_NAME),
    "status_finished": minio_stat_safe(minio_client, BART_TRAIN_MINIO_BUCKET, BART_TRAIN_STATUS_FINISHED_OBJECT_NAME),
    "status_error": minio_stat_safe(minio_client, BART_TRAIN_MINIO_BUCKET, BART_TRAIN_STATUS_ERROR_OBJECT_NAME),
}

bart_train_remote_validation["output_prefix_listing"] = minio_list_prefix_safe(
    minio_client,
    BART_TRAIN_MINIO_BUCKET,
    BART_TRAIN_MINIO_OUTPUT_PREFIX,
)

local_result_path = Path(BART_TRAIN_RESULT_LOCAL_PATH)
bart_train_remote_validation["result_file_present"] = local_result_path.exists()

parsed = read_json_file_safe(local_result_path) if local_result_path.exists() else {
    "path": str(local_result_path),
    "exists": False,
    "ok": False,
    "error": "Nie pobrano raportu result JSON z MinIO.",
    "json": None,
}
bart_train_remote_validation["result_json_read"] = {
    "path": parsed.get("path"),
    "exists": parsed.get("exists"),
    "ok": parsed.get("ok"),
    "error": parsed.get("error"),
    "warning": parsed.get("warning"),
}

if parsed.get("ok"):
    payload = parsed.get("json") or {}
    bart_train_remote_validation["result_json_valid"] = True
    bart_train_remote_validation["result_json"] = payload

    gpu_meta = payload.get("gpu") or {}
    retriever_meta = payload.get("retriever") or {}
    dataset_meta = payload.get("dataset_build") or {}
    train_meta = dataset_meta.get("train") or {}
    dev_meta = dataset_meta.get("dev") or {}
    training_meta = payload.get("training") or {}
    smoke_meta = payload.get("smoke_generation") or {}
    minio_meta = payload.get("minio") or {}
    object_stats = bart_train_remote_validation["output_objects_stat"] or {}

    validation = {
        "ok_flag": payload.get("ok") is True,
        "test_ok": payload.get("test") == "bart-finetuning-with-retrieved-contexts",
        "token_ok": payload.get("token") == BART_TRAIN_TOKEN,
        "instance_label_ok": payload.get("instance_label") == BART_TRAIN_INSTANCE_LABEL,
        "gpu_cuda_ok": gpu_meta.get("cuda_available") is True,
        "gpu_device_name_present": bool(gpu_meta.get("device_name")),
        "gpu_smoke_ok": ((gpu_meta.get("smoke_test") or {}).get("ok") is True),
        "retriever_loaded_ok": retriever_meta.get("loaded_ok") is True,
        "retriever_rows_ok": int(retriever_meta.get("dataset_num_rows") or 0) > 0,
        "train_dataset_written_ok": int(train_meta.get("written") or 0) > 0,
        "dev_dataset_written_ok": int(dev_meta.get("written") or 0) > 0,
        "training_model_dir_exists_ok": training_meta.get("model_dir_exists") is True,
        "training_eval_metrics_present_ok": bool(training_meta.get("eval_metrics") or {}),
        "model_archive_nonempty_ok": int(training_meta.get("model_archive_size_bytes") or 0) > 0,
        "smoke_generation_nonempty_ok": smoke_meta.get("generated_nonempty") is True,
        "payload_uploads_ok": minio_meta.get("all_uploads_ok") is True,
        "report_object_exists_ok": (object_stats.get("report") or {}).get("exists") is True,
        "model_archive_object_exists_ok": (object_stats.get("model_archive") or {}).get("exists") is True,
        "train_dataset_object_exists_ok": (object_stats.get("train_dataset") or {}).get("exists") is True,
        "dev_dataset_object_exists_ok": (object_stats.get("dev_dataset") or {}).get("exists") is True,
        "logs_object_exists_ok": (object_stats.get("logs") or {}).get("exists") is True,
        "status_finished_exists_ok": (object_stats.get("status_finished") or {}).get("exists") is True,
    }
    validation["all_required_output_objects_exist"] = all(
        [
            validation["report_object_exists_ok"],
            validation["model_archive_object_exists_ok"],
            validation["train_dataset_object_exists_ok"],
            validation["dev_dataset_object_exists_ok"],
            validation["logs_object_exists_ok"],
        ]
    )
    bart_train_remote_validation["validation"] = validation
    bart_train_remote_validation["bart_train_pipeline_ok"] = all(validation.values())

write_json(BART_TRAIN_REMOTE_VALIDATION_PATH, bart_train_remote_validation)

bart_train_cleanup = {
    "instance_id": instance_id,
    "keep_instance": BART_TRAIN_KEEP_INSTANCE,
    "destroy_response": None,
    "confirmed_gone": False,
}

if instance_id is not None and not BART_TRAIN_KEEP_INSTANCE:
    destroy_response = destroy_instance_3_2(int(instance_id))
    bart_train_cleanup["destroy_response"] = destroy_response
    if destroy_response.get("ok"):
        absent = wait_for_instance_absent_3_2(int(instance_id), retries=36, sleep_s=5.0)
        bart_train_cleanup["confirmed_gone"] = absent.get("ok") is True
        bart_train_cleanup["wait_absent"] = absent
elif instance_id is not None and BART_TRAIN_KEEP_INSTANCE:
    bart_train_cleanup["destroy_response"] = {
        "ok": False,
        "body_preview": "VAST_KEEP_INSTANCE=true — instancja celowo pozostawiona do debugowania.",
    }
else:
    bart_train_cleanup["destroy_response"] = {
        "ok": False,
        "body_preview": "Nie było instancji do usunięcia.",
    }

write_json(BART_TRAIN_CLEANUP_PATH, bart_train_cleanup)

validation = bart_train_remote_validation.get("validation") or {}
section_3_2_summary = {
    "criterion_1_inputs_uploaded_to_minio": bool((load_json_if_exists(BART_TRAIN_INPUT_SYNC_PATH) or {}).get("uploads")),
    "criterion_2_retriever_archive_exists": ((load_json_if_exists(BART_TRAIN_INPUT_SYNC_PATH) or {}).get("retriever_archive_stat") or {}).get("exists") is True,
    "criterion_3_image_remote_ref_ok": docker_image_ref_looks_remote(BART_TRAIN_TEST_IMAGE),
    "criterion_4_image_built": (load_json_if_exists(BART_TRAIN_IMAGE_BUILD_PATH) or {}).get("build_ok") is True,
    "criterion_5_image_pushed": (load_json_if_exists(BART_TRAIN_IMAGE_BUILD_PATH) or {}).get("push_ok") is True,
    "criterion_6_api_auth_ok": api_probe_3_2.get("ok") is True,
    "criterion_7_offer_selected": bool((load_json_if_exists(BART_TRAIN_OFFER_SEARCH_PATH) or {}).get("selected_offer")),
    "criterion_8_instance_created": bart_train_instance_create.get("create_ok") is True,
    "criterion_9_report_downloaded": bart_train_remote_validation.get("result_file_present") is True,
    "criterion_10_result_json_valid": bart_train_remote_validation.get("result_json_valid") is True,
    "criterion_11_gpu_confirmed": validation.get("gpu_cuda_ok") is True,
    "criterion_12_retriever_loaded": validation.get("retriever_loaded_ok") is True,
    "criterion_13_train_dataset_built": validation.get("train_dataset_written_ok") is True,
    "criterion_14_dev_dataset_built": validation.get("dev_dataset_written_ok") is True,
    "criterion_15_bart_model_saved": validation.get("training_model_dir_exists_ok") is True,
    "criterion_16_model_archive_created": validation.get("model_archive_nonempty_ok") is True,
    "criterion_17_smoke_generation_ok": validation.get("smoke_generation_nonempty_ok") is True,
    "criterion_18_required_output_objects_exist": validation.get("all_required_output_objects_exist") is True,
    "criterion_19_pipeline_ok": bart_train_remote_validation.get("bart_train_pipeline_ok") is True,
    "criterion_20_instance_destroyed_or_not_created": (
        bart_train_cleanup.get("confirmed_gone") is True
        or bart_train_cleanup.get("instance_id") is None
    ),
    "criterion_21_no_debug_keep_instance": BART_TRAIN_KEEP_INSTANCE is False,
    "fine_tuned_bart_model_object": BART_TRAIN_MODEL_ARCHIVE_OBJECT_NAME,
    "artifacts": {
        "config": str(BART_TRAIN_CFG_PATH),
        "input_sync": str(BART_TRAIN_INPUT_SYNC_PATH),
        "image_build": str(BART_TRAIN_IMAGE_BUILD_PATH),
        "offer_search": str(BART_TRAIN_OFFER_SEARCH_PATH),
        "instance_create": str(BART_TRAIN_INSTANCE_CREATE_PATH),
        "remote_validation": str(BART_TRAIN_REMOTE_VALIDATION_PATH),
        "cleanup": str(BART_TRAIN_CLEANUP_PATH),
        "summary": str(BART_TRAIN_SUMMARY_PATH),
        "result_json": str(BART_TRAIN_RESULT_LOCAL_PATH),
    },
    "minio_objects": {
        "report": BART_TRAIN_REPORT_OBJECT_NAME,
        "model_archive": BART_TRAIN_MODEL_ARCHIVE_OBJECT_NAME,
        "train_dataset": BART_TRAIN_TRAIN_DATASET_OBJECT_NAME,
        "dev_dataset": BART_TRAIN_DEV_DATASET_OBJECT_NAME,
        "logs": BART_TRAIN_LOG_OBJECT_NAME,
    },
}
section_3_2_summary["passed"] = all(
    value is True
    for key, value in section_3_2_summary.items()
    if key.startswith("criterion_")
)

write_json(BART_TRAIN_SUMMARY_PATH, section_3_2_summary)

print("=== section_3_2_bart_train_remote_validation ===")
print(json.dumps(bart_train_remote_validation, ensure_ascii=False, indent=2))
print("\n=== section_3_2_bart_train_cleanup ===")
print(json.dumps(bart_train_cleanup, ensure_ascii=False, indent=2))
print("\n=== section_3_2_summary ===")
print(json.dumps(section_3_2_summary, ensure_ascii=False, indent=2))

if section_3_2_summary["passed"]:
    print("\n=== WYNIK 3.2: ZALICZONE ===")
else:
    print("\n=== WYNIK 3.2: DO WERYFIKACJI ===")
if BART_TRAIN_KEEP_INSTANCE:
    print("Uwaga: VAST_KEEP_INSTANCE=true — instancja nie została usunięta, więc sekcja nie może być w pełni zaliczona.")


# %% [markdown]
# **Interpretacja oczekiwanego wyniku sekcji 3.2**
# 
# Po poprawnym wykonaniu komórek sekcji 3.2 plik `section_3_2_summary.json` powinien zawierać `passed: true` oraz pole `fine_tuned_bart_model_object` wskazujące archiwum modelu w MinIO.
# 
# Najważniejsze artefakty sekcji:
# 
# - `section_3_2_summary.json` — końcowy werdykt sekcji,
# - `section_3_2_bart_train_remote_validation.json` — szczegółowa walidacja raportu z kontenera,
# - `model/bart_finetuned_model.tar.gz` w MinIO — dostrojony BART używany w sekcji 3.3,
# - `datasets/train.retrieved.jsonl` i `datasets/dev.retrieved.jsonl` w MinIO — pomocnicze zbiory `source/target`, pokazujące, jakie konteksty pobrał `RagRetriever`.
# 
# Jeżeli `passed == false`, diagnostykę należy rozpocząć od plików `section_3_2_bart_train_image_build.json`, `section_3_2_bart_train_instance_create.json`, `section_3_2_bart_train_remote_validation.json` oraz logów obiektu `logs/bart_train.log` w MinIO.
# 

# %% [markdown]
# ### 3.3 - Model RAG-Sequence

# %% [markdown]
# **Cel sekcji 3.3**
# 
# W tej sekcji realizujemy zadanie nr 3: konfigurujemy i dostrajamy `RagSequenceForGeneration` z trzema komponentami przygotowanymi wcześniej:
# 
# 1. własnym `RagRetriever` z sekcji 3.1,
# 2. wstępnie dostrojonym generatorem BART z sekcji 3.2,
# 3. DPR question encoderem `facebook/dpr-question_encoder-single-nq-base`.
# 
# Trenowane są parametry DPR question encodera oraz generatora BART. Indeks FAISS, embeddingi dokumentów i reprezentacje wyliczone przez DPR context encoder pozostają stałe: sekcja 3.3 ładuje je jako gotową pamięć nieparametryczną i nie przelicza pasaży.
# 

# %%
# # 3.3.1 Konfiguracja zadania 3: RagSequenceForGeneration + własny retriever + dostrojony BART
# #
# from tqdm.auto import tqdm

# try:
#     from minio import Minio
# except Exception as e:
#     raise ImportError("Brak biblioteki 'minio'. Zainstaluj: pip install minio") from e

# RAG_SEQUENCE_SECTION_DIR = VAST_DIR / "section_3_3_rag_sequence"
# RAG_SEQUENCE_SECTION_DIR.mkdir(parents=True, exist_ok=True)

# RAG_SEQUENCE_SOURCE_BUNDLE_DIR = Path(env_str("RAG_SEQUENCE_SOURCE_BUNDLE_DIR", str(BUNDLE_DIR))).expanduser().resolve()
# RAG_SEQUENCE_SOURCE_TRAIN = RAG_SEQUENCE_SOURCE_BUNDLE_DIR / "train.jsonl"
# RAG_SEQUENCE_SOURCE_DEV = RAG_SEQUENCE_SOURCE_BUNDLE_DIR / "dev.jsonl"
# RAG_SEQUENCE_SOURCE_TEST = RAG_SEQUENCE_SOURCE_BUNDLE_DIR / "test.jsonl"
# RAG_SEQUENCE_SOURCE_STATS = RAG_SEQUENCE_SOURCE_BUNDLE_DIR / "statistics.json"

# assert RAG_SEQUENCE_SOURCE_TRAIN.exists(), f"Brak pliku train.jsonl: {RAG_SEQUENCE_SOURCE_TRAIN}"
# assert RAG_SEQUENCE_SOURCE_DEV.exists(), f"Brak pliku dev.jsonl: {RAG_SEQUENCE_SOURCE_DEV}"

# RAG_SEQUENCE_RETRIEVER_SUMMARY_PATH = Path(globals().get("RAG_RETRIEVER_SUMMARY_PATH", ARTIFACTS_DIR / "section_3_1_summary.json"))
# RAG_SEQUENCE_RETRIEVER_CFG_PATH = Path(globals().get("RAG_RETRIEVER_CFG_PATH", ARTIFACTS_DIR / "section_3_1_rag_retriever_config.json"))
# RAG_SEQUENCE_BART_SUMMARY_PATH = Path(globals().get("BART_TRAIN_SUMMARY_PATH", ARTIFACTS_DIR / "section_3_2_summary.json"))
# RAG_SEQUENCE_BART_CFG_PATH = Path(globals().get("BART_TRAIN_CFG_PATH", ARTIFACTS_DIR / "section_3_2_bart_train_config.json"))

# RAG_SEQUENCE_RETRIEVER_SUMMARY = load_json_if_exists(RAG_SEQUENCE_RETRIEVER_SUMMARY_PATH) or {}
# RAG_SEQUENCE_RETRIEVER_CFG = load_json_if_exists(RAG_SEQUENCE_RETRIEVER_CFG_PATH) or {}
# RAG_SEQUENCE_BART_SUMMARY = load_json_if_exists(RAG_SEQUENCE_BART_SUMMARY_PATH) or {}
# RAG_SEQUENCE_BART_CFG = load_json_if_exists(RAG_SEQUENCE_BART_CFG_PATH) or {}

# assert RAG_SEQUENCE_RETRIEVER_SUMMARY.get("passed") is True, (
#     "Sekcja 3.3 wymaga poprawnie zakończonej sekcji 3.1. "
#     f"Sprawdź: {RAG_SEQUENCE_RETRIEVER_SUMMARY_PATH}"
# )
# assert RAG_SEQUENCE_BART_SUMMARY.get("passed") is True, (
#     "Sekcja 3.3 wymaga poprawnie zakończonej sekcji 3.2. "
#     f"Sprawdź: {RAG_SEQUENCE_BART_SUMMARY_PATH}"
# )

# RAG_SEQUENCE_RETRIEVER_ARCHIVE_OBJECT = env_str(
#     "RAG_SEQUENCE_RETRIEVER_ARCHIVE_OBJECT",
#     ((RAG_SEQUENCE_RETRIEVER_CFG.get("minio_objects") or {}).get("archive"))
#     or ((RAG_SEQUENCE_RETRIEVER_SUMMARY.get("minio_objects") or {}).get("archive"))
#     or "",
# )
# RAG_SEQUENCE_BART_MODEL_ARCHIVE_OBJECT = env_str(
#     "RAG_SEQUENCE_BART_MODEL_ARCHIVE_OBJECT",
#     RAG_SEQUENCE_BART_SUMMARY.get("fine_tuned_bart_model_object")
#     or ((RAG_SEQUENCE_BART_CFG.get("minio_objects") or {}).get("model_archive"))
#     or ((RAG_SEQUENCE_BART_SUMMARY.get("minio_objects") or {}).get("model_archive"))
#     or "",
# )
# assert RAG_SEQUENCE_RETRIEVER_ARCHIVE_OBJECT, "Nie udało się ustalić archiwum RagRetriever z sekcji 3.1."
# assert RAG_SEQUENCE_BART_MODEL_ARCHIVE_OBJECT, "Nie udało się ustalić archiwum dostrojonego BART-a z sekcji 3.2."

# RAG_SEQUENCE_TOKEN = env_str("RAG_SEQUENCE_TOKEN", f"RAGSEQ_OK_{uuid.uuid4().hex[:12]}")
# RAG_SEQUENCE_INSTANCE_LABEL = env_str("VAST_INSTANCE_LABEL_3_3", f"{CONFIG['vast']['instance_label']}-rag-sequence")
# RAG_SEQUENCE_KEEP_INSTANCE = env_bool("VAST_KEEP_INSTANCE", False)
# RAG_SEQUENCE_DISK_GB = env_int("VAST_SECTION_3_3_DISK_GB", max(140, int(CONFIG["vast"]["disk_gb"])))

# RAG_SEQUENCE_DPR_QUESTION_MODEL = env_str("RAG_SEQUENCE_DPR_QUESTION_MODEL", str(CONFIG["models"].get("dpr_question") or "facebook/dpr-question_encoder-single-nq-base"))
# RAG_SEQUENCE_RAG_RETRIEVER_BASE_MODEL = env_str("RAG_SEQUENCE_RAG_RETRIEVER_BASE_MODEL", "facebook/rag-sequence-nq")
# RAG_SEQUENCE_N_DOCS = env_int("RAG_SEQUENCE_N_DOCS", int(CONFIG["retriever"].get("n_docs") or 5))
# RAG_SEQUENCE_VECTOR_SIZE = env_int("RAG_SEQUENCE_VECTOR_SIZE", int(CONFIG["retriever"].get("vector_size") or 768))
# RAG_SEQUENCE_MAX_QUERY_LENGTH = env_int("RAG_SEQUENCE_MAX_QUERY_LENGTH", int(CONFIG["retriever"].get("max_query_length") or 128))
# RAG_SEQUENCE_MAX_TARGET_LENGTH = env_int("RAG_SEQUENCE_MAX_TARGET_LENGTH", int(CONFIG["training"]["bart"].get("max_target_length") or 64))
# RAG_SEQUENCE_MAX_COMBINED_LENGTH = env_int("RAG_SEQUENCE_MAX_COMBINED_LENGTH", int(CONFIG["training"]["bart"].get("max_source_length") or 512))

# RAG_SEQUENCE_EPOCHS = env_float("RAG_SEQUENCE_EPOCHS", 1.0)
# RAG_SEQUENCE_LR = env_float("RAG_SEQUENCE_LR", 2e-5)
# RAG_SEQUENCE_WARMUP_RATIO = env_float("RAG_SEQUENCE_WARMUP_RATIO", 0.06)
# RAG_SEQUENCE_WEIGHT_DECAY = env_float("RAG_SEQUENCE_WEIGHT_DECAY", 0.01)
# RAG_SEQUENCE_PER_DEVICE_TRAIN_BATCH_SIZE = env_int("RAG_SEQUENCE_PER_DEVICE_TRAIN_BATCH_SIZE", 1)
# RAG_SEQUENCE_PER_DEVICE_EVAL_BATCH_SIZE = env_int("RAG_SEQUENCE_PER_DEVICE_EVAL_BATCH_SIZE", 1)
# RAG_SEQUENCE_GRAD_ACCUM = env_int("RAG_SEQUENCE_GRAD_ACCUM", 8)
# RAG_SEQUENCE_MAX_GRAD_NORM = env_float("RAG_SEQUENCE_MAX_GRAD_NORM", 1.0)
# RAG_SEQUENCE_SEED = env_int("RAG_SEQUENCE_SEED", SEED)
# RAG_SEQUENCE_FP16 = env_bool("RAG_SEQUENCE_FP16", False)
# RAG_SEQUENCE_BF16 = env_bool("RAG_SEQUENCE_BF16", True)
# RAG_SEQUENCE_LOGGING_STEPS = env_int("RAG_SEQUENCE_LOGGING_STEPS", 20)
# RAG_SEQUENCE_EVAL_MAX_BATCHES = env_int("RAG_SEQUENCE_EVAL_MAX_BATCHES", 0)
# RAG_SEQUENCE_MAX_TRAIN_SAMPLES = env_int("RAG_SEQUENCE_MAX_TRAIN_SAMPLES", 0)
# RAG_SEQUENCE_MAX_DEV_SAMPLES = env_int("RAG_SEQUENCE_MAX_DEV_SAMPLES", 0)
# RAG_SEQUENCE_GENERATION_MAX_NEW_TOKENS = env_int("RAG_SEQUENCE_GENERATION_MAX_NEW_TOKENS", int(CONFIG["generation"].get("max_new_tokens") or 32))
# RAG_SEQUENCE_GENERATION_NUM_BEAMS = env_int("RAG_SEQUENCE_GENERATION_NUM_BEAMS", int(CONFIG["generation"].get("num_beams") or 4))

# RAG_SEQUENCE_RESULT_REMOTE_PATH = env_str("RAG_SEQUENCE_RESULT_REMOTE_PATH", "/workspace/rag_sequence_result.json")
# RAG_SEQUENCE_STATUS_REMOTE_PATH = env_str("RAG_SEQUENCE_STATUS_REMOTE_PATH", "/workspace/rag_sequence_status.txt")
# RAG_SEQUENCE_FETCH_DIR = ARTIFACTS_DIR / "rag_sequence_fetch"
# RAG_SEQUENCE_FETCH_DIR.mkdir(parents=True, exist_ok=True)
# RAG_SEQUENCE_RESULT_LOCAL_PATH = RAG_SEQUENCE_FETCH_DIR / f"{RAG_SEQUENCE_TOKEN}__{Path(RAG_SEQUENCE_RESULT_REMOTE_PATH).name}"

# RAG_SEQUENCE_CFG_PATH = ARTIFACTS_DIR / "section_3_3_rag_sequence_config.json"
# RAG_SEQUENCE_INPUT_SYNC_PATH = ARTIFACTS_DIR / "section_3_3_rag_sequence_input_sync.json"
# RAG_SEQUENCE_IMAGE_BUILD_PATH = ARTIFACTS_DIR / "section_3_3_rag_sequence_image_build.json"
# RAG_SEQUENCE_OFFER_SEARCH_PATH = ARTIFACTS_DIR / "section_3_3_rag_sequence_offer_search.json"
# RAG_SEQUENCE_INSTANCE_CREATE_PATH = ARTIFACTS_DIR / "section_3_3_rag_sequence_instance_create.json"
# RAG_SEQUENCE_REMOTE_VALIDATION_PATH = ARTIFACTS_DIR / "section_3_3_rag_sequence_remote_validation.json"
# RAG_SEQUENCE_CLEANUP_PATH = ARTIFACTS_DIR / "section_3_3_rag_sequence_cleanup.json"
# RAG_SEQUENCE_SUMMARY_PATH = ARTIFACTS_DIR / "section_3_3_summary.json"
# RAG_SEQUENCE_CLI_HELPER_PATH = SCRIPTS_DIR / "section_3_3_rag_sequence_manual_cli.sh"
# RAG_SEQUENCE_BUILD_LOG_PATH = ARTIFACTS_DIR / "section_3_3_rag_sequence_docker_build.log"
# RAG_SEQUENCE_TAG_LOG_PATH = ARTIFACTS_DIR / "section_3_3_rag_sequence_docker_tag.log"
# RAG_SEQUENCE_PUSH_LOG_PATH = ARTIFACTS_DIR / "section_3_3_rag_sequence_docker_push.log"

# RAG_SEQUENCE_MINIO_BUCKET = env_str("RAG_SEQUENCE_MINIO_BUCKET", CONFIG["minio"]["bucket"])
# RAG_SEQUENCE_MINIO_INPUT_PREFIX = env_str("RAG_SEQUENCE_MINIO_INPUT_PREFIX", f"section-3-3/input/{RAG_SEQUENCE_SOURCE_BUNDLE_DIR.name}").strip("/")
# RAG_SEQUENCE_MINIO_OUTPUT_PREFIX = env_str("RAG_SEQUENCE_MINIO_OUTPUT_PREFIX", f"section-3-3/output/{RAG_SEQUENCE_TOKEN}").strip("/")

# RAG_SEQUENCE_IMAGE_LOCAL = env_str("DOCKER_IMAGE_RAG_SEQUENCE", CONFIG["docker"]["images"].get("rag_sequence") or "rag-sequence:latest")
# RAG_SEQUENCE_IMAGE_REMOTE_CONFIGURED = env_str("DOCKER_IMAGE_RAG_SEQUENCE_REMOTE", CONFIG["docker"]["remote_images"].get("rag_sequence") or "").strip()
# docker_username = detect_dockerhub_username()
# local_repo, local_tag = split_repo_tag(RAG_SEQUENCE_IMAGE_LOCAL)
# local_repo_name = local_repo.split("/")[-1]
# RAG_SEQUENCE_TEST_IMAGE = RAG_SEQUENCE_IMAGE_REMOTE_CONFIGURED or (f"{docker_username}/{local_repo_name}:{local_tag}" if docker_username else "")

# RAG_SEQUENCE_REPORT_OBJECT_NAME = f"{RAG_SEQUENCE_MINIO_OUTPUT_PREFIX}/reports/rag_sequence_result.json"
# RAG_SEQUENCE_MODEL_ARCHIVE_OBJECT_NAME = f"{RAG_SEQUENCE_MINIO_OUTPUT_PREFIX}/model/rag_sequence_model.tar.gz"
# RAG_SEQUENCE_TRAIN_DATASET_OBJECT_NAME = f"{RAG_SEQUENCE_MINIO_OUTPUT_PREFIX}/datasets/train.rag_sequence.jsonl"
# RAG_SEQUENCE_DEV_DATASET_OBJECT_NAME = f"{RAG_SEQUENCE_MINIO_OUTPUT_PREFIX}/datasets/dev.rag_sequence.jsonl"
# RAG_SEQUENCE_LOG_OBJECT_NAME = f"{RAG_SEQUENCE_MINIO_OUTPUT_PREFIX}/logs/rag_sequence_train.log"
# RAG_SEQUENCE_STATUS_FINISHED_OBJECT_NAME = f"{RAG_SEQUENCE_MINIO_OUTPUT_PREFIX}/status/finished.json"
# RAG_SEQUENCE_STATUS_ERROR_OBJECT_NAME = f"{RAG_SEQUENCE_MINIO_OUTPUT_PREFIX}/status/error.json"

# print("RAG_SEQUENCE_RETRIEVER_ARCHIVE_OBJECT :", RAG_SEQUENCE_RETRIEVER_ARCHIVE_OBJECT)
# print("RAG_SEQUENCE_BART_MODEL_ARCHIVE_OBJECT:", RAG_SEQUENCE_BART_MODEL_ARCHIVE_OBJECT)
# print("RAG_SEQUENCE_DPR_QUESTION_MODEL       :", RAG_SEQUENCE_DPR_QUESTION_MODEL)
# print("RAG_SEQUENCE_TEST_IMAGE               :", RAG_SEQUENCE_TEST_IMAGE or "<brak zdalnego obrazu>")
# print("RAG_SEQUENCE_MINIO_OUTPUT             :", f"{RAG_SEQUENCE_MINIO_BUCKET}/{RAG_SEQUENCE_MINIO_OUTPUT_PREFIX}")


# %%
# 3.3.2 Przygotowanie wejścia w MinIO oraz obrazu Docker dla treningu RagSequence

rag_sequence_train_py = r'''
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
    line = f"[RAG-SEQUENCE] {time.strftime('%Y-%m-%d %H:%M:%S', time.gmtime())} UTC | {message}"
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
BART_MODEL_ARCHIVE_OBJECT = env_str("BART_MODEL_ARCHIVE_OBJECT")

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
BART_DIR = WORKDIR / "bart"
DATASET_DIR = WORKDIR / "dataset"
MODEL_DIR = WORKDIR / "rag_sequence_model"

for path in [
    INPUT_DIR,
    OUTPUT_DIR,
    RETRIEVER_DIR,
    BART_DIR,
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
    "test": "rag-sequence-finetuning",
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
    bart_archive = INPUT_DIR / "bart.tgz"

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
    download_object(
        BART_MODEL_ARCHIVE_OBJECT,
        bart_archive,
        compressed=True,
    )

    safe_extract_tar(retriever_archive, RETRIEVER_DIR)
    safe_extract_tar(bart_archive, BART_DIR)

    hf_dataset_dir = find_dataset_dir(RETRIEVER_DIR)
    faiss_index_path = first_file(RETRIEVER_DIR, ".faiss")
    bart_model_dir = find_model_dir(BART_DIR)

    if not hf_dataset_dir or not faiss_index_path:
        raise FileNotFoundError(
            "Brak hf_dataset albo indeksu FAISS w archiwum retrievera."
        )

    if not bart_model_dir:
        raise FileNotFoundError(
            "Brak katalogu modelu BART w archiwum z sekcji 3.2."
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

    generator_tokenizer = AutoTokenizer.from_pretrained(str(bart_model_dir))
    generator = AutoModelForSeq2SeqLM.from_pretrained(str(bart_model_dir))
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
            "bart_model_archive_object": BART_MODEL_ARCHIVE_OBJECT,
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
'''


rag_sequence_dockerfile_text = textwrap.dedent(
    f'''
    FROM {CONFIG["docker"]["base_image"]}

    ENV DEBIAN_FRONTEND=noninteractive
    ENV PYTHONUNBUFFERED=1
    ENV TRANSFORMERS_NO_ADVISORY_WARNINGS=1
    ENV HF_HOME=/workspace/.cache/huggingface
    ENV PIP_DISABLE_PIP_VERSION_CHECK=1
    ENV VIRTUAL_ENV=/opt/venv
    ENV PATH=/opt/venv/bin:/usr/local/cuda/bin:$PATH
    ENV TOKENIZERS_PARALLELISM=false

    RUN apt-get update && apt-get install -y --no-install-recommends \
        bash \
        ca-certificates \
        curl \
        git \
        openssh-client \
        openssh-server \
        procps \
        python3 \
        python3-pip \
        python3-venv \
        tmux \
        && rm -rf /var/lib/apt/lists/*

    RUN python3 -m venv "$VIRTUAL_ENV" && \
        "$VIRTUAL_ENV/bin/python" -m pip install --no-cache-dir --upgrade pip setuptools wheel

    RUN "$VIRTUAL_ENV/bin/python" -m pip install --no-cache-dir \
        --index-url https://download.pytorch.org/whl/{CONFIG["docker"]["torch_channel"]} \
        --extra-index-url https://pypi.org/simple \
        torch=={CONFIG["docker"]["torch_version"]}

    RUN "$VIRTUAL_ENV/bin/python" -m pip install --no-cache-dir \
        faiss-cpu \
        minio \
        datasets \
        transformers \
        sentencepiece \
        accelerate \
        tqdm \
        numpy \
        pyarrow \
        safetensors

    RUN "$VIRTUAL_ENV/bin/python" - <<'PY'
import torch
print("torch.__version__ =", torch.__version__)
print("torch.version.cuda =", getattr(torch.version, "cuda", None))
print("torch.cuda.is_available() at build time =", torch.cuda.is_available())
PY

    WORKDIR /app
    COPY rag_sequence_train.py /app/rag_sequence_train.py

    CMD ["python", "/app/rag_sequence_train.py"]
    '''
).strip() + "\n"


rag_sequence_dockerignore_text = textwrap.dedent(
    '''
    __pycache__/
    *.pyc
    *.pyo
    *.pyd
    .pytest_cache/
    .ipynb_checkpoints/
    '''
).strip() + "\n"


write_text(DOCKER_RAG_DIR / "Dockerfile", rag_sequence_dockerfile_text)
write_text(DOCKER_RAG_DIR / "rag_sequence_train.py", rag_sequence_train_py)
write_text(DOCKER_RAG_DIR / ".dockerignore", rag_sequence_dockerignore_text)


RAG_SEQUENCE_CONTEXT_ARCHIVE = ARTIFACTS_DIR / "section_3_3_rag_sequence_context.tar.gz"

with tarfile.open(RAG_SEQUENCE_CONTEXT_ARCHIVE, "w:gz") as tf:
    for rel_name in ["Dockerfile", "rag_sequence_train.py", ".dockerignore"]:
        tf.add(DOCKER_RAG_DIR / rel_name, arcname=rel_name)


RAG_SEQUENCE_ONSTART_ENV = {
    "RAG_SEQUENCE_TOKEN": str(RAG_SEQUENCE_TOKEN),
    "INSTANCE_LABEL": str(RAG_SEQUENCE_INSTANCE_LABEL),
    "CONTAINER_IMAGE": str(RAG_SEQUENCE_TEST_IMAGE),
    "RESULT_PATH": str(RAG_SEQUENCE_RESULT_REMOTE_PATH),
    "STATUS_PATH": str(RAG_SEQUENCE_STATUS_REMOTE_PATH),
    "MINIO_ENDPOINT": f"{CONFIG['minio']['public_host']}:{CONFIG['minio']['api_port']}",
    "MINIO_ACCESS_KEY": str(CONFIG["minio"]["access_key"]),
    "MINIO_SECRET_KEY": str(CONFIG["minio"]["secret_key"]),
    "MINIO_BUCKET": str(RAG_SEQUENCE_MINIO_BUCKET),
    "MINIO_INPUT_PREFIX": str(RAG_SEQUENCE_MINIO_INPUT_PREFIX),
    "MINIO_OUTPUT_PREFIX": str(RAG_SEQUENCE_MINIO_OUTPUT_PREFIX),
    "RETRIEVER_ARCHIVE_OBJECT": str(RAG_SEQUENCE_RETRIEVER_ARCHIVE_OBJECT),
    "BART_MODEL_ARCHIVE_OBJECT": str(RAG_SEQUENCE_BART_MODEL_ARCHIVE_OBJECT),
    "DPR_QUESTION_MODEL": str(RAG_SEQUENCE_DPR_QUESTION_MODEL),
    "RAG_RETRIEVER_BASE_MODEL": str(RAG_SEQUENCE_RAG_RETRIEVER_BASE_MODEL),
    "RAG_SEQUENCE_N_DOCS": str(RAG_SEQUENCE_N_DOCS),
    "RAG_SEQUENCE_VECTOR_SIZE": str(RAG_SEQUENCE_VECTOR_SIZE),
    "RAG_SEQUENCE_MAX_QUERY_LENGTH": str(RAG_SEQUENCE_MAX_QUERY_LENGTH),
    "RAG_SEQUENCE_MAX_TARGET_LENGTH": str(RAG_SEQUENCE_MAX_TARGET_LENGTH),
    "RAG_SEQUENCE_MAX_COMBINED_LENGTH": str(RAG_SEQUENCE_MAX_COMBINED_LENGTH),
    "RAG_SEQUENCE_MAX_TRAIN_SAMPLES": str(RAG_SEQUENCE_MAX_TRAIN_SAMPLES),
    "RAG_SEQUENCE_MAX_DEV_SAMPLES": str(RAG_SEQUENCE_MAX_DEV_SAMPLES),
    "RAG_SEQUENCE_EPOCHS": str(RAG_SEQUENCE_EPOCHS),
    "RAG_SEQUENCE_LR": str(RAG_SEQUENCE_LR),
    "RAG_SEQUENCE_WARMUP_RATIO": str(RAG_SEQUENCE_WARMUP_RATIO),
    "RAG_SEQUENCE_WEIGHT_DECAY": str(RAG_SEQUENCE_WEIGHT_DECAY),
    "RAG_SEQUENCE_PER_DEVICE_TRAIN_BATCH_SIZE": str(RAG_SEQUENCE_PER_DEVICE_TRAIN_BATCH_SIZE),
    "RAG_SEQUENCE_PER_DEVICE_EVAL_BATCH_SIZE": str(RAG_SEQUENCE_PER_DEVICE_EVAL_BATCH_SIZE),
    "RAG_SEQUENCE_GRAD_ACCUM": str(RAG_SEQUENCE_GRAD_ACCUM),
    "RAG_SEQUENCE_MAX_GRAD_NORM": str(RAG_SEQUENCE_MAX_GRAD_NORM),
    "RAG_SEQUENCE_SEED": str(RAG_SEQUENCE_SEED),
    "RAG_SEQUENCE_FP16": str(RAG_SEQUENCE_FP16).lower(),
    "RAG_SEQUENCE_BF16": str(RAG_SEQUENCE_BF16).lower(),
    "RAG_SEQUENCE_LOGGING_STEPS": str(RAG_SEQUENCE_LOGGING_STEPS),
    "RAG_SEQUENCE_EVAL_MAX_BATCHES": str(RAG_SEQUENCE_EVAL_MAX_BATCHES),
    "RAG_SEQUENCE_GENERATION_MAX_NEW_TOKENS": str(RAG_SEQUENCE_GENERATION_MAX_NEW_TOKENS),
    "RAG_SEQUENCE_GENERATION_NUM_BEAMS": str(RAG_SEQUENCE_GENERATION_NUM_BEAMS),
}


RAG_SEQUENCE_ONSTART_CMD = "\n".join(
    [
        "set -euo pipefail",
        "mkdir -p /workspace",
        "touch ~/.no_auto_tmux",
        "echo '[RAG-SEQUENCE onstart] started at '$(date -u +'%Y-%m-%dT%H:%M:%SZ') | tee -a /workspace/onstart.rag_sequence.log",
        "python /app/rag_sequence_train.py 2>&1 | tee -a /workspace/onstart.rag_sequence.log",
        "rc=${PIPESTATUS[0]}",
        "echo '[RAG-SEQUENCE onstart] finished with rc='${rc} | tee -a /workspace/onstart.rag_sequence.log",
        "sync",
        "exit ${rc}",
    ]
)


rag_sequence_helper_script = textwrap.dedent(
    f'''#!/usr/bin/env bash
    set -euo pipefail

    IMAGE_LOCAL={shlex.quote(RAG_SEQUENCE_IMAGE_LOCAL)}
    IMAGE_REMOTE="${{1:-{RAG_SEQUENCE_TEST_IMAGE}}}"
    CTX_DIR={shlex.quote(str(DOCKER_RAG_DIR))}

    docker build --progress=plain -t "$IMAGE_LOCAL" "$CTX_DIR"
    docker tag "$IMAGE_LOCAL" "$IMAGE_REMOTE"
    docker push "$IMAGE_REMOTE"
    '''
).strip() + "\n"

write_text(RAG_SEQUENCE_CLI_HELPER_PATH, rag_sequence_helper_script)
make_executable(RAG_SEQUENCE_CLI_HELPER_PATH)


minio_client = minio_client_local()

if not minio_client.bucket_exists(RAG_SEQUENCE_MINIO_BUCKET):
    minio_client.make_bucket(RAG_SEQUENCE_MINIO_BUCKET)


rag_sequence_input_sync = {
    "bucket": RAG_SEQUENCE_MINIO_BUCKET,
    "input_prefix": RAG_SEQUENCE_MINIO_INPUT_PREFIX,
    "source_bundle_dir": str(RAG_SEQUENCE_SOURCE_BUNDLE_DIR),
    "uploads": [],
    "retriever_archive_object": RAG_SEQUENCE_RETRIEVER_ARCHIVE_OBJECT,
    "retriever_archive_stat": minio_stat_safe(
        minio_client,
        RAG_SEQUENCE_MINIO_BUCKET,
        RAG_SEQUENCE_RETRIEVER_ARCHIVE_OBJECT,
    ),
    "bart_model_archive_object": RAG_SEQUENCE_BART_MODEL_ARCHIVE_OBJECT,
    "bart_model_archive_stat": minio_stat_safe(
        minio_client,
        RAG_SEQUENCE_MINIO_BUCKET,
        RAG_SEQUENCE_BART_MODEL_ARCHIVE_OBJECT,
    ),
}


with tqdm(total=7, desc="3.3 prepare/build", unit="step") as pbar:
    rag_sequence_input_sync["uploads"].append(
        minio_upload_file(
            minio_client,
            RAG_SEQUENCE_MINIO_BUCKET,
            f"{RAG_SEQUENCE_MINIO_INPUT_PREFIX}/train.jsonl",
            RAG_SEQUENCE_SOURCE_TRAIN,
            content_type="application/json",
        )
    )
    pbar.update(1)

    rag_sequence_input_sync["uploads"].append(
        minio_upload_file(
            minio_client,
            RAG_SEQUENCE_MINIO_BUCKET,
            f"{RAG_SEQUENCE_MINIO_INPUT_PREFIX}/dev.jsonl",
            RAG_SEQUENCE_SOURCE_DEV,
            content_type="application/json",
        )
    )
    pbar.update(1)

    if RAG_SEQUENCE_SOURCE_TEST.exists():
        rag_sequence_input_sync["uploads"].append(
            minio_upload_file(
                minio_client,
                RAG_SEQUENCE_MINIO_BUCKET,
                f"{RAG_SEQUENCE_MINIO_INPUT_PREFIX}/test.jsonl",
                RAG_SEQUENCE_SOURCE_TEST,
                content_type="application/json",
            )
        )
    pbar.update(1)

    if RAG_SEQUENCE_SOURCE_STATS.exists():
        rag_sequence_input_sync["uploads"].append(
            minio_upload_file(
                minio_client,
                RAG_SEQUENCE_MINIO_BUCKET,
                f"{RAG_SEQUENCE_MINIO_INPUT_PREFIX}/statistics.json",
                RAG_SEQUENCE_SOURCE_STATS,
                content_type="application/json",
            )
        )
    pbar.update(1)

    write_json(RAG_SEQUENCE_INPUT_SYNC_PATH, rag_sequence_input_sync)
    pbar.update(1)

    rag_sequence_image_build = {
        "docker_available": command_exists("docker"),
        "local_tag": RAG_SEQUENCE_IMAGE_LOCAL,
        "remote_image": RAG_SEQUENCE_TEST_IMAGE,
        "remote_image_ref_ok": docker_image_ref_looks_remote(RAG_SEQUENCE_TEST_IMAGE),
        "context_dir": str(DOCKER_RAG_DIR),
        "context_archive": str(RAG_SEQUENCE_CONTEXT_ARCHIVE),
        "build": None,
        "tag": None,
        "push": None,
        "build_ok": False,
        "push_ok": False,
        "build_log_path": str(RAG_SEQUENCE_BUILD_LOG_PATH),
        "tag_log_path": str(RAG_SEQUENCE_TAG_LOG_PATH),
        "push_log_path": str(RAG_SEQUENCE_PUSH_LOG_PATH),
        "error": None,
    }

    if not rag_sequence_image_build["docker_available"]:
        rag_sequence_image_build["error"] = "Brak polecenia docker w PATH."
        pbar.update(2)

    elif not rag_sequence_image_build["remote_image_ref_ok"]:
        rag_sequence_image_build["error"] = (
            "Nie ustalono poprawnego zdalnego tagu obrazu. "
            "Ustaw DOCKER_IMAGE_RAG_SEQUENCE_REMOTE albo DOCKERHUB_USERNAME / DOCKER_IMAGE_NAMESPACE."
        )
        pbar.update(2)

    else:
        build_res = run_streaming_external(
            [
                "docker",
                "build",
                "--progress=plain",
                "-t",
                RAG_SEQUENCE_IMAGE_LOCAL,
                str(DOCKER_RAG_DIR),
            ],
            log_path=RAG_SEQUENCE_BUILD_LOG_PATH,
            timeout=7200,
        )

        rag_sequence_image_build["build"] = build_res
        rag_sequence_image_build["build_ok"] = build_res["returncode"] == 0
        pbar.update(1)

        if rag_sequence_image_build["build_ok"]:
            tag_res = run_streaming_external(
                [
                    "docker",
                    "tag",
                    RAG_SEQUENCE_IMAGE_LOCAL,
                    RAG_SEQUENCE_TEST_IMAGE,
                ],
                log_path=RAG_SEQUENCE_TAG_LOG_PATH,
                timeout=300,
            )

            rag_sequence_image_build["tag"] = tag_res

            if tag_res["returncode"] == 0:
                push_res = run_streaming_external(
                    [
                        "docker",
                        "push",
                        RAG_SEQUENCE_TEST_IMAGE,
                    ],
                    log_path=RAG_SEQUENCE_PUSH_LOG_PATH,
                    timeout=10800,
                )

                rag_sequence_image_build["push"] = push_res
                rag_sequence_image_build["push_ok"] = push_res["returncode"] == 0

        pbar.update(1)


write_json(RAG_SEQUENCE_IMAGE_BUILD_PATH, rag_sequence_image_build)


rag_sequence_cfg = {
    "task": "3.3",
    "goal": (
        "fine-tune RagSequenceForGeneration with trainable DPR question encoder "
        "and fine-tuned BART generator"
    ),
    "dependencies": {
        "retriever_archive_object": RAG_SEQUENCE_RETRIEVER_ARCHIVE_OBJECT,
        "bart_model_archive_object": RAG_SEQUENCE_BART_MODEL_ARCHIVE_OBJECT,
    },
    "models": {
        "dpr_question": RAG_SEQUENCE_DPR_QUESTION_MODEL,
        "generator": "fine-tuned facebook/bart-base from section 3.2",
        "rag_retriever_base": RAG_SEQUENCE_RAG_RETRIEVER_BASE_MODEL,
    },
    "fixed_nonparametric_memory": {
        "faiss_index_fixed": True,
        "document_embeddings_fixed": True,
        "dpr_context_encoder_representations_fixed": True,
        "dpr_context_encoder_trained_in_3_3": False,
    },
    "gradient_flow_check": {
        "enabled": True,
        "checks": [
            "question_encoder_grad_norm_after_first_backward",
            "generator_grad_norm_after_first_backward",
            "no_context_encoder_parameters_in_rag_sequence_model",
        ],
    },
    "retrieval": {
        "n_docs": RAG_SEQUENCE_N_DOCS,
        "vector_size": RAG_SEQUENCE_VECTOR_SIZE,
        "max_query_length": RAG_SEQUENCE_MAX_QUERY_LENGTH,
        "max_combined_length": RAG_SEQUENCE_MAX_COMBINED_LENGTH,
    },
    "training": {
        "epochs": RAG_SEQUENCE_EPOCHS,
        "learning_rate": RAG_SEQUENCE_LR,
        "warmup_ratio": RAG_SEQUENCE_WARMUP_RATIO,
        "weight_decay": RAG_SEQUENCE_WEIGHT_DECAY,
        "per_device_train_batch_size": RAG_SEQUENCE_PER_DEVICE_TRAIN_BATCH_SIZE,
        "per_device_eval_batch_size": RAG_SEQUENCE_PER_DEVICE_EVAL_BATCH_SIZE,
        "grad_accum": RAG_SEQUENCE_GRAD_ACCUM,
        "max_grad_norm": RAG_SEQUENCE_MAX_GRAD_NORM,
        "bf16": RAG_SEQUENCE_BF16,
        "fp16": RAG_SEQUENCE_FP16,
        "max_train_samples": RAG_SEQUENCE_MAX_TRAIN_SAMPLES,
        "max_dev_samples": RAG_SEQUENCE_MAX_DEV_SAMPLES,
    },
    "image": {
        "local": RAG_SEQUENCE_IMAGE_LOCAL,
        "remote": RAG_SEQUENCE_TEST_IMAGE,
    },
    "minio": {
        "bucket": RAG_SEQUENCE_MINIO_BUCKET,
        "input_prefix": RAG_SEQUENCE_MINIO_INPUT_PREFIX,
        "output_prefix": RAG_SEQUENCE_MINIO_OUTPUT_PREFIX,
        "endpoint_public": f"{CONFIG['minio']['public_host']}:{CONFIG['minio']['api_port']}",
        "access_key_masked": mask_secret(CONFIG["minio"]["access_key"]),
        "secret_key_masked": mask_secret(CONFIG["minio"]["secret_key"]),
    },
    "minio_objects": {
        "report": RAG_SEQUENCE_REPORT_OBJECT_NAME,
        "model_archive": RAG_SEQUENCE_MODEL_ARCHIVE_OBJECT_NAME,
        "train_dataset": RAG_SEQUENCE_TRAIN_DATASET_OBJECT_NAME,
        "dev_dataset": RAG_SEQUENCE_DEV_DATASET_OBJECT_NAME,
        "logs": RAG_SEQUENCE_LOG_OBJECT_NAME,
        "status_finished": RAG_SEQUENCE_STATUS_FINISHED_OBJECT_NAME,
        "status_error": RAG_SEQUENCE_STATUS_ERROR_OBJECT_NAME,
    },
    "artifacts": {
        "config": str(RAG_SEQUENCE_CFG_PATH),
        "input_sync": str(RAG_SEQUENCE_INPUT_SYNC_PATH),
        "image_build": str(RAG_SEQUENCE_IMAGE_BUILD_PATH),
        "context_archive": str(RAG_SEQUENCE_CONTEXT_ARCHIVE),
        "helper_script": str(RAG_SEQUENCE_CLI_HELPER_PATH),
        "result_json_local": str(RAG_SEQUENCE_RESULT_LOCAL_PATH),
        "summary": str(RAG_SEQUENCE_SUMMARY_PATH),
    },
}

write_json(RAG_SEQUENCE_CFG_PATH, rag_sequence_cfg)

print("=== section_3_3_rag_sequence_config ===")
print(json.dumps(rag_sequence_cfg, ensure_ascii=False, indent=2))

print("\n=== section_3_3_rag_sequence_input_sync ===")
print(json.dumps(rag_sequence_input_sync, ensure_ascii=False, indent=2))

print("\n=== section_3_3_rag_sequence_image_build ===")
print(json.dumps(rag_sequence_image_build, ensure_ascii=False, indent=2))

# %%
# 3.3.3 Wybór oferty RTX 5090 i uruchomienie treningu RAG-Sequence na Vast.ai

rag_sequence_image_build = load_json_if_exists(RAG_SEQUENCE_IMAGE_BUILD_PATH) or {}
rag_sequence_input_sync = load_json_if_exists(RAG_SEQUENCE_INPUT_SYNC_PATH) or {}

rag_sequence_offer_search = {"search_ok": False, "selected_offer": None, "candidate_offers": [], "raw": None, "error": None}
rag_sequence_instance_create = {
    "instance_id": None,
    "create_ok": False,
    "label": RAG_SEQUENCE_INSTANCE_LABEL,
    "image": RAG_SEQUENCE_TEST_IMAGE,
    "remote_result_path": RAG_SEQUENCE_RESULT_REMOTE_PATH,
    "remote_status_path": RAG_SEQUENCE_STATUS_REMOTE_PATH,
    "create_attempts": [],
    "create_error": None,
}

api_probe_3_3 = vast_api_request("GET", "/users/current/", timeout=60)

if not api_probe_3_3.get("ok"):
    rag_sequence_instance_create["create_error"] = "Brak poprawnej autoryzacji do API Vast.ai. Sprawdź VAST_API_KEY."
elif not docker_image_ref_looks_remote(RAG_SEQUENCE_TEST_IMAGE):
    rag_sequence_instance_create["create_error"] = "Obraz docelowy nie wygląda jak zdalny ref. Ustaw DOCKER_IMAGE_RAG_SEQUENCE_REMOTE albo DOCKERHUB_USERNAME."
elif not rag_sequence_image_build.get("build_ok"):
    rag_sequence_instance_create["create_error"] = f"Obraz Docker dla sekcji 3.3 nie został poprawnie zbudowany. Sprawdź: {RAG_SEQUENCE_IMAGE_BUILD_PATH}"
elif not rag_sequence_image_build.get("push_ok"):
    rag_sequence_instance_create["create_error"] = f"Obraz Docker dla sekcji 3.3 nie został wypchnięty do rejestru. Sprawdź: {RAG_SEQUENCE_IMAGE_BUILD_PATH}"
elif not rag_sequence_input_sync.get("uploads"):
    rag_sequence_instance_create["create_error"] = f"Nie potwierdzono wysłania wejścia do MinIO. Sprawdź: {RAG_SEQUENCE_INPUT_SYNC_PATH}"
elif not (rag_sequence_input_sync.get("retriever_archive_stat") or {}).get("exists"):
    rag_sequence_instance_create["create_error"] = f"Nie potwierdzono obecności archiwum RagRetriever w MinIO. Sprawdź: {RAG_SEQUENCE_INPUT_SYNC_PATH}"
elif not (rag_sequence_input_sync.get("bart_model_archive_stat") or {}).get("exists"):
    rag_sequence_instance_create["create_error"] = f"Nie potwierdzono obecności archiwum dostrojonego BART-a w MinIO. Sprawdź: {RAG_SEQUENCE_INPUT_SYNC_PATH}"
else:
    search_result = search_rtx5090_offers_for_notebook_5()
    rag_sequence_offer_search["raw"] = search_result
    rag_sequence_offer_search["candidate_offers"] = search_result.get("candidate_offers") or []
    rag_sequence_offer_search["selected_offer"] = search_result.get("selected_offer")
    rag_sequence_offer_search["search_ok"] = bool(search_result.get("selected_offer"))

    if not rag_sequence_offer_search["search_ok"]:
        rag_sequence_instance_create["create_error"] = "Nie znaleziono kompatybilnej oferty Vast.ai: RTX 5090, Europa-only, upload/download >= 2000 Mbps."
    else:
        masked_env = {
            k: (mask_secret(v) if k in {"MINIO_ACCESS_KEY", "MINIO_SECRET_KEY"} else mask_secret(v, keep_start=8, keep_end=4) if k == "RAG_SEQUENCE_TOKEN" else v)
            for k, v in RAG_SEQUENCE_ONSTART_ENV.items()
        }
        for idx, offer in enumerate(tqdm(rag_sequence_offer_search["candidate_offers"][: int(CONFIG["vast"]["max_candidates_to_try"])], desc="3.3 create attempts", unit="offer"), 1):
            offer_id = safe_int(offer.get("id"))
            if offer_id is None:
                continue
            create_body = {
                "image": RAG_SEQUENCE_TEST_IMAGE,
                "label": RAG_SEQUENCE_INSTANCE_LABEL,
                "disk": RAG_SEQUENCE_DISK_GB,
                "runtype": "ssh_direct",
                "target_state": "running",
                "cancel_unavail": True,
                "onstart": RAG_SEQUENCE_ONSTART_CMD,
                "env": RAG_SEQUENCE_ONSTART_ENV,
            }
            create_resp = vast_api_request("PUT", f"/asks/{offer_id}/", json_body=create_body, timeout=120)
            create_json = create_resp.get("json") or {}
            instance_id = safe_int(create_json.get("new_contract"))
            rag_sequence_instance_create["create_attempts"].append({
                "attempt_no": idx,
                "offer": offer,
                "create_body": {**create_body, "env": masked_env},
                "response": {"ok": create_resp.get("ok"), "status_code": create_resp.get("status_code"), "body_preview": (create_resp.get("text") or "")[:1200], "json": sanitize_instance_create_json(create_json)},
                "instance_id": instance_id,
            })
            if create_resp.get("ok") and create_json.get("success") is True and instance_id is not None:
                rag_sequence_instance_create["instance_id"] = int(instance_id)
                rag_sequence_instance_create["create_ok"] = True
                rag_sequence_instance_create["created_from_offer"] = offer
                break
        if not rag_sequence_instance_create["create_ok"] and rag_sequence_instance_create["create_error"] is None:
            rag_sequence_instance_create["create_error"] = "Nie udało się utworzyć instancji z żadnej kompatybilnej oferty."

write_json(RAG_SEQUENCE_OFFER_SEARCH_PATH, rag_sequence_offer_search)
write_json(RAG_SEQUENCE_INSTANCE_CREATE_PATH, rag_sequence_instance_create)

print("=== section_3_3_rag_sequence_offer_search ===")
print(json.dumps(rag_sequence_offer_search, ensure_ascii=False, indent=2))
print("\n=== section_3_3_rag_sequence_instance_create ===")
print(json.dumps(rag_sequence_instance_create, ensure_ascii=False, indent=2))


# %%
# 3.3.4 Odbiór artefaktów RAG-Sequence z MinIO, walidacja i usunięcie instancji

minio_client = minio_client_local()


def wait_for_rag_sequence_terminal_signal_3_3(client: Minio, bucket_name: str, output_prefix: str, *, retries: int = 720, sleep_s: float = 10.0) -> Dict[str, Any]:
    finished_obj = f"{output_prefix}/status/finished.json"
    error_obj = f"{output_prefix}/status/error.json"
    report_obj = f"{output_prefix}/reports/rag_sequence_result.json"
    history = []
    iterator = tqdm(range(1, retries + 1), desc="3.3 wait terminal signal", unit="poll")
    for attempt in iterator:
        snapshot = {"attempt": attempt, "finished_exists": False, "error_exists": False, "report_exists": False}
        for key, object_name in [("finished_exists", finished_obj), ("error_exists", error_obj), ("report_exists", report_obj)]:
            try:
                stat = client.stat_object(bucket_name, object_name)
                snapshot[key] = True
                snapshot[f"{key}_size_bytes"] = int(getattr(stat, "size", 0))
            except Exception:
                pass
        history.append(snapshot)
        if snapshot["finished_exists"]:
            return {"ok": True, "signal": "finished", "attempt": attempt, "history": history}
        if snapshot["error_exists"]:
            return {"ok": True, "signal": "error", "attempt": attempt, "history": history}
        time.sleep(sleep_s)
    return {"ok": False, "signal": None, "attempt": retries, "history": history}


def minio_download_object_3_3(client: Minio, bucket_name: str, object_name: str, local_path: Path) -> Dict[str, Any]:
    local_path = Path(local_path)
    local_path.parent.mkdir(parents=True, exist_ok=True)
    client.fget_object(bucket_name, object_name, str(local_path))
    stat = client.stat_object(bucket_name, object_name)
    return {"ok": True, "bucket": bucket_name, "object_name": object_name, "local_path": str(local_path), "size_bytes": int(getattr(stat, "size", local_path.stat().st_size)), "etag": getattr(stat, "etag", None)}


def list_instances_3_3() -> Dict[str, Any]:
    resp = vast_api_request("GET", "/instances/", timeout=60)
    items = normalize_instances(resp.get("json"))
    return {"response_meta": {"ok": resp.get("ok"), "status_code": resp.get("status_code"), "body_preview": (resp.get("text") or "")[:1000]}, "instances": items, "instances_summary": [summarize_instance(x) for x in items]}


def get_instance_details_3_3(instance_id: int) -> Dict[str, Any]:
    resp = vast_api_request("GET", f"/instances/{int(instance_id)}/", timeout=60)
    items = normalize_instances(resp.get("json"))
    inst = items[0] if items else {}
    if not inst:
        matches = [x for x in (list_instances_3_3().get("instances") or []) if safe_int(x.get("id")) == int(instance_id)]
        if matches:
            inst = matches[0]
    return {"response_meta": {"ok": resp.get("ok"), "status_code": resp.get("status_code"), "body_preview": (resp.get("text") or "")[:1000]}, "instance": inst, "instance_summary": summarize_instance(inst) if inst else {}}


def destroy_instance_3_3(instance_id: int) -> Dict[str, Any]:
    resp = vast_api_request("DELETE", f"/instances/{int(instance_id)}/", timeout=90)
    return {"ok": resp.get("ok"), "status_code": resp.get("status_code"), "body_preview": (resp.get("text") or "")[:1000], "json": resp.get("json")}


def wait_for_instance_absent_3_3(instance_id: int, *, retries: int = 36, sleep_s: float = 5.0) -> Dict[str, Any]:
    history = []
    for attempt in tqdm(range(1, retries + 1), desc="3.3 cleanup wait", unit="poll"):
        detail = get_instance_details_3_3(instance_id)
        listed_ids = {safe_int(x.get("id")) for x in (list_instances_3_3().get("instances") or []) if safe_int(x.get("id")) is not None}
        inst = detail.get("instance") or {}
        visible = int(instance_id) in listed_ids or bool(inst)
        history.append({"attempt": attempt, "visible": visible, "actual_status": inst.get("actual_status"), "cur_state": inst.get("cur_state")})
        if not visible or str(inst.get("actual_status") or "").lower() == "destroyed":
            return {"ok": True, "attempt": attempt, "history": history}
        time.sleep(sleep_s)
    return {"ok": False, "attempt": retries, "history": history}

try:
    if RAG_SEQUENCE_RESULT_LOCAL_PATH.exists():
        RAG_SEQUENCE_RESULT_LOCAL_PATH.unlink()
except Exception:
    pass

rag_sequence_remote_validation = {
    "instance_id": rag_sequence_instance_create.get("instance_id"),
    "bucket": RAG_SEQUENCE_MINIO_BUCKET,
    "output_prefix": RAG_SEQUENCE_MINIO_OUTPUT_PREFIX,
    "report_object_name": RAG_SEQUENCE_REPORT_OBJECT_NAME,
    "model_archive_object_name": RAG_SEQUENCE_MODEL_ARCHIVE_OBJECT_NAME,
    "local_result_path": str(RAG_SEQUENCE_RESULT_LOCAL_PATH),
    "terminal_wait": None,
    "download_result": None,
    "result_file_present": False,
    "result_json_valid": False,
    "result_json": None,
    "validation": None,
    "rag_sequence_pipeline_ok": False,
    "skip_reason": None,
    "output_objects_stat": None,
    "output_prefix_listing": None,
}

instance_id = rag_sequence_instance_create.get("instance_id")
if instance_id is None:
    rag_sequence_remote_validation["skip_reason"] = "Brak instance_id — poprzednia komórka nie utworzyła instancji."
else:
    rag_sequence_remote_validation["terminal_wait"] = wait_for_rag_sequence_terminal_signal_3_3(minio_client, RAG_SEQUENCE_MINIO_BUCKET, RAG_SEQUENCE_MINIO_OUTPUT_PREFIX, retries=env_int("RAG_SEQUENCE_TERMINAL_RETRIES", 720), sleep_s=env_float("RAG_SEQUENCE_TERMINAL_SLEEP_S", 10.0))
    report_wait = wait_for_minio_object_3_1(minio_client, RAG_SEQUENCE_MINIO_BUCKET, RAG_SEQUENCE_REPORT_OBJECT_NAME, retries=env_int("RAG_SEQUENCE_REPORT_RETRIES", 60), sleep_s=env_float("RAG_SEQUENCE_REPORT_SLEEP_S", 10.0), desc="3.3 wait report")
    rag_sequence_remote_validation["report_wait"] = report_wait
    if report_wait.get("ok"):
        rag_sequence_remote_validation["download_result"] = minio_download_object_3_3(minio_client, RAG_SEQUENCE_MINIO_BUCKET, RAG_SEQUENCE_REPORT_OBJECT_NAME, RAG_SEQUENCE_RESULT_LOCAL_PATH)

rag_sequence_remote_validation["output_objects_stat"] = {
    "report": minio_stat_safe(minio_client, RAG_SEQUENCE_MINIO_BUCKET, RAG_SEQUENCE_REPORT_OBJECT_NAME),
    "model_archive": minio_stat_safe(minio_client, RAG_SEQUENCE_MINIO_BUCKET, RAG_SEQUENCE_MODEL_ARCHIVE_OBJECT_NAME),
    "train_dataset": minio_stat_safe(minio_client, RAG_SEQUENCE_MINIO_BUCKET, RAG_SEQUENCE_TRAIN_DATASET_OBJECT_NAME),
    "dev_dataset": minio_stat_safe(minio_client, RAG_SEQUENCE_MINIO_BUCKET, RAG_SEQUENCE_DEV_DATASET_OBJECT_NAME),
    "logs": minio_stat_safe(minio_client, RAG_SEQUENCE_MINIO_BUCKET, RAG_SEQUENCE_LOG_OBJECT_NAME),
    "status_finished": minio_stat_safe(minio_client, RAG_SEQUENCE_MINIO_BUCKET, RAG_SEQUENCE_STATUS_FINISHED_OBJECT_NAME),
    "status_error": minio_stat_safe(minio_client, RAG_SEQUENCE_MINIO_BUCKET, RAG_SEQUENCE_STATUS_ERROR_OBJECT_NAME),
}
rag_sequence_remote_validation["output_prefix_listing"] = minio_list_prefix_safe(minio_client, RAG_SEQUENCE_MINIO_BUCKET, RAG_SEQUENCE_MINIO_OUTPUT_PREFIX)
rag_sequence_remote_validation["result_file_present"] = Path(RAG_SEQUENCE_RESULT_LOCAL_PATH).exists()
parsed = read_json_file_safe(Path(RAG_SEQUENCE_RESULT_LOCAL_PATH)) if Path(RAG_SEQUENCE_RESULT_LOCAL_PATH).exists() else {"ok": False, "error": "Nie pobrano raportu result JSON z MinIO.", "json": None}
rag_sequence_remote_validation["result_json_read"] = {"ok": parsed.get("ok"), "error": parsed.get("error"), "warning": parsed.get("warning")}

if parsed.get("ok"):
    payload = parsed.get("json") or {}
    rag_sequence_remote_validation["result_json_valid"] = True
    rag_sequence_remote_validation["result_json"] = payload
    gpu = payload.get("gpu") or {}; fixed = payload.get("fixed_nonparametric_memory") or {}; retr = payload.get("retriever") or {}; data = payload.get("dataset_build") or {}; model = payload.get("rag_model") or {}; counts = model.get("trainable_parameter_counts") or {}; train = payload.get("training") or {}; smoke = payload.get("smoke_generation") or {}; mini = payload.get("minio") or {}; obj = rag_sequence_remote_validation["output_objects_stat"] or {}
    validation = {
        "ok_flag": payload.get("ok") is True,
        "test_ok": payload.get("test") == "rag-sequence-finetuning",
        "token_ok": payload.get("token") == RAG_SEQUENCE_TOKEN,
        "gpu_cuda_ok": gpu.get("cuda_available") is True,
        "gpu_smoke_ok": ((gpu.get("smoke_test") or {}).get("ok") is True),
        "fixed_faiss_index_ok": fixed.get("faiss_index_fixed") is True,
        "fixed_document_embeddings_ok": fixed.get("document_embeddings_fixed") is True,
        "context_encoder_not_trained_ok": fixed.get("dpr_context_encoder_loaded_for_training") is False,
        "retriever_loaded_ok": retr.get("loaded_ok") is True,
        "faiss_ntotal_matches_rows_ok": int(retr.get("faiss_ntotal") or -1) == int(retr.get("dataset_num_rows") or -2),
        "train_dataset_written_ok": int(((data.get("train") or {}).get("written")) or 0) > 0,
        "dev_dataset_written_ok": int(((data.get("dev") or {}).get("written")) or 0) > 0,
        "rag_model_initialized_ok": model.get("initialized_ok") is True,
        "question_encoder_trainable_ok": int(counts.get("question_encoder_trainable") or 0) > 0,
        "generator_trainable_ok": int(counts.get("generator_trainable") or 0) > 0,
        "context_encoder_trainable_absent_ok": model.get("trains_context_encoder") is False,
        "training_steps_ok": int(train.get("update_steps") or 0) > 0,
        "training_eval_loss_present_ok": ((train.get("eval_metrics") or {}).get("loss") is not None),
        "model_archive_nonempty_ok": int(model.get("model_archive_size_bytes") or 0) > 0,
        "smoke_generation_nonempty_ok": smoke.get("generated_nonempty") is True,
        "payload_uploads_ok": mini.get("all_uploads_ok") is True,
        "report_object_exists_ok": (obj.get("report") or {}).get("exists") is True,
        "model_archive_object_exists_ok": (obj.get("model_archive") or {}).get("exists") is True,
        "train_dataset_object_exists_ok": (obj.get("train_dataset") or {}).get("exists") is True,
        "dev_dataset_object_exists_ok": (obj.get("dev_dataset") or {}).get("exists") is True,
        "logs_object_exists_ok": (obj.get("logs") or {}).get("exists") is True,
        "status_finished_exists_ok": (obj.get("status_finished") or {}).get("exists") is True,
    }
    validation["all_required_output_objects_exist"] = all([validation["report_object_exists_ok"], validation["model_archive_object_exists_ok"], validation["train_dataset_object_exists_ok"], validation["dev_dataset_object_exists_ok"], validation["logs_object_exists_ok"]])
    rag_sequence_remote_validation["validation"] = validation
    rag_sequence_remote_validation["rag_sequence_pipeline_ok"] = all(validation.values())

write_json(RAG_SEQUENCE_REMOTE_VALIDATION_PATH, rag_sequence_remote_validation)

rag_sequence_cleanup = {"instance_id": instance_id, "keep_instance": RAG_SEQUENCE_KEEP_INSTANCE, "destroy_response": None, "confirmed_gone": False}
if instance_id is not None and not RAG_SEQUENCE_KEEP_INSTANCE:
    destroy_response = destroy_instance_3_3(int(instance_id))
    rag_sequence_cleanup["destroy_response"] = destroy_response
    if destroy_response.get("ok"):
        absent = wait_for_instance_absent_3_3(int(instance_id), retries=36, sleep_s=5.0)
        rag_sequence_cleanup["confirmed_gone"] = absent.get("ok") is True
        rag_sequence_cleanup["wait_absent"] = absent
elif instance_id is not None:
    rag_sequence_cleanup["destroy_response"] = {"ok": False, "body_preview": "VAST_KEEP_INSTANCE=true — instancja pozostawiona do debugowania."}
else:
    rag_sequence_cleanup["destroy_response"] = {"ok": False, "body_preview": "Nie było instancji do usunięcia."}
write_json(RAG_SEQUENCE_CLEANUP_PATH, rag_sequence_cleanup)

validation = rag_sequence_remote_validation.get("validation") or {}
section_3_3_summary = {
    "criterion_1_dependencies_passed": RAG_SEQUENCE_RETRIEVER_SUMMARY.get("passed") is True and RAG_SEQUENCE_BART_SUMMARY.get("passed") is True,
    "criterion_2_inputs_uploaded_to_minio": bool((load_json_if_exists(RAG_SEQUENCE_INPUT_SYNC_PATH) or {}).get("uploads")),
    "criterion_3_retriever_archive_exists": ((load_json_if_exists(RAG_SEQUENCE_INPUT_SYNC_PATH) or {}).get("retriever_archive_stat") or {}).get("exists") is True,
    "criterion_4_bart_archive_exists": ((load_json_if_exists(RAG_SEQUENCE_INPUT_SYNC_PATH) or {}).get("bart_model_archive_stat") or {}).get("exists") is True,
    "criterion_5_image_remote_ref_ok": docker_image_ref_looks_remote(RAG_SEQUENCE_TEST_IMAGE),
    "criterion_6_image_built": (load_json_if_exists(RAG_SEQUENCE_IMAGE_BUILD_PATH) or {}).get("build_ok") is True,
    "criterion_7_image_pushed": (load_json_if_exists(RAG_SEQUENCE_IMAGE_BUILD_PATH) or {}).get("push_ok") is True,
    "criterion_8_api_auth_ok": api_probe_3_3.get("ok") is True,
    "criterion_9_offer_selected": bool((load_json_if_exists(RAG_SEQUENCE_OFFER_SEARCH_PATH) or {}).get("selected_offer")),
    "criterion_10_instance_created": rag_sequence_instance_create.get("create_ok") is True,
    "criterion_11_report_downloaded": rag_sequence_remote_validation.get("result_file_present") is True,
    "criterion_12_result_json_valid": rag_sequence_remote_validation.get("result_json_valid") is True,
    "criterion_13_gpu_confirmed": validation.get("gpu_cuda_ok") is True,
    "criterion_14_fixed_nonparametric_memory": validation.get("fixed_faiss_index_ok") is True and validation.get("fixed_document_embeddings_ok") is True and validation.get("context_encoder_not_trained_ok") is True,
    "criterion_15_retriever_loaded": validation.get("retriever_loaded_ok") is True,
    "criterion_16_rag_model_initialized": validation.get("rag_model_initialized_ok") is True,
    "criterion_17_question_encoder_trainable": validation.get("question_encoder_trainable_ok") is True,
    "criterion_18_generator_trainable": validation.get("generator_trainable_ok") is True,
    "criterion_19_context_encoder_not_trained": validation.get("context_encoder_trainable_absent_ok") is True,
    "criterion_20_training_steps_done": validation.get("training_steps_ok") is True,
    "criterion_21_eval_loss_present": validation.get("training_eval_loss_present_ok") is True,
    "criterion_22_model_archive_created": validation.get("model_archive_nonempty_ok") is True,
    "criterion_23_smoke_generation_ok": validation.get("smoke_generation_nonempty_ok") is True,
    "criterion_24_required_output_objects_exist": validation.get("all_required_output_objects_exist") is True,
    "criterion_25_pipeline_ok": rag_sequence_remote_validation.get("rag_sequence_pipeline_ok") is True,
    "criterion_26_instance_destroyed_or_not_created": rag_sequence_cleanup.get("confirmed_gone") is True or rag_sequence_cleanup.get("instance_id") is None,
    "criterion_27_no_debug_keep_instance": RAG_SEQUENCE_KEEP_INSTANCE is False,
    "fine_tuned_rag_sequence_model_object": RAG_SEQUENCE_MODEL_ARCHIVE_OBJECT_NAME,
    "retriever_dependency_object": RAG_SEQUENCE_RETRIEVER_ARCHIVE_OBJECT,
    "generator_dependency_object": RAG_SEQUENCE_BART_MODEL_ARCHIVE_OBJECT,
    "artifacts": {"config": str(RAG_SEQUENCE_CFG_PATH), "input_sync": str(RAG_SEQUENCE_INPUT_SYNC_PATH), "image_build": str(RAG_SEQUENCE_IMAGE_BUILD_PATH), "offer_search": str(RAG_SEQUENCE_OFFER_SEARCH_PATH), "instance_create": str(RAG_SEQUENCE_INSTANCE_CREATE_PATH), "remote_validation": str(RAG_SEQUENCE_REMOTE_VALIDATION_PATH), "cleanup": str(RAG_SEQUENCE_CLEANUP_PATH), "summary": str(RAG_SEQUENCE_SUMMARY_PATH), "result_json": str(RAG_SEQUENCE_RESULT_LOCAL_PATH)},
    "minio_objects": {"report": RAG_SEQUENCE_REPORT_OBJECT_NAME, "model_archive": RAG_SEQUENCE_MODEL_ARCHIVE_OBJECT_NAME, "train_dataset": RAG_SEQUENCE_TRAIN_DATASET_OBJECT_NAME, "dev_dataset": RAG_SEQUENCE_DEV_DATASET_OBJECT_NAME, "logs": RAG_SEQUENCE_LOG_OBJECT_NAME},
}
section_3_3_summary["passed"] = all(value is True for key, value in section_3_3_summary.items() if key.startswith("criterion_"))
write_json(RAG_SEQUENCE_SUMMARY_PATH, section_3_3_summary)

print("=== section_3_3_rag_sequence_remote_validation ===")
print(json.dumps(rag_sequence_remote_validation, ensure_ascii=False, indent=2))
print("\n=== section_3_3_rag_sequence_cleanup ===")
print(json.dumps(rag_sequence_cleanup, ensure_ascii=False, indent=2))
print("\n=== section_3_3_summary ===")
print(json.dumps(section_3_3_summary, ensure_ascii=False, indent=2))

print("\n=== WYNIK 3.3:", "ZALICZONE" if section_3_3_summary["passed"] else "DO WERYFIKACJI", "===")


# %% [markdown]
# **Interpretacja oczekiwanego wyniku sekcji 3.3**
# 
# Po poprawnym wykonaniu komórek sekcji 3.3 plik `section_3_3_summary.json` powinien zawierać `passed: true` oraz pole `fine_tuned_rag_sequence_model_object` wskazujące archiwum dostrojonego modelu RAG-Sequence w MinIO.
# 
# Najważniejsze artefakty sekcji:
# 
# - `section_3_3_summary.json` — końcowy werdykt sekcji,
# - `section_3_3_rag_sequence_remote_validation.json` — szczegółowa walidacja raportu z kontenera,
# - `model/rag_sequence_model.tar.gz` w MinIO — dostrojony model `RagSequenceForGeneration`,
# - `datasets/train.rag_sequence.jsonl` i `datasets/dev.rag_sequence.jsonl` w MinIO — pomocnicze zbiory pytań i odpowiedzi użyte do treningu RAG,
# - `logs/rag_sequence_train.log` w MinIO — pełny log inicjalizacji retrievera, składania modelu i treningu.
# 
# Walidacja sprawdza osobno, czy trenowane były parametry DPR question encodera oraz generatora BART, a także czy pamięć nieparametryczna pozostała stała: indeks FAISS, embeddingi dokumentów i reprezentacje przygotowane przez DPR context encoder nie są przeliczane ani trenowane w sekcji 3.3.
# 

# %% [markdown]
# ### 3.4 - Inferencja i ewaluacja KILT

# %% [markdown]
# **Cel sekcji 3.4**
# 
# W tej sekcji realizujemy zadanie nr 4: uruchamiamy inferencję dostrojonym modelem `RagSequenceForGeneration` z sekcji 3.3, zapisujemy predykcje w formacie KILT, wykonujemy ewaluację KILT i zestawiamy wyniki z referencyjnym pipeline'em z `notebook_4`.
# 
# Pipeline sekcji 3.4:
# 
# 1. wykorzystuje artefakt modelu RAG-Sequence z sekcji 3.3 oraz stały `RagRetriever` z sekcji 3.1,
# 2. pobiera `test.jsonl` z bundla `dataset_ks_100MB__tasks_3pct`,
# 3. generuje odpowiedzi na GPU w kontenerze Vast.ai,
# 4. zapisuje predykcje KILT z polem `output[0].answer` i listą `output[0].provenance`,
# 5. uruchamia `kilt/eval_downstream.py` i `kilt/eval_retrieval.py`,
# 6. zapisuje predykcje, metryki, logi i raport do MinIO,
# 7. usuwa instancję po zakończeniu,
# 8. porównuje metryki RAG-Sequence z wynikami `notebook_4`.
# 
# Za zaliczenie sekcji uznajemy sytuację, w której istnieje poprawny raport z inferencji, predykcje KILT zostały zapisane, ewaluacja zwróciła metryki downstream i retrieval, artefakty znajdują się w MinIO, instancja została usunięta, a na końcu powstał plik porównania z `notebook_4`.
# 

# %%

# 3.4.1 Konfiguracja zadania 4: inferencja RAG-Sequence, KILT eval i porównanie z notebook_4

from tqdm.auto import tqdm
import tarfile
import textwrap
import uuid
import inspect
from pathlib import Path
from typing import Dict, Any, List, Optional, Iterable, Tuple

try:
    from minio import Minio
except Exception as e:
    raise ImportError("Brak biblioteki 'minio'. Zainstaluj: pip install minio") from e


RAG_SEQUENCE_EVAL_SECTION_DIR = VAST_DIR / "section_3_4_rag_sequence_eval"
RAG_SEQUENCE_EVAL_SECTION_DIR.mkdir(parents=True, exist_ok=True)

RAG_SEQUENCE_EVAL_SOURCE_BUNDLE_DIR = Path(
    env_str("RAG_SEQUENCE_EVAL_SOURCE_BUNDLE_DIR", str(BUNDLE_DIR))
).expanduser().resolve()

RAG_SEQUENCE_EVAL_SOURCE_TEST = RAG_SEQUENCE_EVAL_SOURCE_BUNDLE_DIR / "test.jsonl"
RAG_SEQUENCE_EVAL_SOURCE_STATS = RAG_SEQUENCE_EVAL_SOURCE_BUNDLE_DIR / "statistics.json"

assert RAG_SEQUENCE_EVAL_SOURCE_TEST.exists(), (
    f"Brak pliku test.jsonl: {RAG_SEQUENCE_EVAL_SOURCE_TEST}"
)

RAG_SEQUENCE_EVAL_RETRIEVER_SUMMARY_PATH = Path(
    globals().get("RAG_RETRIEVER_SUMMARY_PATH", ARTIFACTS_DIR / "section_3_1_summary.json")
)
RAG_SEQUENCE_EVAL_RETRIEVER_CFG_PATH = Path(
    globals().get("RAG_RETRIEVER_CFG_PATH", ARTIFACTS_DIR / "section_3_1_rag_retriever_config.json")
)
RAG_SEQUENCE_EVAL_RAG_SUMMARY_PATH = Path(
    globals().get("RAG_SEQUENCE_SUMMARY_PATH", ARTIFACTS_DIR / "section_3_3_summary.json")
)
RAG_SEQUENCE_EVAL_RAG_CFG_PATH = Path(
    globals().get("RAG_SEQUENCE_CFG_PATH", ARTIFACTS_DIR / "section_3_3_rag_sequence_config.json")
)
RAG_SEQUENCE_EVAL_RAG_VALIDATION_PATH = Path(
    globals().get("RAG_SEQUENCE_REMOTE_VALIDATION_PATH", ARTIFACTS_DIR / "section_3_3_rag_sequence_remote_validation.json")
)

RAG_SEQUENCE_EVAL_RETRIEVER_SUMMARY = load_json_if_exists(RAG_SEQUENCE_EVAL_RETRIEVER_SUMMARY_PATH) or {}
RAG_SEQUENCE_EVAL_RETRIEVER_CFG = load_json_if_exists(RAG_SEQUENCE_EVAL_RETRIEVER_CFG_PATH) or {}
RAG_SEQUENCE_EVAL_RAG_SUMMARY = load_json_if_exists(RAG_SEQUENCE_EVAL_RAG_SUMMARY_PATH) or {}
RAG_SEQUENCE_EVAL_RAG_CFG = load_json_if_exists(RAG_SEQUENCE_EVAL_RAG_CFG_PATH) or {}
RAG_SEQUENCE_EVAL_RAG_VALIDATION = load_json_if_exists(RAG_SEQUENCE_EVAL_RAG_VALIDATION_PATH) or {}

assert RAG_SEQUENCE_EVAL_RETRIEVER_SUMMARY.get("passed") is True, (
    "Sekcja 3.4 wymaga poprawnie zakończonej sekcji 3.1, ponieważ używa tego samego RagRetrievera. "
    f"Sprawdź: {RAG_SEQUENCE_EVAL_RETRIEVER_SUMMARY_PATH}"
)
assert RAG_SEQUENCE_EVAL_RAG_SUMMARY.get("passed") is True, (
    "Sekcja 3.4 wymaga poprawnie zakończonej sekcji 3.3, ponieważ używa dostrojonego RAG-Sequence. "
    f"Sprawdź: {RAG_SEQUENCE_EVAL_RAG_SUMMARY_PATH}"
)

RAG_SEQUENCE_EVAL_RETRIEVER_ARCHIVE_OBJECT = env_str(
    "RAG_SEQUENCE_EVAL_RETRIEVER_ARCHIVE_OBJECT",
    RAG_SEQUENCE_EVAL_RAG_SUMMARY.get("retriever_dependency_object")
    or ((RAG_SEQUENCE_EVAL_RAG_CFG.get("dependencies") or {}).get("retriever_archive_object"))
    or ((RAG_SEQUENCE_EVAL_RETRIEVER_CFG.get("minio_objects") or {}).get("archive"))
    or ((RAG_SEQUENCE_EVAL_RETRIEVER_SUMMARY.get("minio_objects") or {}).get("archive"))
    or "",
)
RAG_SEQUENCE_EVAL_MODEL_ARCHIVE_OBJECT = env_str(
    "RAG_SEQUENCE_EVAL_MODEL_ARCHIVE_OBJECT",
    RAG_SEQUENCE_EVAL_RAG_SUMMARY.get("fine_tuned_rag_sequence_model_object")
    or ((RAG_SEQUENCE_EVAL_RAG_CFG.get("minio_objects") or {}).get("model_archive"))
    or ((RAG_SEQUENCE_EVAL_RAG_SUMMARY.get("minio_objects") or {}).get("model_archive"))
    or "",
)

assert RAG_SEQUENCE_EVAL_RETRIEVER_ARCHIVE_OBJECT, (
    "Nie udało się ustalić obiektu MinIO z archiwum RagRetriever z sekcji 3.1/3.3."
)
assert RAG_SEQUENCE_EVAL_MODEL_ARCHIVE_OBJECT, (
    "Nie udało się ustalić obiektu MinIO z archiwum dostrojonego RAG-Sequence z sekcji 3.3."
)

RAG_SEQUENCE_EVAL_TOKEN = env_str("RAG_SEQUENCE_EVAL_TOKEN", f"RAGSEQEVAL_OK_{uuid.uuid4().hex[:12]}")
RAG_SEQUENCE_EVAL_INSTANCE_LABEL = env_str(
    "VAST_INSTANCE_LABEL_3_4",
    f"{CONFIG['vast']['instance_label']}-rag-sequence-eval",
)
RAG_SEQUENCE_EVAL_KEEP_INSTANCE = env_bool("VAST_KEEP_INSTANCE", False)
RAG_SEQUENCE_EVAL_DISK_GB = env_int(
    "VAST_SECTION_3_4_DISK_GB",
    max(140, int(CONFIG["vast"]["disk_gb"])),
)

RAG_SEQUENCE_EVAL_DPR_QUESTION_MODEL = env_str(
    "RAG_SEQUENCE_EVAL_DPR_QUESTION_MODEL",
    str(CONFIG["models"].get("dpr_question") or "facebook/dpr-question_encoder-single-nq-base"),
)
RAG_SEQUENCE_EVAL_RAG_RETRIEVER_BASE_MODEL = env_str(
    "RAG_SEQUENCE_EVAL_RAG_RETRIEVER_BASE_MODEL",
    "facebook/rag-sequence-nq",
)

RAG_SEQUENCE_EVAL_N_DOCS = env_int(
    "RAG_SEQUENCE_EVAL_N_DOCS",
    int(CONFIG["retriever"].get("n_docs") or 5),
)
RAG_SEQUENCE_EVAL_K_PAGES = env_int("RAG_SEQUENCE_EVAL_K_PAGES", 100)
RAG_SEQUENCE_EVAL_MAX_QUERY_LENGTH = env_int(
    "RAG_SEQUENCE_EVAL_MAX_QUERY_LENGTH",
    int(CONFIG["retriever"].get("max_query_length") or 128),
)
RAG_SEQUENCE_EVAL_MAX_NEW_TOKENS = env_int(
    "RAG_SEQUENCE_EVAL_MAX_NEW_TOKENS",
    int(CONFIG["generation"].get("max_new_tokens") or 32),
)
RAG_SEQUENCE_EVAL_NUM_BEAMS = env_int(
    "RAG_SEQUENCE_EVAL_NUM_BEAMS",
    int(CONFIG["generation"].get("num_beams") or 4),
)
RAG_SEQUENCE_EVAL_NO_REPEAT_NGRAM = env_int(
    "RAG_SEQUENCE_EVAL_NO_REPEAT_NGRAM",
    int(CONFIG["generation"].get("no_repeat_ngram_size") or 3),
)
RAG_SEQUENCE_EVAL_BATCH_SIZE = env_int("RAG_SEQUENCE_EVAL_BATCH_SIZE", 4)
RAG_SEQUENCE_EVAL_KS_VALUES = env_str(
    "RAG_SEQUENCE_EVAL_KS_VALUES",
    str(CONFIG["generation"].get("ks_values") or "1,20,100"),
)
RAG_SEQUENCE_EVAL_MAX_TEST_SAMPLES = env_int("RAG_SEQUENCE_EVAL_MAX_TEST_SAMPLES", 0)

RAG_SEQUENCE_EVAL_RESULT_REMOTE_PATH = env_str(
    "RAG_SEQUENCE_EVAL_RESULT_REMOTE_PATH",
    "/workspace/rag_sequence_eval_result.json",
)
RAG_SEQUENCE_EVAL_STATUS_REMOTE_PATH = env_str(
    "RAG_SEQUENCE_EVAL_STATUS_REMOTE_PATH",
    "/workspace/rag_sequence_eval_status.txt",
)

RAG_SEQUENCE_EVAL_FETCH_DIR = ARTIFACTS_DIR / "rag_sequence_eval_fetch"
RAG_SEQUENCE_EVAL_FETCH_DIR.mkdir(parents=True, exist_ok=True)

RAG_SEQUENCE_EVAL_RESULT_LOCAL_PATH = (
    RAG_SEQUENCE_EVAL_FETCH_DIR
    / f"{RAG_SEQUENCE_EVAL_TOKEN}__{Path(RAG_SEQUENCE_EVAL_RESULT_REMOTE_PATH).name}"
)
RAG_SEQUENCE_EVAL_PREDICTIONS_LOCAL_PATH = (
    RAG_SEQUENCE_EVAL_FETCH_DIR / f"{RAG_SEQUENCE_EVAL_TOKEN}__rag_sequence.test.jsonl"
)
RAG_SEQUENCE_EVAL_DOWNSTREAM_METRICS_LOCAL_PATH = (
    RAG_SEQUENCE_EVAL_FETCH_DIR / f"{RAG_SEQUENCE_EVAL_TOKEN}__rag_sequence.test.downstream.metrics.txt"
)
RAG_SEQUENCE_EVAL_RETRIEVAL_METRICS_LOCAL_PATH = (
    RAG_SEQUENCE_EVAL_FETCH_DIR / f"{RAG_SEQUENCE_EVAL_TOKEN}__rag_sequence.test.retrieval.metrics.txt"
)

RAG_SEQUENCE_EVAL_CFG_PATH = ARTIFACTS_DIR / "section_3_4_rag_sequence_eval_config.json"
RAG_SEQUENCE_EVAL_INPUT_SYNC_PATH = ARTIFACTS_DIR / "section_3_4_rag_sequence_eval_input_sync.json"
RAG_SEQUENCE_EVAL_IMAGE_BUILD_PATH = ARTIFACTS_DIR / "section_3_4_rag_sequence_eval_image_build.json"
RAG_SEQUENCE_EVAL_OFFER_SEARCH_PATH = ARTIFACTS_DIR / "section_3_4_rag_sequence_eval_offer_search.json"
RAG_SEQUENCE_EVAL_INSTANCE_CREATE_PATH = ARTIFACTS_DIR / "section_3_4_rag_sequence_eval_instance_create.json"
RAG_SEQUENCE_EVAL_REMOTE_VALIDATION_PATH = ARTIFACTS_DIR / "section_3_4_rag_sequence_eval_remote_validation.json"
RAG_SEQUENCE_EVAL_CLEANUP_PATH = ARTIFACTS_DIR / "section_3_4_rag_sequence_eval_cleanup.json"
RAG_SEQUENCE_EVAL_SUMMARY_PATH = ARTIFACTS_DIR / "section_3_4_summary.json"
RAG_SEQUENCE_EVAL_COMPARISON_PATH = ARTIFACTS_DIR / "section_3_4_vs_notebook_4_comparison.json"
RAG_SEQUENCE_EVAL_CLI_HELPER_PATH = SCRIPTS_DIR / "section_3_4_rag_sequence_eval_manual_cli.sh"

RAG_SEQUENCE_EVAL_BUILD_LOG_PATH = ARTIFACTS_DIR / "section_3_4_rag_sequence_eval_docker_build.log"
RAG_SEQUENCE_EVAL_TAG_LOG_PATH = ARTIFACTS_DIR / "section_3_4_rag_sequence_eval_docker_tag.log"
RAG_SEQUENCE_EVAL_PUSH_LOG_PATH = ARTIFACTS_DIR / "section_3_4_rag_sequence_eval_docker_push.log"

DOCKER_RAG_SEQUENCE_EVAL_DIR = DOCKER_DIR / "rag_sequence_eval"
DOCKER_RAG_SEQUENCE_EVAL_DIR.mkdir(parents=True, exist_ok=True)

RAG_SEQUENCE_EVAL_MINIO_BUCKET = env_str("RAG_SEQUENCE_EVAL_MINIO_BUCKET", CONFIG["minio"]["bucket"])
RAG_SEQUENCE_EVAL_MINIO_INPUT_PREFIX = env_str(
    "RAG_SEQUENCE_EVAL_MINIO_INPUT_PREFIX",
    f"section-3-4/input/{RAG_SEQUENCE_EVAL_SOURCE_BUNDLE_DIR.name}",
).strip("/")
RAG_SEQUENCE_EVAL_MINIO_OUTPUT_PREFIX = env_str(
    "RAG_SEQUENCE_EVAL_MINIO_OUTPUT_PREFIX",
    f"section-3-4/output/{RAG_SEQUENCE_EVAL_TOKEN}",
).strip("/")

RAG_SEQUENCE_EVAL_IMAGE_LOCAL = env_str(
    "DOCKER_IMAGE_RAG_SEQUENCE_EVAL",
    "rag-sequence-eval:latest",
)
RAG_SEQUENCE_EVAL_IMAGE_REMOTE_CONFIGURED = env_str(
    "DOCKER_IMAGE_RAG_SEQUENCE_EVAL_REMOTE",
    "",
).strip()

docker_username = detect_dockerhub_username()
local_repo, local_tag = split_repo_tag(RAG_SEQUENCE_EVAL_IMAGE_LOCAL)
local_repo_name = local_repo.split("/")[-1]

if RAG_SEQUENCE_EVAL_IMAGE_REMOTE_CONFIGURED:
    RAG_SEQUENCE_EVAL_TEST_IMAGE = RAG_SEQUENCE_EVAL_IMAGE_REMOTE_CONFIGURED
elif docker_username:
    RAG_SEQUENCE_EVAL_TEST_IMAGE = f"{docker_username}/{local_repo_name}:{local_tag}"
else:
    RAG_SEQUENCE_EVAL_TEST_IMAGE = ""

RAG_SEQUENCE_EVAL_REPORT_OBJECT_NAME = (
    f"{RAG_SEQUENCE_EVAL_MINIO_OUTPUT_PREFIX}/reports/rag_sequence_eval_result.json"
)
RAG_SEQUENCE_EVAL_PREDICTIONS_OBJECT_NAME = (
    f"{RAG_SEQUENCE_EVAL_MINIO_OUTPUT_PREFIX}/predictions/rag_sequence.test.jsonl"
)
RAG_SEQUENCE_EVAL_DOWNSTREAM_METRICS_OBJECT_NAME = (
    f"{RAG_SEQUENCE_EVAL_MINIO_OUTPUT_PREFIX}/metrics/rag_sequence.test.downstream.metrics.txt"
)
RAG_SEQUENCE_EVAL_RETRIEVAL_METRICS_OBJECT_NAME = (
    f"{RAG_SEQUENCE_EVAL_MINIO_OUTPUT_PREFIX}/metrics/rag_sequence.test.retrieval.metrics.txt"
)
RAG_SEQUENCE_EVAL_LOG_OBJECT_NAME = (
    f"{RAG_SEQUENCE_EVAL_MINIO_OUTPUT_PREFIX}/logs/rag_sequence_eval.log"
)
RAG_SEQUENCE_EVAL_STATUS_FINISHED_OBJECT_NAME = (
    f"{RAG_SEQUENCE_EVAL_MINIO_OUTPUT_PREFIX}/status/finished.json"
)
RAG_SEQUENCE_EVAL_STATUS_ERROR_OBJECT_NAME = (
    f"{RAG_SEQUENCE_EVAL_MINIO_OUTPUT_PREFIX}/status/error.json"
)

# Artefakty notebook_4 używane do porównania.
NOTEBOOK_4_RAG_REFERENCE_CANDIDATES = [
    NOTEBOOK_4_DIR / "artifacts" / "section_3_3_bart_train_remote_validation.json",
    NOTEBOOK_4_DIR / "artifacts" / "section_3_3_remote_validation.json",
    NOTEBOOK_4_DIR / "artifacts" / "section_3_3_rag_sequence_eval_remote_validation.json",
]
NOTEBOOK_4_SUMMARY_CANDIDATES = [
    NOTEBOOK_4_DIR / "artifacts" / "section_3_3_summary.json",
    NOTEBOOK_4_DIR / "artifacts" / "section_3_4_summary.json",
]

print("RAG_SEQUENCE_EVAL_SOURCE_TEST              :", RAG_SEQUENCE_EVAL_SOURCE_TEST)
print("RAG_SEQUENCE_EVAL_RETRIEVER_ARCHIVE_OBJECT :", RAG_SEQUENCE_EVAL_RETRIEVER_ARCHIVE_OBJECT)
print("RAG_SEQUENCE_EVAL_MODEL_ARCHIVE_OBJECT     :", RAG_SEQUENCE_EVAL_MODEL_ARCHIVE_OBJECT)
print("RAG_SEQUENCE_EVAL_TEST_IMAGE               :", RAG_SEQUENCE_EVAL_TEST_IMAGE or "<brak zdalnego obrazu>")
print("RAG_SEQUENCE_EVAL_MINIO_INPUT              :", f"{RAG_SEQUENCE_EVAL_MINIO_BUCKET}/{RAG_SEQUENCE_EVAL_MINIO_INPUT_PREFIX}")
print("RAG_SEQUENCE_EVAL_MINIO_OUTPUT             :", f"{RAG_SEQUENCE_EVAL_MINIO_BUCKET}/{RAG_SEQUENCE_EVAL_MINIO_OUTPUT_PREFIX}")
print("RAG_SEQUENCE_EVAL_BATCH_SIZE               :", RAG_SEQUENCE_EVAL_BATCH_SIZE)
print("RAG_SEQUENCE_EVAL_K_PAGES                  :", RAG_SEQUENCE_EVAL_K_PAGES)
print("RAG_SEQUENCE_EVAL_KS_VALUES                :", RAG_SEQUENCE_EVAL_KS_VALUES)


# %%

# 3.4.2 Przygotowanie wejścia w MinIO oraz obrazu Docker dla inferencji i ewaluacji KILT

rag_sequence_eval_py = r'''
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
'''


rag_sequence_eval_dockerfile_text = textwrap.dedent(
    f'''
    FROM {CONFIG["docker"]["base_image"]}

    ENV DEBIAN_FRONTEND=noninteractive
    ENV PYTHONUNBUFFERED=1
    ENV TRANSFORMERS_NO_ADVISORY_WARNINGS=1
    ENV HF_HOME=/workspace/.cache/huggingface
    ENV PIP_DISABLE_PIP_VERSION_CHECK=1
    ENV PYTHONPATH=/opt/KILT
    ENV VIRTUAL_ENV=/opt/venv
    ENV PATH=/opt/venv/bin:/usr/local/cuda/bin:$PATH
    ENV NLTK_DATA=/opt/nltk_data
    ENV TOKENIZERS_PARALLELISM=false

    RUN apt-get update && apt-get install -y --no-install-recommends \\
        bash \\
        ca-certificates \\
        curl \\
        git \\
        openssh-client \\
        openssh-server \\
        procps \\
        python3 \\
        python3-pip \\
        python3-venv \\
        tmux \\
        && rm -rf /var/lib/apt/lists/*

    RUN python3 -m venv "$VIRTUAL_ENV" && \\
        "$VIRTUAL_ENV/bin/python" -m pip install --no-cache-dir --upgrade pip setuptools wheel

    RUN "$VIRTUAL_ENV/bin/python" -m pip install --no-cache-dir \\
        --index-url https://download.pytorch.org/whl/{CONFIG["docker"]["torch_channel"]} \\
        --extra-index-url https://pypi.org/simple \\
        torch=={CONFIG["docker"]["torch_version"]}

    RUN "$VIRTUAL_ENV/bin/python" -m pip install --no-cache-dir \\
        faiss-cpu \\
        minio \\
        datasets \\
        transformers \\
        sentencepiece \\
        accelerate \\
        tqdm \\
        numpy \\
        pyarrow \\
        safetensors \\
        orjson \\
        jsonlines \\
        prettytable \\
        rouge \\
        nltk

    RUN "$VIRTUAL_ENV/bin/python" - <<'PY'
import nltk
for pkg in ["punkt", "punkt_tab", "stopwords"]:
    try:
        nltk.download(pkg, download_dir="/opt/nltk_data", quiet=True)
    except Exception as exc:
        print(f"[warn] NLTK download failed for {{pkg}}: {{exc}}")
PY

    RUN git clone https://github.com/facebookresearch/KILT.git /opt/KILT

    RUN "$VIRTUAL_ENV/bin/python" - <<'PY'
import torch
print("torch.__version__ =", torch.__version__)
print("torch.version.cuda =", getattr(torch.version, "cuda", None))
print("torch.cuda.is_available() at build time =", torch.cuda.is_available())
PY

    WORKDIR /app
    COPY rag_sequence_eval.py /app/rag_sequence_eval.py

    CMD ["python", "/app/rag_sequence_eval.py"]
    '''
).strip() + "\n"

rag_sequence_eval_dockerignore_text = textwrap.dedent(
    '''
    __pycache__/
    *.pyc
    *.pyo
    *.pyd
    .pytest_cache/
    .ipynb_checkpoints/
    '''
).strip() + "\n"

write_text(DOCKER_RAG_SEQUENCE_EVAL_DIR / "Dockerfile", rag_sequence_eval_dockerfile_text)
write_text(DOCKER_RAG_SEQUENCE_EVAL_DIR / "rag_sequence_eval.py", rag_sequence_eval_py)
write_text(DOCKER_RAG_SEQUENCE_EVAL_DIR / ".dockerignore", rag_sequence_eval_dockerignore_text)

RAG_SEQUENCE_EVAL_CONTEXT_ARCHIVE = ARTIFACTS_DIR / "section_3_4_rag_sequence_eval_context.tar.gz"
with tarfile.open(RAG_SEQUENCE_EVAL_CONTEXT_ARCHIVE, "w:gz") as tf:
    for rel_name in ["Dockerfile", "rag_sequence_eval.py", ".dockerignore"]:
        tf.add(DOCKER_RAG_SEQUENCE_EVAL_DIR / rel_name, arcname=rel_name)

RAG_SEQUENCE_EVAL_ONSTART_ENV = {
    "RAG_SEQUENCE_EVAL_TOKEN": str(RAG_SEQUENCE_EVAL_TOKEN),
    "INSTANCE_LABEL": str(RAG_SEQUENCE_EVAL_INSTANCE_LABEL),
    "CONTAINER_IMAGE": str(RAG_SEQUENCE_EVAL_TEST_IMAGE),
    "RESULT_PATH": str(RAG_SEQUENCE_EVAL_RESULT_REMOTE_PATH),
    "STATUS_PATH": str(RAG_SEQUENCE_EVAL_STATUS_REMOTE_PATH),
    "MINIO_ENDPOINT": f"{CONFIG['minio']['public_host']}:{CONFIG['minio']['api_port']}",
    "MINIO_ACCESS_KEY": str(CONFIG["minio"]["access_key"]),
    "MINIO_SECRET_KEY": str(CONFIG["minio"]["secret_key"]),
    "MINIO_BUCKET": str(RAG_SEQUENCE_EVAL_MINIO_BUCKET),
    "MINIO_INPUT_PREFIX": str(RAG_SEQUENCE_EVAL_MINIO_INPUT_PREFIX),
    "MINIO_OUTPUT_PREFIX": str(RAG_SEQUENCE_EVAL_MINIO_OUTPUT_PREFIX),
    "RETRIEVER_ARCHIVE_OBJECT": str(RAG_SEQUENCE_EVAL_RETRIEVER_ARCHIVE_OBJECT),
    "RAG_MODEL_ARCHIVE_OBJECT": str(RAG_SEQUENCE_EVAL_MODEL_ARCHIVE_OBJECT),
    "DPR_QUESTION_MODEL": str(RAG_SEQUENCE_EVAL_DPR_QUESTION_MODEL),
    "RAG_RETRIEVER_BASE_MODEL": str(RAG_SEQUENCE_EVAL_RAG_RETRIEVER_BASE_MODEL),
    "RAG_SEQUENCE_EVAL_N_DOCS": str(RAG_SEQUENCE_EVAL_N_DOCS),
    "RAG_SEQUENCE_EVAL_K_PAGES": str(RAG_SEQUENCE_EVAL_K_PAGES),
    "RAG_SEQUENCE_EVAL_MAX_QUERY_LENGTH": str(RAG_SEQUENCE_EVAL_MAX_QUERY_LENGTH),
    "RAG_SEQUENCE_EVAL_MAX_NEW_TOKENS": str(RAG_SEQUENCE_EVAL_MAX_NEW_TOKENS),
    "RAG_SEQUENCE_EVAL_NUM_BEAMS": str(RAG_SEQUENCE_EVAL_NUM_BEAMS),
    "RAG_SEQUENCE_EVAL_NO_REPEAT_NGRAM": str(RAG_SEQUENCE_EVAL_NO_REPEAT_NGRAM),
    "RAG_SEQUENCE_EVAL_BATCH_SIZE": str(RAG_SEQUENCE_EVAL_BATCH_SIZE),
    "RAG_SEQUENCE_EVAL_KS_VALUES": str(RAG_SEQUENCE_EVAL_KS_VALUES),
    "RAG_SEQUENCE_EVAL_MAX_TEST_SAMPLES": str(RAG_SEQUENCE_EVAL_MAX_TEST_SAMPLES),
}

RAG_SEQUENCE_EVAL_ONSTART_CMD = "\n".join(
    [
        "set -euo pipefail",
        "mkdir -p /workspace",
        "touch ~/.no_auto_tmux",
        "echo '[RAG-SEQUENCE-EVAL onstart] started at '$(date -u +'%Y-%m-%dT%H:%M:%SZ') | tee -a /workspace/onstart.rag_sequence_eval.log",
        "python /app/rag_sequence_eval.py 2>&1 | tee -a /workspace/onstart.rag_sequence_eval.log",
        "rc=${PIPESTATUS[0]}",
        "echo '[RAG-SEQUENCE-EVAL onstart] finished with rc='${rc} | tee -a /workspace/onstart.rag_sequence_eval.log",
        "sync",
        "exit ${rc}",
    ]
)

rag_sequence_eval_helper_script = textwrap.dedent(
    f'''#!/usr/bin/env bash
    set -euo pipefail

    IMAGE_LOCAL={shlex.quote(RAG_SEQUENCE_EVAL_IMAGE_LOCAL)}
    IMAGE_REMOTE="${{1:-{RAG_SEQUENCE_EVAL_TEST_IMAGE}}}"
    CTX_DIR={shlex.quote(str(DOCKER_RAG_SEQUENCE_EVAL_DIR))}

    docker build --progress=plain -t "$IMAGE_LOCAL" "$CTX_DIR"
    docker tag "$IMAGE_LOCAL" "$IMAGE_REMOTE"
    docker push "$IMAGE_REMOTE"
    '''
).strip() + "\n"

write_text(RAG_SEQUENCE_EVAL_CLI_HELPER_PATH, rag_sequence_eval_helper_script)
make_executable(RAG_SEQUENCE_EVAL_CLI_HELPER_PATH)

minio_client = minio_client_local()
if not minio_client.bucket_exists(RAG_SEQUENCE_EVAL_MINIO_BUCKET):
    minio_client.make_bucket(RAG_SEQUENCE_EVAL_MINIO_BUCKET)

rag_sequence_eval_input_sync = {
    "bucket": RAG_SEQUENCE_EVAL_MINIO_BUCKET,
    "input_prefix": RAG_SEQUENCE_EVAL_MINIO_INPUT_PREFIX,
    "source_bundle_dir": str(RAG_SEQUENCE_EVAL_SOURCE_BUNDLE_DIR),
    "uploads": [],
    "retriever_archive_object": RAG_SEQUENCE_EVAL_RETRIEVER_ARCHIVE_OBJECT,
    "retriever_archive_stat": minio_stat_safe(
        minio_client,
        RAG_SEQUENCE_EVAL_MINIO_BUCKET,
        RAG_SEQUENCE_EVAL_RETRIEVER_ARCHIVE_OBJECT,
    ),
    "rag_model_archive_object": RAG_SEQUENCE_EVAL_MODEL_ARCHIVE_OBJECT,
    "rag_model_archive_stat": minio_stat_safe(
        minio_client,
        RAG_SEQUENCE_EVAL_MINIO_BUCKET,
        RAG_SEQUENCE_EVAL_MODEL_ARCHIVE_OBJECT,
    ),
}

with tqdm(total=6, desc="3.4 prepare/build", unit="step") as pbar:
    rag_sequence_eval_input_sync["uploads"].append(
        minio_upload_file(
            minio_client,
            RAG_SEQUENCE_EVAL_MINIO_BUCKET,
            f"{RAG_SEQUENCE_EVAL_MINIO_INPUT_PREFIX}/test.jsonl",
            RAG_SEQUENCE_EVAL_SOURCE_TEST,
            content_type="application/json",
        )
    )
    pbar.update(1)

    if RAG_SEQUENCE_EVAL_SOURCE_STATS.exists():
        rag_sequence_eval_input_sync["uploads"].append(
            minio_upload_file(
                minio_client,
                RAG_SEQUENCE_EVAL_MINIO_BUCKET,
                f"{RAG_SEQUENCE_EVAL_MINIO_INPUT_PREFIX}/statistics.json",
                RAG_SEQUENCE_EVAL_SOURCE_STATS,
                content_type="application/json",
            )
        )
    pbar.update(1)

    write_json(RAG_SEQUENCE_EVAL_INPUT_SYNC_PATH, rag_sequence_eval_input_sync)
    pbar.update(1)

    rag_sequence_eval_image_build = {
        "docker_available": command_exists("docker"),
        "local_tag": RAG_SEQUENCE_EVAL_IMAGE_LOCAL,
        "remote_image": RAG_SEQUENCE_EVAL_TEST_IMAGE,
        "remote_image_ref_ok": docker_image_ref_looks_remote(RAG_SEQUENCE_EVAL_TEST_IMAGE),
        "context_dir": str(DOCKER_RAG_SEQUENCE_EVAL_DIR),
        "context_archive": str(RAG_SEQUENCE_EVAL_CONTEXT_ARCHIVE),
        "base_image": CONFIG["docker"]["base_image"],
        "torch_version": CONFIG["docker"]["torch_version"],
        "torch_channel": CONFIG["docker"]["torch_channel"],
        "build": None,
        "tag": None,
        "push": None,
        "build_ok": False,
        "push_ok": False,
        "build_log_path": str(RAG_SEQUENCE_EVAL_BUILD_LOG_PATH),
        "tag_log_path": str(RAG_SEQUENCE_EVAL_TAG_LOG_PATH),
        "push_log_path": str(RAG_SEQUENCE_EVAL_PUSH_LOG_PATH),
        "error": None,
    }

    if not rag_sequence_eval_image_build["docker_available"]:
        rag_sequence_eval_image_build["error"] = "Brak polecenia docker w PATH."
        pbar.update(3)
    elif not rag_sequence_eval_image_build["remote_image_ref_ok"]:
        rag_sequence_eval_image_build["error"] = (
            "Nie ustalono poprawnego zdalnego tagu obrazu. "
            "Ustaw DOCKER_IMAGE_RAG_SEQUENCE_EVAL_REMOTE albo DOCKERHUB_USERNAME / DOCKER_IMAGE_NAMESPACE."
        )
        pbar.update(3)
    else:
        build_res = run_streaming_external(
            [
                "docker",
                "build",
                "--progress=plain",
                "-t",
                RAG_SEQUENCE_EVAL_IMAGE_LOCAL,
                str(DOCKER_RAG_SEQUENCE_EVAL_DIR),
            ],
            log_path=RAG_SEQUENCE_EVAL_BUILD_LOG_PATH,
            timeout=7200,
        )
        rag_sequence_eval_image_build["build"] = build_res
        rag_sequence_eval_image_build["build_ok"] = build_res["returncode"] == 0
        pbar.update(1)

        if rag_sequence_eval_image_build["build_ok"]:
            tag_res = run_streaming_external(
                [
                    "docker",
                    "tag",
                    RAG_SEQUENCE_EVAL_IMAGE_LOCAL,
                    RAG_SEQUENCE_EVAL_TEST_IMAGE,
                ],
                log_path=RAG_SEQUENCE_EVAL_TAG_LOG_PATH,
                timeout=300,
            )
            rag_sequence_eval_image_build["tag"] = tag_res

            if tag_res["returncode"] == 0:
                push_res = run_streaming_external(
                    ["docker", "push", RAG_SEQUENCE_EVAL_TEST_IMAGE],
                    log_path=RAG_SEQUENCE_EVAL_PUSH_LOG_PATH,
                    timeout=10800,
                )
                rag_sequence_eval_image_build["push"] = push_res
                rag_sequence_eval_image_build["push_ok"] = push_res["returncode"] == 0
        pbar.update(2)

write_json(RAG_SEQUENCE_EVAL_IMAGE_BUILD_PATH, rag_sequence_eval_image_build)

rag_sequence_eval_cfg = {
    "task": "3.4",
    "goal": "generate RAG-Sequence predictions in KILT format, run KILT eval and compare with notebook_4",
    "dependencies": {
        "section_3_1_summary": str(RAG_SEQUENCE_EVAL_RETRIEVER_SUMMARY_PATH),
        "section_3_3_summary": str(RAG_SEQUENCE_EVAL_RAG_SUMMARY_PATH),
        "retriever_archive_object": RAG_SEQUENCE_EVAL_RETRIEVER_ARCHIVE_OBJECT,
        "rag_sequence_model_archive_object": RAG_SEQUENCE_EVAL_MODEL_ARCHIVE_OBJECT,
    },
    "models": {
        "rag_sequence": "fine-tuned RagSequenceForGeneration from section 3.3",
        "dpr_question": RAG_SEQUENCE_EVAL_DPR_QUESTION_MODEL,
        "rag_retriever_base": RAG_SEQUENCE_EVAL_RAG_RETRIEVER_BASE_MODEL,
    },
    "generation": {
        "n_docs": RAG_SEQUENCE_EVAL_N_DOCS,
        "k_pages": RAG_SEQUENCE_EVAL_K_PAGES,
        "max_query_length": RAG_SEQUENCE_EVAL_MAX_QUERY_LENGTH,
        "max_new_tokens": RAG_SEQUENCE_EVAL_MAX_NEW_TOKENS,
        "num_beams": RAG_SEQUENCE_EVAL_NUM_BEAMS,
        "no_repeat_ngram_size": RAG_SEQUENCE_EVAL_NO_REPEAT_NGRAM,
        "batch_size": RAG_SEQUENCE_EVAL_BATCH_SIZE,
        "max_test_samples": RAG_SEQUENCE_EVAL_MAX_TEST_SAMPLES,
    },
    "evaluation": {
        "format": "KILT JSONL",
        "downstream_script": "/opt/KILT/kilt/eval_downstream.py",
        "retrieval_script": "/opt/KILT/kilt/eval_retrieval.py",
        "ks_values": RAG_SEQUENCE_EVAL_KS_VALUES,
    },
    "notebook_4_reference_candidates": {
        "validation": [str(p) for p in NOTEBOOK_4_RAG_REFERENCE_CANDIDATES],
        "summary": [str(p) for p in NOTEBOOK_4_SUMMARY_CANDIDATES],
    },
    "vast": {
        "instance_label": RAG_SEQUENCE_EVAL_INSTANCE_LABEL,
        "disk_gb": RAG_SEQUENCE_EVAL_DISK_GB,
        "keep_instance": RAG_SEQUENCE_EVAL_KEEP_INSTANCE,
        "selection_goal": CONFIG["vast"]["selection_goal"],
        "target_gpu_regex": CONFIG["vast"]["target_gpu_regex"],
        "min_upload_mbps": CONFIG["vast"]["min_internet_up_mbps"],
        "min_download_mbps": CONFIG["vast"]["min_internet_down_mbps"],
    },
    "image": {
        "local": RAG_SEQUENCE_EVAL_IMAGE_LOCAL,
        "remote": RAG_SEQUENCE_EVAL_TEST_IMAGE,
    },
    "minio": {
        "bucket": RAG_SEQUENCE_EVAL_MINIO_BUCKET,
        "input_prefix": RAG_SEQUENCE_EVAL_MINIO_INPUT_PREFIX,
        "output_prefix": RAG_SEQUENCE_EVAL_MINIO_OUTPUT_PREFIX,
        "endpoint_public": f"{CONFIG['minio']['public_host']}:{CONFIG['minio']['api_port']}",
        "access_key_masked": mask_secret(CONFIG["minio"]["access_key"]),
        "secret_key_masked": mask_secret(CONFIG["minio"]["secret_key"]),
    },
    "minio_objects": {
        "report": RAG_SEQUENCE_EVAL_REPORT_OBJECT_NAME,
        "predictions": RAG_SEQUENCE_EVAL_PREDICTIONS_OBJECT_NAME,
        "downstream_metrics": RAG_SEQUENCE_EVAL_DOWNSTREAM_METRICS_OBJECT_NAME,
        "retrieval_metrics": RAG_SEQUENCE_EVAL_RETRIEVAL_METRICS_OBJECT_NAME,
        "logs": RAG_SEQUENCE_EVAL_LOG_OBJECT_NAME,
        "status_finished": RAG_SEQUENCE_EVAL_STATUS_FINISHED_OBJECT_NAME,
        "status_error": RAG_SEQUENCE_EVAL_STATUS_ERROR_OBJECT_NAME,
    },
    "artifacts": {
        "config": str(RAG_SEQUENCE_EVAL_CFG_PATH),
        "input_sync": str(RAG_SEQUENCE_EVAL_INPUT_SYNC_PATH),
        "image_build": str(RAG_SEQUENCE_EVAL_IMAGE_BUILD_PATH),
        "context_archive": str(RAG_SEQUENCE_EVAL_CONTEXT_ARCHIVE),
        "helper_script": str(RAG_SEQUENCE_EVAL_CLI_HELPER_PATH),
        "result_json_local": str(RAG_SEQUENCE_EVAL_RESULT_LOCAL_PATH),
        "predictions_local": str(RAG_SEQUENCE_EVAL_PREDICTIONS_LOCAL_PATH),
        "summary": str(RAG_SEQUENCE_EVAL_SUMMARY_PATH),
        "comparison": str(RAG_SEQUENCE_EVAL_COMPARISON_PATH),
    },
}
write_json(RAG_SEQUENCE_EVAL_CFG_PATH, rag_sequence_eval_cfg)

print("=== section_3_4_rag_sequence_eval_config ===")
print(json.dumps(rag_sequence_eval_cfg, ensure_ascii=False, indent=2))
print("\n=== section_3_4_rag_sequence_eval_input_sync ===")
print(json.dumps(rag_sequence_eval_input_sync, ensure_ascii=False, indent=2))
print("\n=== section_3_4_rag_sequence_eval_image_build ===")
print(json.dumps(rag_sequence_eval_image_build, ensure_ascii=False, indent=2))

if rag_sequence_eval_image_build.get("push_ok"):
    print("\n[OK] Obraz inferencji i ewaluacji RAG-Sequence został zbudowany i wypchnięty do rejestru.")
else:
    print("\n[INFO] Obraz nie jest jeszcze gotowy. Sprawdź logi Docker build/tag/push.")


# %%

# 3.4.3 Wybór oferty RTX 5090 i uruchomienie inferencji/evaluacji RAG-Sequence na Vast.ai

rag_sequence_eval_image_build = load_json_if_exists(RAG_SEQUENCE_EVAL_IMAGE_BUILD_PATH) or {}
rag_sequence_eval_input_sync = load_json_if_exists(RAG_SEQUENCE_EVAL_INPUT_SYNC_PATH) or {}

rag_sequence_eval_offer_search = {
    "search_ok": False,
    "selected_offer": None,
    "candidate_offers": [],
    "raw": None,
    "error": None,
}

rag_sequence_eval_instance_create = {
    "instance_id": None,
    "create_ok": False,
    "label": RAG_SEQUENCE_EVAL_INSTANCE_LABEL,
    "image": RAG_SEQUENCE_EVAL_TEST_IMAGE,
    "remote_result_path": RAG_SEQUENCE_EVAL_RESULT_REMOTE_PATH,
    "remote_status_path": RAG_SEQUENCE_EVAL_STATUS_REMOTE_PATH,
    "create_attempts": [],
    "create_error": None,
}

api_probe_3_4 = vast_api_request("GET", "/users/current/", timeout=60)

if not api_probe_3_4.get("ok"):
    rag_sequence_eval_instance_create["create_error"] = (
        "Brak poprawnej autoryzacji do API Vast.ai. Sprawdź zmienną VAST_API_KEY."
    )
elif not docker_image_ref_looks_remote(RAG_SEQUENCE_EVAL_TEST_IMAGE):
    rag_sequence_eval_instance_create["create_error"] = (
        "Obraz docelowy nie wygląda jak zdalny ref. "
        "Ustaw DOCKER_IMAGE_RAG_SEQUENCE_EVAL_REMOTE albo DOCKERHUB_USERNAME / DOCKER_IMAGE_NAMESPACE."
    )
elif not rag_sequence_eval_image_build.get("build_ok"):
    rag_sequence_eval_instance_create["create_error"] = (
        f"Obraz Docker dla sekcji 3.4 nie został poprawnie zbudowany. Sprawdź: {RAG_SEQUENCE_EVAL_IMAGE_BUILD_PATH}"
    )
elif not rag_sequence_eval_image_build.get("push_ok"):
    rag_sequence_eval_instance_create["create_error"] = (
        f"Obraz Docker dla sekcji 3.4 nie został wypchnięty do rejestru. Sprawdź: {RAG_SEQUENCE_EVAL_IMAGE_BUILD_PATH}"
    )
elif not rag_sequence_eval_input_sync.get("uploads"):
    rag_sequence_eval_instance_create["create_error"] = (
        f"Nie potwierdzono wysłania wejścia do MinIO. Sprawdź: {RAG_SEQUENCE_EVAL_INPUT_SYNC_PATH}"
    )
elif not (rag_sequence_eval_input_sync.get("retriever_archive_stat") or {}).get("exists"):
    rag_sequence_eval_instance_create["create_error"] = (
        f"Nie potwierdzono obecności archiwum RagRetriever w MinIO. Sprawdź: {RAG_SEQUENCE_EVAL_INPUT_SYNC_PATH}"
    )
elif not (rag_sequence_eval_input_sync.get("rag_model_archive_stat") or {}).get("exists"):
    rag_sequence_eval_instance_create["create_error"] = (
        f"Nie potwierdzono obecności archiwum modelu RAG-Sequence w MinIO. Sprawdź: {RAG_SEQUENCE_EVAL_INPUT_SYNC_PATH}"
    )
else:
    search_result = search_rtx5090_offers_for_notebook_5()
    rag_sequence_eval_offer_search["raw"] = search_result
    rag_sequence_eval_offer_search["candidate_offers"] = search_result.get("candidate_offers") or []
    rag_sequence_eval_offer_search["selected_offer"] = search_result.get("selected_offer")
    rag_sequence_eval_offer_search["search_ok"] = bool(search_result.get("selected_offer"))

    if not rag_sequence_eval_offer_search["search_ok"]:
        rag_sequence_eval_instance_create["create_error"] = (
            "Nie znaleziono kompatybilnej oferty Vast.ai: RTX 5090, Europa-only, "
            "upload/download >= 2000 Mbps, tani download."
        )
    else:
        masked_env = {
            key: (
                mask_secret(value)
                if key in {"MINIO_ACCESS_KEY", "MINIO_SECRET_KEY"}
                else mask_secret(value, keep_start=11, keep_end=4)
                if key == "RAG_SEQUENCE_EVAL_TOKEN"
                else value
            )
            for key, value in RAG_SEQUENCE_EVAL_ONSTART_ENV.items()
        }

        for idx, offer in enumerate(
            tqdm(
                rag_sequence_eval_offer_search["candidate_offers"][: int(CONFIG["vast"]["max_candidates_to_try"])],
                desc="3.4 create attempts",
                unit="offer",
            ),
            1,
        ):
            offer_id = safe_int(offer.get("id"))
            if offer_id is None:
                continue

            create_body = {
                "image": RAG_SEQUENCE_EVAL_TEST_IMAGE,
                "label": RAG_SEQUENCE_EVAL_INSTANCE_LABEL,
                "disk": RAG_SEQUENCE_EVAL_DISK_GB,
                "runtype": "ssh_direct",
                "target_state": "running",
                "cancel_unavail": True,
                "onstart": RAG_SEQUENCE_EVAL_ONSTART_CMD,
                "env": RAG_SEQUENCE_EVAL_ONSTART_ENV,
            }

            create_resp = vast_api_request("PUT", f"/asks/{offer_id}/", json_body=create_body, timeout=120)
            create_json = create_resp.get("json") or {}
            instance_id = safe_int(create_json.get("new_contract"))

            attempt = {
                "attempt_no": idx,
                "offer": offer,
                "create_body": {**create_body, "env": masked_env},
                "response": {
                    "ok": create_resp.get("ok"),
                    "status_code": create_resp.get("status_code"),
                    "body_preview": (create_resp.get("text") or "")[:1200],
                    "json": sanitize_instance_create_json(create_json),
                },
                "instance_id": instance_id,
            }
            rag_sequence_eval_instance_create["create_attempts"].append(attempt)

            if create_resp.get("ok") and create_json.get("success") is True and instance_id is not None:
                rag_sequence_eval_instance_create["instance_id"] = int(instance_id)
                rag_sequence_eval_instance_create["create_ok"] = True
                rag_sequence_eval_instance_create["created_from_offer"] = offer
                break

        if not rag_sequence_eval_instance_create["create_ok"] and rag_sequence_eval_instance_create["create_error"] is None:
            rag_sequence_eval_instance_create["create_error"] = (
                "Nie udało się utworzyć instancji z żadnej kompatybilnej oferty."
            )

write_json(RAG_SEQUENCE_EVAL_OFFER_SEARCH_PATH, rag_sequence_eval_offer_search)
write_json(RAG_SEQUENCE_EVAL_INSTANCE_CREATE_PATH, rag_sequence_eval_instance_create)

print("=== section_3_4_rag_sequence_eval_offer_search ===")
print(json.dumps(rag_sequence_eval_offer_search, ensure_ascii=False, indent=2))
print("\n=== section_3_4_rag_sequence_eval_instance_create ===")
print(json.dumps(rag_sequence_eval_instance_create, ensure_ascii=False, indent=2))

if rag_sequence_eval_instance_create["create_ok"]:
    print("\n[OK] Instancja Vast.ai dla sekcji 3.4 została utworzona.")
else:
    print("\n[INFO] Instancja Vast.ai dla sekcji 3.4 nie została utworzona.")


# %%

# 3.4.4 Odbiór predykcji i metryk KILT z MinIO, walidacja i usunięcie instancji

minio_client = minio_client_local()


def wait_for_rag_sequence_eval_terminal_signal_3_4(
    client: Minio,
    bucket_name: str,
    output_prefix: str,
    *,
    retries: int = 720,
    sleep_s: float = 10.0,
) -> Dict[str, Any]:
    finished_obj = f"{output_prefix}/status/finished.json"
    error_obj = f"{output_prefix}/status/error.json"
    report_obj = f"{output_prefix}/reports/rag_sequence_eval_result.json"
    history: List[Dict[str, Any]] = []

    iterator = tqdm(range(1, retries + 1), desc="3.4 wait terminal signal", unit="poll")
    for attempt in iterator:
        snapshot = {
            "attempt": attempt,
            "finished_exists": False,
            "error_exists": False,
            "report_exists": False,
        }

        for key, object_name in [
            ("finished_exists", finished_obj),
            ("error_exists", error_obj),
            ("report_exists", report_obj),
        ]:
            try:
                stat = client.stat_object(bucket_name, object_name)
                snapshot[key] = True
                snapshot[f"{key}_size_bytes"] = int(getattr(stat, "size", 0))
            except Exception:
                pass

        history.append(snapshot)

        if snapshot["finished_exists"]:
            iterator.set_postfix(signal="finished", attempt=attempt)
            return {"ok": True, "signal": "finished", "attempt": attempt, "history": history}

        if snapshot["error_exists"]:
            iterator.set_postfix(signal="error", attempt=attempt)
            return {"ok": True, "signal": "error", "attempt": attempt, "history": history}

        iterator.set_postfix(signal="-", attempt=attempt)
        time.sleep(sleep_s)

    return {"ok": False, "signal": None, "attempt": retries, "history": history}


def minio_download_object_3_4(
    client: Minio,
    bucket_name: str,
    object_name: str,
    local_path: Path,
) -> Dict[str, Any]:
    local_path = Path(local_path)
    local_path.parent.mkdir(parents=True, exist_ok=True)
    client.fget_object(bucket_name, object_name, str(local_path))
    stat = client.stat_object(bucket_name, object_name)
    return {
        "ok": True,
        "bucket": bucket_name,
        "object_name": object_name,
        "local_path": str(local_path),
        "size_bytes": int(getattr(stat, "size", local_path.stat().st_size)),
        "etag": getattr(stat, "etag", None),
    }


def list_instances_3_4() -> Dict[str, Any]:
    resp = vast_api_request("GET", "/instances/", timeout=60)
    items = normalize_instances(resp.get("json"))
    return {
        "response_meta": {
            "ok": resp.get("ok"),
            "status_code": resp.get("status_code"),
            "body_preview": (resp.get("text") or "")[:1000],
        },
        "instances": items,
        "instances_summary": [summarize_instance(x) for x in items],
    }


def get_instance_details_3_4(instance_id: int) -> Dict[str, Any]:
    resp = vast_api_request("GET", f"/instances/{int(instance_id)}/", timeout=60)
    items = normalize_instances(resp.get("json"))
    inst = items[0] if items else {}
    if not inst:
        matches = [
            x for x in (list_instances_3_4().get("instances") or [])
            if safe_int(x.get("id")) == int(instance_id)
        ]
        if matches:
            inst = matches[0]
    return {
        "response_meta": {
            "ok": resp.get("ok"),
            "status_code": resp.get("status_code"),
            "body_preview": (resp.get("text") or "")[:1000],
        },
        "instance": inst,
        "instance_summary": summarize_instance(inst) if inst else {},
    }


def destroy_instance_3_4(instance_id: int) -> Dict[str, Any]:
    resp = vast_api_request("DELETE", f"/instances/{int(instance_id)}/", timeout=90)
    return {
        "ok": resp.get("ok"),
        "status_code": resp.get("status_code"),
        "body_preview": (resp.get("text") or "")[:1000],
        "json": resp.get("json"),
    }


def wait_for_instance_absent_3_4(
    instance_id: int,
    *,
    retries: int = 36,
    sleep_s: float = 5.0,
) -> Dict[str, Any]:
    history: List[Dict[str, Any]] = []
    for attempt in tqdm(range(1, retries + 1), desc="3.4 cleanup wait", unit="poll"):
        detail = get_instance_details_3_4(instance_id)
        listed_ids = {
            safe_int(x.get("id"))
            for x in (list_instances_3_4().get("instances") or [])
            if safe_int(x.get("id")) is not None
        }
        inst = detail.get("instance") or {}
        visible = int(instance_id) in listed_ids or bool(inst)
        history.append(
            {
                "attempt": attempt,
                "visible": visible,
                "actual_status": inst.get("actual_status"),
                "cur_state": inst.get("cur_state"),
            }
        )
        if not visible or str(inst.get("actual_status") or "").lower() == "destroyed":
            return {"ok": True, "attempt": attempt, "history": history}
        time.sleep(sleep_s)
    return {"ok": False, "attempt": retries, "history": history}


try:
    for path in [
        RAG_SEQUENCE_EVAL_RESULT_LOCAL_PATH,
        RAG_SEQUENCE_EVAL_PREDICTIONS_LOCAL_PATH,
        RAG_SEQUENCE_EVAL_DOWNSTREAM_METRICS_LOCAL_PATH,
        RAG_SEQUENCE_EVAL_RETRIEVAL_METRICS_LOCAL_PATH,
    ]:
        path = Path(path)
        if path.exists():
            path.unlink()
except Exception:
    pass

rag_sequence_eval_remote_validation = {
    "instance_id": rag_sequence_eval_instance_create.get("instance_id"),
    "bucket": RAG_SEQUENCE_EVAL_MINIO_BUCKET,
    "output_prefix": RAG_SEQUENCE_EVAL_MINIO_OUTPUT_PREFIX,
    "report_object_name": RAG_SEQUENCE_EVAL_REPORT_OBJECT_NAME,
    "predictions_object_name": RAG_SEQUENCE_EVAL_PREDICTIONS_OBJECT_NAME,
    "downstream_metrics_object_name": RAG_SEQUENCE_EVAL_DOWNSTREAM_METRICS_OBJECT_NAME,
    "retrieval_metrics_object_name": RAG_SEQUENCE_EVAL_RETRIEVAL_METRICS_OBJECT_NAME,
    "local_result_path": str(RAG_SEQUENCE_EVAL_RESULT_LOCAL_PATH),
    "terminal_wait": None,
    "download_result": None,
    "downloads_extra": {},
    "result_file_present": False,
    "result_json_valid": False,
    "result_json": None,
    "validation": None,
    "rag_sequence_eval_pipeline_ok": False,
    "skip_reason": None,
    "output_objects_stat": None,
    "output_prefix_listing": None,
}

instance_id = rag_sequence_eval_instance_create.get("instance_id")

if instance_id is None:
    rag_sequence_eval_remote_validation["skip_reason"] = (
        "Brak instance_id — poprzednia komórka nie utworzyła instancji, więc nie ma czego odbierać z Vast.ai."
    )
else:
    terminal_wait = wait_for_rag_sequence_eval_terminal_signal_3_4(
        minio_client,
        RAG_SEQUENCE_EVAL_MINIO_BUCKET,
        RAG_SEQUENCE_EVAL_MINIO_OUTPUT_PREFIX,
        retries=env_int("RAG_SEQUENCE_EVAL_TERMINAL_RETRIES", 720),
        sleep_s=env_float("RAG_SEQUENCE_EVAL_TERMINAL_SLEEP_S", 10.0),
    )
    rag_sequence_eval_remote_validation["terminal_wait"] = terminal_wait

    report_wait = wait_for_minio_object_3_1(
        minio_client,
        RAG_SEQUENCE_EVAL_MINIO_BUCKET,
        RAG_SEQUENCE_EVAL_REPORT_OBJECT_NAME,
        retries=env_int("RAG_SEQUENCE_EVAL_REPORT_RETRIES", 60),
        sleep_s=env_float("RAG_SEQUENCE_EVAL_REPORT_SLEEP_S", 10.0),
        desc="3.4 wait report",
    )
    rag_sequence_eval_remote_validation["report_wait"] = report_wait

    if report_wait.get("ok"):
        rag_sequence_eval_remote_validation["download_result"] = minio_download_object_3_4(
            minio_client,
            RAG_SEQUENCE_EVAL_MINIO_BUCKET,
            RAG_SEQUENCE_EVAL_REPORT_OBJECT_NAME,
            RAG_SEQUENCE_EVAL_RESULT_LOCAL_PATH,
        )

        for key, object_name, local_path in [
            ("predictions", RAG_SEQUENCE_EVAL_PREDICTIONS_OBJECT_NAME, RAG_SEQUENCE_EVAL_PREDICTIONS_LOCAL_PATH),
            ("downstream_metrics", RAG_SEQUENCE_EVAL_DOWNSTREAM_METRICS_OBJECT_NAME, RAG_SEQUENCE_EVAL_DOWNSTREAM_METRICS_LOCAL_PATH),
            ("retrieval_metrics", RAG_SEQUENCE_EVAL_RETRIEVAL_METRICS_OBJECT_NAME, RAG_SEQUENCE_EVAL_RETRIEVAL_METRICS_LOCAL_PATH),
        ]:
            try:
                rag_sequence_eval_remote_validation["downloads_extra"][key] = minio_download_object_3_4(
                    minio_client,
                    RAG_SEQUENCE_EVAL_MINIO_BUCKET,
                    object_name,
                    local_path,
                )
            except Exception as exc:
                rag_sequence_eval_remote_validation["downloads_extra"][key] = {
                    "ok": False,
                    "object_name": object_name,
                    "local_path": str(local_path),
                    "error": repr(exc),
                }

rag_sequence_eval_remote_validation["output_objects_stat"] = {
    "report": minio_stat_safe(minio_client, RAG_SEQUENCE_EVAL_MINIO_BUCKET, RAG_SEQUENCE_EVAL_REPORT_OBJECT_NAME),
    "predictions": minio_stat_safe(minio_client, RAG_SEQUENCE_EVAL_MINIO_BUCKET, RAG_SEQUENCE_EVAL_PREDICTIONS_OBJECT_NAME),
    "downstream_metrics": minio_stat_safe(minio_client, RAG_SEQUENCE_EVAL_MINIO_BUCKET, RAG_SEQUENCE_EVAL_DOWNSTREAM_METRICS_OBJECT_NAME),
    "retrieval_metrics": minio_stat_safe(minio_client, RAG_SEQUENCE_EVAL_MINIO_BUCKET, RAG_SEQUENCE_EVAL_RETRIEVAL_METRICS_OBJECT_NAME),
    "logs": minio_stat_safe(minio_client, RAG_SEQUENCE_EVAL_MINIO_BUCKET, RAG_SEQUENCE_EVAL_LOG_OBJECT_NAME),
    "status_finished": minio_stat_safe(minio_client, RAG_SEQUENCE_EVAL_MINIO_BUCKET, RAG_SEQUENCE_EVAL_STATUS_FINISHED_OBJECT_NAME),
    "status_error": minio_stat_safe(minio_client, RAG_SEQUENCE_EVAL_MINIO_BUCKET, RAG_SEQUENCE_EVAL_STATUS_ERROR_OBJECT_NAME),
}

rag_sequence_eval_remote_validation["output_prefix_listing"] = minio_list_prefix_safe(
    minio_client,
    RAG_SEQUENCE_EVAL_MINIO_BUCKET,
    RAG_SEQUENCE_EVAL_MINIO_OUTPUT_PREFIX,
)

local_result_path = Path(RAG_SEQUENCE_EVAL_RESULT_LOCAL_PATH)
rag_sequence_eval_remote_validation["result_file_present"] = local_result_path.exists()

parsed = read_json_file_safe(local_result_path) if local_result_path.exists() else {
    "path": str(local_result_path),
    "exists": False,
    "ok": False,
    "error": "Nie pobrano raportu result JSON z MinIO.",
    "json": None,
}
rag_sequence_eval_remote_validation["result_json_read"] = {
    "path": parsed.get("path"),
    "exists": parsed.get("exists"),
    "ok": parsed.get("ok"),
    "error": parsed.get("error"),
    "warning": parsed.get("warning"),
}

if parsed.get("ok"):
    payload = parsed.get("json") or {}
    rag_sequence_eval_remote_validation["result_json_valid"] = True
    rag_sequence_eval_remote_validation["result_json"] = payload

    gpu = payload.get("gpu") or {}
    retriever_meta = payload.get("retriever") or {}
    model_load = payload.get("model_load") or {}
    generation = payload.get("generation") or {}
    metrics = payload.get("metrics") or {}
    downstream_metrics = metrics.get("downstream") or {}
    retrieval_metrics = metrics.get("retrieval") or {}
    minio_meta = payload.get("minio") or {}
    object_stats = rag_sequence_eval_remote_validation["output_objects_stat"] or {}

    validation = {
        "ok_flag": payload.get("ok") is True,
        "test_ok": payload.get("test") == "rag-sequence-kilt-eval",
        "token_ok": payload.get("token") == RAG_SEQUENCE_EVAL_TOKEN,
        "instance_label_ok": payload.get("instance_label") == RAG_SEQUENCE_EVAL_INSTANCE_LABEL,
        "gpu_cuda_ok": gpu.get("cuda_available") is True,
        "gpu_smoke_ok": ((gpu.get("smoke_test") or {}).get("ok") is True),
        "retriever_loaded_ok": retriever_meta.get("loaded_ok") is True,
        "faiss_ntotal_matches_rows_ok": int(retriever_meta.get("faiss_ntotal") or -1) == int(retriever_meta.get("dataset_num_rows") or -2),
        "model_loaded_ok": model_load.get("loaded_ok") is True,
        "predictions_written_ok": int(generation.get("predictions_written") or 0) > 0,
        "downstream_metrics_present_ok": bool(downstream_metrics),
        "retrieval_metrics_present_ok": bool(retrieval_metrics),
        "retrieval_metrics_has_recall100": "recall@100" in retrieval_metrics,
        "payload_uploads_ok": minio_meta.get("all_uploads_ok") is True,
        "report_object_exists_ok": (object_stats.get("report") or {}).get("exists") is True,
        "predictions_object_exists_ok": (object_stats.get("predictions") or {}).get("exists") is True,
        "downstream_metrics_object_exists_ok": (object_stats.get("downstream_metrics") or {}).get("exists") is True,
        "retrieval_metrics_object_exists_ok": (object_stats.get("retrieval_metrics") or {}).get("exists") is True,
        "logs_object_exists_ok": (object_stats.get("logs") or {}).get("exists") is True,
        "status_finished_exists_ok": (object_stats.get("status_finished") or {}).get("exists") is True,
    }
    validation["all_required_output_objects_exist"] = all(
        [
            validation["report_object_exists_ok"],
            validation["predictions_object_exists_ok"],
            validation["downstream_metrics_object_exists_ok"],
            validation["retrieval_metrics_object_exists_ok"],
            validation["logs_object_exists_ok"],
        ]
    )
    rag_sequence_eval_remote_validation["validation"] = validation
    rag_sequence_eval_remote_validation["rag_sequence_eval_pipeline_ok"] = all(validation.values())

write_json(RAG_SEQUENCE_EVAL_REMOTE_VALIDATION_PATH, rag_sequence_eval_remote_validation)

rag_sequence_eval_cleanup = {
    "instance_id": instance_id,
    "keep_instance": RAG_SEQUENCE_EVAL_KEEP_INSTANCE,
    "destroy_response": None,
    "confirmed_gone": False,
}

if instance_id is not None and not RAG_SEQUENCE_EVAL_KEEP_INSTANCE:
    destroy_response = destroy_instance_3_4(int(instance_id))
    rag_sequence_eval_cleanup["destroy_response"] = destroy_response
    if destroy_response.get("ok"):
        absent = wait_for_instance_absent_3_4(int(instance_id), retries=36, sleep_s=5.0)
        rag_sequence_eval_cleanup["confirmed_gone"] = absent.get("ok") is True
        rag_sequence_eval_cleanup["wait_absent"] = absent
elif instance_id is not None and RAG_SEQUENCE_EVAL_KEEP_INSTANCE:
    rag_sequence_eval_cleanup["destroy_response"] = {
        "ok": False,
        "body_preview": "VAST_KEEP_INSTANCE=true — instancja celowo pozostawiona do debugowania.",
    }
else:
    rag_sequence_eval_cleanup["destroy_response"] = {
        "ok": False,
        "body_preview": "Nie było instancji do usunięcia.",
    }

write_json(RAG_SEQUENCE_EVAL_CLEANUP_PATH, rag_sequence_eval_cleanup)

validation = rag_sequence_eval_remote_validation.get("validation") or {}
section_3_4_summary = {
    "criterion_1_dependencies_passed": (
        RAG_SEQUENCE_EVAL_RETRIEVER_SUMMARY.get("passed") is True
        and RAG_SEQUENCE_EVAL_RAG_SUMMARY.get("passed") is True
    ),
    "criterion_2_inputs_uploaded_to_minio": bool((load_json_if_exists(RAG_SEQUENCE_EVAL_INPUT_SYNC_PATH) or {}).get("uploads")),
    "criterion_3_retriever_archive_exists": ((load_json_if_exists(RAG_SEQUENCE_EVAL_INPUT_SYNC_PATH) or {}).get("retriever_archive_stat") or {}).get("exists") is True,
    "criterion_4_rag_model_archive_exists": ((load_json_if_exists(RAG_SEQUENCE_EVAL_INPUT_SYNC_PATH) or {}).get("rag_model_archive_stat") or {}).get("exists") is True,
    "criterion_5_image_remote_ref_ok": docker_image_ref_looks_remote(RAG_SEQUENCE_EVAL_TEST_IMAGE),
    "criterion_6_image_built": (load_json_if_exists(RAG_SEQUENCE_EVAL_IMAGE_BUILD_PATH) or {}).get("build_ok") is True,
    "criterion_7_image_pushed": (load_json_if_exists(RAG_SEQUENCE_EVAL_IMAGE_BUILD_PATH) or {}).get("push_ok") is True,
    "criterion_8_api_auth_ok": api_probe_3_4.get("ok") is True,
    "criterion_9_offer_selected": bool((load_json_if_exists(RAG_SEQUENCE_EVAL_OFFER_SEARCH_PATH) or {}).get("selected_offer")),
    "criterion_10_instance_created": rag_sequence_eval_instance_create.get("create_ok") is True,
    "criterion_11_report_downloaded": rag_sequence_eval_remote_validation.get("result_file_present") is True,
    "criterion_12_result_json_valid": rag_sequence_eval_remote_validation.get("result_json_valid") is True,
    "criterion_13_gpu_confirmed": validation.get("gpu_cuda_ok") is True,
    "criterion_14_retriever_loaded": validation.get("retriever_loaded_ok") is True,
    "criterion_15_model_loaded": validation.get("model_loaded_ok") is True,
    "criterion_16_predictions_created": validation.get("predictions_written_ok") is True,
    "criterion_17_downstream_metrics_present": validation.get("downstream_metrics_present_ok") is True,
    "criterion_18_retrieval_metrics_present": validation.get("retrieval_metrics_present_ok") is True,
    "criterion_19_retrieval_metrics_has_recall100": validation.get("retrieval_metrics_has_recall100") is True,
    "criterion_20_required_output_objects_exist": validation.get("all_required_output_objects_exist") is True,
    "criterion_21_pipeline_ok": rag_sequence_eval_remote_validation.get("rag_sequence_eval_pipeline_ok") is True,
    "criterion_22_instance_destroyed_or_not_created": (
        rag_sequence_eval_cleanup.get("confirmed_gone") is True
        or rag_sequence_eval_cleanup.get("instance_id") is None
    ),
    "criterion_23_no_debug_keep_instance": RAG_SEQUENCE_EVAL_KEEP_INSTANCE is False,
    "criterion_24_comparison_with_notebook_4_created": False,
    "rag_sequence_eval_predictions_object": RAG_SEQUENCE_EVAL_PREDICTIONS_OBJECT_NAME,
    "rag_sequence_eval_report_object": RAG_SEQUENCE_EVAL_REPORT_OBJECT_NAME,
    "artifacts": {
        "config": str(RAG_SEQUENCE_EVAL_CFG_PATH),
        "input_sync": str(RAG_SEQUENCE_EVAL_INPUT_SYNC_PATH),
        "image_build": str(RAG_SEQUENCE_EVAL_IMAGE_BUILD_PATH),
        "offer_search": str(RAG_SEQUENCE_EVAL_OFFER_SEARCH_PATH),
        "instance_create": str(RAG_SEQUENCE_EVAL_INSTANCE_CREATE_PATH),
        "remote_validation": str(RAG_SEQUENCE_EVAL_REMOTE_VALIDATION_PATH),
        "cleanup": str(RAG_SEQUENCE_EVAL_CLEANUP_PATH),
        "summary": str(RAG_SEQUENCE_EVAL_SUMMARY_PATH),
        "result_json": str(RAG_SEQUENCE_EVAL_RESULT_LOCAL_PATH),
        "predictions": str(RAG_SEQUENCE_EVAL_PREDICTIONS_LOCAL_PATH),
        "downstream_metrics": str(RAG_SEQUENCE_EVAL_DOWNSTREAM_METRICS_LOCAL_PATH),
        "retrieval_metrics": str(RAG_SEQUENCE_EVAL_RETRIEVAL_METRICS_LOCAL_PATH),
        "comparison": str(RAG_SEQUENCE_EVAL_COMPARISON_PATH),
    },
    "minio_objects": {
        "report": RAG_SEQUENCE_EVAL_REPORT_OBJECT_NAME,
        "predictions": RAG_SEQUENCE_EVAL_PREDICTIONS_OBJECT_NAME,
        "downstream_metrics": RAG_SEQUENCE_EVAL_DOWNSTREAM_METRICS_OBJECT_NAME,
        "retrieval_metrics": RAG_SEQUENCE_EVAL_RETRIEVAL_METRICS_OBJECT_NAME,
        "logs": RAG_SEQUENCE_EVAL_LOG_OBJECT_NAME,
    },
}

section_3_4_summary["passed"] = all(
    value is True
    for key, value in section_3_4_summary.items()
    if key.startswith("criterion_") and key != "criterion_24_comparison_with_notebook_4_created"
)

write_json(RAG_SEQUENCE_EVAL_SUMMARY_PATH, section_3_4_summary)

print("=== section_3_4_rag_sequence_eval_remote_validation ===")
print(json.dumps(rag_sequence_eval_remote_validation, ensure_ascii=False, indent=2))
print("\n=== section_3_4_rag_sequence_eval_cleanup ===")
print(json.dumps(rag_sequence_eval_cleanup, ensure_ascii=False, indent=2))
print("\n=== section_3_4_summary_precomparison ===")
print(json.dumps(section_3_4_summary, ensure_ascii=False, indent=2))

print("\n=== WYNIK 3.4 / INFERENCJA:", "OK" if section_3_4_summary["passed"] else "DO WERYFIKACJI", "===")


# %%

# 3.4.5 Porównanie wyników RAG-Sequence z notebook_4

from typing import Dict, Any, Optional, List


def flatten_metrics_recursive(prefix: str, payload: Dict[str, Any]) -> Dict[str, float]:
    out: Dict[str, float] = {}
    if not isinstance(payload, dict):
        return out

    for k, v in payload.items():
        key = f"{prefix}.{k}" if prefix else str(k)
        if isinstance(v, dict):
            out.update(flatten_metrics_recursive(key, v))
        elif isinstance(v, (int, float)):
            out[key] = float(v)

    return out


def get_result_json_from_validation(path: Path) -> Dict[str, Any]:
    payload = load_json_if_exists(path) or {}
    if not isinstance(payload, dict):
        return {}
    result_json = payload.get("result_json") or {}
    return result_json if isinstance(result_json, dict) else {}


def first_existing_path(paths: List[Path]) -> Optional[Path]:
    for path in paths:
        if Path(path).exists():
            return Path(path)
    return None


def get_nested(d: Dict[str, Any], *keys: str, default=None):
    cur = d
    for key in keys:
        if not isinstance(cur, dict):
            return default
        cur = cur.get(key)
    return cur if cur is not None else default


def build_metrics_for_comparison(result_json: Dict[str, Any]) -> Dict[str, float]:
    metrics_root = result_json.get("metrics") or {}
    if not isinstance(metrics_root, dict):
        return {}

    downstream_block = metrics_root.get("downstream") or {}
    retrieval_block = metrics_root.get("retrieval") or {}

    out: Dict[str, float] = {}

    # Metryki generacyjne i KILT z eval_downstream.py.
    out.update(flatten_metrics_recursive("downstream", get_nested(downstream_block, "downstream", default={})))
    out.update(flatten_metrics_recursive("kilt", get_nested(downstream_block, "kilt", default={})))

    # Niektóre wersje KILT zwracają metryki retrieval także w bloku downstream.
    out.update(flatten_metrics_recursive("downstream_retrieval", get_nested(downstream_block, "retrieval", default={})))

    # Pełne metryki z eval_retrieval.py.
    out.update(flatten_metrics_recursive("retrieval", retrieval_block))

    # Fallback: jeśli eval_downstream zwrócił płaski słownik.
    if not out:
        out.update(flatten_metrics_recursive("downstream_raw", downstream_block))
        out.update(flatten_metrics_recursive("retrieval", retrieval_block))

    return out


def pick_training_or_generation_summary(payload: Dict[str, Any]) -> Dict[str, Any]:
    if not isinstance(payload, dict):
        return {}

    generation = payload.get("generation") or {}
    training = payload.get("training") or {}
    retriever = payload.get("retriever") or {}

    keys_generation = [
        "predictions_written",
        "n_docs",
        "k_pages",
        "max_new_tokens",
        "num_beams",
        "batch_size",
    ]
    keys_training = [
        "train_examples",
        "dev_examples",
        "epochs",
        "learning_rate",
        "train_loss",
        "eval_metrics",
    ]

    return {
        "generation": {k: generation.get(k) for k in keys_generation if k in generation},
        "training": {k: training.get(k) for k in keys_training if k in training},
        "retriever": {
            "dataset_num_rows": retriever.get("dataset_num_rows"),
            "faiss_ntotal": retriever.get("faiss_ntotal"),
        },
    }


def headline_pick(rows: List[Dict[str, Any]], metric_name: str) -> Optional[str]:
    row = next((r for r in rows if r["metric"] == metric_name), None)
    if not row:
        return None

    v4 = row.get("notebook_4")
    v5 = row.get("notebook_5_rag_sequence")
    if v4 is None or v5 is None:
        return None
    if v5 > v4:
        return "notebook_5_rag_sequence"
    if v5 < v4:
        return "notebook_4"
    return "tie"


notebook_4_validation_path = first_existing_path(NOTEBOOK_4_RAG_REFERENCE_CANDIDATES)
notebook_4_summary_path = first_existing_path(NOTEBOOK_4_SUMMARY_CANDIDATES)

notebook_4_result = get_result_json_from_validation(notebook_4_validation_path) if notebook_4_validation_path else {}
notebook_5_result = get_result_json_from_validation(RAG_SEQUENCE_EVAL_REMOTE_VALIDATION_PATH)

metrics_notebook_4 = build_metrics_for_comparison(notebook_4_result)
metrics_notebook_5 = build_metrics_for_comparison(notebook_5_result)

all_metric_names = sorted(set(metrics_notebook_4.keys()) | set(metrics_notebook_5.keys()))
comparison_rows = []

for name in all_metric_names:
    v4 = metrics_notebook_4.get(name)
    v5 = metrics_notebook_5.get(name)
    delta = None
    if v4 is not None and v5 is not None:
        delta = v5 - v4

    comparison_rows.append(
        {
            "metric": name,
            "notebook_4": v4,
            "notebook_5_rag_sequence": v5,
            "delta_notebook_5_minus_notebook_4": delta,
        }
    )

notebook_4_summary_payload = load_json_if_exists(notebook_4_summary_path) if notebook_4_summary_path else {}
notebook_5_summary_payload = load_json_if_exists(RAG_SEQUENCE_EVAL_SUMMARY_PATH) or {}

comparison_summary = {
    "created_at": datetime.datetime.now().isoformat(timespec="seconds"),
    "notebook_4_validation_path": str(notebook_4_validation_path) if notebook_4_validation_path else None,
    "notebook_4_summary_path": str(notebook_4_summary_path) if notebook_4_summary_path else None,
    "notebook_5_validation_path": str(RAG_SEQUENCE_EVAL_REMOTE_VALIDATION_PATH),
    "notebook_5_summary_path": str(RAG_SEQUENCE_EVAL_SUMMARY_PATH),
    "notebook_4_available": bool(notebook_4_result),
    "notebook_5_available": bool(notebook_5_result),
    "notebook_4_passed": (notebook_4_summary_payload or {}).get("passed") if isinstance(notebook_4_summary_payload, dict) else None,
    "notebook_5_passed_before_comparison": (notebook_5_summary_payload or {}).get("passed") if isinstance(notebook_5_summary_payload, dict) else None,
    "metrics_comparison": comparison_rows,
    "notebook_4_run_summary": pick_training_or_generation_summary(notebook_4_result),
    "notebook_5_rag_sequence_run_summary": pick_training_or_generation_summary(notebook_5_result),
    "headline": {
        "better_downstream_accuracy": headline_pick(comparison_rows, "downstream.accuracy"),
        "better_downstream_em": headline_pick(comparison_rows, "downstream.em"),
        "better_downstream_f1": headline_pick(comparison_rows, "downstream.f1"),
        "better_downstream_rougel": headline_pick(comparison_rows, "downstream.rougel"),
        "better_kilt_accuracy": headline_pick(comparison_rows, "kilt.KILT-accuracy"),
        "better_kilt_em": headline_pick(comparison_rows, "kilt.KILT-em"),
        "better_kilt_f1": headline_pick(comparison_rows, "kilt.KILT-f1"),
        "better_kilt_rougel": headline_pick(comparison_rows, "kilt.KILT-rougel"),
        "better_retrieval_recall100": headline_pick(comparison_rows, "retrieval.recall@100"),
        "better_retrieval_rprec": headline_pick(comparison_rows, "retrieval.Rprec"),
    },
    "note": (
        "notebook_4 oznacza najlepszy dostępny raport referencyjny z katalogu notebooks/notebook_4/artifacts; "
        "notebook_5_rag_sequence oznacza inferencję dostrojonym RagSequenceForGeneration z sekcji 3.4."
    ),
}

comparison_created = bool(comparison_rows) and bool(notebook_5_result)
write_json(RAG_SEQUENCE_EVAL_COMPARISON_PATH, comparison_summary)

# Uzupełniamy finalny werdykt sekcji 3.4 o kryterium porównania z notebook_4.
section_3_4_summary = load_json_if_exists(RAG_SEQUENCE_EVAL_SUMMARY_PATH) or {}
if isinstance(section_3_4_summary, dict):
    section_3_4_summary["criterion_24_comparison_with_notebook_4_created"] = comparison_created
    section_3_4_summary["comparison_path"] = str(RAG_SEQUENCE_EVAL_COMPARISON_PATH)
    section_3_4_summary["notebook_4_reference_validation_path"] = (
        str(notebook_4_validation_path) if notebook_4_validation_path else None
    )
    section_3_4_summary["passed"] = all(
        value is True
        for key, value in section_3_4_summary.items()
        if key.startswith("criterion_")
    )
    write_json(RAG_SEQUENCE_EVAL_SUMMARY_PATH, section_3_4_summary)

print("=== section_3_4_vs_notebook_4_comparison ===")
print(json.dumps(comparison_summary, ensure_ascii=False, indent=2))

print("\n=== section_3_4_summary_final ===")
print(json.dumps(section_3_4_summary, ensure_ascii=False, indent=2))

if comparison_rows:
    print("\nTabela porównawcza metryk (notebook_5 RAG-Sequence - notebook_4):")
    for row in comparison_rows:
        print(
            f" - {row['metric']:36s} | notebook_4={row['notebook_4']} "
            f"| notebook_5={row['notebook_5_rag_sequence']} "
            f"| delta={row['delta_notebook_5_minus_notebook_4']}"
        )
else:
    print("\n[INFO] Brak kompletnych raportów do automatycznego porównania notebook_5 RAG-Sequence vs notebook_4.")

print("\n=== WYNIK 3.4:", "ZALICZONE" if section_3_4_summary.get("passed") else "DO WERYFIKACJI", "===")


# %% [markdown]
# **Interpretacja oczekiwanego wyniku sekcji 3.4**
# 
# Po poprawnym wykonaniu sekcji 3.4 plik `section_3_4_summary.json` powinien zawierać `passed: true`. Oznacza to, że:
# 
# - wykorzystano artefakty z sekcji 3.1 i 3.3,
# - wygenerowano predykcje dostrojonym `RagSequenceForGeneration`,
# - predykcje zapisano w formacie KILT,
# - uruchomiono ewaluację downstream i retrieval,
# - pobrano raport oraz opcjonalnie predykcje i metryki do katalogu `artifacts/rag_sequence_eval_fetch`,
# - instancja Vast.ai została usunięta,
# - powstał plik `section_3_4_vs_notebook_4_comparison.json` z porównaniem wyników względem `notebook_4`.
# 
# Jeżeli `passed == false`, diagnostykę należy rozpocząć od plików:
# 
# - `section_3_4_rag_sequence_eval_image_build.json`,
# - `section_3_4_rag_sequence_eval_instance_create.json`,
# - `section_3_4_rag_sequence_eval_remote_validation.json`,
# - `section_3_4_vs_notebook_4_comparison.json`,
# - logów obiektu `logs/rag_sequence_eval.log` w MinIO.
# 


