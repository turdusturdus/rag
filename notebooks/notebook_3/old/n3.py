# %% [markdown]
# \setcounter{secnumdepth}{0}

# %% [markdown]
# # Notebook 3
# Autor: Łukasz Kowalewski 

# %% [markdown]
# ## 1. TREŚCI ZADAŃ
# 
# Kontenery docker uruchamiamy na GPU vast.ai, instancja ma być najtańszą opcją na rynku, po zakończeniu działania powinna zostać usunięta
# 1. Kontener powinien wykonać podstawowe operacje wymagające użycia procesora GPU
# 2. Kontener powinien dokonać komunikacji(wszystkie podstawowe operacje) z usługą minIO skonfigurowaną w notebook_2.
# 3. Kontener powininen mieć zainstalowane środowisko uruchomieniowego venv projektu (~/Studia/magisterka/rag/.venv/share/jupyter/kernels/python3), oraz wykonać podstawową operację korzystającą z wybranej biblioteki z venv  
# 4. Kontener powininen stworzyć indeks bm25 oraz zrealizować kilt test odpowiednio tak jak w notebook_1. Wszystkie potrzebne pliki, modele, indeksy i dane zostaną pobrane z MinIO, wynik zostanie również zapisany w MinIO

# %% [markdown]
# ## 2. PRZYGOTOWANIE

# %% [markdown]
# W tej części przygotowujemy wspólne środowisko dla wszystkich dalszych zadań notebooka 3.  
# Celem sekcji jest:
# 
# - ustalenie ścieżek projektu i katalogów roboczych,
# - wczytanie konfiguracji z `.env` oraz artefaktów z `notebook_1` i `notebook_2`,
# - przygotowanie pomocniczych funkcji do pracy z Dockerem, Vast.ai, SSH, plikami i prostą diagnostyką,
# - wykonanie szybkich testów gotowości środowiska przed budową kolejnych kontenerów.
# 
# Sekcja nie uruchamia jeszcze docelowych kontenerów z zadań 3.1–3.4, ale przygotowuje wszystkie obiekty, ścieżki, parametry i helpery potrzebne do ich późniejszej realizacji.

# %% [markdown]
# ### 2.1 Środowisko i biblioteki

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
from pathlib import Path
from typing import Optional, Dict, Any, Iterable, List

SEED = 42
random.seed(SEED)

print("Data uruchomienia:", datetime.datetime.now().isoformat(timespec="seconds"))
print("Python         :", sys.version.split()[0])
print("Platform       :", platform.platform())

def _ver(modname: str) -> str:
    try:
        m = __import__(modname)
        return getattr(m, "__version__", "unknown")
    except Exception:
        return "not-installed"

for mod in [
    "numpy",
    "pandas",
    "requests",
    "tqdm",
    "docker",
    "minio",
    "torch",
    "pyserini",
    "kilt",
    "boto3",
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
    print(" - torch.version.cuda      :", getattr(torch.version, "cuda", None))
    if torch.cuda.is_available():
        try:
            print(" - torch.cuda.device_count():", torch.cuda.device_count())
            print(" - torch.cuda.get_device_name(0):", torch.cuda.get_device_name(0))
        except Exception as e:
            print(" - [warn] nie udało się odczytać nazwy GPU:", repr(e))
except Exception:
    pass

# %% [markdown]
# ### 2.2 Ścieżki projektu i katalogi robocze

# %%
from pathlib import Path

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
NOTEBOOK_DIR = NOTEBOOKS_DIR / "notebook_3"

DOCKER_DIR = NOTEBOOK_DIR / "docker"
SCRIPTS_DIR = NOTEBOOK_DIR / "scripts"
ARTIFACTS_DIR = NOTEBOOK_DIR / "artifacts"
VAST_DIR = NOTEBOOK_DIR / "vast"
BM25_WORKDIR = NOTEBOOK_DIR / "bm25"

DOCKER_CUDA_DIR = DOCKER_DIR / "cuda"
DOCKER_MINIO_DIR = DOCKER_DIR / "minio"
DOCKER_VENV_DIR = DOCKER_DIR / "venv"
DOCKER_BM25_DIR = DOCKER_DIR / "bm25"

MINIO_DIR = PROJECT_ROOT / "minio"
MINIO_DATA_DIR = MINIO_DIR / "data"
MINIO_CONFIG_DIR = MINIO_DIR / "config"

PROJECT_VENV_DIR = PROJECT_ROOT / ".venv"
PROJECT_VENV_PYTHON = PROJECT_VENV_DIR / "bin" / "python"
PROJECT_VENV_KERNEL_DIR = PROJECT_VENV_DIR / "share" / "jupyter" / "kernels" / "python3"

for p in [
    DATA_DIR,
    NOTEBOOK_DIR,
    DOCKER_DIR,
    SCRIPTS_DIR,
    ARTIFACTS_DIR,
    VAST_DIR,
    BM25_WORKDIR,
    DOCKER_CUDA_DIR,
    DOCKER_MINIO_DIR,
    DOCKER_VENV_DIR,
    DOCKER_BM25_DIR,
]:
    p.mkdir(parents=True, exist_ok=True)

print("PROJECT_ROOT          :", PROJECT_ROOT)
print("DATA_DIR              :", DATA_DIR)
print("NOTEBOOK_1_DIR        :", NOTEBOOK_1_DIR)
print("NOTEBOOK_2_DIR        :", NOTEBOOK_2_DIR)
print("NOTEBOOK_DIR          :", NOTEBOOK_DIR)
print("DOCKER_DIR            :", DOCKER_DIR)
print("SCRIPTS_DIR           :", SCRIPTS_DIR)
print("ARTIFACTS_DIR         :", ARTIFACTS_DIR)
print("VAST_DIR              :", VAST_DIR)
print("BM25_WORKDIR          :", BM25_WORKDIR)
print("MINIO_DIR             :", MINIO_DIR)
print("MINIO_DATA_DIR        :", MINIO_DATA_DIR)
print("MINIO_CONFIG_DIR      :", MINIO_CONFIG_DIR)
print("PROJECT_VENV_DIR      :", PROJECT_VENV_DIR)
print("PROJECT_VENV_PYTHON   :", PROJECT_VENV_PYTHON)
print("PROJECT_VENV_KERNEL_DIR:", PROJECT_VENV_KERNEL_DIR)

# %% [markdown]
# ### 2.3 Konfiguracja eksperymentów i usług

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

def dotenv_quote(value: str) -> str:
    value = str(value)
    return "'" + value.replace("'", "'\"'\"'") + "'"

def upsert_env_values(path: Path, updates: Dict[str, Any]) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    existing_lines = []
    if path.exists():
        existing_lines = path.read_text(encoding="utf-8").splitlines()

    seen = set()
    out_lines = []

    for raw_line in existing_lines:
        stripped = raw_line.strip()
        if not stripped or stripped.startswith("#") or "=" not in raw_line:
            out_lines.append(raw_line)
            continue

        key, _ = raw_line.split("=", 1)
        key = key.strip()

        if key in updates and updates[key] is not None:
            out_lines.append(f"{key}={dotenv_quote(str(updates[key]))}")
            seen.add(key)
        else:
            out_lines.append(raw_line)

    if not existing_lines:
        out_lines.extend([
            "# Konfiguracja projektu rag",
            "# Uzupełniane automatycznie przez notebooki",
            "",
        ])

    if out_lines and out_lines[-1].strip() != "":
        out_lines.append("")

    for key, value in updates.items():
        if value is None or key in seen:
            continue
        out_lines.append(f"{key}={dotenv_quote(str(value))}")

    path.write_text("\n".join(out_lines).rstrip() + "\n", encoding="utf-8")
    return path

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
    for x in env_str("VAST_SEARCH_TYPES", "ondemand,bid").split(",")
    if x.strip()
]
if not VAST_SEARCH_TYPES:
    VAST_SEARCH_TYPES = ["ondemand", "bid"]

CONFIG: Dict[str, Any] = {
    "seed": SEED,
    "project": {
        "root_dir": str(PROJECT_ROOT),
        "dotenv_path": str(PROJECT_DOTENV_PATH),
        "dotenv_exists": PROJECT_DOTENV_PATH.exists(),
    },
    "network": {
        "ubuntu_public_ip": HOST_PUBLIC_IP,
        "remote_test_host": REMOTE_TEST_HOST,
        "remote_test_ssh": REMOTE_TEST_SSH,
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
        "image_base": env_str("VAST_BASE_IMAGE", "nvidia/cuda:12.4.1-runtime-ubuntu22.04"),
        "disk_gb": env_int("VAST_DISK_GB", 25),
        "instance_label": env_str("VAST_INSTANCE_LABEL", "rag-notebook-3"),
        "min_reliability": env_float("VAST_RELIABILITY_MIN", 0.0),
        "min_gpu_ram_gb": env_float("VAST_MIN_GPU_RAM_GB", 0.0),
        "search_limit_per_type": env_int("VAST_SEARCH_LIMIT_PER_TYPE", 200),
        "max_candidates_to_try": env_int("VAST_MAX_CANDIDATES_TO_TRY", 12),
        "ssh_user": env_str("VAST_SSH_USER", "root"),
        "ssh_key_name": env_str("VAST_SSH_KEY_NAME", "id_ed25519_vast"),
    },
    "docker": {
        "context_dir": str(DOCKER_DIR),
        "images": {
            "cuda": env_str("DOCKER_IMAGE_CUDA", "rag-cuda:latest"),
            "minio": env_str("DOCKER_IMAGE_MINIO", "rag-minio-client:latest"),
            "venv": env_str("DOCKER_IMAGE_VENV", "rag-venv:latest"),
            "bm25": env_str("DOCKER_IMAGE_BM25", "rag-bm25:latest"),
        },
        "remote_images": {
            "cuda": env_str("DOCKER_IMAGE_CUDA_REMOTE", ""),
            "minio": env_str("DOCKER_IMAGE_MINIO_REMOTE", ""),
            "venv": env_str("DOCKER_IMAGE_VENV_REMOTE", ""),
            "bm25": env_str("DOCKER_IMAGE_BM25_REMOTE", ""),
        },
        "push_enabled_default": env_str("DOCKER_PUSH", "false").strip().lower() in {"1", "true", "yes", "y"},
    },
    "venv": {
        "root_dir": str(PROJECT_VENV_DIR),
        "python_path": str(PROJECT_VENV_PYTHON),
        "kernel_dir": str(PROJECT_VENV_KERNEL_DIR),
        "expected_kernel_path": str(Path("~/Studia/magisterka/rag/.venv/share/jupyter/kernels/python3").expanduser()),
        "test_library": env_str("VENV_TEST_LIBRARY", "pyserini"),
    },
    "bm25": {
        "passages_path": str(DATA_DIR / "psgs_w100.jsonl"),
        "train_path": str(DATA_DIR / "nq-train-kilt.jsonl"),
        "dev_path": str(DATA_DIR / "nq-dev-kilt.jsonl"),
        "test_path": str(DATA_DIR / "nq-test-kilt.jsonl"),
        "task2_stats_path": str(NOTEBOOK_1_DIR / "task2_stats.json"),
        "task3_stats_path": str(NOTEBOOK_1_DIR / "task3_stats.json"),
        "task4_stats_path": str(NOTEBOOK_1_DIR / "task4_stats.json"),
        "bundle_ks_size_mb": env_int("BUNDLE_KS_SIZE_MB", 1000),
        "bundle_tasks_pct": env_float("BUNDLE_TASKS_PCT", 1.0),
        "topk_pages": env_int("BM25_TOPK_PAGES", 100),
        "topk_passages": env_int("BM25_TOPK_PASSAGES", 1000),
    },
    "artifacts_from_notebook_2": {
        "minio_local_verification": str(NOTEBOOK_2_DIR / "artifacts" / "minio_local_verification.json"),
        "minio_remote_verification": str(NOTEBOOK_2_DIR / "artifacts" / "minio_remote_verification.json"),
        "vast_section_3_2_summary": str(NOTEBOOK_2_DIR / "artifacts" / "section_3_2_summary.json"),
        "docker_echo_summary": str(NOTEBOOK_2_DIR / "artifacts" / "section_3_3_1_summary.json"),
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

print("PROJECT_DOTENV_PATH :", PROJECT_DOTENV_PATH)
print("PROJECT_DOTENV_EXISTS:", PROJECT_DOTENV_PATH.exists())
print(json.dumps(CONFIG_PRINT, ensure_ascii=False, indent=2))

# %% [markdown]
# ### 2.4 Funkcje pomocnicze: pliki, CLI, diagnostyka, Docker, SSH i Vast.ai

# %%
try:
    import requests
except Exception as e:
    raise ImportError("Brak biblioteki 'requests'. Zainstaluj: pip install requests") from e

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

def make_executable(path: Path) -> Path:
    path = Path(path)
    mode = path.stat().st_mode
    path.chmod(mode | 0o111)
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
    print("$", " ".join(cmd))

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

def read_json_file_safe(path: Path) -> Dict[str, Any]:
    path = Path(path)
    result = {
        "path": str(path),
        "exists": path.exists(),
        "ok": False,
        "json": None,
        "error": None,
        "text_preview": None,
    }

    if not path.exists():
        result["error"] = "Plik nie istnieje."
        return result

    try:
        raw = path.read_text(encoding="utf-8")
        result["text_preview"] = raw[:500]

        stripped = raw.lstrip()
        if not stripped:
            result["error"] = "Plik jest pusty."
            return result

        if stripped.startswith("{") or stripped.startswith("["):
            result["json"] = json.loads(raw)
            result["ok"] = True
            return result

        result["error"] = f"Plik nie zawiera JSON. Początek: {raw[:200]!r}"
        return result

    except Exception as e:
        result["error"] = repr(e)
        return result

def load_json_if_exists(path: Path) -> Optional[Dict[str, Any]]:
    try:
        path = Path(path)
        if not path.exists():
            return None
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None

def docker_image_ref_looks_remote(image_ref: str) -> bool:
    image_ref = str(image_ref or "").strip()
    if not image_ref:
        return False
    return "/" in image_ref or image_ref.startswith("ghcr.io/") or image_ref.startswith("docker.io/")

def minio_setup_targets(cfg: Dict[str, Any]) -> Dict[str, Any]:
    m = cfg["minio"]
    n = cfg["network"]
    return {
        "bind_address": f"{m['bind_host']}:{m['api_port']}",
        "console_bind_address": f"{m['bind_host']}:{m['console_port']}",
        "local_api_url": m["api_url_local"],
        "local_console_url": m["console_url_local"],
        "public_api_url": m["api_url_public"],
        "public_console_url": m["console_url_public"],
        "remote_test_host": n["remote_test_host"],
        "remote_test_ssh": n["remote_test_ssh"],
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

def vast_api_request(method: str, endpoint: str, *, json_body: Optional[Dict[str, Any]] = None, timeout: int = 60) -> Dict[str, Any]:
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

def extract_instance(payload: Optional[Any]) -> Dict[str, Any]:
    items = normalize_instances(payload)
    return items[0] if items else {}

def summarize_offer(offer: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "id": offer.get("id"),
        "market_type": offer.get("_market_type", offer.get("type")),
        "gpu_name": offer.get("gpu_name"),
        "num_gpus": offer.get("num_gpus"),
        "gpu_ram": offer.get("gpu_ram"),
        "dph_total": offer.get("dph_total"),
        "reliability": offer.get("reliability"),
        "direct_port_count": offer.get("direct_port_count"),
        "cuda_max_good": offer.get("cuda_max_good"),
        "geolocation": offer.get("geolocation"),
        "machine_id": offer.get("machine_id"),
    }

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
        "ports": inst.get("ports"),
        "status_msg": inst.get("status_msg"),
    }

def list_instances() -> Dict[str, Any]:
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

def get_instance_details(instance_id: int) -> Dict[str, Any]:
    resp = vast_api_request("GET", f"/instances/{int(instance_id)}/", timeout=60)
    inst = extract_instance(resp.get("json"))
    used_list_fallback = False

    if not inst:
        listing = list_instances()
        matches = [
            x for x in (listing.get("instances") or [])
            if safe_int(x.get("id")) == int(instance_id)
        ]
        if matches:
            inst = matches[0]
            used_list_fallback = True

    return {
        "response_meta": {
            "ok": resp.get("ok"),
            "status_code": resp.get("status_code"),
            "body_preview": (resp.get("text") or "")[:1000],
        },
        "instance": inst,
        "instance_summary": summarize_instance(inst) if inst else {},
        "used_list_fallback": used_list_fallback,
    }

def search_market_offers(search_bodies: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    combined: List[Dict[str, Any]] = []
    per_type: Dict[str, Any] = {}

    for market_type, body in search_bodies.items():
        resp = vast_api_request("POST", "/bundles/", json_body=body, timeout=90)
        offers = normalize_offers(resp.get("json"))

        normalized: List[Dict[str, Any]] = []
        for offer in offers:
            row = dict(offer)
            row["_market_type"] = market_type
            row["_sort_price"] = safe_float(offer.get("dph_total"))
            row["_reliability_sort"] = safe_float(offer.get("reliability"), default=0.0)
            row["_bid_price_to_use"] = round(
                max(
                    safe_float(offer.get("dph_total"), default=0.0),
                    safe_float(offer.get("min_bid"), default=0.0),
                    safe_float(offer.get("price"), default=0.0),
                ),
                6,
            )
            if row.get("id") is not None and math.isfinite(row["_sort_price"]):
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
            "raw_json": resp.get("json"),
        }
        combined.extend(normalized)

    combined_sorted = sorted(
        combined,
        key=lambda x: (
            x["_sort_price"],
            -x["_reliability_sort"],
            safe_float(x.get("gpu_ram"), default=0.0),
            safe_int(x.get("id"), default=10**12) or 10**12,
        ),
    )

    return {
        "per_type": per_type,
        "combined_sorted": combined_sorted,
        "combined_preview": [summarize_offer(x) for x in combined_sorted[:20]],
    }

def extract_instance_access(instance: Dict[str, Any]) -> Dict[str, Any]:
    ssh_host = str(instance.get("ssh_host") or "").strip()
    ssh_port = safe_int(instance.get("ssh_port"))
    public_ip = str(instance.get("public_ipaddr") or "").strip()

    if not ssh_host and public_ip:
        ssh_host = public_ip
        if ssh_port is None:
            ssh_port = 22

    return {
        "ssh_host": ssh_host,
        "ssh_port": ssh_port,
        "public_ipaddr": public_ip,
        "ssh_user": CONFIG["vast"]["ssh_user"],
        "ssh_private_key": str(VAST_SSH_PRIVATE_KEY),
    }

def build_ssh_base_cmd(host: str, port: int, *, user: str = CONFIG["vast"]["ssh_user"], ssh_key_path: Path = VAST_SSH_PRIVATE_KEY) -> List[str]:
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
    cmd = build_ssh_base_cmd(ssh_host, int(ssh_port), user=ssh_user, ssh_key_path=ssh_key_path) + [remote_cmd]
    return run_quiet_external(cmd, timeout=timeout)

def wait_for_ssh_ready(
    ssh_host: str,
    ssh_port: int,
    *,
    ssh_user: str = CONFIG["vast"]["ssh_user"],
    ssh_key_path: Path = VAST_SSH_PRIVATE_KEY,
    retries: int = 24,
    sleep_s: float = 5.0,
) -> Dict[str, Any]:
    history: List[Dict[str, Any]] = []

    for attempt in range(1, retries + 1):
        probe = ssh_exec(
            ssh_host,
            int(ssh_port),
            "echo VAST_SSH_OK",
            ssh_user=ssh_user,
            ssh_key_path=ssh_key_path,
            timeout=60,
        )
        ok = probe["returncode"] == 0 and "VAST_SSH_OK" in (probe.get("stdout") or "")
        history.append({
            "attempt": attempt,
            "returncode": probe["returncode"],
            "stdout": probe["stdout"][-500:],
            "stderr": probe["stderr"][-500:],
            "ok": ok,
        })
        if ok:
            return {
                "ok": True,
                "attempt": attempt,
                "history": history,
            }
        time.sleep(sleep_s)

    return {
        "ok": False,
        "attempt": retries,
        "history": history,
    }

def scp_fetch_instance_file_with_retry(
    ssh_host: str,
    ssh_port: int,
    remote_path: str,
    local_dir: Path,
    *,
    ssh_user: str = CONFIG["vast"]["ssh_user"],
    ssh_key_path: Path = VAST_SSH_PRIVATE_KEY,
    retries: int = 12,
    sleep_s: float = 3.0,
) -> Dict[str, Any]:
    local_dir = Path(local_dir)
    ssh_key_path = Path(ssh_key_path)
    local_file_path = local_dir / Path(remote_path).name
    history: List[Dict[str, Any]] = []

    for attempt in range(1, retries + 1):
        local_dir.mkdir(parents=True, exist_ok=True)

        scp_cmd = [
            "scp",
            "-i", str(ssh_key_path),
            "-P", str(int(ssh_port)),
            "-o", "StrictHostKeyChecking=no",
            "-o", "UserKnownHostsFile=/dev/null",
            "-o", "BatchMode=yes",
            f"{ssh_user}@{ssh_host}:{remote_path}",
            str(local_file_path),
        ]
        res = run_quiet_external(scp_cmd, timeout=120)
        local_exists = local_file_path.exists()

        history.append({
            "attempt": attempt,
            "returncode": res["returncode"],
            "stdout": res["stdout"][-1500:],
            "stderr": res["stderr"][-1500:],
            "local_exists": local_exists,
            "local_file_path": str(local_file_path),
        })

        if res["returncode"] == 0 and local_exists:
            return {
                "ok": True,
                "attempt": attempt,
                "history": history,
                "local_dir": str(local_dir),
                "local_file_path": str(local_file_path),
                "ssh_host": ssh_host,
                "ssh_port": int(ssh_port),
            }

        time.sleep(sleep_s)

    return {
        "ok": False,
        "attempt": retries,
        "history": history,
        "local_dir": str(local_dir),
        "local_file_path": str(local_file_path),
        "ssh_host": ssh_host,
        "ssh_port": int(ssh_port),
    }

def destroy_instance_and_wait(instance_id: int, *, timeout_s: int = 180, sleep_s: float = 5.0) -> Dict[str, Any]:
    delete_resp = vast_api_request("DELETE", f"/instances/{int(instance_id)}/", timeout=90)
    started = time.time()
    history: List[Dict[str, Any]] = []
    confirmed_gone = False

    while time.time() - started < timeout_s:
        detail = get_instance_details(int(instance_id))
        listing = list_instances()

        detail_inst = detail.get("instance") or {}
        listed_ids = {
            safe_int(x.get("id"))
            for x in (listing.get("instances") or [])
            if safe_int(x.get("id")) is not None
        }
        visible_in_list = int(instance_id) in listed_ids
        actual_status = str(detail_inst.get("actual_status") or "").lower()
        cur_state = str(detail_inst.get("cur_state") or "").lower()
        detail_status_code = detail["response_meta"].get("status_code")

        history.append({
            "detail_status_code": detail_status_code,
            "actual_status": actual_status,
            "cur_state": cur_state,
            "visible_in_list": visible_in_list,
        })

        if detail_status_code == 404:
            confirmed_gone = True
            break

        if (not detail_inst) and (not visible_in_list):
            confirmed_gone = True
            break

        if actual_status == "destroyed" and (not visible_in_list):
            confirmed_gone = True
            break

        time.sleep(sleep_s)

    return {
        "delete_response": {
            "ok": delete_resp.get("ok"),
            "status_code": delete_resp.get("status_code"),
            "body_preview": (delete_resp.get("text") or "")[:1000],
            "json": delete_resp.get("json"),
        },
        "confirmed_gone": confirmed_gone,
        "elapsed_s": round(time.time() - started, 2),
        "history": history,
        "final_detail": get_instance_details(int(instance_id)),
        "final_list": list_instances(),
    }

def cleanup_instances_with_same_label(label: str) -> Dict[str, Any]:
    listing = list_instances()
    candidates = [
        x for x in (listing.get("instances") or [])
        if str(x.get("label") or "") == str(label)
        and str(x.get("actual_status") or "").lower() not in {"destroyed"}
    ]

    cleanup_runs = []
    for inst in candidates:
        inst_id = safe_int(inst.get("id"))
        if inst_id is None:
            continue
        cleanup_runs.append({
            "instance_before": summarize_instance(inst),
            "destroy_result": destroy_instance_and_wait(inst_id, timeout_s=180, sleep_s=5.0),
        })

    return {
        "label": label,
        "instances_found": [summarize_instance(x) for x in candidates],
        "cleanup_runs": cleanup_runs,
        "all_destroyed": all(x["destroy_result"]["confirmed_gone"] for x in cleanup_runs) if cleanup_runs else True,
    }

# %% [markdown]
# ### 2.5 Szybkie sanity checks przed realizacją zadań 3.1–3.4

# %%
required_files = {
    "kilt_knowledgesource_preprocessed.jsonl": DATA_DIR / "kilt_knowledgesource_preprocessed.jsonl",
    "psgs_w100.jsonl": Path(CONFIG["bm25"]["passages_path"]),
    "nq-train-kilt.jsonl": Path(CONFIG["bm25"]["train_path"]),
    "nq-dev-kilt.jsonl": Path(CONFIG["bm25"]["dev_path"]),
    "nq-test-kilt.jsonl": Path(CONFIG["bm25"]["test_path"]),
    "task2_stats.json": Path(CONFIG["bm25"]["task2_stats_path"]),
    "task3_stats.json": Path(CONFIG["bm25"]["task3_stats_path"]),
    "task4_stats.json": Path(CONFIG["bm25"]["task4_stats_path"]),
}

notebook_2_artifacts = {
    "minio_local_verification": Path(CONFIG["artifacts_from_notebook_2"]["minio_local_verification"]),
    "minio_remote_verification": Path(CONFIG["artifacts_from_notebook_2"]["minio_remote_verification"]),
    "vast_section_3_2_summary": Path(CONFIG["artifacts_from_notebook_2"]["vast_section_3_2_summary"]),
    "docker_echo_summary": Path(CONFIG["artifacts_from_notebook_2"]["docker_echo_summary"]),
}

print("Pliki wejściowe z notebook_1:")
for name, path in required_files.items():
    exists = path.exists()
    size = human_bytes(path.stat().st_size) if exists else "missing"
    print(f" - {name:35s}: {exists} | {size} | {path}")

print("\nArtefakty i wyniki z notebook_2:")
for name, path in notebook_2_artifacts.items():
    payload = load_json_if_exists(path)
    exists = path.exists()
    passed = None
    if isinstance(payload, dict) and "passed" in payload:
        passed = payload.get("passed")
    print(f" - {name:35s}: exists={exists} | passed={passed} | {path}")

print("\nŚrodowisko venv projektu:")
venv_checks = {
    "venv_dir_exists": PROJECT_VENV_DIR.exists(),
    "venv_python_exists": PROJECT_VENV_PYTHON.exists(),
    "venv_kernel_dir_exists": PROJECT_VENV_KERNEL_DIR.exists(),
    "expected_kernel_path_exists": Path(CONFIG["venv"]["expected_kernel_path"]).exists(),
    "test_library": CONFIG["venv"]["test_library"],
}
print_kv("venv_checks", venv_checks)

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
}
print_kv("vast_env", vast_env)

vast_cli_probe = None
if command_exists("vastai"):
    vast_cli_probe = run_quiet_external(["vastai", "show", "user"], timeout=60)
    print_kv("vast_cli_probe", {
        "returncode": vast_cli_probe["returncode"],
        "stdout_preview": vast_cli_probe["stdout"][:400],
        "stderr_preview": vast_cli_probe["stderr"][:400],
    })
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
    r = requests.get(CONFIG["minio"]["health_live_local"], timeout=3)
    minio_info["health_status_code"] = r.status_code
    minio_info["health_ok"] = (r.status_code == 200)
except Exception as e:
    minio_info["health_status_code"] = None
    minio_info["health_ok"] = False
    minio_info["health_error"] = repr(e)
print_kv("minio_info", minio_info)

prep_summary = {
    "created_at": datetime.datetime.now().isoformat(timespec="seconds"),
    "project_root": str(PROJECT_ROOT),
    "required_files": {
        name: {
            "exists": path.exists(),
            "size_bytes": path.stat().st_size if path.exists() else None,
            "path": str(path),
        }
        for name, path in required_files.items()
    },
    "notebook_2_artifacts": {
        name: {
            "exists": path.exists(),
            "passed": (load_json_if_exists(path) or {}).get("passed") if path.exists() else None,
            "path": str(path),
        }
        for name, path in notebook_2_artifacts.items()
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
    "ready_flags": {
        "ready_for_3_1_cuda": all([
            docker_status.get("daemon_ok") is True,
            bool(VAST_API_KEY),
            required_files["psgs_w100.jsonl"].exists(),
        ]),
        "ready_for_3_2_minio": all([
            minio_info.get("health_ok") is True,
            notebook_2_artifacts["minio_local_verification"].exists(),
            notebook_2_artifacts["minio_remote_verification"].exists(),
            bool(VAST_API_KEY),
        ]),
        "ready_for_3_3_venv": all([
            PROJECT_VENV_PYTHON.exists(),
            PROJECT_VENV_KERNEL_DIR.exists(),
            docker_status.get("daemon_ok") is True,
            bool(VAST_API_KEY),
        ]),
        "ready_for_3_4_bm25": all([
            required_files["psgs_w100.jsonl"].exists(),
            required_files["nq-train-kilt.jsonl"].exists(),
            required_files["nq-dev-kilt.jsonl"].exists(),
            required_files["nq-test-kilt.jsonl"].exists(),
            minio_info.get("health_ok") is True,
            docker_status.get("daemon_ok") is True,
            bool(VAST_API_KEY),
        ]),
    },
}

PREP_SUMMARY_PATH = ARTIFACTS_DIR / "preparation_summary.json"
write_json(PREP_SUMMARY_PATH, prep_summary)

print("\nArtefakt podsumowania sekcji przygotowanie:")
print(PREP_SUMMARY_PATH)

print("\nGotowość do kolejnych sekcji:")
for name, flag in prep_summary["ready_flags"].items():
    print(f" - {name:25s}: {flag}")

# %% [markdown]
# ## 3. REALIZACJA ZADAŃ

# %% [markdown]
# ### 3.1 - kontener z testem cuda

# %% [markdown]
# #### 3.1.1 Cel sekcji, założenia i sposób weryfikacji
# 
# W tej sekcji uruchamiamy **najtańszy aktualnie dostępny kontener GPU na Vast.ai** i weryfikujemy, że rzeczywiście wykonał pracę z użyciem GPU.
# 
# Przyjęty scenariusz jest celowo prosty, ale „twardy”:
# 
# - wybór najtańszej oferty w całym marketplace Vast.ai spełniającej minimalne warunki techniczne,
# - uruchomienie publicznego obrazu `nvidia/cuda` na instancji GPU,
# - wykonanie w kontenerze dwóch klas operacji:
#   - diagnostyki `nvidia-smi`,
#   - prostego programu CUDA (`vector add`) kompilowanego i uruchamianego na GPU,
# - zapis wyniku do pliku JSON w `/workspace`,
# - pobranie tego pliku przez SSH/SCP na host lokalny,
# - automatyczna walidacja wyniku,
# - zniszczenie instancji po zakończeniu testu, aby nie naliczały się dalsze opłaty.
# 
# Za zaliczenie sekcji 3.1 uznajemy sytuację, w której jednocześnie:
# 
# 1. znaleziono co najmniej jedną ofertę GPU,
# 2. udało się utworzyć instancję dla najtańszego dostępnego kandydata,
# 3. kontener wykonał `nvidia-smi`,
# 4. program CUDA zwrócił poprawny wynik operacji `vector add`,
# 5. wynik został pobrany lokalnie do artefaktu JSON,
# 6. instancja została usunięta po zakończeniu testu.

# %%
# 3.1.1 Parametry sekcji 3.1 + helpery API/SSH dla testu GPU/CUDA
import uuid
import re

CUDA_SECTION_DIR = VAST_DIR / "section_3_1_cuda"
CUDA_SECTION_DIR.mkdir(parents=True, exist_ok=True)

CUDA_TEST_IMAGE = env_str(
    "VAST_SECTION_3_1_IMAGE",
    env_str("VAST_BASE_IMAGE", "nvidia/cuda:12.4.1-devel-ubuntu22.04"),
)
CUDA_TEST_DISK_GB = env_int("VAST_SECTION_3_1_DISK_GB", int(CONFIG["vast"]["disk_gb"]))
CUDA_TEST_KEEP_INSTANCE = env_str("VAST_KEEP_INSTANCE", "false").strip().lower() in {"1", "true", "yes", "y"}
CUDA_TEST_INSTANCE_LABEL = env_str(
    "VAST_INSTANCE_LABEL_3_1",
    f"{CONFIG['vast']['instance_label']}-cuda-basic",
)
CUDA_TEST_TOKEN = env_str("VAST_GPU_TEST_TOKEN", f"CUDA_GPU_OK_{uuid.uuid4().hex[:12]}")

CUDA_RESULT_REMOTE_PATH = env_str("VAST_GPU_RESULT_REMOTE_PATH", "/workspace/gpu_probe_result.json")
CUDA_STATUS_REMOTE_PATH = env_str("VAST_GPU_STATUS_REMOTE_PATH", "/workspace/gpu_probe_status.txt")
CUDA_FETCH_DIR = ARTIFACTS_DIR / "gpu_cuda_fetch"
CUDA_FETCH_DIR.mkdir(parents=True, exist_ok=True)
CUDA_RESULT_LOCAL_PATH = CUDA_FETCH_DIR / Path(CUDA_RESULT_REMOTE_PATH).name
CUDA_LOGS_PATH = ARTIFACTS_DIR / "gpu_cuda_instance_logs.txt"
CUDA_CFG_PATH = ARTIFACTS_DIR / "section_3_1_cuda_config.json"
CUDA_CLI_HELPER_PATH = SCRIPTS_DIR / "section_3_1_cuda_manual_cli.sh"

VAST_SSH_USER = env_str("VAST_SSH_USER", "root")

VAST_BASE_SEARCH_BODY_3_1 = {
    "limit": env_int("VAST_SEARCH_LIMIT_PER_TYPE", 200),
    "rentable": {"eq": True},
    "rented": {"eq": False},
    "verified": {"eq": True},
    "num_gpus": {"eq": 1},
    "direct_port_count": {"gte": 1},
}

min_reliability_3_1 = env_float("VAST_RELIABILITY_MIN", 0.0)
min_gpu_ram_gb_3_1 = env_float("VAST_MIN_GPU_RAM_GB", 0.0)
if min_reliability_3_1 > 0:
    VAST_BASE_SEARCH_BODY_3_1["reliability"] = {"gte": min_reliability_3_1}
if min_gpu_ram_gb_3_1 > 0:
    VAST_BASE_SEARCH_BODY_3_1["gpu_ram"] = {"gte": min_gpu_ram_gb_3_1}

VAST_SEARCH_BODIES_3_1 = {
    market_type: dict(VAST_BASE_SEARCH_BODY_3_1, type=market_type)
    for market_type in VAST_SEARCH_TYPES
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


def vast_api_request(method: str, endpoint: str, *, json_body: Optional[Dict[str, Any]] = None, timeout: int = 60) -> Dict[str, Any]:
    url = VAST_API_BASE.rstrip("/") + "/" + endpoint.lstrip("/")
    headers: Dict[str, str] = {}
    if VAST_API_KEY:
        headers["Authorization"] = f"Bearer {VAST_API_KEY}"
    if json_body is not None:
        headers["Content-Type"] = "application/json"

    out: Dict[str, Any] = {
        "method": method.upper(),
        "url": url,
        "ok": False,
        "status_code": None,
        "json": None,
        "text": "",
    }
    try:
        resp = requests.request(method.upper(), url, headers=headers, json=json_body, timeout=timeout)
        out["ok"] = bool(resp.ok)
        out["status_code"] = resp.status_code
        out["text"] = (resp.text or "")[:12000]
        try:
            out["json"] = resp.json()
        except Exception:
            out["json"] = None
    except Exception as e:
        out["error"] = repr(e)
    return out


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


def extract_instance(payload: Optional[Any]) -> Dict[str, Any]:
    items = normalize_instances(payload)
    return items[0] if items else {}


def extract_account_ssh_keys(payload: Optional[Any]) -> List[Dict[str, Any]]:
    if payload is None:
        return []
    if isinstance(payload, list):
        return [x for x in payload if isinstance(x, dict)]
    if isinstance(payload, dict):
        for key in ["keys", "results", "data"]:
            value = payload.get(key)
            if isinstance(value, list):
                return [x for x in value if isinstance(x, dict)]
        ssh_keys = payload.get("ssh_keys")
        if isinstance(ssh_keys, list):
            return [x for x in ssh_keys if isinstance(x, dict)]
        if isinstance(ssh_keys, str):
            try:
                parsed = json.loads(ssh_keys)
                if isinstance(parsed, list):
                    return [x for x in parsed if isinstance(x, dict)]
            except Exception:
                pass
        if "id" in payload and (payload.get("key") or payload.get("public_key")):
            return [payload]
    return []


def summarize_offer(offer: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "id": offer.get("id"),
        "market_type": offer.get("_market_type", offer.get("type")),
        "gpu_name": offer.get("gpu_name"),
        "num_gpus": offer.get("num_gpus"),
        "gpu_ram": offer.get("gpu_ram"),
        "dph_total": offer.get("dph_total"),
        "reliability": offer.get("reliability"),
        "direct_port_count": offer.get("direct_port_count"),
        "cuda_max_good": offer.get("cuda_max_good"),
        "geolocation": offer.get("geolocation"),
        "machine_id": offer.get("machine_id"),
    }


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
        "ports": inst.get("ports"),
        "status_msg": inst.get("status_msg"),
    }


def ssh_public_key_matches(row: Dict[str, Any], public_key: str) -> bool:
    lhs = " ".join(str(public_key or "").strip().split())
    rhs = " ".join(str(row.get("key") or row.get("public_key") or "").strip().split())
    return bool(lhs) and lhs == rhs


def list_instances() -> Dict[str, Any]:
    resp = vast_api_request("GET", "/instances/", timeout=60)
    items = normalize_instances(resp.get("json"))
    return {
        "response_meta": {
            "ok": resp.get("ok"),
            "status_code": resp.get("status_code"),
            "body_preview": (resp.get("text") or "")[:1200],
        },
        "instances": items,
        "instances_summary": [summarize_instance(x) for x in items],
    }


def get_instance_details(instance_id: int) -> Dict[str, Any]:
    resp = vast_api_request("GET", f"/instances/{int(instance_id)}/", timeout=60)
    inst = extract_instance(resp.get("json"))
    if not inst:
        listing = list_instances()
        matches = [x for x in listing.get("instances", []) if safe_int(x.get("id")) == int(instance_id)]
        inst = matches[0] if matches else {}
    return {
        "response_meta": {
            "ok": resp.get("ok"),
            "status_code": resp.get("status_code"),
            "body_preview": (resp.get("text") or "")[:1200],
        },
        "instance": inst,
        "instance_summary": summarize_instance(inst) if inst else {},
    }


def search_market_offers(search_bodies: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    per_type: Dict[str, Any] = {}
    combined: List[Dict[str, Any]] = []

    for market_type, body in search_bodies.items():
        resp = vast_api_request("POST", "/bundles/", json_body=body, timeout=90)
        offers = normalize_offers(resp.get("json"))
        normalized: List[Dict[str, Any]] = []
        for offer in offers:
            row = dict(offer)
            row["_market_type"] = market_type
            row["_sort_price"] = safe_float(offer.get("dph_total"))
            row["_reliability_sort"] = safe_float(offer.get("reliability"), default=0.0)
            row["_bid_price_to_use"] = round(
                max(
                    safe_float(offer.get("dph_total"), default=0.0),
                    safe_float(offer.get("min_bid"), default=0.0),
                    safe_float(offer.get("price"), default=0.0),
                ),
                6,
            )
            if row.get("id") is not None and math.isfinite(row["_sort_price"]):
                normalized.append(row)
        per_type[market_type] = {
            "search_body": body,
            "response_meta": {
                "ok": resp.get("ok"),
                "status_code": resp.get("status_code"),
                "body_preview": (resp.get("text") or "")[:1500],
            },
            "offers_found": len(normalized),
            "offers_preview": [summarize_offer(x) for x in normalized[:10]],
        }
        combined.extend(normalized)

    combined_sorted = sorted(
        combined,
        key=lambda x: (
            x["_sort_price"],
            -x["_reliability_sort"],
            safe_float(x.get("gpu_ram"), default=0.0),
            safe_int(x.get("id"), default=10**12) or 10**12,
        ),
    )
    return {
        "per_type": per_type,
        "combined_sorted": combined_sorted,
        "combined_preview": [summarize_offer(x) for x in combined_sorted[:20]],
    }


def wait_for_instance_running(instance_id: int, *, timeout_s: int = 300, sleep_s: float = 5.0) -> Dict[str, Any]:
    started = time.time()
    history: List[Dict[str, Any]] = []
    last_summary: Dict[str, Any] = {}
    while time.time() - started < timeout_s:
        probe = get_instance_details(instance_id)
        inst = probe.get("instance") or {}
        last_summary = probe.get("instance_summary") or {}
        history.append({
            "status_code": probe["response_meta"].get("status_code"),
            "actual_status": inst.get("actual_status"),
            "cur_state": inst.get("cur_state"),
            "next_state": inst.get("next_state"),
            "intended_status": inst.get("intended_status"),
            "status_msg": inst.get("status_msg"),
        })
        if str(inst.get("actual_status") or "").lower() == "running" or str(inst.get("cur_state") or "").lower() == "running":
            return {
                "ok": True,
                "elapsed_s": round(time.time() - started, 2),
                "history": history,
                "instance": inst,
                "instance_summary": last_summary,
            }
        time.sleep(sleep_s)
    return {
        "ok": False,
        "elapsed_s": round(time.time() - started, 2),
        "history": history,
        "instance": {},
        "instance_summary": last_summary,
    }


def ensure_local_ssh_keypair(private_key_path: Path, *, comment: str) -> Dict[str, Any]:
    private_key_path = Path(private_key_path)
    public_key_path = Path(str(private_key_path) + ".pub")
    private_key_path.parent.mkdir(parents=True, exist_ok=True)
    private_key_path.parent.chmod(0o700)

    if not command_exists("ssh-keygen"):
        raise RuntimeError("Brak polecenia ssh-keygen w systemie.")

    generated = False
    if not private_key_path.exists() or not public_key_path.exists():
        if private_key_path.exists():
            private_key_path.unlink()
        if public_key_path.exists():
            public_key_path.unlink()
        res = run_quiet_external([
            "ssh-keygen", "-t", "ed25519", "-f", str(private_key_path), "-N", "", "-C", comment,
        ], timeout=60)
        if res["returncode"] != 0:
            raise RuntimeError(f"Nie udało się wygenerować klucza SSH: {res['stderr'] or res['stdout']}")
        generated = True

    private_key_path.chmod(0o600)
    public_key_path.chmod(0o644)
    public_key = public_key_path.read_text(encoding="utf-8").strip()
    fingerprint = run_quiet_external(["ssh-keygen", "-lf", str(public_key_path)], timeout=30)
    return {
        "generated": generated,
        "private_key_path": str(private_key_path),
        "public_key_path": str(public_key_path),
        "public_key": public_key,
        "fingerprint": (fingerprint.get("stdout") or "").strip(),
    }


def ensure_vast_account_has_ssh_key(public_key: str) -> Dict[str, Any]:
    show_before = vast_api_request("GET", "/ssh/", timeout=60)
    keys_before = extract_account_ssh_keys(show_before.get("json"))
    already_present = any(ssh_public_key_matches(row, public_key) for row in keys_before)
    create_resp = None
    if not already_present:
        create_resp = vast_api_request("POST", "/ssh/", json_body={"ssh_key": public_key}, timeout=60)
    show_after = vast_api_request("GET", "/ssh/", timeout=60)
    keys_after = extract_account_ssh_keys(show_after.get("json"))
    present_after = any(ssh_public_key_matches(row, public_key) for row in keys_after)
    return {
        "already_present": already_present,
        "present_after": present_after,
        "count_before": len(keys_before),
        "count_after": len(keys_after),
        "create_response": None if create_resp is None else {
            "ok": create_resp.get("ok"),
            "status_code": create_resp.get("status_code"),
            "body_preview": (create_resp.get("text") or "")[:500],
        },
    }


def attach_vast_ssh_key_to_instance(instance_id: int, public_key: str) -> Dict[str, Any]:
    resp = vast_api_request("POST", f"/instances/{int(instance_id)}/ssh/", json_body={"ssh_key": public_key}, timeout=60)
    return {
        "ok": resp.get("ok"),
        "status_code": resp.get("status_code"),
        "body_preview": (resp.get("text") or "")[:1000],
        "json": resp.get("json"),
    }


def extract_instance_access(instance: Dict[str, Any]) -> Dict[str, Any]:
    ssh_host = str(instance.get("ssh_host") or "").strip()
    ssh_port = safe_int(instance.get("ssh_port"))
    public_ip = str(instance.get("public_ipaddr") or "").strip()
    if not ssh_host and public_ip:
        ssh_host = public_ip
        if ssh_port is None:
            ssh_port = 22
    return {
        "ssh_host": ssh_host,
        "ssh_port": ssh_port,
        "public_ipaddr": public_ip,
        "ssh_user": VAST_SSH_USER,
        "ssh_private_key": str(VAST_SSH_PRIVATE_KEY),
    }


def build_ssh_base_cmd(host: str, port: int, *, user: str = VAST_SSH_USER, ssh_key_path: Path = VAST_SSH_PRIVATE_KEY) -> List[str]:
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


def ssh_exec(ssh_host: str, ssh_port: int, remote_cmd: str, *, ssh_user: str = VAST_SSH_USER, ssh_key_path: Path = VAST_SSH_PRIVATE_KEY, timeout: int = 120) -> Dict[str, Any]:
    cmd = build_ssh_base_cmd(ssh_host, int(ssh_port), user=ssh_user, ssh_key_path=ssh_key_path) + [remote_cmd]
    return run_quiet_external(cmd, timeout=timeout)


def wait_for_ssh_ready(ssh_host: str, ssh_port: int, *, ssh_user: str = VAST_SSH_USER, ssh_key_path: Path = VAST_SSH_PRIVATE_KEY, retries: int = 24, sleep_s: float = 5.0) -> Dict[str, Any]:
    history: List[Dict[str, Any]] = []
    for attempt in range(1, retries + 1):
        probe = ssh_exec(ssh_host, int(ssh_port), "echo VAST_SSH_OK", ssh_user=ssh_user, ssh_key_path=ssh_key_path, timeout=60)
        ok = probe["returncode"] == 0 and "VAST_SSH_OK" in (probe.get("stdout") or "")
        history.append({
            "attempt": attempt,
            "returncode": probe["returncode"],
            "stdout": probe["stdout"][-500:],
            "stderr": probe["stderr"][-500:],
            "ok": ok,
        })
        if ok:
            return {"ok": True, "attempt": attempt, "history": history}
        time.sleep(sleep_s)
    return {"ok": False, "attempt": retries, "history": history}


def wait_for_remote_file(ssh_host: str, ssh_port: int, remote_path: str, *, ssh_user: str = VAST_SSH_USER, ssh_key_path: Path = VAST_SSH_PRIVATE_KEY, retries: int = 24, sleep_s: float = 5.0) -> Dict[str, Any]:
    history: List[Dict[str, Any]] = []
    quoted_remote = shlex.quote(remote_path)
    for attempt in range(1, retries + 1):
        probe = ssh_exec(
            ssh_host,
            int(ssh_port),
            f"bash -lc 'test -f {quoted_remote} && echo REMOTE_FILE_OK'",
            ssh_user=ssh_user,
            ssh_key_path=ssh_key_path,
            timeout=60,
        )
        ok = probe["returncode"] == 0 and "REMOTE_FILE_OK" in (probe.get("stdout") or "")
        history.append({
            "attempt": attempt,
            "returncode": probe["returncode"],
            "stdout": probe["stdout"][-500:],
            "stderr": probe["stderr"][-500:],
            "ok": ok,
        })
        if ok:
            return {"ok": True, "attempt": attempt, "history": history}
        time.sleep(sleep_s)
    return {"ok": False, "attempt": retries, "history": history}


def scp_fetch_instance_file_with_retry(ssh_host: str, ssh_port: int, remote_path: str, local_dir: Path, *, ssh_user: str = VAST_SSH_USER, ssh_key_path: Path = VAST_SSH_PRIVATE_KEY, retries: int = 12, sleep_s: float = 3.0) -> Dict[str, Any]:
    local_dir = Path(local_dir)
    local_file_path = local_dir / Path(remote_path).name
    history: List[Dict[str, Any]] = []
    for attempt in range(1, retries + 1):
        local_dir.mkdir(parents=True, exist_ok=True)
        cmd = [
            "scp",
            "-i", str(ssh_key_path),
            "-P", str(int(ssh_port)),
            "-o", "StrictHostKeyChecking=no",
            "-o", "UserKnownHostsFile=/dev/null",
            "-o", "BatchMode=yes",
            f"{ssh_user}@{ssh_host}:{remote_path}",
            str(local_file_path),
        ]
        res = run_quiet_external(cmd, timeout=120)
        local_exists = local_file_path.exists()
        history.append({
            "attempt": attempt,
            "returncode": res["returncode"],
            "stdout": res["stdout"][-1500:],
            "stderr": res["stderr"][-1500:],
            "local_exists": local_exists,
            "local_file_path": str(local_file_path),
        })
        if res["returncode"] == 0 and local_exists:
            return {
                "ok": True,
                "attempt": attempt,
                "history": history,
                "local_dir": str(local_dir),
                "local_file_path": str(local_file_path),
                "ssh_host": ssh_host,
                "ssh_port": int(ssh_port),
            }
        time.sleep(sleep_s)
    return {
        "ok": False,
        "attempt": retries,
        "history": history,
        "local_dir": str(local_dir),
        "local_file_path": str(local_file_path),
        "ssh_host": ssh_host,
        "ssh_port": int(ssh_port),
    }


def ssh_cat_remote_file(ssh_host: str, ssh_port: int, remote_path: str, *, ssh_user: str = VAST_SSH_USER, ssh_key_path: Path = VAST_SSH_PRIVATE_KEY) -> Dict[str, Any]:
    quoted_remote = shlex.quote(remote_path)
    return ssh_exec(
        ssh_host,
        int(ssh_port),
        f"bash -lc 'cat {quoted_remote}'",
        ssh_user=ssh_user,
        ssh_key_path=ssh_key_path,
        timeout=120,
    )


def collect_instance_logs_debug(instance_id: int, *, tail: int = 200) -> Dict[str, Any]:
    return run_quiet_external(["vastai", "logs", "--tail", str(tail), str(instance_id)], timeout=120)


def destroy_instance_and_wait(instance_id: int, *, timeout_s: int = 180, sleep_s: float = 5.0) -> Dict[str, Any]:
    delete_resp = vast_api_request("DELETE", f"/instances/{int(instance_id)}/", timeout=90)
    started = time.time()
    history: List[Dict[str, Any]] = []
    confirmed_gone = False
    while time.time() - started < timeout_s:
        detail = get_instance_details(int(instance_id))
        listing = list_instances()
        detail_inst = detail.get("instance") or {}
        listed_ids = {safe_int(x.get("id")) for x in (listing.get("instances") or []) if safe_int(x.get("id")) is not None}
        visible_in_list = int(instance_id) in listed_ids
        actual_status = str(detail_inst.get("actual_status") or "").lower()
        cur_state = str(detail_inst.get("cur_state") or "").lower()
        detail_status_code = detail["response_meta"].get("status_code")
        history.append({
            "detail_status_code": detail_status_code,
            "actual_status": actual_status,
            "cur_state": cur_state,
            "visible_in_list": visible_in_list,
        })
        if detail_status_code == 404:
            confirmed_gone = True
            break
        if (not detail_inst) and (not visible_in_list):
            confirmed_gone = True
            break
        if actual_status == "destroyed" and (not visible_in_list):
            confirmed_gone = True
            break
        time.sleep(sleep_s)
    return {
        "delete_response": {
            "ok": delete_resp.get("ok"),
            "status_code": delete_resp.get("status_code"),
            "body_preview": (delete_resp.get("text") or "")[:1000],
            "json": delete_resp.get("json"),
        },
        "confirmed_gone": confirmed_gone,
        "elapsed_s": round(time.time() - started, 2),
        "history": history,
        "final_detail": get_instance_details(int(instance_id)),
        "final_list": list_instances(),
    }


def cleanup_instances_with_same_label(label: str) -> Dict[str, Any]:
    listing = list_instances()
    candidates = [
        x for x in (listing.get("instances") or [])
        if str(x.get("label") or "") == str(label)
        and str(x.get("actual_status") or "").lower() not in {"destroyed"}
    ]
    cleanup_runs = []
    for inst in candidates:
        inst_id = safe_int(inst.get("id"))
        if inst_id is None:
            continue
        cleanup_runs.append({
            "instance_before": summarize_instance(inst),
            "destroy_result": destroy_instance_and_wait(inst_id, timeout_s=180, sleep_s=5.0),
        })
    return {
        "label": label,
        "instances_found": [summarize_instance(x) for x in candidates],
        "cleanup_runs": cleanup_runs,
        "all_destroyed": all(x["destroy_result"]["confirmed_gone"] for x in cleanup_runs) if cleanup_runs else True,
    }


def build_cuda_gpu_onstart_cmd(*, token: str, result_path: str, status_path: str, instance_label: str, container_image: str) -> str:
    cuda_program = r"""#include <cstdio>
#include <cuda_runtime.h>
__global__ void k(float*x){x[0]+=2.5f;}
int main(){int n=0;if(cudaGetDeviceCount(&n)!=cudaSuccess||n<1)return 2;cudaDeviceProp p{};if(cudaGetDeviceProperties(&p,0)!=cudaSuccess)return 3;float h=1.25f,*d=nullptr;if(cudaMalloc(&d,sizeof(float))!=cudaSuccess)return 4;if(cudaMemcpy(d,&h,sizeof(float),cudaMemcpyHostToDevice)!=cudaSuccess)return 5;k<<<1,1>>>(d);if(cudaDeviceSynchronize()!=cudaSuccess)return 6;if(cudaMemcpy(&h,d,sizeof(float),cudaMemcpyDeviceToHost)!=cudaSuccess)return 7;cudaFree(d);int ok=(h>3.749f&&h<3.751f)?1:0;std::printf("DEVICE_COUNT=%d\nVECTOR_ADD_OK=%d\n",n,ok);return ok?0:8;}"""

    lines = [
        "set -u",
        "mkdir -p /workspace",
        "apt-get update >/workspace/apt.log 2>&1 || true",
        "apt-get install -y --no-install-recommends g++ >/workspace/apt_install.log 2>&1 || true",
        "cat >/workspace/v.cu <<'CU'",
        cuda_program,
        "CU",
        "C=0",
        "nvcc -O2 -o /workspace/vadd /workspace/v.cu >/workspace/compile.log 2>&1 || C=$?",
        "printf '%s\\n' \"$C\" >/workspace/compile.rc",
        "R=0",
        "if [ \"$C\" -eq 0 ]; then /workspace/vadd >/workspace/cuda.out 2>/workspace/cuda.err || R=$?; else echo compile_failed >/workspace/cuda.err; R=90; fi",
        "printf '%s\\n' \"$R\" >/workspace/run.rc",
        "nvidia-smi -L >/workspace/smi.txt 2>/workspace/smi.err || true",
        "D=$(grep '^DEVICE_COUNT=' /workspace/cuda.out 2>/dev/null | head -1 | cut -d= -f2- | tr -dc '0-9' || true)",
        "V=$(grep '^VECTOR_ADD_OK=' /workspace/cuda.out 2>/dev/null | head -1 | cut -d= -f2- | tr -dc '0-9' || true)",
        "[ -n \"$D\" ] || D=null",
        "CO=false; [ \"$C\" -eq 0 ] && CO=true",
        "RO=false; [ \"$R\" -eq 0 ] && RO=true",
        "VO=false; [ \"$V\" = 1 ] && VO=true",
        "SO=false; [ -s /workspace/smi.txt ] && SO=true",
        "OK=false; [ \"$CO\" = true ] && [ \"$RO\" = true ] && [ \"$VO\" = true ] && [ \"$SO\" = true ] && OK=true",
        f"printf '{{\"test\":\"cuda-vector-add\",\"ok\":%s,\"token\":\"{token}\",\"instance_label\":\"{instance_label}\",\"container_image\":\"{container_image}\",\"compile_ok\":%s,\"compile_rc\":%s,\"run_ok\":%s,\"run_rc\":%s,\"vector_add_ok\":%s,\"nvidia_smi_ok\":%s,\"device_count\":%s}}\\n' \"$OK\" \"$CO\" \"$C\" \"$RO\" \"$R\" \"$VO\" \"$SO\" \"$D\" > {result_path}",
        f"ST=ERROR; [ \"$OK\" = true ] && ST=OK; printf '%s\\n' \"$ST\" > {status_path}",
        "sync",
    ]
    return "bash -lc " + shlex.quote("\n".join(lines))


CUDA_ONSTART_CMD = build_cuda_gpu_onstart_cmd(
    token=CUDA_TEST_TOKEN,
    result_path=CUDA_RESULT_REMOTE_PATH,
    status_path=CUDA_STATUS_REMOTE_PATH,
    instance_label=CUDA_TEST_INSTANCE_LABEL,
    container_image=CUDA_TEST_IMAGE,
)
CUDA_ONSTART_CMD_LEN = len(CUDA_ONSTART_CMD)

CUDA_CFG = {
    "image": CUDA_TEST_IMAGE,
    "disk_gb": CUDA_TEST_DISK_GB,
    "keep_instance": CUDA_TEST_KEEP_INSTANCE,
    "instance_label": CUDA_TEST_INSTANCE_LABEL,
    "token_masked": mask_secret(CUDA_TEST_TOKEN, keep_start=8, keep_end=4),
    "remote_result_path": CUDA_RESULT_REMOTE_PATH,
    "remote_status_path": CUDA_STATUS_REMOTE_PATH,
    "local_result_path": str(CUDA_RESULT_LOCAL_PATH),
    "ssh_private_key": str(VAST_SSH_PRIVATE_KEY),
    "ssh_public_key": str(VAST_SSH_PUBLIC_KEY),
    "search_types": VAST_SEARCH_TYPES,
    "search_bodies": VAST_SEARCH_BODIES_3_1,
    "onstart_len": CUDA_ONSTART_CMD_LEN,
    "onstart_preview": CUDA_ONSTART_CMD[:500],
}
write_json(CUDA_CFG_PATH, CUDA_CFG)

cuda_cli_helper_text = textwrap.dedent(f"""#!/usr/bin/env bash
set -euo pipefail

: "${{{VAST_API_KEY_ENV}:?Ustaw zmienną {VAST_API_KEY_ENV}}}"

echo "[1/4] sprawdzenie konta"
vastai show user

echo "[2/4] wyszukanie ofert"
vastai search offers 'num_gpus=1 rented=False rentable=True verified=True direct_port_count>=1' --type on-demand --raw || true
vastai search offers 'num_gpus=1 rented=False rentable=True verified=True direct_port_count>=1' --type bid --raw || true

echo "[3/4] uruchomienie instancji (podstaw OFFER_ID)"
echo vastai create instance OFFER_ID --image {shlex.quote(CUDA_TEST_IMAGE)} --disk {CUDA_TEST_DISK_GB} --label {shlex.quote(CUDA_TEST_INSTANCE_LABEL)} --onstart-cmd {shlex.quote(CUDA_ONSTART_CMD)} --ssh --direct --raw

echo "[4/4] zniszczenie instancji po teście"
echo vastai destroy instance INSTANCE_ID --raw
""")
write_text(CUDA_CLI_HELPER_PATH, cuda_cli_helper_text)
make_executable(CUDA_CLI_HELPER_PATH)

print(json.dumps(CUDA_CFG, ensure_ascii=False, indent=2))
print("\nDługość CUDA_ONSTART_CMD:", CUDA_ONSTART_CMD_LEN)
print("Czy poniżej limitu bezpieczeństwa 3800?:", CUDA_ONSTART_CMD_LEN < 3800)
print("\nPlik pomocniczy CLI:", CUDA_CLI_HELPER_PATH)
print("Artefakt konfiguracji:", CUDA_CFG_PATH)

# %% [markdown]
# #### 3.1.2 Przygotowanie klucza SSH i rejestracja w Vast.ai
# 
# W tej komórce upewniamy się, że lokalny klucz SSH istnieje oraz jest widoczny po stronie konta Vast.ai. Dzięki temu późniejsze pobranie pliku wynikowego przez `scp` nie wymaga ręcznych działań.

# %%
# 3.1.2 Klucz SSH lokalny + rejestracja w koncie Vast.ai
CUDA_SSH_SETUP_PATH = ARTIFACTS_DIR / "section_3_1_cuda_ssh_setup.json"

cuda_ssh_local_setup = ensure_local_ssh_keypair(
    VAST_SSH_PRIVATE_KEY,
    comment=f"{os.environ.get('USER', 'user')}@{platform.node()}-vast",
)
CUDA_SSH_PUBLIC_KEY_TEXT = cuda_ssh_local_setup["public_key"]

cuda_account_ssh_setup = ensure_vast_account_has_ssh_key(CUDA_SSH_PUBLIC_KEY_TEXT)

cuda_ssh_setup = {
    "private_key_path": cuda_ssh_local_setup["private_key_path"],
    "public_key_path": cuda_ssh_local_setup["public_key_path"],
    "generated_now": cuda_ssh_local_setup["generated"],
    "fingerprint": cuda_ssh_local_setup["fingerprint"],
    "public_key_masked": mask_secret(CUDA_SSH_PUBLIC_KEY_TEXT, keep_start=24, keep_end=20),
    "account_key_present": cuda_account_ssh_setup["present_after"],
    "account_key_already_present": cuda_account_ssh_setup["already_present"],
    "account_key_count_before": cuda_account_ssh_setup["count_before"],
    "account_key_count_after": cuda_account_ssh_setup["count_after"],
    "account_key_create_response": cuda_account_ssh_setup["create_response"],
}

write_json(CUDA_SSH_SETUP_PATH, cuda_ssh_setup)
print(json.dumps(cuda_ssh_setup, ensure_ascii=False, indent=2))

if cuda_ssh_setup["account_key_present"]:
    print("\n[OK] Klucz SSH jest gotowy do użycia w sekcji 3.1.")
else:
    print("\n[ERROR] Nie udało się potwierdzić klucza SSH w koncie Vast.ai.")

# %% [markdown]
# #### 3.1.3 Wyszukanie najtańszej oferty GPU i utworzenie instancji
# 
# Wyszukiwanie obejmuje cały marketplace Vast.ai (`ondemand` oraz `bid`). Oferty są sortowane po `dph_total`, a notebook próbuje utworzyć instancję od najtańszego kandydata wzwyż — tak, aby przejść do kolejnej oferty, jeśli pierwsza w międzyczasie zniknie.

# %%
# 3.1.3 Wyszukanie ofert + próba utworzenia instancji od najtańszej
CUDA_OFFER_SEARCH_PATH = ARTIFACTS_DIR / "section_3_1_cuda_offer_search.json"
CUDA_INSTANCE_CREATE_PATH = ARTIFACTS_DIR / "section_3_1_cuda_instance_create.json"

cuda_offer_search = {
    "search_bodies": VAST_SEARCH_BODIES_3_1,
    "offers_found_total": 0,
    "offers_found_by_type": {},
    "search_ok": False,
    "selected_offer": None,
    "candidate_offers": [],
}

cuda_instance_create = {
    "instance_id": None,
    "create_ok": False,
    "label": CUDA_TEST_INSTANCE_LABEL,
    "image": CUDA_TEST_IMAGE,
    "remote_result_path": CUDA_RESULT_REMOTE_PATH,
    "remote_status_path": CUDA_STATUS_REMOTE_PATH,
    "onstart_len": len(CUDA_ONSTART_CMD),
    "onstart_limit_soft": 3800,
    "onstart_limit_ok": len(CUDA_ONSTART_CMD) < 3800,
    "pre_cleanup_same_label": None,
    "create_attempts": [],
    "created_from_offer": None,
    "create_error": None,
}

cuda_api_probe = vast_api_request("GET", "/users/current/", timeout=60)

if not cuda_instance_create["onstart_limit_ok"]:
    cuda_instance_create["create_error"] = (
        f"CUDA_ONSTART_CMD jest nadal zbyt długi ({len(CUDA_ONSTART_CMD)} znaków). "
        "Nie podejmuję prób create instance."
    )

elif cuda_api_probe.get("ok"):
    market_search = search_market_offers(VAST_SEARCH_BODIES_3_1)
    combined_sorted = market_search["combined_sorted"]

    cuda_offer_search["offers_found_total"] = len(combined_sorted)
    cuda_offer_search["offers_found_by_type"] = {
        market_type: block["offers_found"]
        for market_type, block in market_search["per_type"].items()
    }
    cuda_offer_search["search_response_meta"] = {
        market_type: block["response_meta"]
        for market_type, block in market_search["per_type"].items()
    }
    cuda_offer_search["offers_preview"] = market_search["combined_preview"]
    cuda_offer_search["candidate_offers"] = [summarize_offer(x) for x in combined_sorted[:12]]

    if combined_sorted:
        cuda_offer_search["selected_offer"] = summarize_offer(combined_sorted[0])
        cuda_offer_search["search_ok"] = True

    cuda_instance_create["pre_cleanup_same_label"] = cleanup_instances_with_same_label(CUDA_TEST_INSTANCE_LABEL)

    for idx, offer in enumerate(combined_sorted[:12], 1):
        offer_id = safe_int(offer.get("id"))
        if offer_id is None:
            continue

        create_body = {
            "image": CUDA_TEST_IMAGE,
            "label": CUDA_TEST_INSTANCE_LABEL,
            "disk": CUDA_TEST_DISK_GB,
            "runtype": "ssh_direct",
            "target_state": "running",
            "cancel_unavail": True,
            "onstart": CUDA_ONSTART_CMD,
        }
        if str(offer.get("_market_type") or "").lower() == "bid":
            create_body["price"] = offer.get("_bid_price_to_use") or round(safe_float(offer.get("dph_total"), default=0.0), 6)

        create_resp = vast_api_request("PUT", f"/asks/{offer_id}/", json_body=create_body, timeout=120)
        create_json = create_resp.get("json") or {}
        instance_id = safe_int(create_json.get("new_contract"))

        attempt = {
            "attempt_no": idx,
            "offer": summarize_offer(offer),
            "create_body_meta": {
                "runtype": create_body["runtype"],
                "disk": create_body["disk"],
                "label_len": len(create_body["label"]),
                "image_len": len(create_body["image"]),
                "onstart_len": len(create_body["onstart"]),
            },
            "response": {
                "ok": create_resp.get("ok"),
                "status_code": create_resp.get("status_code"),
                "body_preview": (create_resp.get("text") or "")[:1200],
                "json": create_json,
            },
            "instance_id": instance_id,
        }

        if create_resp.get("ok") and create_json.get("success") is True and instance_id is not None:
            attempt["attach_ssh_key_response"] = attach_vast_ssh_key_to_instance(int(instance_id), CUDA_SSH_PUBLIC_KEY_TEXT)
            cuda_instance_create["create_attempts"].append(attempt)
            cuda_instance_create["instance_id"] = instance_id
            cuda_instance_create["create_ok"] = True
            cuda_instance_create["created_from_offer"] = summarize_offer(offer)
            break

        cuda_instance_create["create_attempts"].append(attempt)

    if not cuda_instance_create["create_ok"] and cuda_instance_create["create_error"] is None:
        cuda_instance_create["create_error"] = "Nie udało się utworzyć instancji z kandydatów wyszukanych w marketplace."
else:
    cuda_offer_search["search_response_meta"] = {
        "global": {
            "ok": False,
            "status_code": cuda_api_probe.get("status_code"),
            "body_preview": (cuda_api_probe.get("text") or cuda_api_probe.get("error") or "")[:1200],
        }
    }
    cuda_instance_create["create_error"] = "Autoryzacja do Vast.ai API nie została potwierdzona."

write_json(CUDA_OFFER_SEARCH_PATH, cuda_offer_search)
write_json(CUDA_INSTANCE_CREATE_PATH, cuda_instance_create)

print("=== cuda_offer_search ===")
print(json.dumps(cuda_offer_search, ensure_ascii=False, indent=2))
print("\n=== cuda_instance_create ===")
print(json.dumps(cuda_instance_create, ensure_ascii=False, indent=2))

if cuda_instance_create["create_ok"]:
    print("\n[OK] Instancja do testu GPU została utworzona.")
else:
    print("\n[INFO] Nie udało się utworzyć instancji w sekcji 3.1.")

# %% [markdown]
# #### 3.1.4 Oczekiwanie na `running`, pobranie pliku wynikowego i walidacja
# 
# Po starcie instancji notebook:
# 
# - czeka na stan `running`,
# - czeka na gotowość SSH,
# - czeka na pojawienie się pliku `/workspace/gpu_probe_result.json`,
# - pobiera go przez `scp`,
# - sprawdza, czy potwierdzono zarówno `nvidia-smi`, jak i poprawny wynik obliczenia CUDA.

# %%
# 3.1.4 Status instancji + pobranie artefaktu JSON i walidacja testu GPU
CUDA_INSTANCE_STATUS_PATH = ARTIFACTS_DIR / "section_3_1_cuda_instance_status.json"
CUDA_REMOTE_VALIDATION_PATH = ARTIFACTS_DIR / "section_3_1_cuda_remote_validation.json"

cuda_instance_status = {
    "instance_id": cuda_instance_create.get("instance_id"),
    "wait_result": None,
    "running_ok": False,
    "instance_details": None,
    "ssh_connection": None,
    "ssh_ready": None,
    "ssh_ready_ok": False,
}

cuda_remote_validation = {
    "instance_id": cuda_instance_create.get("instance_id"),
    "remote_result_path": CUDA_RESULT_REMOTE_PATH,
    "local_result_path": str(CUDA_RESULT_LOCAL_PATH),
    "result_file_present": False,
    "result_json_valid": False,
    "cuda_confirmed": False,
    "wait_for_remote_file": None,
    "fetch_result": None,
    "ssh_cat_fallback": None,
    "result_json_read": None,
    "result_json": None,
    "validation": None,
    "logs_debug": None,
    "logs_artifact": str(CUDA_LOGS_PATH),
}

instance_id = cuda_instance_create.get("instance_id")
if instance_id is not None:
    wait_result = wait_for_instance_running(int(instance_id), timeout_s=300, sleep_s=5.0)
    cuda_instance_status["wait_result"] = {
        "ok": wait_result.get("ok"),
        "elapsed_s": wait_result.get("elapsed_s"),
        "instance_summary": wait_result.get("instance_summary"),
        "history": wait_result.get("history"),
    }

    if wait_result.get("instance"):
        inst = wait_result["instance"]
        cuda_instance_status["instance_details"] = summarize_instance(inst)
        cuda_instance_status["running_ok"] = bool(wait_result.get("ok"))

        access = extract_instance_access(inst)
        cuda_instance_status["ssh_connection"] = access
        if access["ssh_host"] and access["ssh_port"]:
            ssh_ready = wait_for_ssh_ready(
                access["ssh_host"],
                int(access["ssh_port"]),
                ssh_user=VAST_SSH_USER,
                ssh_key_path=VAST_SSH_PRIVATE_KEY,
                retries=24,
                sleep_s=5.0,
            )
            cuda_instance_status["ssh_ready"] = ssh_ready
            cuda_instance_status["ssh_ready_ok"] = bool(ssh_ready.get("ok"))

            wait_file = wait_for_remote_file(
                access["ssh_host"],
                int(access["ssh_port"]),
                CUDA_RESULT_REMOTE_PATH,
                ssh_user=VAST_SSH_USER,
                ssh_key_path=VAST_SSH_PRIVATE_KEY,
                retries=24,
                sleep_s=5.0,
            )
            cuda_remote_validation["wait_for_remote_file"] = wait_file

            fetch_result = scp_fetch_instance_file_with_retry(
                ssh_host=access["ssh_host"],
                ssh_port=int(access["ssh_port"]),
                remote_path=CUDA_RESULT_REMOTE_PATH,
                local_dir=CUDA_FETCH_DIR,
                ssh_user=VAST_SSH_USER,
                ssh_key_path=VAST_SSH_PRIVATE_KEY,
                retries=8,
                sleep_s=2.0,
            )
            cuda_remote_validation["fetch_result"] = {
                "ok": fetch_result.get("ok"),
                "attempt": fetch_result.get("attempt"),
                "local_dir": fetch_result.get("local_dir"),
                "local_file_path": fetch_result.get("local_file_path"),
                "ssh_host": fetch_result.get("ssh_host"),
                "ssh_port": fetch_result.get("ssh_port"),
                "history": fetch_result.get("history", [])[-8:],
            }

            local_result_path = Path(fetch_result.get("local_file_path", str(CUDA_RESULT_LOCAL_PATH)))
            if not fetch_result.get("ok"):
                fallback = ssh_cat_remote_file(
                    access["ssh_host"],
                    int(access["ssh_port"]),
                    CUDA_RESULT_REMOTE_PATH,
                    ssh_user=VAST_SSH_USER,
                    ssh_key_path=VAST_SSH_PRIVATE_KEY,
                )
                cuda_remote_validation["ssh_cat_fallback"] = {
                    "ok": fallback.get("returncode") == 0,
                    "returncode": fallback.get("returncode"),
                    "stdout_preview": (fallback.get("stdout") or "")[:1500],
                    "stderr_preview": (fallback.get("stderr") or "")[:1500],
                }
                if fallback.get("returncode") == 0 and (fallback.get("stdout") or "").strip():
                    write_text(local_result_path, fallback["stdout"])

            cuda_remote_validation["result_file_present"] = local_result_path.exists()
            parsed_result = read_json_file_safe(local_result_path)
            cuda_remote_validation["result_json_read"] = {
                "path": parsed_result["path"],
                "exists": parsed_result["exists"],
                "ok": parsed_result["ok"],
                "error": parsed_result["error"],
            }

            if parsed_result["ok"]:
                payload = parsed_result["json"] or {}
                cuda_remote_validation["result_json"] = payload
                cuda_remote_validation["result_json_valid"] = True
                validation = {
                    "test_ok": payload.get("test") == "cuda-vector-add",
                    "ok_flag": payload.get("ok") is True,
                    "token_ok": payload.get("token") == CUDA_TEST_TOKEN,
                    "instance_label_ok": payload.get("instance_label") == CUDA_TEST_INSTANCE_LABEL,
                    "compile_ok": payload.get("compile_ok") is True,
                    "run_ok": payload.get("run_ok") is True,
                    "vector_add_ok": payload.get("vector_add_ok") is True,
                    "nvidia_smi_ok": payload.get("nvidia_smi_ok") is True,
                    "device_count_ok": safe_int(payload.get("device_count"), 0) is not None and safe_int(payload.get("device_count"), 0) >= 1,
                }
                cuda_remote_validation["validation"] = validation
                cuda_remote_validation["cuda_confirmed"] = all(validation.values())

    logs_debug = collect_instance_logs_debug(int(instance_id), tail=200)
    cuda_remote_validation["logs_debug"] = {
        "returncode": logs_debug.get("returncode"),
        "stdout_preview": logs_debug.get("stdout", "")[-4000:],
        "stderr_preview": logs_debug.get("stderr", "")[-2000:],
    }
    write_text(
        CUDA_LOGS_PATH,
        (logs_debug.get("stdout") or "") + ("\n[stderr]\n" + logs_debug.get("stderr", "") if logs_debug.get("stderr") else ""),
    )

write_json(CUDA_INSTANCE_STATUS_PATH, cuda_instance_status)
write_json(CUDA_REMOTE_VALIDATION_PATH, cuda_remote_validation)

print("=== cuda_instance_status ===")
print(json.dumps(cuda_instance_status, ensure_ascii=False, indent=2))
print("\n=== cuda_remote_validation ===")
print(json.dumps(cuda_remote_validation, ensure_ascii=False, indent=2))

if cuda_remote_validation["cuda_confirmed"]:
    print("\n=== WYNIK TESTU GPU/CUDA: OK ===")
else:
    print("\n=== WYNIK TESTU GPU/CUDA: BRAK PEŁNEGO POTWIERDZENIA ===")

# %% [markdown]
# #### 3.1.5 Sprzątanie instancji i końcowy werdykt sekcji 3.1
# 
# Ostatni krok zawsze próbuje zniszczyć utworzoną instancję, a następnie potwierdza jej zniknięcie z API/listingu Vast.ai. Dzięki temu po zakończeniu testu nie powinny być dalej naliczane koszty.

# %%
# 3.1.5 Destroy instancji + końcowe podsumowanie sekcji 3.1
CUDA_CLEANUP_PATH = ARTIFACTS_DIR / "section_3_1_cuda_cleanup.json"
CUDA_SUMMARY_PATH = ARTIFACTS_DIR / "section_3_1_summary.json"

cuda_cleanup = {
    "instance_id": cuda_instance_create.get("instance_id"),
    "keep_instance": CUDA_TEST_KEEP_INSTANCE,
    "destroy_response": None,
    "destroy_ok": False,
    "confirmed_gone": False,
}

instance_id = cuda_instance_create.get("instance_id")
if instance_id is not None and not CUDA_TEST_KEEP_INSTANCE:
    destroy_result = destroy_instance_and_wait(int(instance_id), timeout_s=180, sleep_s=5.0)
    cuda_cleanup["destroy_response"] = destroy_result["delete_response"]
    cuda_cleanup["destroy_ok"] = bool(destroy_result["delete_response"].get("ok"))
    cuda_cleanup["confirmed_gone"] = bool(destroy_result.get("confirmed_gone"))
    cuda_cleanup["destroy_verification"] = {
        "elapsed_s": destroy_result.get("elapsed_s"),
        "history": destroy_result.get("history"),
        "final_detail": destroy_result.get("final_detail", {}).get("instance_summary"),
        "final_list_count": len((destroy_result.get("final_list") or {}).get("instances", [])),
    }
elif instance_id is not None and CUDA_TEST_KEEP_INSTANCE:
    cuda_cleanup["destroy_response"] = {
        "ok": False,
        "status_code": None,
        "json": {"success": False, "msg": "VAST_KEEP_INSTANCE=true — instancja celowo nie została usunięta."},
        "body_preview": "Tryb debugowania aktywny — brak destroy.",
    }
else:
    cuda_cleanup["destroy_response"] = {
        "ok": False,
        "status_code": None,
        "json": None,
        "body_preview": "Nie było instancji do usunięcia.",
    }

section_3_1_summary = {
    "criterion_1_api_auth_ok": cuda_api_probe.get("ok") is True,
    "criterion_2_account_ssh_key_present": cuda_ssh_setup.get("account_key_present") is True,
    "criterion_3_gpu_offer_found": cuda_offer_search.get("offers_found_total", 0) > 0,
    "criterion_4_instance_created": cuda_instance_create.get("create_ok") is True,
    "criterion_5_instance_running": cuda_instance_status.get("running_ok") is True,
    "criterion_6_ssh_ready": cuda_instance_status.get("ssh_ready_ok") is True,
    "criterion_7_result_file_present": cuda_remote_validation.get("result_file_present") is True,
    "criterion_8_nvidia_smi_ok": (cuda_remote_validation.get("validation") or {}).get("nvidia_smi_ok") is True,
    "criterion_9_cuda_vector_add_ok": (cuda_remote_validation.get("validation") or {}).get("vector_add_ok") is True,
    "criterion_10_result_json_valid": cuda_remote_validation.get("cuda_confirmed") is True,
    "criterion_11_instance_destroyed": cuda_cleanup.get("destroy_ok") is True,
    "criterion_12_instance_absent_after_destroy": cuda_cleanup.get("confirmed_gone") is True,
    "criterion_13_no_debug_keep_instance": CUDA_TEST_KEEP_INSTANCE is False,
    "artifacts": {
        "config": str(CUDA_CFG_PATH),
        "ssh_setup": str(CUDA_SSH_SETUP_PATH),
        "offer_search": str(CUDA_OFFER_SEARCH_PATH),
        "instance_create": str(CUDA_INSTANCE_CREATE_PATH),
        "instance_status": str(CUDA_INSTANCE_STATUS_PATH),
        "remote_validation": str(CUDA_REMOTE_VALIDATION_PATH),
        "cleanup": str(CUDA_CLEANUP_PATH),
        "result_json": str(CUDA_RESULT_LOCAL_PATH),
        "logs_debug": str(CUDA_LOGS_PATH),
        "cli_helper": str(CUDA_CLI_HELPER_PATH),
    },
}
section_3_1_summary["passed"] = all([
    section_3_1_summary["criterion_1_api_auth_ok"],
    section_3_1_summary["criterion_2_account_ssh_key_present"],
    section_3_1_summary["criterion_3_gpu_offer_found"],
    section_3_1_summary["criterion_4_instance_created"],
    section_3_1_summary["criterion_5_instance_running"],
    section_3_1_summary["criterion_6_ssh_ready"],
    section_3_1_summary["criterion_7_result_file_present"],
    section_3_1_summary["criterion_8_nvidia_smi_ok"],
    section_3_1_summary["criterion_9_cuda_vector_add_ok"],
    section_3_1_summary["criterion_10_result_json_valid"],
    section_3_1_summary["criterion_11_instance_destroyed"],
    section_3_1_summary["criterion_12_instance_absent_after_destroy"],
    section_3_1_summary["criterion_13_no_debug_keep_instance"],
])

write_json(CUDA_CLEANUP_PATH, cuda_cleanup)
write_json(CUDA_SUMMARY_PATH, section_3_1_summary)

print("=== cuda_cleanup ===")
print(json.dumps(cuda_cleanup, ensure_ascii=False, indent=2))
print("\n=== section_3_1_summary ===")
print(json.dumps(section_3_1_summary, ensure_ascii=False, indent=2))

if section_3_1_summary["passed"]:
    print("\n=== WYNIK 3.1: ZALICZONE ===")
    print("Kontener wykonał podstawowe operacje GPU i instancja została usunięta.")
else:
    print("\n=== WYNIK 3.1: NIEZALICZONE / DO WERYFIKACJI ===")
    if CUDA_TEST_KEEP_INSTANCE:
        print("Uwaga: aktywny jest tryb debugowania VAST_KEEP_INSTANCE=true.")

# %% [markdown]
# **Interpretacja oczekiwanego wyniku sekcji 3.1**
# 
# Najmocniejszym potwierdzeniem użycia GPU są tutaj jednocześnie dwa niezależne sygnały:
# 
# - `nvidia-smi_ok = true`, czyli kontener poprawnie widzi urządzenie GPU,
# - `cuda_vector_add_ok = true`, czyli program CUDA uruchomił kernel na GPU i zwrócił poprawny wynik dodawania wektorów.
# 
# Dzięki temu test nie ogranicza się do samego wykrycia sprzętu, lecz potwierdza również wykonanie obliczenia na urządzeniu GPU.

# %% [markdown]
# ### 3.2 - kontener z testem MinIO

# %% [markdown]
# #### 3.2.1 Cel sekcji, założenia i sposób weryfikacji
# 
# W tej sekcji uruchamiamy kontener na instancji Vast.ai i wykonujemy z jego wnętrza pełny zestaw podstawowych operacji na usłudze MinIO skonfigurowanej wcześniej w notebooku 2.
# 
# Za wynik pozytywny uznajemy sytuację, w której kontener:
# 1. osiąga publiczny endpoint MinIO i poprawnie przechodzi `health check`,
# 2. łączy się z MinIO przez interfejs zgodny z S3,
# 3. tworzy bucket testowy,
# 4. wykonuje upload, listowanie, odczyt metadanych, pobranie, kopiowanie i usuwanie obiektów,
# 5. usuwa bucket testowy po zakończeniu próby,
# 6. zapisuje raport JSON do pliku, który następnie pobieramy z instancji do katalogu `artifacts`.
# 
# Sekcja kończy się automatycznym usunięciem instancji Vast.ai, chyba że celowo ustawiono tryb debugowania `VAST_KEEP_INSTANCE=true`.

# %%
# %%
# 3.2.2 Parametry sekcji 3.2 + budowa własnego obrazu Dockera do testu MinIO
import uuid
import re

MINIO_SECTION_DIR = VAST_DIR / "section_3_2_minio"
MINIO_SECTION_DIR.mkdir(parents=True, exist_ok=True)

_minio_bucket_base = re.sub(r"[^a-z0-9-]+", "-", str(CONFIG["minio"]["bucket"]).lower()).strip("-") or "rag-test"
_minio_bucket_suffix = uuid.uuid4().hex[:8]
MINIO_TEST_BUCKET = env_str(
    "VAST_MINIO_TEST_BUCKET",
    (f"{_minio_bucket_base}-vast-32-{_minio_bucket_suffix}")[:63].strip("-") or "rag-test-vast-32",
)

MINIO_TEST_DISK_GB = env_int("VAST_SECTION_3_2_DISK_GB", int(CONFIG["vast"]["disk_gb"]))
MINIO_TEST_KEEP_INSTANCE = env_str("VAST_KEEP_INSTANCE", "false").strip().lower() in {"1", "true", "yes", "y"}
MINIO_TEST_INSTANCE_LABEL = env_str(
    "VAST_INSTANCE_LABEL_3_2",
    f"{CONFIG['vast']['instance_label']}-minio-basic",
)
MINIO_TEST_TOKEN = env_str("VAST_MINIO_TEST_TOKEN", f"MINIO_OK_{uuid.uuid4().hex[:12]}")

MINIO_RESULT_REMOTE_PATH = env_str("VAST_MINIO_RESULT_REMOTE_PATH", "/workspace/minio_probe_result.json")
MINIO_STATUS_REMOTE_PATH = env_str("VAST_MINIO_STATUS_REMOTE_PATH", "/workspace/minio_probe_status.txt")
MINIO_FETCH_DIR = ARTIFACTS_DIR / "minio_fetch"
MINIO_FETCH_DIR.mkdir(parents=True, exist_ok=True)
MINIO_RESULT_LOCAL_PATH = MINIO_FETCH_DIR / Path(MINIO_RESULT_REMOTE_PATH).name

MINIO_LOGS_PATH = ARTIFACTS_DIR / "minio_instance_logs.txt"
MINIO_CFG_PATH = ARTIFACTS_DIR / "section_3_2_minio_config.json"
MINIO_IMAGE_BUILD_PATH = ARTIFACTS_DIR / "section_3_2_minio_image_build.json"
MINIO_SSH_SETUP_PATH = ARTIFACTS_DIR / "section_3_2_minio_ssh_setup.json"
MINIO_OFFER_SEARCH_PATH = ARTIFACTS_DIR / "section_3_2_minio_offer_search.json"
MINIO_INSTANCE_CREATE_PATH = ARTIFACTS_DIR / "section_3_2_minio_instance_create.json"
MINIO_INSTANCE_STATUS_PATH = ARTIFACTS_DIR / "section_3_2_minio_instance_status.json"
MINIO_REMOTE_VALIDATION_PATH = ARTIFACTS_DIR / "section_3_2_minio_remote_validation.json"
MINIO_CLEANUP_PATH = ARTIFACTS_DIR / "section_3_2_minio_cleanup.json"
MINIO_SUMMARY_PATH = ARTIFACTS_DIR / "section_3_2_summary.json"
MINIO_CLI_HELPER_PATH = SCRIPTS_DIR / "section_3_2_minio_manual_cli.sh"

VAST_SSH_USER = env_str("VAST_SSH_USER", CONFIG["vast"]["ssh_user"])

VAST_BASE_SEARCH_BODY_3_2 = {
    "limit": env_int("VAST_SEARCH_LIMIT_PER_TYPE", int(CONFIG["vast"]["search_limit_per_type"])),
    "rentable": {"eq": True},
    "rented": {"eq": False},
    "verified": {"eq": True},
    "num_gpus": {"eq": 1},
    "direct_port_count": {"gte": 1},
}
min_reliability_3_2 = env_float("VAST_RELIABILITY_MIN", float(CONFIG["vast"]["min_reliability"]))
min_gpu_ram_gb_3_2 = env_float("VAST_MIN_GPU_RAM_GB", float(CONFIG["vast"]["min_gpu_ram_gb"]))
if min_reliability_3_2 > 0:
    VAST_BASE_SEARCH_BODY_3_2["reliability"] = {"gte": min_reliability_3_2}
if min_gpu_ram_gb_3_2 > 0:
    VAST_BASE_SEARCH_BODY_3_2["gpu_ram"] = {"gte": min_gpu_ram_gb_3_2}

VAST_SEARCH_BODIES_3_2 = {
    market_type: dict(VAST_BASE_SEARCH_BODY_3_2, type=market_type)
    for market_type in VAST_SEARCH_TYPES
}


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


def split_repo_tag(image_ref: str) -> tuple[str, str]:
    image_ref = str(image_ref).strip()
    if ":" in image_ref and "/" in image_ref.rsplit(":", 1)[0]:
        repo, tag = image_ref.rsplit(":", 1)
        return repo, tag
    if ":" in image_ref and image_ref.count(":") == 1 and "/" not in image_ref.split(":")[1]:
        repo, tag = image_ref.rsplit(":", 1)
        return repo, tag
    return image_ref, "latest"


def mask_many(text: str, secrets: List[str]) -> str:
    out = str(text)
    for secret in secrets:
        if secret:
            out = out.replace(secret, mask_secret(secret, keep_start=4, keep_end=3))
    return out


def build_minio_probe_onstart_cmd(
    *,
    endpoint_url: str,
    health_url: str,
    access_key: str,
    secret_key: str,
    bucket_name: str,
    token: str,
    result_path: str,
    status_path: str,
) -> str:
    exports = {
        "MINIO_ENDPOINT_URL": endpoint_url,
        "MINIO_HEALTH_URL": health_url,
        "MINIO_ACCESS_KEY": access_key,
        "MINIO_SECRET_KEY": secret_key,
        "MINIO_BUCKET": bucket_name,
        "MINIO_TOKEN": token,
        "MINIO_RESULT_PATH": result_path,
        "MINIO_STATUS_PATH": status_path,
    }

    lines = [
        "set -euo pipefail",
        "mkdir -p /workspace",
    ]
    for key, value in exports.items():
        lines.append(f"export {key}={shlex.quote(str(value))}")

    lines.extend([
        "python3 /opt/rag/minio_probe.py",
        f"test -f {shlex.quote(result_path)} || printf '%s' '{{\"all_basic_ops_ok\": false, \"bootstrap_error\": \"result_file_missing\"}}' > {shlex.quote(result_path)}",
        f"test -f {shlex.quote(status_path)} || printf 'ERROR' > {shlex.quote(status_path)}",
        "sync",
    ])
    return "bash -lc " + shlex.quote("\n".join(lines))


docker_username = detect_dockerhub_username()

MINIO_IMAGE_LOCAL = env_str(
    "DOCKER_IMAGE_MINIO",
    CONFIG["docker"]["images"].get("minio") or "rag-minio-client:latest",
)

configured_remote = env_str(
    "DOCKER_IMAGE_MINIO_REMOTE",
    CONFIG["docker"]["remote_images"].get("minio") or "",
).strip()

local_repo, local_tag = split_repo_tag(MINIO_IMAGE_LOCAL)
local_repo_name = local_repo.split("/")[-1]

if configured_remote:
    MINIO_TEST_IMAGE = configured_remote
elif docker_username:
    MINIO_TEST_IMAGE = f"{docker_username}/{local_repo_name}:{local_tag}"
else:
    raise RuntimeError(
        "Nie udało się wyznaczyć zdalnego obrazu dla 3.2. "
        "Ustaw DOCKER_IMAGE_MINIO_REMOTE albo DOCKERHUB_USERNAME / DOCKER_IMAGE_NAMESPACE."
    )

CONFIG["docker"]["remote_images"]["minio"] = MINIO_TEST_IMAGE
os.environ["DOCKER_IMAGE_MINIO_REMOTE"] = MINIO_TEST_IMAGE
upsert_env_values(PROJECT_DOTENV_PATH, {"DOCKER_IMAGE_MINIO_REMOTE": MINIO_TEST_IMAGE})

dockerfile_text = textwrap.dedent("""\
FROM nvidia/cuda:12.4.1-devel-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive
ENV PIP_DISABLE_PIP_VERSION_CHECK=1
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

RUN apt-get update && apt-get install -y --no-install-recommends \\
    python3 \\
    python3-pip \\
    ca-certificates \\
    curl \\
    rsync \\
    openssh-client \\
    openssh-server \\
    tini \\
    && rm -rf /var/lib/apt/lists/*

RUN python3 -m pip install --no-cache-dir boto3

WORKDIR /opt/rag
COPY minio_probe.py /opt/rag/minio_probe.py

RUN chmod 755 /opt/rag/minio_probe.py && mkdir -p /workspace

CMD ["bash", "-lc", "sleep infinity"]
""")

minio_probe_script = textwrap.dedent("""\
#!/usr/bin/env python3
import json
import os
import traceback
import urllib.request

import boto3


def env(name: str, default: str = "") -> str:
    return os.environ.get(name, default).strip()


def list_keys(client, bucket: str, prefix: str):
    resp = client.list_objects_v2(Bucket=bucket, Prefix=prefix)
    return [x["Key"] for x in (resp.get("Contents") or [])]


def main():
    endpoint_url = env("MINIO_ENDPOINT_URL")
    health_url = env("MINIO_HEALTH_URL")
    access_key = env("MINIO_ACCESS_KEY")
    secret_key = env("MINIO_SECRET_KEY")
    bucket_name = env("MINIO_BUCKET")
    token = env("MINIO_TOKEN")
    result_path = env("MINIO_RESULT_PATH", "/workspace/minio_probe_result.json")
    status_path = env("MINIO_STATUS_PATH", "/workspace/minio_probe_status.txt")

    result = {
        "token": token,
        "endpoint_url": endpoint_url,
        "health_url": health_url,
        "bucket": bucket_name,
        "health_ok": False,
        "list_buckets_ok": False,
        "bucket_exists_ok": False,
        "put_text_ok": False,
        "put_json_ok": False,
        "head_object_ok": False,
        "list_objects_ok": False,
        "get_object_ok": False,
        "download_file_ok": False,
        "copy_object_ok": False,
        "delete_objects_ok": False,
        "delete_bucket_ok": False,
    }

    try:
        result["health_ok"] = urllib.request.urlopen(health_url, timeout=10).status == 200
    except Exception as exc:
        result["health_error"] = repr(exc)

    try:
        client = boto3.client(
            "s3",
            endpoint_url=endpoint_url,
            aws_access_key_id=access_key,
            aws_secret_access_key=secret_key,
            region_name="us-east-1",
        )

        buckets_before = [x["Name"] for x in client.list_buckets().get("Buckets", [])]
        result["list_buckets_ok"] = True

        if bucket_name not in buckets_before:
            client.create_bucket(Bucket=bucket_name)

        buckets_after = [x["Name"] for x in client.list_buckets().get("Buckets", [])]
        result["bucket_exists_ok"] = bucket_name in buckets_after

        key_txt = "probe/hello.txt"
        key_json = "probe/meta.json"
        key_copy = "probe/hello-copy.txt"
        body = f"hello-minio-from-vast\\ntoken={token}\\n"

        client.put_object(Bucket=bucket_name, Key=key_txt, Body=body.encode("utf-8"))
        result["put_text_ok"] = True

        client.put_object(
            Bucket=bucket_name,
            Key=key_json,
            Body=json.dumps({"token": token}, ensure_ascii=False).encode("utf-8"),
        )
        result["put_json_ok"] = True

        head = client.head_object(Bucket=bucket_name, Key=key_txt)
        result["head_object_ok"] = head.get("ContentLength", 0) == len(body.encode("utf-8"))

        keys_after_put = list_keys(client, bucket_name, "probe/")
        result["list_objects_ok"] = (key_txt in keys_after_put and key_json in keys_after_put)

        txt = client.get_object(Bucket=bucket_name, Key=key_txt)["Body"].read().decode("utf-8")
        result["get_object_ok"] = (txt == body)

        download_path = "/tmp/minio_download.txt"
        client.download_file(bucket_name, key_txt, download_path)
        with open(download_path, "r", encoding="utf-8") as f:
            downloaded = f.read()
        result["download_file_ok"] = (downloaded == body)

        client.copy_object(
            Bucket=bucket_name,
            Key=key_copy,
            CopySource={"Bucket": bucket_name, "Key": key_txt},
        )
        keys_after_copy = list_keys(client, bucket_name, "probe/")
        result["copy_object_ok"] = (key_copy in keys_after_copy)

        client.delete_objects(
            Bucket=bucket_name,
            Delete={"Objects": [{"Key": key_txt}, {"Key": key_json}, {"Key": key_copy}]},
        )
        keys_after_delete = list_keys(client, bucket_name, "probe/")
        result["delete_objects_ok"] = (len(keys_after_delete) == 0)

        client.delete_bucket(Bucket=bucket_name)
        result["delete_bucket_ok"] = True

    except Exception as exc:
        result["s3_error"] = repr(exc)
        result["s3_traceback_tail"] = traceback.format_exc()[-4000:]

    required = [
        "health_ok",
        "list_buckets_ok",
        "bucket_exists_ok",
        "put_text_ok",
        "put_json_ok",
        "head_object_ok",
        "list_objects_ok",
        "get_object_ok",
        "download_file_ok",
        "copy_object_ok",
        "delete_objects_ok",
        "delete_bucket_ok",
    ]
    result["all_basic_ops_ok"] = all(result.get(k) is True for k in required)

    os.makedirs(os.path.dirname(result_path) or ".", exist_ok=True)

    with open(result_path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    with open(status_path, "w", encoding="utf-8") as f:
        f.write("OK" if result["all_basic_ops_ok"] else "ERROR")


if __name__ == "__main__":
    main()
""")

write_text(DOCKER_MINIO_DIR / "Dockerfile", dockerfile_text)
write_text(DOCKER_MINIO_DIR / "minio_probe.py", minio_probe_script)
make_executable(DOCKER_MINIO_DIR / "minio_probe.py")

docker_status_now = docker_daemon_status()
if not docker_status_now.get("daemon_ok"):
    raise RuntimeError(f"Docker daemon nie jest gotowy: {docker_status_now}")

print("Buduję obraz 3.2:")
print(" - lokalny :", MINIO_IMAGE_LOCAL)
print(" - zdalny  :", MINIO_TEST_IMAGE)
print(" - katalog :", DOCKER_MINIO_DIR)

build_cp = run(
    ["docker", "build", "--pull", "-t", MINIO_IMAGE_LOCAL, "-t", MINIO_TEST_IMAGE, "."],
    cwd=DOCKER_MINIO_DIR,
    check=False,
    capture_output=False,
)

push_cp = None
if docker_image_ref_looks_remote(MINIO_TEST_IMAGE):
    push_cp = run(
        ["docker", "push", MINIO_TEST_IMAGE],
        cwd=DOCKER_MINIO_DIR,
        check=False,
        capture_output=False,
    )

build_summary = {
    "created_at": datetime.datetime.now().isoformat(timespec="seconds"),
    "docker_username_detected": docker_username,
    "local_image": MINIO_IMAGE_LOCAL,
    "remote_image": MINIO_TEST_IMAGE,
    "build_returncode": build_cp.returncode,
    "build_ok": build_cp.returncode == 0,
    "push_returncode": None if push_cp is None else push_cp.returncode,
    "push_ok": True if push_cp is None else (push_cp.returncode == 0),
    "docker_dir": str(DOCKER_MINIO_DIR),
    "dockerfile_path": str(DOCKER_MINIO_DIR / "Dockerfile"),
    "probe_script_path": str(DOCKER_MINIO_DIR / "minio_probe.py"),
}
write_json(MINIO_IMAGE_BUILD_PATH, build_summary)

if build_cp.returncode != 0:
    raise RuntimeError(
        f"Budowa obrazu 3.2 nie powiodła się. Sprawdź artefakt: {MINIO_IMAGE_BUILD_PATH}"
    )
if push_cp is not None and push_cp.returncode != 0:
    raise RuntimeError(
        f"Push obrazu 3.2 nie powiódł się. Sprawdź log i upewnij się, że docker login jest wykonany. "
        f"Artefakt: {MINIO_IMAGE_BUILD_PATH}"
    )

MINIO_ONSTART_CMD = build_minio_probe_onstart_cmd(
    endpoint_url=CONFIG["minio"]["api_url_public"],
    health_url=CONFIG["minio"]["health_live_public"],
    access_key=CONFIG["minio"]["access_key"],
    secret_key=CONFIG["minio"]["secret_key"],
    bucket_name=MINIO_TEST_BUCKET,
    token=MINIO_TEST_TOKEN,
    result_path=MINIO_RESULT_REMOTE_PATH,
    status_path=MINIO_STATUS_REMOTE_PATH,
)
MINIO_ONSTART_CMD_LEN = len(MINIO_ONSTART_CMD)

MINIO_ONSTART_CMD_PREVIEW_MASKED = mask_many(
    MINIO_ONSTART_CMD[:800],
    [
        CONFIG["minio"]["access_key"],
        CONFIG["minio"]["secret_key"],
        MINIO_TEST_TOKEN,
    ],
)

MINIO_CFG = {
    "image": MINIO_TEST_IMAGE,
    "image_local": MINIO_IMAGE_LOCAL,
    "image_remote": MINIO_TEST_IMAGE,
    "image_build_summary_path": str(MINIO_IMAGE_BUILD_PATH),
    "disk_gb": MINIO_TEST_DISK_GB,
    "keep_instance": MINIO_TEST_KEEP_INSTANCE,
    "instance_label": MINIO_TEST_INSTANCE_LABEL,
    "token_masked": mask_secret(MINIO_TEST_TOKEN, keep_start=9, keep_end=4),
    "bucket_name": MINIO_TEST_BUCKET,
    "endpoint_url": CONFIG["minio"]["api_url_public"],
    "health_url": CONFIG["minio"]["health_live_public"],
    "remote_result_path": MINIO_RESULT_REMOTE_PATH,
    "remote_status_path": MINIO_STATUS_REMOTE_PATH,
    "local_result_path": str(MINIO_RESULT_LOCAL_PATH),
    "ssh_private_key": str(VAST_SSH_PRIVATE_KEY),
    "ssh_public_key": str(VAST_SSH_PUBLIC_KEY),
    "search_types": VAST_SEARCH_TYPES,
    "search_bodies": VAST_SEARCH_BODIES_3_2,
    "onstart_len": MINIO_ONSTART_CMD_LEN,
    "onstart_preview_masked": MINIO_ONSTART_CMD_PREVIEW_MASKED,
}
write_json(MINIO_CFG_PATH, MINIO_CFG)

minio_cli_helper_text = textwrap.dedent(f"""#!/usr/bin/env bash
set -euo pipefail

: "${{{VAST_API_KEY_ENV}:?Ustaw zmienną {VAST_API_KEY_ENV}}}"

echo "[1/5] sprawdzenie konta"
vastai show user

echo "[2/5] obraz zdalny do użycia"
echo {shlex.quote(MINIO_TEST_IMAGE)}

echo "[3/5] wyszukanie ofert"
vastai search offers 'num_gpus=1 rented=False rentable=True verified=True direct_port_count>=1' --type on-demand --raw || true
vastai search offers 'num_gpus=1 rented=False rentable=True verified=True direct_port_count>=1' --type bid --raw || true

echo "[4/5] uruchomienie instancji (podstaw OFFER_ID)"
echo vastai create instance OFFER_ID --image {shlex.quote(MINIO_TEST_IMAGE)} --disk {MINIO_TEST_DISK_GB} --label {shlex.quote(MINIO_TEST_INSTANCE_LABEL)} --onstart-cmd {shlex.quote(MINIO_ONSTART_CMD)} --ssh --direct --raw

echo "[5/5] zniszczenie instancji po teście"
echo vastai destroy instance INSTANCE_ID --raw
""")
write_text(MINIO_CLI_HELPER_PATH, minio_cli_helper_text)
make_executable(MINIO_CLI_HELPER_PATH)

print("=== MINIO_CFG ===")
print(json.dumps(MINIO_CFG, ensure_ascii=False, indent=2))
print("\n=== MINIO_IMAGE_BUILD ===")
print(json.dumps(build_summary, ensure_ascii=False, indent=2))
print("\nDługość MINIO_ONSTART_CMD:", MINIO_ONSTART_CMD_LEN)
print("Czy poniżej limitu bezpieczeństwa 3800?:", MINIO_ONSTART_CMD_LEN < 3800)
print("\nPlik pomocniczy CLI:", MINIO_CLI_HELPER_PATH)
print("Artefakt konfiguracji:", MINIO_CFG_PATH)
print("Artefakt build/push:", MINIO_IMAGE_BUILD_PATH)

# %% [markdown]
# #### 3.2.3 Przygotowanie klucza SSH i rejestracja w koncie Vast.ai

# %%
# 3.2.3 Klucz SSH lokalny + rejestracja w koncie Vast.ai
minio_ssh_local_setup = ensure_local_ssh_keypair(
    VAST_SSH_PRIVATE_KEY,
    comment=f"{os.environ.get('USER', 'user')}@{platform.node()}-vast",
)
MINIO_SSH_PUBLIC_KEY_TEXT = minio_ssh_local_setup["public_key"]

minio_account_ssh_setup = ensure_vast_account_has_ssh_key(MINIO_SSH_PUBLIC_KEY_TEXT)

minio_ssh_setup = {
    "private_key_path": minio_ssh_local_setup["private_key_path"],
    "public_key_path": minio_ssh_local_setup["public_key_path"],
    "generated_now": minio_ssh_local_setup["generated"],
    "fingerprint": minio_ssh_local_setup["fingerprint"],
    "public_key_masked": mask_secret(MINIO_SSH_PUBLIC_KEY_TEXT, keep_start=24, keep_end=20),
    "account_key_present": minio_account_ssh_setup["present_after"],
    "account_key_already_present": minio_account_ssh_setup["already_present"],
    "account_key_count_before": minio_account_ssh_setup["count_before"],
    "account_key_count_after": minio_account_ssh_setup["count_after"],
    "account_key_create_response": minio_account_ssh_setup["create_response"],
}

write_json(MINIO_SSH_SETUP_PATH, minio_ssh_setup)
print(json.dumps(minio_ssh_setup, ensure_ascii=False, indent=2))

if minio_ssh_setup["account_key_present"]:
    print("\n[OK] Klucz SSH jest gotowy do użycia w sekcji 3.2.")
else:
    print("\n[ERROR] Nie udało się potwierdzić klucza SSH w koncie Vast.ai.")


# %% [markdown]
# #### 3.2.4 Wyszukanie najtańszej oferty GPU i utworzenie instancji

# %%
# %%
# 3.2.4 Wyszukanie najtańszej oferty GPU i utworzenie instancji
minio_offer_search = {
    "search_bodies": VAST_SEARCH_BODIES_3_2,
    "offers_found_total": 0,
    "offers_found_by_type": {},
    "search_ok": False,
    "selected_offer": None,
    "candidate_offers": [],
}

minio_instance_create = {
    "instance_id": None,
    "create_ok": False,
    "label": MINIO_TEST_INSTANCE_LABEL,
    "image": MINIO_TEST_IMAGE,
    "remote_result_path": MINIO_RESULT_REMOTE_PATH,
    "remote_status_path": MINIO_STATUS_REMOTE_PATH,
    "onstart_len": len(MINIO_ONSTART_CMD),
    "onstart_limit_soft": 3800,
    "onstart_limit_ok": len(MINIO_ONSTART_CMD) < 3800,
    "image_remote_ref_ok": docker_image_ref_looks_remote(MINIO_TEST_IMAGE),
    "image_build_summary_path": str(MINIO_IMAGE_BUILD_PATH),
    "pre_cleanup_same_label": None,
    "create_attempts": [],
    "created_from_offer": None,
    "create_error": None,
}

minio_api_probe = vast_api_request("GET", "/users/current/", timeout=60)
minio_image_build = load_json_if_exists(MINIO_IMAGE_BUILD_PATH) or {}

if not minio_instance_create["image_remote_ref_ok"]:
    minio_instance_create["create_error"] = (
        f"MINIO_TEST_IMAGE nie wygląda na zdalny ref obrazu: {MINIO_TEST_IMAGE!r}. "
        "Vast.ai nie pobierze obrazu lokalnego."
    )

elif not minio_image_build.get("build_ok"):
    minio_instance_create["create_error"] = (
        "Obraz 3.2 nie został poprawnie zbudowany. "
        f"Sprawdź artefakt: {MINIO_IMAGE_BUILD_PATH}"
    )

elif not minio_image_build.get("push_ok"):
    minio_instance_create["create_error"] = (
        "Obraz 3.2 nie został poprawnie wypchnięty do rejestru. "
        f"Sprawdź artefakt: {MINIO_IMAGE_BUILD_PATH}"
    )

elif minio_api_probe.get("ok"):
    market_search = search_market_offers(VAST_SEARCH_BODIES_3_2)
    combined_sorted = market_search["combined_sorted"]

    minio_offer_search["offers_found_total"] = len(combined_sorted)
    minio_offer_search["offers_found_by_type"] = {
        market_type: block["offers_found"]
        for market_type, block in market_search["per_type"].items()
    }
    minio_offer_search["search_response_meta"] = {
        market_type: block["response_meta"]
        for market_type, block in market_search["per_type"].items()
    }
    minio_offer_search["offers_preview"] = market_search["combined_preview"]
    minio_offer_search["candidate_offers"] = [summarize_offer(x) for x in combined_sorted[:12]]

    if combined_sorted:
        minio_offer_search["selected_offer"] = summarize_offer(combined_sorted[0])
        minio_offer_search["search_ok"] = True

    minio_instance_create["pre_cleanup_same_label"] = cleanup_instances_with_same_label(MINIO_TEST_INSTANCE_LABEL)

    for idx, offer in enumerate(combined_sorted[:12], 1):
        offer_id = safe_int(offer.get("id"))
        if offer_id is None:
            continue

        create_body = {
            "image": MINIO_TEST_IMAGE,
            "label": MINIO_TEST_INSTANCE_LABEL,
            "disk": MINIO_TEST_DISK_GB,
            "runtype": "ssh_direct",
            "target_state": "running",
            "cancel_unavail": True,
            "onstart": MINIO_ONSTART_CMD,
        }
        if str(offer.get("_market_type") or "").lower() == "bid":
            create_body["price"] = offer.get("_bid_price_to_use") or round(
                safe_float(offer.get("dph_total"), default=0.0), 6
            )

        create_resp = vast_api_request("PUT", f"/asks/{offer_id}/", json_body=create_body, timeout=120)
        create_json = create_resp.get("json") or {}
        instance_id = safe_int(create_json.get("new_contract"))

        attempt = {
            "attempt_no": idx,
            "offer": summarize_offer(offer),
            "create_body_meta": {
                "runtype": create_body["runtype"],
                "disk": create_body["disk"],
                "label_len": len(create_body["label"]),
                "image_len": len(create_body["image"]),
                "onstart_len": len(create_body["onstart"]),
            },
            "response": {
                "ok": create_resp.get("ok"),
                "status_code": create_resp.get("status_code"),
                "body_preview": (create_resp.get("text") or "")[:1200],
                "json": create_json,
            },
            "instance_id": instance_id,
        }

        if create_resp.get("ok") and create_json.get("success") is True and instance_id is not None:
            attempt["attach_ssh_key_response"] = attach_vast_ssh_key_to_instance(
                int(instance_id), MINIO_SSH_PUBLIC_KEY_TEXT
            )
            minio_instance_create["instance_id"] = int(instance_id)
            minio_instance_create["create_ok"] = True
            minio_instance_create["created_from_offer"] = summarize_offer(offer)
            minio_instance_create["create_attempts"].append(attempt)
            break

        minio_instance_create["create_attempts"].append(attempt)

    if not minio_instance_create["create_ok"] and minio_instance_create["create_error"] is None:
        minio_instance_create["create_error"] = "Nie udało się utworzyć instancji z żadnej z analizowanych ofert."
else:
    minio_instance_create["create_error"] = "Brak poprawnej autoryzacji do API Vast.ai."

write_json(MINIO_OFFER_SEARCH_PATH, minio_offer_search)
write_json(MINIO_INSTANCE_CREATE_PATH, minio_instance_create)

print("=== minio_offer_search ===")
print(json.dumps(minio_offer_search, ensure_ascii=False, indent=2))
print("\n=== minio_instance_create ===")
print(json.dumps(minio_instance_create, ensure_ascii=False, indent=2))

# %% [markdown]
# #### 3.2.5 Oczekiwanie na `running`, pobranie artefaktu JSON i walidacja operacji MinIO

# %%
# %%
# 3.2.5 Status instancji + pobranie artefaktu JSON i walidacja testu MinIO
minio_instance_status = {
    "instance_id": minio_instance_create.get("instance_id"),
    "wait_result": None,
    "running_ok": False,
    "instance_details": None,
    "ssh_connection": None,
    "ssh_ready": None,
    "ssh_ready_ok": False,
}

minio_remote_validation = {
    "instance_id": minio_instance_create.get("instance_id"),
    "remote_result_path": MINIO_RESULT_REMOTE_PATH,
    "local_result_path": str(MINIO_RESULT_LOCAL_PATH),
    "result_file_present": False,
    "result_json_valid": False,
    "all_basic_ops_ok": False,
    "wait_for_remote_file": None,
    "fetch_result": None,
    "ssh_cat_fallback": None,
    "result_json_read": None,
    "result_json": None,
    "validation": None,
    "logs_debug": None,
    "logs_artifact": str(MINIO_LOGS_PATH),
}

instance_id = minio_instance_create.get("instance_id")
if instance_id is not None:
    wait_result = wait_for_instance_running(int(instance_id), timeout_s=300, sleep_s=5.0)
    minio_instance_status["wait_result"] = {
        "ok": wait_result.get("ok"),
        "elapsed_s": wait_result.get("elapsed_s"),
        "instance_summary": wait_result.get("instance_summary"),
        "history": wait_result.get("history"),
    }

    if wait_result.get("instance"):
        inst = wait_result["instance"]
        minio_instance_status["instance_details"] = summarize_instance(inst)
        minio_instance_status["running_ok"] = bool(wait_result.get("ok"))

        access = extract_instance_access(inst)
        minio_instance_status["ssh_connection"] = access

        if access["ssh_host"] and access["ssh_port"]:
            ssh_ready = wait_for_ssh_ready(
                access["ssh_host"],
                int(access["ssh_port"]),
                ssh_user=VAST_SSH_USER,
                ssh_key_path=VAST_SSH_PRIVATE_KEY,
                retries=30,
                sleep_s=5.0,
            )
            minio_instance_status["ssh_ready"] = ssh_ready
            minio_instance_status["ssh_ready_ok"] = bool(ssh_ready.get("ok"))

            if minio_instance_status["ssh_ready_ok"]:
                wait_file = wait_for_remote_file(
                    access["ssh_host"],
                    int(access["ssh_port"]),
                    MINIO_RESULT_REMOTE_PATH,
                    ssh_user=VAST_SSH_USER,
                    ssh_key_path=VAST_SSH_PRIVATE_KEY,
                    retries=36,
                    sleep_s=5.0,
                )
                minio_remote_validation["wait_for_remote_file"] = wait_file

                fetch_result = scp_fetch_instance_file_with_retry(
                    ssh_host=access["ssh_host"],
                    ssh_port=int(access["ssh_port"]),
                    remote_path=MINIO_RESULT_REMOTE_PATH,
                    local_dir=MINIO_FETCH_DIR,
                    ssh_user=VAST_SSH_USER,
                    ssh_key_path=VAST_SSH_PRIVATE_KEY,
                    retries=10,
                    sleep_s=2.0,
                )
                minio_remote_validation["fetch_result"] = {
                    "ok": fetch_result.get("ok"),
                    "attempt": fetch_result.get("attempt"),
                    "local_dir": fetch_result.get("local_dir"),
                    "local_file_path": fetch_result.get("local_file_path"),
                    "ssh_host": fetch_result.get("ssh_host"),
                    "ssh_port": fetch_result.get("ssh_port"),
                    "history": fetch_result.get("history", [])[-10:],
                }

                local_result_path = Path(fetch_result.get("local_file_path", str(MINIO_RESULT_LOCAL_PATH)))

                if not fetch_result.get("ok"):
                    fallback = ssh_cat_remote_file(
                        access["ssh_host"],
                        int(access["ssh_port"]),
                        MINIO_RESULT_REMOTE_PATH,
                        ssh_user=VAST_SSH_USER,
                        ssh_key_path=VAST_SSH_PRIVATE_KEY,
                    )
                    minio_remote_validation["ssh_cat_fallback"] = {
                        "returncode": fallback.get("returncode"),
                        "stdout_preview": (fallback.get("stdout") or "")[:4000],
                        "stderr_preview": (fallback.get("stderr") or "")[:1500],
                    }
                    if fallback.get("returncode") == 0 and (fallback.get("stdout") or "").strip():
                        local_result_path.write_text(fallback["stdout"], encoding="utf-8")

                if local_result_path.exists():
                    minio_remote_validation["result_file_present"] = True
                    raw_text = local_result_path.read_text(encoding="utf-8")
                    minio_remote_validation["result_json_read"] = raw_text

                    try:
                        remote_json = json.loads(raw_text)
                        minio_remote_validation["result_json_valid"] = isinstance(remote_json, dict)
                        minio_remote_validation["result_json"] = remote_json

                        validation = {
                            "token_ok": remote_json.get("token") == MINIO_TEST_TOKEN,
                            "endpoint_url_ok": remote_json.get("endpoint_url") == CONFIG["minio"]["api_url_public"],
                            "bucket_name_ok": remote_json.get("bucket") == MINIO_TEST_BUCKET,
                            "health_ok": remote_json.get("health_ok") is True,
                            "list_buckets_ok": remote_json.get("list_buckets_ok") is True,
                            "bucket_exists_ok": remote_json.get("bucket_exists_ok") is True,
                            "put_text_ok": remote_json.get("put_text_ok") is True,
                            "put_json_ok": remote_json.get("put_json_ok") is True,
                            "head_object_ok": remote_json.get("head_object_ok") is True,
                            "list_objects_ok": remote_json.get("list_objects_ok") is True,
                            "get_object_ok": remote_json.get("get_object_ok") is True,
                            "download_file_ok": remote_json.get("download_file_ok") is True,
                            "copy_object_ok": remote_json.get("copy_object_ok") is True,
                            "delete_objects_ok": remote_json.get("delete_objects_ok") is True,
                            "delete_bucket_ok": remote_json.get("delete_bucket_ok") is True,
                            "all_basic_ops_ok": remote_json.get("all_basic_ops_ok") is True,
                        }
                        validation["passed"] = all(validation.values())
                        minio_remote_validation["validation"] = validation
                        minio_remote_validation["all_basic_ops_ok"] = validation["all_basic_ops_ok"]

                    except Exception as e:
                        minio_remote_validation["result_json_valid"] = False
                        minio_remote_validation["result_json_error"] = repr(e)

logs_debug = None
if instance_id is not None:
    logs_debug = collect_instance_logs_debug(int(instance_id), tail=200)
    minio_remote_validation["logs_debug"] = {
        "returncode": logs_debug.get("returncode"),
        "stdout_tail": (logs_debug.get("stdout") or "")[-12000:],
        "stderr_tail": (logs_debug.get("stderr") or "")[-4000:],
    }
    write_text(
        MINIO_LOGS_PATH,
        (logs_debug.get("stdout") or "") + (
            "\n\n[stderr]\n" + (logs_debug.get("stderr") or "")
            if logs_debug.get("stderr")
            else ""
        ),
    )

write_json(MINIO_INSTANCE_STATUS_PATH, minio_instance_status)
write_json(MINIO_REMOTE_VALIDATION_PATH, minio_remote_validation)

print("=== minio_instance_status ===")
print(json.dumps(minio_instance_status, ensure_ascii=False, indent=2))
print("\n=== minio_remote_validation ===")
print(json.dumps(minio_remote_validation, ensure_ascii=False, indent=2))

if minio_remote_validation["all_basic_ops_ok"]:
    print("\n=== WYNIK TESTU MINIO: OK ===")
else:
    print("\n=== WYNIK TESTU MINIO: BRAK PEŁNEGO POTWIERDZENIA ===")

# %% [markdown]
# #### 3.2.6 Sprzątanie instancji i końcowy werdykt sekcji 3.2

# %%
# 3.2.6 Destroy instancji + końcowe podsumowanie sekcji 3.2
minio_cleanup = {
    "instance_id": minio_instance_create.get("instance_id"),
    "keep_instance": MINIO_TEST_KEEP_INSTANCE,
    "destroy_response": None,
    "destroy_ok": False,
    "confirmed_gone": False,
}

instance_id = minio_instance_create.get("instance_id")
if instance_id is not None and not MINIO_TEST_KEEP_INSTANCE:
    destroy_result = destroy_instance_and_wait(int(instance_id), timeout_s=180, sleep_s=5.0)
    minio_cleanup["destroy_response"] = destroy_result["delete_response"]
    minio_cleanup["destroy_ok"] = bool(destroy_result["delete_response"].get("ok"))
    minio_cleanup["confirmed_gone"] = bool(destroy_result.get("confirmed_gone"))
    minio_cleanup["destroy_verification"] = {
        "elapsed_s": destroy_result.get("elapsed_s"),
        "history": destroy_result.get("history"),
        "final_detail": destroy_result.get("final_detail", {}).get("instance_summary"),
        "final_list_count": len((destroy_result.get("final_list") or {}).get("instances", [])),
    }
elif instance_id is not None and MINIO_TEST_KEEP_INSTANCE:
    minio_cleanup["destroy_response"] = {
        "ok": False,
        "status_code": None,
        "json": {"success": False, "msg": "VAST_KEEP_INSTANCE=true — instancja celowo nie została usunięta."},
        "body_preview": "Tryb debugowania aktywny — brak destroy.",
    }
else:
    minio_cleanup["destroy_response"] = {
        "ok": False,
        "status_code": None,
        "json": None,
        "body_preview": "Nie było instancji do usunięcia.",
    }

section_3_2_summary = {
    "criterion_1_api_auth_ok": minio_api_probe.get("ok") is True,
    "criterion_2_account_ssh_key_present": minio_ssh_setup.get("account_key_present") is True,
    "criterion_3_offer_found": minio_offer_search.get("offers_found_total", 0) > 0,
    "criterion_4_instance_created": minio_instance_create.get("create_ok") is True,
    "criterion_5_instance_running": minio_instance_status.get("running_ok") is True,
    "criterion_6_ssh_ready": minio_instance_status.get("ssh_ready_ok") is True,
    "criterion_7_result_file_present": minio_remote_validation.get("result_file_present") is True,
    "criterion_8_result_json_valid": minio_remote_validation.get("result_json_valid") is True,
    "criterion_9_health_ok": (minio_remote_validation.get("validation") or {}).get("health_ok") is True,
    "criterion_10_list_buckets_ok": (minio_remote_validation.get("validation") or {}).get("list_buckets_ok") is True,
    "criterion_11_bucket_exists_ok": (minio_remote_validation.get("validation") or {}).get("bucket_exists_ok") is True,
    "criterion_12_put_text_ok": (minio_remote_validation.get("validation") or {}).get("put_text_ok") is True,
    "criterion_13_put_json_ok": (minio_remote_validation.get("validation") or {}).get("put_json_ok") is True,
    "criterion_14_head_object_ok": (minio_remote_validation.get("validation") or {}).get("head_object_ok") is True,
    "criterion_15_list_objects_ok": (minio_remote_validation.get("validation") or {}).get("list_objects_ok") is True,
    "criterion_16_get_object_ok": (minio_remote_validation.get("validation") or {}).get("get_object_ok") is True,
    "criterion_17_download_file_ok": (minio_remote_validation.get("validation") or {}).get("download_file_ok") is True,
    "criterion_18_copy_object_ok": (minio_remote_validation.get("validation") or {}).get("copy_object_ok") is True,
    "criterion_19_delete_objects_ok": (minio_remote_validation.get("validation") or {}).get("delete_objects_ok") is True,
    "criterion_20_delete_bucket_ok": (minio_remote_validation.get("validation") or {}).get("delete_bucket_ok") is True,
    "criterion_21_all_basic_ops_ok": (minio_remote_validation.get("validation") or {}).get("all_basic_ops_ok") is True,
    "criterion_22_instance_destroyed": minio_cleanup.get("destroy_ok") is True,
    "criterion_23_instance_absent_after_destroy": minio_cleanup.get("confirmed_gone") is True,
    "criterion_24_no_debug_keep_instance": MINIO_TEST_KEEP_INSTANCE is False,
    "artifacts": {
        "config": str(MINIO_CFG_PATH),
        "ssh_setup": str(MINIO_SSH_SETUP_PATH),
        "offer_search": str(MINIO_OFFER_SEARCH_PATH),
        "instance_create": str(MINIO_INSTANCE_CREATE_PATH),
        "instance_status": str(MINIO_INSTANCE_STATUS_PATH),
        "remote_validation": str(MINIO_REMOTE_VALIDATION_PATH),
        "cleanup": str(MINIO_CLEANUP_PATH),
        "result_json": str(MINIO_RESULT_LOCAL_PATH),
        "logs_debug": str(MINIO_LOGS_PATH),
        "cli_helper": str(MINIO_CLI_HELPER_PATH),
    },
}
section_3_2_summary["passed"] = all([
    section_3_2_summary["criterion_1_api_auth_ok"],
    section_3_2_summary["criterion_2_account_ssh_key_present"],
    section_3_2_summary["criterion_3_offer_found"],
    section_3_2_summary["criterion_4_instance_created"],
    section_3_2_summary["criterion_5_instance_running"],
    section_3_2_summary["criterion_6_ssh_ready"],
    section_3_2_summary["criterion_7_result_file_present"],
    section_3_2_summary["criterion_8_result_json_valid"],
    section_3_2_summary["criterion_9_health_ok"],
    section_3_2_summary["criterion_10_list_buckets_ok"],
    section_3_2_summary["criterion_11_bucket_exists_ok"],
    section_3_2_summary["criterion_12_put_text_ok"],
    section_3_2_summary["criterion_13_put_json_ok"],
    section_3_2_summary["criterion_14_head_object_ok"],
    section_3_2_summary["criterion_15_list_objects_ok"],
    section_3_2_summary["criterion_16_get_object_ok"],
    section_3_2_summary["criterion_17_download_file_ok"],
    section_3_2_summary["criterion_18_copy_object_ok"],
    section_3_2_summary["criterion_19_delete_objects_ok"],
    section_3_2_summary["criterion_20_delete_bucket_ok"],
    section_3_2_summary["criterion_21_all_basic_ops_ok"],
    section_3_2_summary["criterion_22_instance_destroyed"],
    section_3_2_summary["criterion_23_instance_absent_after_destroy"],
    section_3_2_summary["criterion_24_no_debug_keep_instance"],
])

write_json(MINIO_CLEANUP_PATH, minio_cleanup)
write_json(MINIO_SUMMARY_PATH, section_3_2_summary)

print("=== minio_cleanup ===")
print(json.dumps(minio_cleanup, ensure_ascii=False, indent=2))
print("\n=== section_3_2_summary ===")
print(json.dumps(section_3_2_summary, ensure_ascii=False, indent=2))
print(
    f"\n[SEKCJA 3.2] wynik końcowy: {'PASS' if section_3_2_summary['passed'] else 'FAIL'} | "
    f"summary={MINIO_SUMMARY_PATH}"
)


# %% [markdown]
# **Interpretacja oczekiwanego wyniku sekcji 3.2**
# 
# Po poprawnym wykonaniu wszystkich komórek sekcji 3.2 w pliku `section_3_2_summary.json` pole `passed` powinno mieć wartość `true`. Oznacza to, że kontener uruchomiony na Vast.ai:
# - połączył się z publicznym endpointem MinIO,
# - wykonał pełen zestaw podstawowych operacji na obiektach i bucketach,
# - zwrócił raport JSON możliwy do pobrania przez SSH/SCP,
# - a następnie instancja została poprawnie usunięta.
# 
# Jeżeli `passed == false`, diagnostykę należy rozpocząć od plików:
# `section_3_2_minio_instance_create.json`,
# `section_3_2_minio_remote_validation.json`
# oraz `minio_instance_logs.txt`.

# %% [markdown]
# ### 3.3 - kontener z testem bibliotek środowiska venv

# %% [markdown]
# #### 3.3.1 Cel sekcji, założenia i sposób weryfikacji
# 
# W tej sekcji uruchamiamy kontener na instancji Vast.ai i **odtwarzamy środowisko projektu z locka**, zamiast kopiować gotowy katalog `.venv` z hosta.
# 
# Przyjęty wariant rekonstrukcji jest celowo prosty i powtarzalny:
# 1. z lokalnego środowiska projektu generujemy plik `requirements.lock` przez `pip freeze`,
# 2. odrzucamy wpisy lokalne / edytowalne (`-e`, lokalne `file://`), aby kontener nie zależał od ścieżek hosta,
# 3. obraz Docker tworzy od zera nowe środowisko `.venv` w ścieżce odpowiadającej projektowi,
# 4. do `.venv` instalujemy pakiety z locka oraz `ipykernel`,
# 5. w kontenerze wykonywany jest test importu i prosta operacja na wybranej bibliotece z odtworzonego środowiska.
# 
# Za wynik pozytywny uznajemy sytuację, w której:
# - obraz został zbudowany i wypchnięty do rejestru,
# - instancja Vast.ai uruchomiła kontener,
# - w kontenerze istnieje katalog kernela `~/Studia/magisterka/rag/.venv/share/jupyter/kernels/python3`,
# - test biblioteki z odtworzonego `.venv` zakończył się powodzeniem,
# - raport JSON został pobrany do `artifacts`,
# - a instancja została usunięta po zakończeniu próby.

# %%
# %%
# 3.3.2 Parametry sekcji 3.3 + generowanie locka z hostowego venv + budowa obrazu Docker
import uuid
import textwrap
import re
from pathlib import Path

VENV_SECTION_DIR = VAST_DIR / "section_3_3_venv"
VENV_SECTION_DIR.mkdir(parents=True, exist_ok=True)

VENV_TEST_DISK_GB = env_int("VAST_SECTION_3_3_DISK_GB", int(CONFIG["vast"]["disk_gb"]))
VENV_TEST_KEEP_INSTANCE = env_str("VAST_KEEP_INSTANCE", "false").strip().lower() in {"1", "true", "yes", "y"}
VENV_TEST_INSTANCE_LABEL = env_str(
    "VAST_INSTANCE_LABEL_3_3",
    f"{CONFIG['vast']['instance_label']}-venv-lock",
)
VENV_TEST_TOKEN = env_str("VAST_VENV_TEST_TOKEN", f"VENV_OK_{uuid.uuid4().hex[:12]}")
VENV_TEST_LIBRARY = env_str("VENV_TEST_LIBRARY", "numpy")

VENV_RESULT_REMOTE_PATH = env_str("VAST_VENV_RESULT_REMOTE_PATH", "/workspace/venv_probe_result.json")
VENV_STATUS_REMOTE_PATH = env_str("VAST_VENV_STATUS_REMOTE_PATH", "/workspace/venv_probe_status.txt")
VENV_FETCH_DIR = ARTIFACTS_DIR / "venv_fetch"
VENV_FETCH_DIR.mkdir(parents=True, exist_ok=True)
VENV_RESULT_LOCAL_PATH = VENV_FETCH_DIR / Path(VENV_RESULT_REMOTE_PATH).name

VENV_LOGS_PATH = ARTIFACTS_DIR / "section_3_3_venv_logs.txt"
VENV_CFG_PATH = ARTIFACTS_DIR / "section_3_3_venv_config.json"
VENV_LOCK_PATH = ARTIFACTS_DIR / "section_3_3_requirements.lock"
VENV_LOCK_META_PATH = ARTIFACTS_DIR / "section_3_3_requirements_lock_meta.json"
VENV_IMAGE_BUILD_PATH = ARTIFACTS_DIR / "section_3_3_venv_image_build.json"
VENV_SSH_SETUP_PATH = ARTIFACTS_DIR / "section_3_3_venv_ssh_setup.json"
VENV_OFFER_SEARCH_PATH = ARTIFACTS_DIR / "section_3_3_venv_offer_search.json"
VENV_INSTANCE_CREATE_PATH = ARTIFACTS_DIR / "section_3_3_venv_instance_create.json"
VENV_INSTANCE_STATUS_PATH = ARTIFACTS_DIR / "section_3_3_venv_instance_status.json"
VENV_REMOTE_VALIDATION_PATH = ARTIFACTS_DIR / "section_3_3_venv_remote_validation.json"
VENV_CLEANUP_PATH = ARTIFACTS_DIR / "section_3_3_venv_cleanup.json"
VENV_SUMMARY_PATH = ARTIFACTS_DIR / "section_3_3_summary.json"
VENV_CLI_HELPER_PATH = SCRIPTS_DIR / "section_3_3_venv_manual_cli.sh"

VAST_SSH_USER = env_str("VAST_SSH_USER", CONFIG["vast"]["ssh_user"])

VAST_BASE_SEARCH_BODY_3_3 = {
    "limit": env_int("VAST_SEARCH_LIMIT_PER_TYPE", int(CONFIG["vast"]["search_limit_per_type"])),
    "rentable": {"eq": True},
    "rented": {"eq": False},
    "verified": {"eq": True},
    "num_gpus": {"eq": 1},
    "direct_port_count": {"gte": 1},
}
min_reliability_3_3 = env_float("VAST_RELIABILITY_MIN", float(CONFIG["vast"]["min_reliability"]))
min_gpu_ram_gb_3_3 = env_float("VAST_MIN_GPU_RAM_GB", float(CONFIG["vast"]["min_gpu_ram_gb"]))
if min_reliability_3_3 > 0:
    VAST_BASE_SEARCH_BODY_3_3["reliability"] = {"gte": min_reliability_3_3}
if min_gpu_ram_gb_3_3 > 0:
    VAST_BASE_SEARCH_BODY_3_3["gpu_ram"] = {"gte": min_gpu_ram_gb_3_3}

VAST_SEARCH_BODIES_3_3 = {
    market_type: dict(VAST_BASE_SEARCH_BODY_3_3, type=market_type)
    for market_type in VAST_SEARCH_TYPES
}

CONTAINER_PROJECT_ROOT = Path("/root/Studia/magisterka/rag")
CONTAINER_VENV_DIR = CONTAINER_PROJECT_ROOT / ".venv"
CONTAINER_VENV_PYTHON = CONTAINER_VENV_DIR / "bin" / "python"
CONTAINER_VENV_KERNEL_DIR = CONTAINER_VENV_DIR / "share" / "jupyter" / "kernels" / "python3"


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


def split_repo_tag(image_ref: str) -> tuple[str, str]:
    image_ref = str(image_ref).strip()
    if ":" in image_ref and "/" in image_ref.rsplit(":", 1)[0]:
        repo, tag = image_ref.rsplit(":", 1)
        return repo, tag
    if ":" in image_ref and image_ref.count(":") == 1 and "/" not in image_ref.split(":")[1]:
        repo, tag = image_ref.rsplit(":", 1)
        return repo, tag
    return image_ref, "latest"


def mask_many(text: str, secrets: list[str]) -> str:
    out = str(text)
    for secret in secrets:
        if secret:
            out = out.replace(secret, mask_secret(secret, keep_start=4, keep_end=3))
    return out


def sanitize_pip_freeze_lock(raw_text: str, *, project_root: Path) -> tuple[str, list[str]]:
    kept: list[str] = []
    dropped: list[str] = []

    project_root_str = str(project_root.resolve())
    home_str = str(Path.home().resolve())

    for raw_line in raw_text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith("#"):
            continue

        lower = line.lower()
        is_local_editable = lower.startswith("-e ")
        is_local_file = " @ file://" in lower
        points_to_project = project_root_str in line or home_str in line

        if is_local_editable or (is_local_file and points_to_project):
            dropped.append(line)
            continue

        kept.append(line)

    return "\n".join(kept).strip() + "\n", dropped


def build_venv_probe_onstart_cmd(
    *,
    token: str,
    preferred_library: str,
    result_path: str,
    status_path: str,
    instance_label: str,
    image_ref: str,
    expected_kernel_dir: str,
    venv_python: str,
) -> str:
    exports = {
        "VENV_TEST_TOKEN": token,
        "VENV_TEST_LIBRARY": preferred_library,
        "VENV_RESULT_PATH": result_path,
        "VENV_STATUS_PATH": status_path,
        "VENV_INSTANCE_LABEL": instance_label,
        "VENV_CONTAINER_IMAGE": image_ref,
        "VENV_EXPECTED_KERNEL_DIR": expected_kernel_dir,
    }

    lines = [
        "set -euo pipefail",
        "mkdir -p /workspace",
    ]
    for key, value in exports.items():
        lines.append(f"export {key}={shlex.quote(str(value))}")

    lines.extend([
        f"{shlex.quote(venv_python)} /opt/rag/venv_probe.py",
        f"test -f {shlex.quote(result_path)} || printf '%s' '{{\"library_ok\": false, \"bootstrap_error\": \"result_file_missing\"}}' > {shlex.quote(result_path)}",
        f"test -f {shlex.quote(status_path)} || printf 'ERROR' > {shlex.quote(status_path)}",
        "sync",
    ])
    return "bash -lc " + shlex.quote("\n".join(lines))


if not PROJECT_VENV_PYTHON.exists():
    raise RuntimeError(
        f"Brak interpretera projektu: {PROJECT_VENV_PYTHON}. "
        "Sekcja 3.3 zakłada gotowe lokalne środowisko projektu, z którego generujemy lock przez pip freeze."
    )

docker_username = detect_dockerhub_username()

VENV_IMAGE_LOCAL = env_str(
    "DOCKER_IMAGE_VENV",
    CONFIG["docker"]["images"].get("venv") or "rag-venv:latest",
)
configured_remote = env_str(
    "DOCKER_IMAGE_VENV_REMOTE",
    CONFIG["docker"]["remote_images"].get("venv") or "",
).strip()

local_repo, local_tag = split_repo_tag(VENV_IMAGE_LOCAL)
local_repo_name = local_repo.split("/")[-1]

if configured_remote:
    VENV_TEST_IMAGE = configured_remote
elif docker_username:
    VENV_TEST_IMAGE = f"{docker_username}/{local_repo_name}:{local_tag}"
else:
    raise RuntimeError(
        "Nie udało się wyznaczyć zdalnego obrazu dla 3.3. "
        "Ustaw DOCKER_IMAGE_VENV_REMOTE albo DOCKERHUB_USERNAME / DOCKER_IMAGE_NAMESPACE."
    )

CONFIG["docker"]["remote_images"]["venv"] = VENV_TEST_IMAGE
os.environ["DOCKER_IMAGE_VENV_REMOTE"] = VENV_TEST_IMAGE
upsert_env_values(PROJECT_DOTENV_PATH, {"DOCKER_IMAGE_VENV_REMOTE": VENV_TEST_IMAGE})

freeze_cp = run_quiet_external(
    [str(PROJECT_VENV_PYTHON), "-m", "pip", "freeze"],
    timeout=300,
)
if freeze_cp["returncode"] != 0:
    raise RuntimeError(
        "Nie udało się wygenerować locka przez pip freeze z lokalnego środowiska projektu. "
        f"Sprawdź interpreter: {PROJECT_VENV_PYTHON}"
    )

sanitized_lock_text, dropped_lock_lines = sanitize_pip_freeze_lock(
    freeze_cp.get("stdout", ""),
    project_root=PROJECT_ROOT,
)
if not sanitized_lock_text.strip():
    raise RuntimeError(
        "Po sanitizacji locka nie zostały żadne wpisy do instalacji. "
        "Sprawdź, czy pip freeze zwraca poprawną listę pakietów."
    )

write_text(VENV_LOCK_PATH, sanitized_lock_text)
lock_line_count = sum(1 for line in sanitized_lock_text.splitlines() if line.strip())

lock_meta = {
    "source_python": str(PROJECT_VENV_PYTHON),
    "source_venv_dir": str(PROJECT_VENV_DIR),
    "lock_path": str(VENV_LOCK_PATH),
    "lock_line_count": lock_line_count,
    "dropped_local_entries": dropped_lock_lines,
    "dropped_local_entries_count": len(dropped_lock_lines),
    "reconstruction_mode": "lockfile-generated-via-pip-freeze",
    "install_mode": "pip-freeze-lock-without-dependency-resolution",
}
write_json(VENV_LOCK_META_PATH, lock_meta)

dockerfile_text = textwrap.dedent(f"""\
FROM nvidia/cuda:12.4.1-devel-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive
ENV PIP_DISABLE_PIP_VERSION_CHECK=1
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1
ENV PROJECT_HOME={CONTAINER_PROJECT_ROOT}
ENV VENV_PATH={CONTAINER_VENV_DIR}
ENV PATH={CONTAINER_VENV_DIR}/bin:$PATH

RUN apt-get update && apt-get install -y --no-install-recommends \\
    python3 \\
    python3-venv \\
    python3-pip \\
    ca-certificates \\
    curl \\
    rsync \\
    openssh-client \\
    openssh-server \\
    tini \\
    procps \\
    bash \\
    git \\
    default-jre-headless \\
    && rm -rf /var/lib/apt/lists/*

RUN mkdir -p /var/run/sshd /workspace /opt/rag $PROJECT_HOME

COPY requirements.lock /opt/rag/requirements.lock
COPY venv_probe.py /opt/rag/venv_probe.py

RUN python3 -m venv "$VENV_PATH" \\
    && "$VENV_PATH/bin/python" -m pip install --upgrade pip setuptools wheel \\
    && "$VENV_PATH/bin/pip" install --no-cache-dir --no-deps -r /opt/rag/requirements.lock \\
    && "$VENV_PATH/bin/python" -m ipykernel install --prefix "$VENV_PATH" --name python3 --display-name "Python 3 (.venv reconstructed)" \\
    && test -f "{CONTAINER_VENV_KERNEL_DIR / 'kernel.json'}"

WORKDIR /opt/rag
CMD ["bash", "-lc", "sleep infinity"]
""")

venv_probe_script = textwrap.dedent("""\
#!/usr/bin/env python3
import importlib
import json
import os
import pathlib
import subprocess
import sys
import traceback

def env(name: str, default: str = "") -> str:
    return os.environ.get(name, default).strip()

def try_library(name: str):
    if name == "numpy":
        import numpy as np
        arr = np.arange(6)
        return {"version": np.__version__, "sum": int(arr.sum()), "shape": list(arr.shape)}
    if name == "pandas":
        import pandas as pd
        df = pd.DataFrame({"a": [1, 2], "b": [3, 4]})
        return {"version": pd.__version__, "sum_a": int(df["a"].sum()), "rows": int(len(df))}
    if name == "requests":
        import requests
        prepared = requests.Request("GET", "https://example.com", params={"probe": "1"}).prepare()
        return {"version": requests.__version__, "prepared_url": prepared.url}
    if name == "tqdm":
        import tqdm
        values = list(tqdm.tqdm(range(3), disable=True))
        return {"version": tqdm.__version__, "values": values}
    if name == "minio":
        import minio
        from minio import Minio
        return {"version": getattr(minio, "__version__", "unknown"), "client_class": Minio.__name__}
    if name == "pyserini":
        import pyserini
        return {"version": getattr(pyserini, "__version__", "unknown")}
    if name == "torch":
        import torch
        t = torch.tensor([1.0, 2.0, 3.0])
        return {"version": torch.__version__, "sum": float(t.sum().item())}
    module = importlib.import_module(name)
    return {"module": name, "version": getattr(module, "__version__", "unknown")}

def main():
    token = env("VENV_TEST_TOKEN")
    preferred = env("VENV_TEST_LIBRARY", "numpy")
    result_path = pathlib.Path(env("VENV_RESULT_PATH", "/workspace/venv_probe_result.json"))
    status_path = pathlib.Path(env("VENV_STATUS_PATH", "/workspace/venv_probe_status.txt"))
    instance_label = env("VENV_INSTANCE_LABEL")
    container_image = env("VENV_CONTAINER_IMAGE")
    expected_kernel_dir = pathlib.Path(env("VENV_EXPECTED_KERNEL_DIR"))

    result = {
        "test": "venv-lock-reconstruction",
        "reconstruction_mode": "lockfile-generated-via-pip-freeze",
        "install_mode": "pip-freeze-lock-without-dependency-resolution",
        "ok": False,
        "token": token,
        "preferred_library": preferred,
        "instance_label": instance_label,
        "container_image": container_image,
        "python_executable": sys.executable,
        "python_version": sys.version.split()[0],
        "expected_kernel_dir": str(expected_kernel_dir),
        "expected_kernel_dir_exists": expected_kernel_dir.is_dir(),
        "expected_kernel_json_exists": (expected_kernel_dir / "kernel.json").is_file(),
    }

    try:
        pip_freeze = subprocess.run(
            [sys.executable, "-m", "pip", "freeze"],
            capture_output=True,
            text=True,
            check=False,
        )
        packages = [line.strip() for line in (pip_freeze.stdout or "").splitlines() if line.strip()]
        result["installed_packages_count"] = len(packages)
        result["installed_packages_preview"] = packages[:20]

        candidates = []
        if preferred:
            candidates.append(preferred)
        for name in ["numpy", "pandas", "requests", "tqdm", "minio", "pyserini", "torch"]:
            if name not in candidates:
                candidates.append(name)

        library_ok = False
        library_error = None
        for name in candidates:
            try:
                library_result = try_library(name)
                result["tested_library"] = name
                result["library_result"] = library_result
                library_ok = True
                break
            except Exception as e:
                library_error = f"{name}: {repr(e)}"

        result["library_ok"] = library_ok
        if not library_ok:
            result["library_error"] = library_error

        result["ok"] = (
            result["expected_kernel_dir_exists"]
            and result["expected_kernel_json_exists"]
            and result["library_ok"]
        )
    except Exception:
        result["ok"] = False
        result["error"] = traceback.format_exc()

    result_path.parent.mkdir(parents=True, exist_ok=True)
    status_path.parent.mkdir(parents=True, exist_ok=True)
    result_path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\\n", encoding="utf-8")
    status_path.write_text(("OK" if result["ok"] else "ERROR") + "\\n", encoding="utf-8")

if __name__ == "__main__":
    main()
""")

write_text(DOCKER_VENV_DIR / "Dockerfile", dockerfile_text)
write_text(DOCKER_VENV_DIR / "requirements.lock", sanitized_lock_text)
write_text(DOCKER_VENV_DIR / "venv_probe.py", venv_probe_script)

build_cmd = ["docker", "build", "--pull", "-t", VENV_IMAGE_LOCAL, str(DOCKER_VENV_DIR)]
tag_cmd = ["docker", "tag", VENV_IMAGE_LOCAL, VENV_TEST_IMAGE]
push_cmd = ["docker", "push", VENV_TEST_IMAGE]

build_cp = run_quiet_external(build_cmd, timeout=7200)
tag_cp = None
push_cp = None

if build_cp["returncode"] == 0:
    tag_cp = run_quiet_external(tag_cmd, timeout=300)
    if tag_cp["returncode"] == 0:
        push_cp = run_quiet_external(push_cmd, timeout=7200)

build_summary = {
    "image_local": VENV_IMAGE_LOCAL,
    "image_remote": VENV_TEST_IMAGE,
    "docker_dir": str(DOCKER_VENV_DIR),
    "dockerfile_path": str(DOCKER_VENV_DIR / "Dockerfile"),
    "lock_path": str(DOCKER_VENV_DIR / "requirements.lock"),
    "probe_script_path": str(DOCKER_VENV_DIR / "venv_probe.py"),
    "build_cmd": build_cmd,
    "tag_cmd": tag_cmd,
    "push_cmd": push_cmd,
    "build_returncode": build_cp["returncode"],
    "build_ok": build_cp["returncode"] == 0,
    "tag_returncode": None if tag_cp is None else tag_cp["returncode"],
    "tag_ok": False if tag_cp is None else (tag_cp["returncode"] == 0),
    "push_returncode": None if push_cp is None else push_cp["returncode"],
    "push_ok": False if push_cp is None else (push_cp["returncode"] == 0),
    "build_stdout_tail": (build_cp.get("stdout") or "")[-4000:],
    "build_stderr_tail": (build_cp.get("stderr") or "")[-12000:],
    "tag_stdout_tail": "" if tag_cp is None else (tag_cp.get("stdout") or "")[-2000:],
    "tag_stderr_tail": "" if tag_cp is None else (tag_cp.get("stderr") or "")[-4000:],
    "push_stdout_tail": "" if push_cp is None else (push_cp.get("stdout") or "")[-4000:],
    "push_stderr_tail": "" if push_cp is None else (push_cp.get("stderr") or "")[-8000:],
    "lock_meta_path": str(VENV_LOCK_META_PATH),
}
write_json(VENV_IMAGE_BUILD_PATH, build_summary)

if build_cp["returncode"] != 0:
    raise RuntimeError(
        f"Budowa obrazu 3.3 nie powiodła się. Sprawdź artefakt: {VENV_IMAGE_BUILD_PATH}"
    )
if tag_cp is None or tag_cp["returncode"] != 0:
    raise RuntimeError(
        f"Tag obrazu 3.3 nie powiódł się. Sprawdź artefakt: {VENV_IMAGE_BUILD_PATH}"
    )
if push_cp is None or push_cp["returncode"] != 0:
    raise RuntimeError(
        f"Push obrazu 3.3 nie powiódł się. Upewnij się, że wykonano docker login. Artefakt: {VENV_IMAGE_BUILD_PATH}"
    )

VENV_ONSTART_CMD = build_venv_probe_onstart_cmd(
    token=VENV_TEST_TOKEN,
    preferred_library=VENV_TEST_LIBRARY,
    result_path=VENV_RESULT_REMOTE_PATH,
    status_path=VENV_STATUS_REMOTE_PATH,
    instance_label=VENV_TEST_INSTANCE_LABEL,
    image_ref=VENV_TEST_IMAGE,
    expected_kernel_dir=str(CONTAINER_VENV_KERNEL_DIR),
    venv_python=str(CONTAINER_VENV_PYTHON),
)
VENV_ONSTART_CMD_LEN = len(VENV_ONSTART_CMD)

VENV_ONSTART_CMD_PREVIEW_MASKED = mask_many(
    VENV_ONSTART_CMD[:800],
    [VENV_TEST_TOKEN],
)

VENV_CFG = {
    "image": VENV_TEST_IMAGE,
    "image_local": VENV_IMAGE_LOCAL,
    "image_remote": VENV_TEST_IMAGE,
    "image_build_summary_path": str(VENV_IMAGE_BUILD_PATH),
    "lock_meta_path": str(VENV_LOCK_META_PATH),
    "lock_reconstruction_mode": "pip-freeze-generated-lock",
    "install_mode": "pip-freeze-lock-without-dependency-resolution",
    "disk_gb": VENV_TEST_DISK_GB,
    "keep_instance": VENV_TEST_KEEP_INSTANCE,
    "instance_label": VENV_TEST_INSTANCE_LABEL,
    "token_masked": mask_secret(VENV_TEST_TOKEN, keep_start=8, keep_end=4),
    "preferred_library": VENV_TEST_LIBRARY,
    "remote_result_path": VENV_RESULT_REMOTE_PATH,
    "remote_status_path": VENV_STATUS_REMOTE_PATH,
    "local_result_path": str(VENV_RESULT_LOCAL_PATH),
    "container_project_root": str(CONTAINER_PROJECT_ROOT),
    "container_venv_dir": str(CONTAINER_VENV_DIR),
    "container_kernel_dir": str(CONTAINER_VENV_KERNEL_DIR),
    "ssh_private_key": str(VAST_SSH_PRIVATE_KEY),
    "ssh_public_key": str(VAST_SSH_PUBLIC_KEY),
    "search_types": VAST_SEARCH_TYPES,
    "search_bodies": VAST_SEARCH_BODIES_3_3,
    "onstart_len": VENV_ONSTART_CMD_LEN,
    "onstart_preview_masked": VENV_ONSTART_CMD_PREVIEW_MASKED,
}
write_json(VENV_CFG_PATH, VENV_CFG)

venv_cli_helper_text = textwrap.dedent(f"""#!/usr/bin/env bash
set -euo pipefail

: "${{{VAST_API_KEY_ENV}:?Ustaw zmienną {VAST_API_KEY_ENV}}}"

echo "[1/5] lock użyty do rekonstrukcji"
echo {shlex.quote(str(VENV_LOCK_PATH))}

echo "[2/5] obraz zdalny do użycia"
echo {shlex.quote(VENV_TEST_IMAGE)}

echo "[3/5] wyszukanie ofert"
vastai search offers 'num_gpus=1 rented=False rentable=True verified=True direct_port_count>=1' --type on-demand --raw || true
vastai search offers 'num_gpus=1 rented=False rentable=True verified=True direct_port_count>=1' --type bid --raw || true

echo "[4/5] uruchomienie instancji (podstaw OFFER_ID)"
echo vastai create instance OFFER_ID --image {shlex.quote(VENV_TEST_IMAGE)} --disk {VENV_TEST_DISK_GB} --label {shlex.quote(VENV_TEST_INSTANCE_LABEL)} --onstart-cmd {shlex.quote(VENV_ONSTART_CMD)} --ssh --direct --raw

echo "[5/5] po teście usuń instancję"
echo vastai destroy instance INSTANCE_ID --raw
""")
write_text(VENV_CLI_HELPER_PATH, venv_cli_helper_text)
make_executable(VENV_CLI_HELPER_PATH)

print(json.dumps(VENV_CFG, ensure_ascii=False, indent=2))
print("\nLock meta:")
print(json.dumps(lock_meta, ensure_ascii=False, indent=2))
print("\nBuild summary:")
print(json.dumps(build_summary, ensure_ascii=False, indent=2))

# %% [markdown]
# #### 3.3.3 Przygotowanie klucza SSH i rejestracja w koncie Vast.ai

# %%
# 3.3.3 Klucz SSH lokalny + rejestracja w koncie Vast.ai
venv_ssh_local_setup = ensure_local_ssh_keypair(
    VAST_SSH_PRIVATE_KEY,
    comment=f"{os.environ.get('USER', 'user')}@{platform.node()}-vast",
)
VENV_SSH_PUBLIC_KEY_TEXT = venv_ssh_local_setup["public_key"]

venv_account_ssh_setup = ensure_vast_account_has_ssh_key(VENV_SSH_PUBLIC_KEY_TEXT)

venv_ssh_setup = {
    "private_key_path": venv_ssh_local_setup["private_key_path"],
    "public_key_path": venv_ssh_local_setup["public_key_path"],
    "generated_now": venv_ssh_local_setup["generated"],
    "fingerprint": venv_ssh_local_setup["fingerprint"],
    "public_key_masked": mask_secret(VENV_SSH_PUBLIC_KEY_TEXT, keep_start=24, keep_end=20),
    "account_key_present": venv_account_ssh_setup["present_after"],
    "account_key_already_present": venv_account_ssh_setup["already_present"],
    "account_key_count_before": venv_account_ssh_setup["count_before"],
    "account_key_count_after": venv_account_ssh_setup["count_after"],
    "account_key_create_response": venv_account_ssh_setup["create_response"],
}

write_json(VENV_SSH_SETUP_PATH, venv_ssh_setup)
print(json.dumps(venv_ssh_setup, ensure_ascii=False, indent=2))

if venv_ssh_setup["account_key_present"]:
    print("\n[OK] Klucz SSH jest gotowy do użycia w sekcji 3.3.")
else:
    print("\n[ERROR] Nie udało się potwierdzić klucza SSH w koncie Vast.ai.")

# %% [markdown]
# #### 3.3.4 Wyszukanie najtańszej oferty GPU i utworzenie instancji

# %%
# %%
# 3.3.4 Wyszukanie najtańszej oferty GPU i utworzenie instancji
venv_offer_search = {
    "search_bodies": VAST_SEARCH_BODIES_3_3,
    "offers_found_total": 0,
    "offers_found_by_type": {},
    "search_ok": False,
    "selected_offer": None,
    "candidate_offers": [],
}

venv_instance_create = {
    "instance_id": None,
    "create_ok": False,
    "label": VENV_TEST_INSTANCE_LABEL,
    "image": VENV_TEST_IMAGE,
    "remote_result_path": VENV_RESULT_REMOTE_PATH,
    "remote_status_path": VENV_STATUS_REMOTE_PATH,
    "onstart_len": len(VENV_ONSTART_CMD),
    "onstart_limit_soft": 3800,
    "onstart_limit_ok": len(VENV_ONSTART_CMD) < 3800,
    "image_remote_ref_ok": docker_image_ref_looks_remote(VENV_TEST_IMAGE),
    "image_build_summary_path": str(VENV_IMAGE_BUILD_PATH),
    "pre_cleanup_same_label": None,
    "create_attempts": [],
    "created_from_offer": None,
    "create_error": None,
}

venv_api_probe = vast_api_request("GET", "/users/current/", timeout=60)
venv_image_build = load_json_if_exists(VENV_IMAGE_BUILD_PATH) or {}

if not venv_instance_create["image_remote_ref_ok"]:
    venv_instance_create["create_error"] = (
        f"VENV_TEST_IMAGE nie wygląda na zdalny ref obrazu: {VENV_TEST_IMAGE!r}. "
        "Vast.ai nie pobierze obrazu lokalnego."
    )

elif not venv_image_build.get("build_ok"):
    venv_instance_create["create_error"] = (
        "Obraz 3.3 nie został poprawnie zbudowany. "
        f"Sprawdź artefakt: {VENV_IMAGE_BUILD_PATH}"
    )

elif not venv_image_build.get("push_ok"):
    venv_instance_create["create_error"] = (
        "Obraz 3.3 nie został poprawnie wypchnięty do rejestru. "
        f"Sprawdź artefakt: {VENV_IMAGE_BUILD_PATH}"
    )

elif venv_api_probe.get("ok"):
    market_search = search_market_offers(VAST_SEARCH_BODIES_3_3)
    combined_sorted = market_search["combined_sorted"]

    venv_offer_search["offers_found_total"] = len(combined_sorted)
    venv_offer_search["offers_found_by_type"] = {
        market_type: block["offers_found"]
        for market_type, block in market_search["per_type"].items()
    }
    venv_offer_search["search_response_meta"] = {
        market_type: block["response_meta"]
        for market_type, block in market_search["per_type"].items()
    }
    venv_offer_search["offers_preview"] = market_search["combined_preview"]

    candidate_offers = combined_sorted[:int(CONFIG["vast"]["max_candidates_to_try"])]
    venv_offer_search["candidate_offers"] = [summarize_offer(x) for x in candidate_offers]

    if combined_sorted:
        chosen = combined_sorted[0]
        venv_offer_search["selected_offer"] = summarize_offer(chosen)
        venv_offer_search["search_ok"] = True

    pre_cleanup = cleanup_instances_with_same_label(VENV_TEST_INSTANCE_LABEL)
    venv_instance_create["pre_cleanup_same_label"] = pre_cleanup

    for idx, offer in enumerate(candidate_offers, 1):
        offer_id = safe_int(offer.get("id"))
        if offer_id is None:
            continue

        create_body = {
            "image": VENV_TEST_IMAGE,
            "label": VENV_TEST_INSTANCE_LABEL,
            "disk": VENV_TEST_DISK_GB,
            "runtype": "ssh_direct",
            "target_state": "running",
            "cancel_unavail": True,
            "onstart": VENV_ONSTART_CMD,
        }

        if str(offer.get("_market_type") or "").lower() == "bid":
            create_body["price"] = offer.get("_bid_price_to_use") or round(
                safe_float(offer.get("dph_total"), default=0.0), 6
            )

        create_resp = vast_api_request("PUT", f"/asks/{offer_id}/", json_body=create_body, timeout=120)
        create_json_raw = create_resp.get("json") or {}
        instance_id = safe_int(create_json_raw.get("new_contract"))

        attempt = {
            "attempt_no": idx,
            "offer": summarize_offer(offer),
            "create_body": {
                **create_body,
                "onstart": create_body["onstart"].replace(
                    VENV_TEST_TOKEN,
                    mask_secret(VENV_TEST_TOKEN, keep_start=8, keep_end=4),
                ),
            },
            "response": {
                "ok": create_resp.get("ok"),
                "status_code": create_resp.get("status_code"),
                "body_preview": (create_resp.get("text") or "")[:1200],
                "json": create_json_raw,
            },
            "instance_id": instance_id,
        }

        if create_resp.get("ok") and create_json_raw.get("success") is True and instance_id is not None:
            attach_resp = attach_vast_ssh_key_to_instance(int(instance_id), VENV_SSH_PUBLIC_KEY_TEXT)
            attempt["attach_ssh_key_response"] = attach_resp

            venv_instance_create["create_attempts"].append(attempt)
            venv_instance_create["instance_id"] = instance_id
            venv_instance_create["create_ok"] = True
            venv_instance_create["created_from_offer"] = summarize_offer(offer)
            break

        venv_instance_create["create_attempts"].append(attempt)

    if not venv_instance_create["create_ok"] and venv_instance_create["create_error"] is None:
        venv_instance_create["create_error"] = "Nie udało się utworzyć instancji z żadnej z analizowanych ofert."

else:
    venv_instance_create["create_error"] = "Autoryzacja Vast.ai API nie powiodła się."

write_json(VENV_OFFER_SEARCH_PATH, venv_offer_search)
write_json(VENV_INSTANCE_CREATE_PATH, venv_instance_create)

print(json.dumps(venv_offer_search, ensure_ascii=False, indent=2))
print("\n")
print(json.dumps(venv_instance_create, ensure_ascii=False, indent=2))

# %% [markdown]
# #### 3.3.5 Oczekiwanie na `running`, pobranie artefaktu JSON i walidacja rekonstrukcji środowiska

# %%
# %%
# 3.3.5 Status instancji + pobranie artefaktu JSON i walidacja rekonstrukcji venv
VENV_POST_RUNNING_GRACE_S = env_float("VAST_SECTION_3_3_POST_RUNNING_GRACE_S", 30.0)
VENV_SSH_RETRIES = env_int("VAST_SECTION_3_3_SSH_RETRIES", 90)
VENV_SSH_SLEEP_S = env_float("VAST_SECTION_3_3_SSH_SLEEP_S", 10.0)
VENV_FILE_RETRIES = env_int("VAST_SECTION_3_3_FILE_RETRIES", 60)
VENV_FILE_SLEEP_S = env_float("VAST_SECTION_3_3_FILE_SLEEP_S", 10.0)

venv_instance_status = {
    "instance_id": venv_instance_create.get("instance_id"),
    "wait_result": None,
    "running_ok": False,
    "instance_details": None,
    "ssh_connection": None,
    "ssh_ready": None,
    "ssh_ready_ok": False,
    "timing": {
        "post_running_grace_s": VENV_POST_RUNNING_GRACE_S,
        "ssh_retries": VENV_SSH_RETRIES,
        "ssh_sleep_s": VENV_SSH_SLEEP_S,
        "file_retries": VENV_FILE_RETRIES,
        "file_sleep_s": VENV_FILE_SLEEP_S,
    },
}

venv_remote_validation = {
    "instance_id": venv_instance_create.get("instance_id"),
    "remote_result_path": VENV_RESULT_REMOTE_PATH,
    "local_result_path": str(VENV_RESULT_LOCAL_PATH),
    "result_file_present": False,
    "result_json_valid": False,
    "kernel_dir_ok": False,
    "library_ok": False,
    "wait_for_remote_file": None,
    "fetch_result": None,
    "ssh_cat_fallback": None,
    "result_json_read": None,
    "result_json": None,
    "validation": None,
    "instance_detail_after_ssh_timeout": None,
    "logs_debug": None,
    "logs_artifact": str(VENV_LOGS_PATH),
}

instance_id = venv_instance_create.get("instance_id")
if instance_id is not None:
    wait_result = wait_for_instance_running(int(instance_id), timeout_s=300, sleep_s=5.0)
    venv_instance_status["wait_result"] = {
        "ok": wait_result.get("ok"),
        "elapsed_s": wait_result.get("elapsed_s"),
        "instance_summary": wait_result.get("instance_summary"),
        "history": wait_result.get("history"),
    }

    if wait_result.get("instance"):
        inst = wait_result["instance"]
        venv_instance_status["instance_details"] = summarize_instance(inst)
        venv_instance_status["running_ok"] = bool(wait_result.get("ok"))

        access = extract_instance_access(inst)
        venv_instance_status["ssh_connection"] = access

        if access["ssh_host"] and access["ssh_port"]:
            if VENV_POST_RUNNING_GRACE_S > 0:
                print(f"[3.3.5] Dodatkowe oczekiwanie po stanie running: {VENV_POST_RUNNING_GRACE_S} s")
                time.sleep(VENV_POST_RUNNING_GRACE_S)

            ssh_ready = wait_for_ssh_ready(
                access["ssh_host"],
                int(access["ssh_port"]),
                ssh_user=VAST_SSH_USER,
                ssh_key_path=VAST_SSH_PRIVATE_KEY,
                retries=VENV_SSH_RETRIES,
                sleep_s=VENV_SSH_SLEEP_S,
            )
            venv_instance_status["ssh_ready"] = ssh_ready
            venv_instance_status["ssh_ready_ok"] = bool(ssh_ready.get("ok"))

            if not venv_instance_status["ssh_ready_ok"]:
                detail_after_timeout = get_instance_details(int(instance_id))
                venv_remote_validation["instance_detail_after_ssh_timeout"] = {
                    "response_meta": detail_after_timeout.get("response_meta"),
                    "instance_summary": detail_after_timeout.get("instance_summary"),
                }

            if venv_instance_status["ssh_ready_ok"]:
                wait_file = wait_for_remote_file(
                    access["ssh_host"],
                    int(access["ssh_port"]),
                    VENV_RESULT_REMOTE_PATH,
                    ssh_user=VAST_SSH_USER,
                    ssh_key_path=VAST_SSH_PRIVATE_KEY,
                    retries=VENV_FILE_RETRIES,
                    sleep_s=VENV_FILE_SLEEP_S,
                )
                venv_remote_validation["wait_for_remote_file"] = wait_file

                fetch_result = scp_fetch_instance_file_with_retry(
                    ssh_host=access["ssh_host"],
                    ssh_port=int(access["ssh_port"]),
                    remote_path=VENV_RESULT_REMOTE_PATH,
                    local_dir=VENV_FETCH_DIR,
                    ssh_user=VAST_SSH_USER,
                    ssh_key_path=VAST_SSH_PRIVATE_KEY,
                    retries=8,
                    sleep_s=2.0,
                )
                venv_remote_validation["fetch_result"] = {
                    "ok": fetch_result.get("ok"),
                    "attempt": fetch_result.get("attempt"),
                    "local_dir": fetch_result.get("local_dir"),
                    "local_file_path": fetch_result.get("local_file_path"),
                    "ssh_host": fetch_result.get("ssh_host"),
                    "ssh_port": fetch_result.get("ssh_port"),
                    "history": fetch_result.get("history", [])[-8:],
                }

                local_result_path = Path(fetch_result.get("local_file_path", str(VENV_RESULT_LOCAL_PATH)))

                if not fetch_result.get("ok"):
                    fallback = ssh_cat_remote_file(
                        access["ssh_host"],
                        int(access["ssh_port"]),
                        VENV_RESULT_REMOTE_PATH,
                        ssh_user=VAST_SSH_USER,
                        ssh_key_path=VAST_SSH_PRIVATE_KEY,
                    )
                    venv_remote_validation["ssh_cat_fallback"] = {
                        "ok": fallback.get("returncode") == 0,
                        "returncode": fallback.get("returncode"),
                        "stdout_preview": (fallback.get("stdout") or "")[:1500],
                        "stderr_preview": (fallback.get("stderr") or "")[:1500],
                    }
                    if fallback.get("returncode") == 0 and (fallback.get("stdout") or "").strip():
                        local_result_path.parent.mkdir(parents=True, exist_ok=True)
                        write_text(local_result_path, fallback["stdout"])

                venv_remote_validation["result_file_present"] = local_result_path.exists()

                parsed_result = read_json_file_safe(local_result_path)
                venv_remote_validation["result_json_read"] = {
                    "path": parsed_result["path"],
                    "exists": parsed_result["exists"],
                    "ok": parsed_result["ok"],
                    "error": parsed_result["error"],
                }

                if parsed_result["ok"]:
                    payload = parsed_result["json"] or {}
                    venv_remote_validation["result_json"] = payload
                    venv_remote_validation["result_json_valid"] = True

                    validation = {
                        "test_ok": payload.get("test") == "venv-lock-reconstruction",
                        "reconstruction_mode_ok": payload.get("reconstruction_mode") == "lockfile-generated-via-pip-freeze",
                        "install_mode_ok": payload.get("install_mode") == "pip-freeze-lock-without-dependency-resolution",
                        "token_ok": payload.get("token") == VENV_TEST_TOKEN,
                        "kernel_dir_ok": payload.get("expected_kernel_dir_exists") is True,
                        "kernel_json_ok": payload.get("expected_kernel_json_exists") is True,
                        "library_ok": payload.get("library_ok") is True,
                        "instance_label_ok": payload.get("instance_label") == VENV_TEST_INSTANCE_LABEL,
                        "container_image_ok": payload.get("container_image") == VENV_TEST_IMAGE,
                    }
                    validation["passed"] = all(validation.values())

                    venv_remote_validation["validation"] = validation
                    venv_remote_validation["kernel_dir_ok"] = validation["kernel_dir_ok"] and validation["kernel_json_ok"]
                    venv_remote_validation["library_ok"] = validation["library_ok"]

        logs_debug = collect_instance_logs_debug(int(instance_id), tail=200)
        venv_remote_validation["logs_debug"] = {
            "returncode": logs_debug.get("returncode"),
            "stdout_preview": (logs_debug.get("stdout") or "")[-6000:],
            "stderr_preview": (logs_debug.get("stderr") or "")[-3000:],
        }
        write_text(
            VENV_LOGS_PATH,
            (logs_debug.get("stdout") or "")
            + ("\n[stderr]\n" + logs_debug.get("stderr", "") if logs_debug.get("stderr") else ""),
        )

write_json(VENV_INSTANCE_STATUS_PATH, venv_instance_status)
write_json(VENV_REMOTE_VALIDATION_PATH, venv_remote_validation)

print(json.dumps(venv_instance_status, ensure_ascii=False, indent=2))
print("\n")
print(json.dumps(venv_remote_validation, ensure_ascii=False, indent=2))

if (venv_remote_validation.get("validation") or {}).get("passed"):
    print("\n=== WYNIK TESTU VENV: OK ===")
else:
    print("\n=== WYNIK TESTU VENV: BRAK PEŁNEGO POTWIERDZENIA ===")

# %% [markdown]
# #### 3.3.6 Sprzątanie instancji i końcowy werdykt sekcji 3.3

# %%
# 3.3.6 Destroy instancji + końcowe podsumowanie sekcji 3.3
venv_cleanup = {
    "instance_id": venv_instance_create.get("instance_id"),
    "keep_instance": VENV_TEST_KEEP_INSTANCE,
    "destroy_response": None,
    "destroy_ok": False,
    "confirmed_gone": False,
}

instance_id = venv_instance_create.get("instance_id")
if instance_id is not None and not VENV_TEST_KEEP_INSTANCE:
    destroy_result = destroy_instance_and_wait(int(instance_id), timeout_s=180, sleep_s=5.0)
    venv_cleanup["destroy_response"] = destroy_result["delete_response"]
    venv_cleanup["destroy_ok"] = bool(destroy_result["delete_response"].get("ok"))
    venv_cleanup["confirmed_gone"] = bool(destroy_result.get("confirmed_gone"))
    venv_cleanup["destroy_verification"] = {
        "elapsed_s": destroy_result.get("elapsed_s"),
        "history": destroy_result.get("history"),
        "final_detail": destroy_result.get("final_detail", {}).get("instance_summary"),
        "final_list_count": len((destroy_result.get("final_list") or {}).get("instances", [])),
    }
elif instance_id is not None and VENV_TEST_KEEP_INSTANCE:
    venv_cleanup["destroy_response"] = {
        "ok": False,
        "status_code": None,
        "json": {"success": False, "msg": "VAST_KEEP_INSTANCE=true — instancja celowo nie została usunięta."},
        "body_preview": "Tryb debugowania aktywny — brak destroy.",
    }
else:
    venv_cleanup["destroy_response"] = {
        "ok": False,
        "status_code": None,
        "json": None,
        "body_preview": "Nie było instancji do usunięcia.",
    }

lock_meta = load_json_if_exists(VENV_LOCK_META_PATH) or {}
venv_image_build = load_json_if_exists(VENV_IMAGE_BUILD_PATH) or {}
venv_validation = venv_remote_validation.get("validation") or {}

section_3_3_summary = {
    "criterion_1_api_auth_ok": venv_api_probe.get("ok") is True,
    "criterion_2_account_ssh_key_present": venv_ssh_setup.get("account_key_present") is True,
    "criterion_3_lock_created": Path(VENV_LOCK_PATH).exists() and lock_meta.get("lock_line_count", 0) > 0,
    "criterion_4_lock_mode_not_copy_venv": lock_meta.get("reconstruction_mode") == "lockfile-generated-via-pip-freeze",
    "criterion_5_install_mode_ok": lock_meta.get("install_mode") == "pip-freeze-lock-without-dependency-resolution",
    "criterion_6_image_built": venv_image_build.get("build_ok") is True,
    "criterion_7_image_pushed": venv_image_build.get("push_ok") is True,
    "criterion_8_offer_found": venv_offer_search.get("offers_found_total", 0) > 0,
    "criterion_9_instance_created": venv_instance_create.get("create_ok") is True,
    "criterion_10_instance_running": venv_instance_status.get("running_ok") is True,
    "criterion_11_ssh_ready": venv_instance_status.get("ssh_ready_ok") is True,
    "criterion_12_result_file_present": venv_remote_validation.get("result_file_present") is True,
    "criterion_13_result_json_valid": venv_remote_validation.get("result_json_valid") is True,
    "criterion_14_kernel_dir_present": venv_remote_validation.get("kernel_dir_ok") is True,
    "criterion_15_library_test_ok": venv_remote_validation.get("library_ok") is True,
    "criterion_16_remote_validation_passed": venv_validation.get("passed") is True,
    "criterion_17_instance_destroyed": venv_cleanup.get("destroy_ok") is True,
    "criterion_18_instance_absent_after_destroy": venv_cleanup.get("confirmed_gone") is True,
    "criterion_19_no_debug_keep_instance": VENV_TEST_KEEP_INSTANCE is False,
    "artifacts": {
        "config": str(VENV_CFG_PATH),
        "lock": str(VENV_LOCK_PATH),
        "lock_meta": str(VENV_LOCK_META_PATH),
        "image_build": str(VENV_IMAGE_BUILD_PATH),
        "ssh_setup": str(VENV_SSH_SETUP_PATH),
        "offer_search": str(VENV_OFFER_SEARCH_PATH),
        "instance_create": str(VENV_INSTANCE_CREATE_PATH),
        "instance_status": str(VENV_INSTANCE_STATUS_PATH),
        "remote_validation": str(VENV_REMOTE_VALIDATION_PATH),
        "cleanup": str(VENV_CLEANUP_PATH),
        "result_json": str(VENV_RESULT_LOCAL_PATH),
        "logs_debug": str(VENV_LOGS_PATH),
        "cli_helper": str(VENV_CLI_HELPER_PATH),
    },
}

section_3_3_summary["passed"] = all([
    section_3_3_summary["criterion_1_api_auth_ok"],
    section_3_3_summary["criterion_2_account_ssh_key_present"],
    section_3_3_summary["criterion_3_lock_created"],
    section_3_3_summary["criterion_4_lock_mode_not_copy_venv"],
    section_3_3_summary["criterion_5_install_mode_ok"],
    section_3_3_summary["criterion_6_image_built"],
    section_3_3_summary["criterion_7_image_pushed"],
    section_3_3_summary["criterion_8_offer_found"],
    section_3_3_summary["criterion_9_instance_created"],
    section_3_3_summary["criterion_10_instance_running"],
    section_3_3_summary["criterion_11_ssh_ready"],
    section_3_3_summary["criterion_12_result_file_present"],
    section_3_3_summary["criterion_13_result_json_valid"],
    section_3_3_summary["criterion_14_kernel_dir_present"],
    section_3_3_summary["criterion_15_library_test_ok"],
    section_3_3_summary["criterion_16_remote_validation_passed"],
    section_3_3_summary["criterion_17_instance_destroyed"],
    section_3_3_summary["criterion_18_instance_absent_after_destroy"],
    section_3_3_summary["criterion_19_no_debug_keep_instance"],
])

write_json(VENV_CLEANUP_PATH, venv_cleanup)
write_json(VENV_SUMMARY_PATH, section_3_3_summary)

print(json.dumps(venv_cleanup, ensure_ascii=False, indent=2))
print("\n")
print(json.dumps(section_3_3_summary, ensure_ascii=False, indent=2))

if section_3_3_summary["passed"]:
    print("\n=== WYNIK 3.3: ZALICZONE ===")
else:
    print("\n=== WYNIK 3.3: NIEZALICZONE ===")

# %% [markdown]
# **Interpretacja oczekiwanego wyniku sekcji 3.3**
# 
# Po poprawnym wykonaniu wszystkich komórek sekcji 3.3 w pliku `section_3_3_summary.json` pole `passed` powinno mieć wartość `true`. Oznacza to, że:
# - kontener nie dostał gotowej kopii `.venv`, tylko odtworzył środowisko z locka wygenerowanego przez `pip freeze`,
# - w odtworzonym `.venv` istnieje katalog kernela `python3`,
# - udało się wykonać prostą operację na bibliotece zrekonstruowanej z locka,
# - wynik JSON został pobrany lokalnie,
# - a instancja Vast.ai została usunięta po zakończeniu testu.
# 
# Jeżeli `passed == false`, diagnostykę należy rozpocząć od plików:
# `section_3_3_requirements_lock_meta.json`,
# `section_3_3_venv_image_build.json`,
# `section_3_3_venv_remote_validation.json`
# oraz `section_3_3_venv_logs.txt`.

# %% [markdown]
# ### 3.4. - kontener tworzący i testujący indeks bm25

# %% [markdown]
# #### 3.4.1 Cel sekcji, założenia i sposób weryfikacji
# 
# W tej sekcji przygotowujemy kontener Docker uruchamiany na instancji GPU Vast.ai, który:
# - pobiera z MinIO komplet wejść potrzebnych do testu BM25/KILT,
# - buduje indeks Lucene BM25 na `passages.jsonl`,
# - uruchamia retrieval dla splitu `test.jsonl` analogicznie jak w `notebook_1`,
# - zapisuje predykcje, metryki i artefakty indeksu z powrotem do MinIO,
# - zwraca lokalny artefakt JSON potwierdzający przebieg całego pipeline'u.
# 
# Zakładany przepływ:
# 1. notebook lokalnie wybiera bundle datasetu (`dataset_ks_<MB>MB__tasks_<pct>pct`),
# 2. wymagane pliki wejściowe są synchronizowane do MinIO,
# 3. budowany i publikowany jest obraz `rag-bm25`,
# 4. instancja Vast.ai uruchamia kontener, który pobiera wejścia z MinIO i wykonuje cały pipeline BM25,
# 5. wynik lokalny oraz wyniki w MinIO są walidowane,
# 6. instancja zostaje zniszczona po teście.
# 
# Kryterium zaliczenia sekcji 3.4:
# - wejścia zostały przesłane do MinIO,
# - kontener pobrał je z MinIO i zbudował indeks BM25,
# - powstały pliki `bm25.test.jsonl` oraz `bm25.test.metrics.txt`/`json`,
# - artefakty zostały zapisane z powrotem do MinIO,
# - lokalny plik wynikowy JSON potwierdza sukces,
# - instancja Vast.ai została usunięta po zakończeniu testu.

# %%
# %%
# 3.4.2 Parametry sekcji 3.4 + synchronizacja wejść do MinIO + budowa obrazu Dockera
import uuid
import re
import collections
from boto3.s3.transfer import TransferConfig

BM25_SECTION_DIR = VAST_DIR / "section_3_4_bm25"
BM25_SECTION_DIR.mkdir(parents=True, exist_ok=True)

BM25_TEST_DISK_GB = env_int("VAST_SECTION_3_4_DISK_GB", int(CONFIG["vast"]["disk_gb"]))
BM25_TEST_KEEP_INSTANCE = env_str("VAST_KEEP_INSTANCE", "false").strip().lower() in {"1", "true", "yes", "y"}
BM25_TEST_INSTANCE_LABEL = env_str(
    "VAST_INSTANCE_LABEL_3_4",
    f"{CONFIG['vast']['instance_label']}-bm25-kilt",
)
BM25_TEST_TOKEN = env_str("VAST_BM25_TEST_TOKEN", f"BM25_OK_{uuid.uuid4().hex[:12]}")

BM25_RESULT_REMOTE_PATH = env_str("VAST_BM25_RESULT_REMOTE_PATH", "/workspace/bm25_probe_result.json")
BM25_STATUS_REMOTE_PATH = env_str("VAST_BM25_STATUS_REMOTE_PATH", "/workspace/bm25_probe_status.txt")
BM25_FETCH_DIR = ARTIFACTS_DIR / "bm25_fetch"
BM25_FETCH_DIR.mkdir(parents=True, exist_ok=True)
BM25_RESULT_LOCAL_PATH = BM25_FETCH_DIR / Path(BM25_RESULT_REMOTE_PATH).name

BM25_LOGS_PATH = ARTIFACTS_DIR / "bm25_instance_logs.txt"
BM25_CFG_PATH = ARTIFACTS_DIR / "section_3_4_bm25_config.json"
BM25_INPUT_SYNC_PATH = ARTIFACTS_DIR / "section_3_4_bm25_input_sync.json"
BM25_IMAGE_BUILD_PATH = ARTIFACTS_DIR / "section_3_4_bm25_image_build.json"
BM25_SSH_SETUP_PATH = ARTIFACTS_DIR / "section_3_4_bm25_ssh_setup.json"
BM25_OFFER_SEARCH_PATH = ARTIFACTS_DIR / "section_3_4_bm25_offer_search.json"
BM25_INSTANCE_CREATE_PATH = ARTIFACTS_DIR / "section_3_4_bm25_instance_create.json"
BM25_INSTANCE_STATUS_PATH = ARTIFACTS_DIR / "section_3_4_bm25_instance_status.json"
BM25_REMOTE_VALIDATION_PATH = ARTIFACTS_DIR / "section_3_4_bm25_remote_validation.json"
BM25_CLEANUP_PATH = ARTIFACTS_DIR / "section_3_4_bm25_cleanup.json"
BM25_SUMMARY_PATH = ARTIFACTS_DIR / "section_3_4_summary.json"
BM25_CLI_HELPER_PATH = SCRIPTS_DIR / "section_3_4_bm25_manual_cli.sh"

VAST_SSH_USER = env_str("VAST_SSH_USER", CONFIG["vast"]["ssh_user"])

VAST_BASE_SEARCH_BODY_3_4 = {
    "limit": env_int("VAST_SEARCH_LIMIT_PER_TYPE", int(CONFIG["vast"]["search_limit_per_type"])),
    "rentable": {"eq": True},
    "rented": {"eq": False},
    "verified": {"eq": True},
    "num_gpus": {"eq": 1},
    "direct_port_count": {"gte": 1},
}
min_reliability_3_4 = env_float("VAST_RELIABILITY_MIN", float(CONFIG["vast"]["min_reliability"]))
min_gpu_ram_gb_3_4 = env_float("VAST_MIN_GPU_RAM_GB", float(CONFIG["vast"]["min_gpu_ram_gb"]))
if min_reliability_3_4 > 0:
    VAST_BASE_SEARCH_BODY_3_4["reliability"] = {"gte": min_reliability_3_4}
if min_gpu_ram_gb_3_4 > 0:
    VAST_BASE_SEARCH_BODY_3_4["gpu_ram"] = {"gte": min_gpu_ram_gb_3_4}

VAST_SEARCH_BODIES_3_4 = {
    market_type: dict(VAST_BASE_SEARCH_BODY_3_4, type=market_type)
    for market_type in VAST_SEARCH_TYPES
}


def pct_tag(value: float) -> str:
    return str(value).rstrip("0").rstrip(".").replace(".", "p")


def find_bm25_bundle_dir(project_root: Path, ks_size_mb: int, preferred_pct: float) -> Path:
    preferred = project_root / f"dataset_ks_{ks_size_mb}MB__tasks_{pct_tag(float(preferred_pct))}pct"
    if preferred.is_dir() and (preferred / "passages.jsonl").exists() and (preferred / "test.jsonl").exists():
        return preferred

    candidates = []
    for p in sorted(project_root.glob(f"dataset_ks_{ks_size_mb}MB__tasks_*pct")):
        if not p.is_dir():
            continue
        if not (p / "passages.jsonl").exists():
            continue
        if not (p / "test.jsonl").exists():
            continue
        candidates.append(p)

    if not candidates:
        raise FileNotFoundError(
            f"Nie znaleziono bundla dataset_ks_{ks_size_mb}MB__tasks_*pct z passages.jsonl i test.jsonl. "
            "Najpierw wygeneruj bundle w notebook_1."
        )
    return candidates[0]


if "detect_dockerhub_username" not in globals():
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

if "split_repo_tag" not in globals():
    def split_repo_tag(image_ref: str) -> tuple[str, str]:
        image_ref = str(image_ref).strip()
        if ":" in image_ref and "/" in image_ref.rsplit(":", 1)[0]:
            repo, tag = image_ref.rsplit(":", 1)
            return repo, tag
        if ":" in image_ref and image_ref.count(":") == 1 and "/" not in image_ref.split(":")[1]:
            repo, tag = image_ref.rsplit(":", 1)
            return repo, tag
        return image_ref, "latest"

if "mask_many" not in globals():
    def mask_many(text: str, secrets: List[str]) -> str:
        out = str(text)
        for secret in secrets:
            if secret:
                out = out.replace(secret, mask_secret(secret, keep_start=4, keep_end=3))
        return out


def ensure_minio_bucket_local(client, bucket_name: str) -> None:
    try:
        client.head_bucket(Bucket=bucket_name)
        return
    except Exception:
        pass
    client.create_bucket(Bucket=bucket_name)


def s3_head_size_or_none(client, bucket: str, key: str) -> Optional[int]:
    try:
        resp = client.head_object(Bucket=bucket, Key=key)
        return int(resp.get("ContentLength"))
    except Exception:
        return None


def s3_upload_file_if_needed(client, bucket: str, key: str, local_path: Path, config: TransferConfig) -> Dict[str, Any]:
    local_path = Path(local_path)
    local_size = local_path.stat().st_size
    remote_size = s3_head_size_or_none(client, bucket, key)
    if remote_size == local_size:
        return {
            "bucket": bucket,
            "key": key,
            "local_path": str(local_path),
            "local_size": local_size,
            "remote_size_before": remote_size,
            "uploaded": False,
            "skipped": True,
        }

    client.upload_file(str(local_path), bucket, key, Config=config)
    remote_size_after = s3_head_size_or_none(client, bucket, key)
    return {
        "bucket": bucket,
        "key": key,
        "local_path": str(local_path),
        "local_size": local_size,
        "remote_size_before": remote_size,
        "remote_size_after": remote_size_after,
        "uploaded": True,
        "skipped": False,
    }


def build_bm25_probe_onstart_cmd(
    *,
    endpoint_url: str,
    access_key: str,
    secret_key: str,
    bucket_name: str,
    input_passages_key: str,
    input_test_key: str,
    input_stats_key: str,
    output_prefix: str,
    token: str,
    result_path: str,
    status_path: str,
    k1: float,
    b: float,
    topk_pages: int,
    topk_passages: int,
    index_threads: int,
    jvm_xmx_gb: int,
) -> str:
    exports = {
        "MINIO_ENDPOINT_URL": endpoint_url,
        "MINIO_ACCESS_KEY": access_key,
        "MINIO_SECRET_KEY": secret_key,
        "BM25_BUCKET": bucket_name,
        "BM25_INPUT_PASSAGES_KEY": input_passages_key,
        "BM25_INPUT_TEST_KEY": input_test_key,
        "BM25_INPUT_STATS_KEY": input_stats_key,
        "BM25_OUTPUT_PREFIX": output_prefix,
        "BM25_TOKEN": token,
        "BM25_RESULT_PATH": result_path,
        "BM25_STATUS_PATH": status_path,
        "BM25_K1": str(k1),
        "BM25_B": str(b),
        "BM25_TOPK_PAGES": str(topk_pages),
        "BM25_TOPK_PASSAGES": str(topk_passages),
        "BM25_INDEX_THREADS": str(index_threads),
        "BM25_JVM_XMX_GB": str(jvm_xmx_gb),
    }
    lines = [
        "set -euo pipefail",
        "mkdir -p /workspace",
    ]
    for key, value in exports.items():
        lines.append(f"export {key}={shlex.quote(str(value))}")
    lines.extend([
        "python3 /opt/rag/bm25_minio_runner.py",
        f"test -f {shlex.quote(result_path)} || (echo '[3.4] Brak pliku wynikowego' >&2; exit 21)",
        f"test -f {shlex.quote(status_path)} || printf 'ERROR\n' > {shlex.quote(status_path)}",
        "sync",
    ])
    return "bash -lc " + shlex.quote("\n".join(lines))


docker_username = detect_dockerhub_username()
BM25_IMAGE_LOCAL = env_str(
    "DOCKER_IMAGE_BM25",
    CONFIG["docker"]["images"].get("bm25") or "rag-bm25:latest",
)
configured_remote = env_str(
    "DOCKER_IMAGE_BM25_REMOTE",
    CONFIG["docker"]["remote_images"].get("bm25") or "",
).strip()
local_repo, local_tag = split_repo_tag(BM25_IMAGE_LOCAL)
local_repo_name = local_repo.split("/")[-1]
if configured_remote:
    BM25_TEST_IMAGE = configured_remote
elif docker_username:
    BM25_TEST_IMAGE = f"{docker_username}/{local_repo_name}:{local_tag}"
else:
    raise RuntimeError(
        "Nie udało się wyznaczyć zdalnego obrazu dla 3.4. "
        "Ustaw DOCKER_IMAGE_BM25_REMOTE albo DOCKERHUB_USERNAME / DOCKER_IMAGE_NAMESPACE."
    )
CONFIG["docker"]["remote_images"]["bm25"] = BM25_TEST_IMAGE
os.environ["DOCKER_IMAGE_BM25_REMOTE"] = BM25_TEST_IMAGE
upsert_env_values(PROJECT_DOTENV_PATH, {"DOCKER_IMAGE_BM25_REMOTE": BM25_TEST_IMAGE})

BM25_BUNDLE_DIR = find_bm25_bundle_dir(
    PROJECT_ROOT,
    int(CONFIG["bm25"]["bundle_ks_size_mb"]),
    float(CONFIG["bm25"]["bundle_tasks_pct"]),
)
BM25_INPUT_PASSAGES_LOCAL = BM25_BUNDLE_DIR / "passages.jsonl"
BM25_INPUT_TEST_LOCAL = BM25_BUNDLE_DIR / "test.jsonl"
BM25_INPUT_STATS_LOCAL = BM25_BUNDLE_DIR / "statistics.json"

BM25_INPUT_PREFIX = env_str(
    "VAST_SECTION_3_4_MINIO_INPUT_PREFIX",
    f"section_3_4/bm25/input/{BM25_BUNDLE_DIR.name}",
).strip().strip("/")
BM25_OUTPUT_PREFIX = env_str(
    "VAST_SECTION_3_4_MINIO_OUTPUT_PREFIX",
    f"section_3_4/bm25/output/{BM25_BUNDLE_DIR.name}/{BM25_TEST_TOKEN}",
).strip().strip("/")

BM25_INPUT_PASSAGES_KEY = f"{BM25_INPUT_PREFIX}/passages.jsonl"
BM25_INPUT_TEST_KEY = f"{BM25_INPUT_PREFIX}/test.jsonl"
BM25_INPUT_STATS_KEY = f"{BM25_INPUT_PREFIX}/statistics.json"
BM25_INPUT_MANIFEST_KEY = f"{BM25_INPUT_PREFIX}/input_manifest.json"

BM25_INDEX_THREADS = env_int("VAST_SECTION_3_4_INDEX_THREADS", 4)
BM25_JVM_XMX_GB = env_int("VAST_SECTION_3_4_JVM_XMX_GB", 8)
BM25_TOPK_PAGES = env_int("BM25_TOPK_PAGES", int(CONFIG["bm25"]["topk_pages"]))
BM25_TOPK_PASSAGES = env_int("BM25_TOPK_PASSAGES", int(CONFIG["bm25"]["topk_passages"]))
BM25_K1 = env_float("VAST_SECTION_3_4_BM25_K1", 0.9)
BM25_B = env_float("VAST_SECTION_3_4_BM25_B", 0.4)

bm25_dockerfile_text = textwrap.dedent("""\
FROM python:3.10-slim-bookworm

ENV DEBIAN_FRONTEND=noninteractive
ENV PIP_DISABLE_PIP_VERSION_CHECK=1
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    openjdk-17-jre-headless \
    ca-certificates \
    curl \
    git \
    rsync \
    openssh-client \
    openssh-server \
    tini \
    && rm -rf /var/lib/apt/lists/*

ENV JAVA_HOME=/usr/lib/jvm/java-17-openjdk-amd64
ENV PATH="$JAVA_HOME/bin:$PATH"

RUN python -m pip install --no-cache-dir --upgrade pip && \
    python -m pip install --no-cache-dir \
        boto3 \
        orjson \
        pandas \
        pyserini \
        requests \
        tqdm && \
    (python -m pip install --no-cache-dir kilt || true)

WORKDIR /opt/rag
COPY bm25_minio_runner.py /opt/rag/bm25_minio_runner.py
RUN chmod 755 /opt/rag/bm25_minio_runner.py && mkdir -p /workspace

CMD ["bash", "-lc", "sleep infinity"]
""")

bm25_runner_script = textwrap.dedent("""\
#!/usr/bin/env python3
import ast
import collections
import json
import os
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Dict, List, Optional

import boto3
from boto3.s3.transfer import TransferConfig


def env(name: str, default: str = "") -> str:
    return os.environ.get(name, default).strip()


def safe_int(value: Any, default: int) -> int:
    try:
        return int(value)
    except Exception:
        return int(default)


def safe_float(value: Any, default: float) -> float:
    try:
        return float(value)
    except Exception:
        return float(default)


def count_lines(path: Path) -> int:
    with open(path, "rb") as f:
        return sum(1 for line in f if line.strip())


def json_loads_bytes(b: bytes):
    try:
        import orjson  # type: ignore
        return orjson.loads(b)
    except Exception:
        return json.loads(b.decode("utf-8", errors="replace"))


def json_dumps_text(obj: Any) -> str:
    try:
        import orjson  # type: ignore
        return orjson.dumps(obj).decode("utf-8")
    except Exception:
        return json.dumps(obj, ensure_ascii=False)


def unique_in_order(items: List[str]) -> List[str]:
    seen = set()
    out = []
    for x in items:
        if x in seen:
            continue
        seen.add(x)
        out.append(x)
    return out


def wid_from_docid(docid: str) -> str:
    return docid.split("_", 1)[0] if "_" in docid else docid


def extract_gold_wids(ex: Dict[str, Any]) -> set[str]:
    gold = set()
    for out in ex.get("output") or []:
        if not isinstance(out, dict):
            continue
        for p in out.get("provenance") or []:
            if not isinstance(p, dict):
                continue
            wid = p.get("wikipedia_id")
            if wid is None:
                continue
            gold.add(str(wid))
    return gold


def eval_retrieval(pred_path: Path, gold_path: Path, ks=(1, 20, 100)) -> Dict[str, float]:
    gold_by_id: Dict[str, set[str]] = {}
    with open(gold_path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            ex = json.loads(line)
            qid = str(ex.get("id", "")).strip()
            if qid:
                gold_by_id[qid] = extract_gold_wids(ex)

    preds = []
    with open(pred_path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if line:
                preds.append(json.loads(line))

    n = len(preds)
    out: Dict[str, float] = {}
    rprec_sum = 0.0
    for k in ks:
        prec_sum = 0.0
        rec_sum = 0.0
        succ = 0
        for pr in preds:
            qid = str(pr.get("id", "")).strip()
            gold = gold_by_id.get(qid, set())
            prov = (pr.get("output") or [{}])[0].get("provenance") or []
            ranked = [str(p.get("wikipedia_id")) for p in prov if isinstance(p, dict)]
            topk = ranked[:k]
            hits = sum(1 for x in topk if x in gold)
            prec_sum += hits / k
            rec_sum += (hits / len(gold)) if gold else 0.0
            if hits > 0:
                succ += 1
        out[f"precision@{k}"] = prec_sum / n if n else 0.0
        out[f"recall@{k}"] = rec_sum / n if n else 0.0
        out[f"success_rate@{k}"] = succ / n if n else 0.0

    for pr in preds:
        qid = str(pr.get("id", "")).strip()
        gold = gold_by_id.get(qid, set())
        R = max(1, len(gold))
        prov = (pr.get("output") or [{}])[0].get("provenance") or []
        ranked = [str(p.get("wikipedia_id")) for p in prov if isinstance(p, dict)]
        topR = ranked[:R]
        hits = sum(1 for x in topR if x in gold)
        rprec_sum += hits / R
    out["Rprec"] = rprec_sum / n if n else 0.0
    return out


def ordered_metrics_repr(metrics: Dict[str, float]) -> str:
    order = [
        "Rprec",
        "precision@1",
        "precision@20",
        "recall@20",
        "success_rate@20",
        "precision@100",
        "recall@100",
        "success_rate@100",
    ]
    od = collections.OrderedDict()
    for key in order:
        if key in metrics:
            od[key] = metrics[key]
    for key, value in metrics.items():
        if key not in od:
            od[key] = value
    return repr(od)


def maybe_external_kilt_eval(pred_path: Path, gold_path: Path) -> Dict[str, Any]:
    cmd = [sys.executable, "-m", "kilt.eval_retrieval", str(pred_path), str(gold_path), "--ks", "1,20,100"]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    payload: Dict[str, Any] = {
        "returncode": proc.returncode,
        "stdout": proc.stdout,
        "stderr": proc.stderr,
        "metrics": None,
    }
    if proc.returncode == 0:
        text = (proc.stdout or "").strip()
        try:
            if text.startswith("OrderedDict(") and text.endswith(")"):
                inner = text[len("OrderedDict("):-1]
                parsed = ast.literal_eval(inner)
                payload["metrics"] = dict(parsed)
            elif text.startswith("{"):
                payload["metrics"] = json.loads(text)
        except Exception:
            payload["metrics"] = None
    return payload


def run_cmd(cmd: List[str], *, cwd: Optional[Path] = None, env_extra: Optional[Dict[str, str]] = None) -> Dict[str, Any]:
    env_full = os.environ.copy()
    if env_extra:
        env_full.update({str(k): str(v) for k, v in env_extra.items()})
    print("$", " ".join(str(x) for x in cmd), flush=True)
    proc = subprocess.run(cmd, cwd=str(cwd) if cwd else None, env=env_full, capture_output=True, text=True)
    if proc.stdout:
        print(proc.stdout, flush=True)
    if proc.stderr:
        print(proc.stderr, file=sys.stderr, flush=True)
    return {
        "returncode": proc.returncode,
        "stdout": proc.stdout,
        "stderr": proc.stderr,
    }


def ensure_contents(in_path: Path, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(in_path, "rb") as fin, open(out_path, "w", encoding="utf-8", buffering=8 * 1024 * 1024) as fout:
        for raw in fin:
            if not raw.strip():
                continue
            obj = json_loads_bytes(raw)
            if "contents" not in obj or not isinstance(obj.get("contents"), str) or not obj.get("contents"):
                title = str(obj.get("title") or obj.get("wikipedia_title") or "").strip()
                text = str(obj.get("text") or "").strip()
                obj["contents"] = (title + "\n" + text).strip() if title else text
                if "title" not in obj:
                    obj["title"] = title
            fout.write(json_dumps_text(obj) + "\n")


def s3_client(endpoint_url: str, access_key: str, secret_key: str):
    return boto3.client(
        "s3",
        endpoint_url=endpoint_url,
        aws_access_key_id=access_key,
        aws_secret_access_key=secret_key,
        region_name="us-east-1",
    )


def download_file(client, bucket: str, key: str, local_path: Path) -> Dict[str, Any]:
    local_path = Path(local_path)
    local_path.parent.mkdir(parents=True, exist_ok=True)
    client.download_file(bucket, key, str(local_path))
    return {
        "bucket": bucket,
        "key": key,
        "local_path": str(local_path),
        "size_bytes": local_path.stat().st_size,
    }


def upload_file(client, bucket: str, key: str, local_path: Path, transfer_cfg: TransferConfig) -> Dict[str, Any]:
    local_path = Path(local_path)
    client.upload_file(str(local_path), bucket, key, Config=transfer_cfg)
    return {
        "bucket": bucket,
        "key": key,
        "local_path": str(local_path),
        "size_bytes": local_path.stat().st_size,
    }


def upload_dir(client, bucket: str, local_dir: Path, prefix: str, transfer_cfg: TransferConfig) -> List[Dict[str, Any]]:
    local_dir = Path(local_dir)
    uploads = []
    for path in sorted(local_dir.rglob("*")):
        if path.is_file():
            rel = path.relative_to(local_dir).as_posix()
            key = prefix.rstrip("/") + "/" + rel
            uploads.append(upload_file(client, bucket, key, path, transfer_cfg))
    return uploads


def main() -> None:
    endpoint_url = env("MINIO_ENDPOINT_URL")
    access_key = env("MINIO_ACCESS_KEY")
    secret_key = env("MINIO_SECRET_KEY")
    bucket = env("BM25_BUCKET")
    input_passages_key = env("BM25_INPUT_PASSAGES_KEY")
    input_test_key = env("BM25_INPUT_TEST_KEY")
    input_stats_key = env("BM25_INPUT_STATS_KEY")
    output_prefix = env("BM25_OUTPUT_PREFIX")
    token = env("BM25_TOKEN")
    result_path = Path(env("BM25_RESULT_PATH", "/workspace/bm25_probe_result.json"))
    status_path = Path(env("BM25_STATUS_PATH", "/workspace/bm25_probe_status.txt"))
    bm25_k1 = safe_float(env("BM25_K1", "0.9"), 0.9)
    bm25_b = safe_float(env("BM25_B", "0.4"), 0.4)
    topk_pages = safe_int(env("BM25_TOPK_PAGES", "100"), 100)
    topk_passages = safe_int(env("BM25_TOPK_PASSAGES", "1000"), 1000)
    index_threads = safe_int(env("BM25_INDEX_THREADS", "4"), 4)
    jvm_xmx_gb = safe_int(env("BM25_JVM_XMX_GB", "8"), 8)

    started = time.time()
    result: Dict[str, Any] = {
        "test": "bm25-kilt-minio",
        "ok": False,
        "token": token,
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "params": {
            "k1": bm25_k1,
            "b": bm25_b,
            "topk_pages": topk_pages,
            "topk_passages": topk_passages,
            "index_threads": index_threads,
            "jvm_xmx_gb": jvm_xmx_gb,
        },
        "inputs": {
            "bucket": bucket,
            "passages_key": input_passages_key,
            "test_key": input_test_key,
            "stats_key": input_stats_key,
            "output_prefix": output_prefix,
        },
        "downloads": {},
        "index": {},
        "retrieval": {},
        "uploads": {},
        "validation": {},
        "error": None,
    }

    workdir = Path("/workspace/bm25_run")
    input_dir = workdir / "input"
    pred_dir = workdir / "predictions"
    collection_dir = workdir / "_lucene_collection"
    bm25_dir = workdir / "bm25"
    index_dir = bm25_dir / "lucene.psgs_w100"
    input_dir.mkdir(parents=True, exist_ok=True)
    pred_dir.mkdir(parents=True, exist_ok=True)
    collection_dir.mkdir(parents=True, exist_ok=True)
    bm25_dir.mkdir(parents=True, exist_ok=True)
    status_path.parent.mkdir(parents=True, exist_ok=True)
    result_path.parent.mkdir(parents=True, exist_ok=True)
    status_path.write_text("RUNNING\n", encoding="utf-8")

    transfer_cfg = TransferConfig(
        multipart_threshold=64 * 1024 * 1024,
        multipart_chunksize=64 * 1024 * 1024,
        max_concurrency=4,
        use_threads=True,
    )

    client = s3_client(endpoint_url, access_key, secret_key)

    passages_local = input_dir / "passages.jsonl"
    test_local = input_dir / "test.jsonl"
    stats_local = input_dir / "statistics.json"
    try:
        result["downloads"]["passages"] = download_file(client, bucket, input_passages_key, passages_local)
        result["downloads"]["test"] = download_file(client, bucket, input_test_key, test_local)
        result["downloads"]["statistics"] = download_file(client, bucket, input_stats_key, stats_local)

        passages_for_index = collection_dir / "passages.jsonl"
        ensure_contents(passages_local, passages_for_index)

        index_cmd = [
            sys.executable, "-m", "pyserini.index.lucene",
            "--collection", "JsonCollection",
            "--input", str(collection_dir),
            "--index", str(index_dir),
            "--generator", "DefaultLuceneDocumentGenerator",
            "--threads", str(index_threads),
            "--storePositions",
            "--storeDocvectors",
            "--storeRaw",
        ]
        index_run = run_cmd(
            index_cmd,
            cwd=workdir,
            env_extra={"JAVA_TOOL_OPTIONS": f"-Xms1g -Xmx{jvm_xmx_gb}g"},
        )
        if index_run["returncode"] != 0:
            raise RuntimeError("Budowa indeksu Lucene zakończyła się błędem.")
        if not index_dir.exists() or not any(p.name.startswith("segments_") for p in index_dir.iterdir()):
            raise RuntimeError("Po indeksowaniu nie znaleziono poprawnego indeksu Lucene.")

        result["index"] = {
            "index_dir": str(index_dir),
            "files": sorted(p.name for p in index_dir.iterdir()),
            "segments_present": any(p.name.startswith("segments_") for p in index_dir.iterdir()),
        }

        from pyserini.search.lucene import LuceneSearcher

        pred_path = pred_dir / "bm25.test.jsonl"
        metrics_path = workdir / "bm25.test.metrics.txt"
        metrics_json_path = workdir / "bm25.test.metrics.json"

        searcher = LuceneSearcher(str(index_dir))
        searcher.set_bm25(k1=bm25_k1, b=bm25_b)

        total_q = count_lines(test_local)
        with open(test_local, "r", encoding="utf-8", errors="replace") as fin, open(pred_path, "w", encoding="utf-8") as fout:
            for line in fin:
                line = line.strip()
                if not line:
                    continue
                ex = json.loads(line)
                qid = ex.get("id")
                query = ex.get("input", "") or ""
                hits = searcher.search(query, k=topk_passages)
                wids = unique_in_order([wid_from_docid(h.docid) for h in hits])[:topk_pages]
                pred = {
                    "id": qid,
                    "input": query,
                    "output": [{
                        "answer": "",
                        "provenance": [{"wikipedia_id": str(w), "title": ""} for w in wids],
                    }],
                }
                fout.write(json.dumps(pred, ensure_ascii=False) + "\n")

        metrics_py = eval_retrieval(pred_path, test_local, ks=(1, 20, 100))
        metrics_external = maybe_external_kilt_eval(pred_path, test_local)
        metrics_for_txt = metrics_external.get("metrics") or metrics_py
        metrics_path.write_text(ordered_metrics_repr(metrics_for_txt) + "\n", encoding="utf-8")
        metrics_json_path.write_text(
            json.dumps(
                {
                    "python_eval": metrics_py,
                    "external_eval": metrics_external,
                    "metrics_for_txt": metrics_for_txt,
                    "questions": total_q,
                },
                ensure_ascii=False,
                indent=2,
            ) + "\n",
            encoding="utf-8",
        )

        result["retrieval"] = {
            "questions": total_q,
            "predictions_path": str(pred_path),
            "metrics_path": str(metrics_path),
            "metrics_json_path": str(metrics_json_path),
            "metrics_python": metrics_py,
            "metrics_external": {
                "returncode": metrics_external.get("returncode"),
                "metrics": metrics_external.get("metrics"),
            },
        }

        uploads: Dict[str, Any] = {}
        uploads["predictions"] = upload_file(
            client,
            bucket,
            output_prefix.rstrip("/") + "/predictions/bm25.test.jsonl",
            pred_path,
            transfer_cfg,
        )
        uploads["metrics_txt"] = upload_file(
            client,
            bucket,
            output_prefix.rstrip("/") + "/bm25.test.metrics.txt",
            metrics_path,
            transfer_cfg,
        )
        uploads["metrics_json"] = upload_file(
            client,
            bucket,
            output_prefix.rstrip("/") + "/bm25.test.metrics.json",
            metrics_json_path,
            transfer_cfg,
        )
        uploads["index_files"] = upload_dir(
            client,
            bucket,
            index_dir,
            output_prefix.rstrip("/") + "/bm25/lucene.psgs_w100",
            transfer_cfg,
        )
        result["uploads"] = uploads

        validation = {
            "downloads_ok": all(bool(x) for x in result["downloads"].values()),
            "index_created": bool(result["index"].get("segments_present")),
            "predictions_written": pred_path.exists() and pred_path.stat().st_size > 0,
            "metrics_written": metrics_path.exists() and metrics_json_path.exists(),
            "outputs_uploaded": bool(uploads.get("predictions")) and bool(uploads.get("metrics_txt")) and len(uploads.get("index_files") or []) > 0,
        }
        result["validation"] = validation
        result["ok"] = all(validation.values())
    except Exception:
        result["error"] = traceback.format_exc()
        result["ok"] = False
    finally:
        result["elapsed_s"] = round(time.time() - started, 2)
        result_text = json.dumps(result, ensure_ascii=False, indent=2) + "\n"
        result_path.write_text(result_text, encoding="utf-8")
        status_path.write_text("OK\n" if result.get("ok") else "ERROR\n", encoding="utf-8")
        try:
            final_client = s3_client(endpoint_url, access_key, secret_key)
            final_client.upload_file(str(result_path), bucket, output_prefix.rstrip("/") + "/bm25_probe_result.json")
            final_client.upload_file(str(status_path), bucket, output_prefix.rstrip("/") + "/bm25_probe_status.txt")
        except Exception:
            pass

    if not result.get("ok"):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
""")

write_text(DOCKER_BM25_DIR / "Dockerfile", bm25_dockerfile_text)
write_text(DOCKER_BM25_DIR / "bm25_minio_runner.py", bm25_runner_script)
make_executable(DOCKER_BM25_DIR / "bm25_minio_runner.py")

# Synchronizacja wejść do MinIO (lokalny host -> lokalne MinIO)
import boto3
local_s3 = boto3.client(
    "s3",
    endpoint_url=CONFIG["minio"]["api_url_local"],
    aws_access_key_id=CONFIG["minio"]["access_key"],
    aws_secret_access_key=CONFIG["minio"]["secret_key"],
    region_name="us-east-1",
)
ensure_minio_bucket_local(local_s3, CONFIG["minio"]["bucket"])
transfer_cfg_local = TransferConfig(
    multipart_threshold=64 * 1024 * 1024,
    multipart_chunksize=64 * 1024 * 1024,
    max_concurrency=4,
    use_threads=True,
)

bm25_input_manifest = {
    "bundle_dir": str(BM25_BUNDLE_DIR),
    "bundle_name": BM25_BUNDLE_DIR.name,
    "paths": {
        "passages": str(BM25_INPUT_PASSAGES_LOCAL),
        "test": str(BM25_INPUT_TEST_LOCAL),
        "statistics": str(BM25_INPUT_STATS_LOCAL),
    },
    "minio": {
        "bucket": CONFIG["minio"]["bucket"],
        "input_prefix": BM25_INPUT_PREFIX,
        "output_prefix": BM25_OUTPUT_PREFIX,
        "passages_key": BM25_INPUT_PASSAGES_KEY,
        "test_key": BM25_INPUT_TEST_KEY,
        "statistics_key": BM25_INPUT_STATS_KEY,
        "manifest_key": BM25_INPUT_MANIFEST_KEY,
    },
    "sizes": {
        "passages": BM25_INPUT_PASSAGES_LOCAL.stat().st_size,
        "test": BM25_INPUT_TEST_LOCAL.stat().st_size,
        "statistics": BM25_INPUT_STATS_LOCAL.stat().st_size if BM25_INPUT_STATS_LOCAL.exists() else None,
    },
}
input_manifest_local = BM25_SECTION_DIR / "input_manifest.json"
write_json(input_manifest_local, bm25_input_manifest)

input_sync_summary = {
    "created_at": datetime.datetime.now().isoformat(timespec="seconds"),
    "bucket": CONFIG["minio"]["bucket"],
    "uploads": {},
}
input_sync_summary["uploads"]["passages"] = s3_upload_file_if_needed(
    local_s3,
    CONFIG["minio"]["bucket"],
    BM25_INPUT_PASSAGES_KEY,
    BM25_INPUT_PASSAGES_LOCAL,
    transfer_cfg_local,
)
input_sync_summary["uploads"]["test"] = s3_upload_file_if_needed(
    local_s3,
    CONFIG["minio"]["bucket"],
    BM25_INPUT_TEST_KEY,
    BM25_INPUT_TEST_LOCAL,
    transfer_cfg_local,
)
input_sync_summary["uploads"]["statistics"] = s3_upload_file_if_needed(
    local_s3,
    CONFIG["minio"]["bucket"],
    BM25_INPUT_STATS_KEY,
    BM25_INPUT_STATS_LOCAL,
    transfer_cfg_local,
)
input_sync_summary["uploads"]["manifest"] = s3_upload_file_if_needed(
    local_s3,
    CONFIG["minio"]["bucket"],
    BM25_INPUT_MANIFEST_KEY,
    input_manifest_local,
    transfer_cfg_local,
)
write_json(BM25_INPUT_SYNC_PATH, input_sync_summary)

print("Buduję obraz 3.4:")
print(" - lokalny :", BM25_IMAGE_LOCAL)
print(" - zdalny  :", BM25_TEST_IMAGE)
print(" - katalog :", DOCKER_BM25_DIR)

docker_status_now = docker_daemon_status()
if not docker_status_now.get("daemon_ok"):
    raise RuntimeError(f"Docker daemon nie jest gotowy: {docker_status_now}")

build_cp = run(
    ["docker", "build", "--pull", "-t", BM25_IMAGE_LOCAL, "-t", BM25_TEST_IMAGE, "."],
    cwd=DOCKER_BM25_DIR,
    check=False,
    capture_output=False,
)
push_cp = None
if docker_image_ref_looks_remote(BM25_TEST_IMAGE):
    push_cp = run(
        ["docker", "push", BM25_TEST_IMAGE],
        cwd=DOCKER_BM25_DIR,
        check=False,
        capture_output=False,
    )

build_summary = {
    "created_at": datetime.datetime.now().isoformat(timespec="seconds"),
    "docker_username_detected": docker_username,
    "local_image": BM25_IMAGE_LOCAL,
    "remote_image": BM25_TEST_IMAGE,
    "build_returncode": build_cp.returncode,
    "build_ok": build_cp.returncode == 0,
    "push_returncode": None if push_cp is None else push_cp.returncode,
    "push_ok": True if push_cp is None else (push_cp.returncode == 0),
    "docker_dir": str(DOCKER_BM25_DIR),
    "dockerfile_path": str(DOCKER_BM25_DIR / "Dockerfile"),
    "runner_script_path": str(DOCKER_BM25_DIR / "bm25_minio_runner.py"),
}
write_json(BM25_IMAGE_BUILD_PATH, build_summary)

if build_cp.returncode != 0:
    raise RuntimeError(f"Budowa obrazu 3.4 nie powiodła się. Sprawdź artefakt: {BM25_IMAGE_BUILD_PATH}")
if push_cp is not None and push_cp.returncode != 0:
    raise RuntimeError(
        "Push obrazu 3.4 nie powiódł się. Sprawdź log i upewnij się, że docker login jest wykonany. "
        f"Artefakt: {BM25_IMAGE_BUILD_PATH}"
    )

BM25_ONSTART_CMD = build_bm25_probe_onstart_cmd(
    endpoint_url=CONFIG["minio"]["api_url_public"],
    access_key=CONFIG["minio"]["access_key"],
    secret_key=CONFIG["minio"]["secret_key"],
    bucket_name=CONFIG["minio"]["bucket"],
    input_passages_key=BM25_INPUT_PASSAGES_KEY,
    input_test_key=BM25_INPUT_TEST_KEY,
    input_stats_key=BM25_INPUT_STATS_KEY,
    output_prefix=BM25_OUTPUT_PREFIX,
    token=BM25_TEST_TOKEN,
    result_path=BM25_RESULT_REMOTE_PATH,
    status_path=BM25_STATUS_REMOTE_PATH,
    k1=BM25_K1,
    b=BM25_B,
    topk_pages=BM25_TOPK_PAGES,
    topk_passages=BM25_TOPK_PASSAGES,
    index_threads=BM25_INDEX_THREADS,
    jvm_xmx_gb=BM25_JVM_XMX_GB,
)
BM25_ONSTART_CMD_LEN = len(BM25_ONSTART_CMD)
BM25_ONSTART_CMD_PREVIEW_MASKED = mask_many(
    BM25_ONSTART_CMD[:800],
    [CONFIG["minio"]["access_key"], CONFIG["minio"]["secret_key"], BM25_TEST_TOKEN],
)

BM25_CFG = {
    "image": BM25_TEST_IMAGE,
    "image_local": BM25_IMAGE_LOCAL,
    "image_remote": BM25_TEST_IMAGE,
    "image_build_summary_path": str(BM25_IMAGE_BUILD_PATH),
    "input_sync_summary_path": str(BM25_INPUT_SYNC_PATH),
    "disk_gb": BM25_TEST_DISK_GB,
    "keep_instance": BM25_TEST_KEEP_INSTANCE,
    "instance_label": BM25_TEST_INSTANCE_LABEL,
    "token_masked": mask_secret(BM25_TEST_TOKEN, keep_start=8, keep_end=4),
    "bundle_dir": str(BM25_BUNDLE_DIR),
    "bundle_name": BM25_BUNDLE_DIR.name,
    "minio_bucket": CONFIG["minio"]["bucket"],
    "input_prefix": BM25_INPUT_PREFIX,
    "output_prefix": BM25_OUTPUT_PREFIX,
    "passages_key": BM25_INPUT_PASSAGES_KEY,
    "test_key": BM25_INPUT_TEST_KEY,
    "statistics_key": BM25_INPUT_STATS_KEY,
    "endpoint_url_public": CONFIG["minio"]["api_url_public"],
    "remote_result_path": BM25_RESULT_REMOTE_PATH,
    "remote_status_path": BM25_STATUS_REMOTE_PATH,
    "local_result_path": str(BM25_RESULT_LOCAL_PATH),
    "ssh_private_key": str(VAST_SSH_PRIVATE_KEY),
    "ssh_public_key": str(VAST_SSH_PUBLIC_KEY),
    "search_types": VAST_SEARCH_TYPES,
    "search_bodies": VAST_SEARCH_BODIES_3_4,
    "bm25_params": {
        "k1": BM25_K1,
        "b": BM25_B,
        "topk_pages": BM25_TOPK_PAGES,
        "topk_passages": BM25_TOPK_PASSAGES,
        "index_threads": BM25_INDEX_THREADS,
        "jvm_xmx_gb": BM25_JVM_XMX_GB,
    },
    "onstart_len": BM25_ONSTART_CMD_LEN,
    "onstart_preview_masked": BM25_ONSTART_CMD_PREVIEW_MASKED,
}
write_json(BM25_CFG_PATH, BM25_CFG)

bm25_cli_helper_text = textwrap.dedent(f"""#!/usr/bin/env bash
set -euo pipefail

: "${{{VAST_API_KEY_ENV}:?Ustaw zmienną {VAST_API_KEY_ENV}}}"

echo "[1/6] sprawdzenie konta"
vastai show user

echo "[2/6] obraz zdalny do użycia"
echo {shlex.quote(BM25_TEST_IMAGE)}

echo "[3/6] wejścia zostały zsynchronizowane do MinIO pod prefixem:"
echo {shlex.quote(BM25_INPUT_PREFIX)}

echo "[4/6] wyszukanie ofert"
vastai search offers 'num_gpus=1 rented=False rentable=True verified=True direct_port_count>=1' --type on-demand --raw || true
vastai search offers 'num_gpus=1 rented=False rentable=True verified=True direct_port_count>=1' --type bid --raw || true

echo "[5/6] uruchomienie instancji (podstaw OFFER_ID)"
echo vastai create instance OFFER_ID --image {shlex.quote(BM25_TEST_IMAGE)} --disk {BM25_TEST_DISK_GB} --label {shlex.quote(BM25_TEST_INSTANCE_LABEL)} --onstart-cmd {shlex.quote(BM25_ONSTART_CMD)} --ssh --direct --raw

echo "[6/6] zniszczenie instancji po teście"
echo vastai destroy instance INSTANCE_ID --raw
""")
write_text(BM25_CLI_HELPER_PATH, bm25_cli_helper_text)
make_executable(BM25_CLI_HELPER_PATH)

print("=== BM25_CFG ===")
print(json.dumps(BM25_CFG, ensure_ascii=False, indent=2))
print("\n=== BM25_INPUT_SYNC ===")
print(json.dumps(input_sync_summary, ensure_ascii=False, indent=2))
print("\n=== BM25_IMAGE_BUILD ===")
print(json.dumps(build_summary, ensure_ascii=False, indent=2))
print("\nDługość BM25_ONSTART_CMD:", BM25_ONSTART_CMD_LEN)
print("Czy poniżej limitu bezpieczeństwa 3800?:", BM25_ONSTART_CMD_LEN < 3800)
print("\nPlik pomocniczy CLI:", BM25_CLI_HELPER_PATH)

# %% [markdown]
# #### 3.4.3 Przygotowanie klucza SSH i rejestracja w koncie Vast.ai

# %%
# 3.4.3 Klucz SSH lokalny + rejestracja w koncie Vast.ai
bm25_ssh_local_setup = ensure_local_ssh_keypair(
    VAST_SSH_PRIVATE_KEY,
    comment=f"{os.environ.get('USER', 'user')}@{platform.node()}-vast",
)
BM25_SSH_PUBLIC_KEY_TEXT = bm25_ssh_local_setup["public_key"]

bm25_account_ssh_setup = ensure_vast_account_has_ssh_key(BM25_SSH_PUBLIC_KEY_TEXT)

bm25_ssh_setup = {
    "private_key_path": bm25_ssh_local_setup["private_key_path"],
    "public_key_path": bm25_ssh_local_setup["public_key_path"],
    "generated_now": bm25_ssh_local_setup["generated"],
    "fingerprint": bm25_ssh_local_setup["fingerprint"],
    "public_key_masked": mask_secret(BM25_SSH_PUBLIC_KEY_TEXT, keep_start=24, keep_end=20),
    "account_key_present": bm25_account_ssh_setup["present_after"],
    "account_key_already_present": bm25_account_ssh_setup["already_present"],
    "account_key_count_before": bm25_account_ssh_setup["count_before"],
    "account_key_count_after": bm25_account_ssh_setup["count_after"],
    "account_key_create_response": bm25_account_ssh_setup["create_response"],
}

write_json(BM25_SSH_SETUP_PATH, bm25_ssh_setup)
print(json.dumps(bm25_ssh_setup, ensure_ascii=False, indent=2))

if bm25_ssh_setup["account_key_present"]:
    print("\n[OK] Klucz SSH jest gotowy do użycia w sekcji 3.4.")
else:
    print("\n[ERROR] Nie udało się potwierdzić klucza SSH w koncie Vast.ai.")

# %% [markdown]
# #### 3.4.4 Wyszukanie najtańszej oferty GPU i utworzenie instancji

# %%
# %%
# 3.4.4 Wyszukanie najtańszej oferty GPU i utworzenie instancji
bm25_offer_search = {
    "search_bodies": VAST_SEARCH_BODIES_3_4,
    "offers_found_total": 0,
    "offers_found_by_type": {},
    "search_ok": False,
    "selected_offer": None,
    "candidate_offers": [],
}

bm25_instance_create = {
    "instance_id": None,
    "create_ok": False,
    "label": BM25_TEST_INSTANCE_LABEL,
    "image": BM25_TEST_IMAGE,
    "remote_result_path": BM25_RESULT_REMOTE_PATH,
    "remote_status_path": BM25_STATUS_REMOTE_PATH,
    "onstart_len": len(BM25_ONSTART_CMD),
    "onstart_limit_soft": 3800,
    "onstart_limit_ok": len(BM25_ONSTART_CMD) < 3800,
    "image_remote_ref_ok": docker_image_ref_looks_remote(BM25_TEST_IMAGE),
    "image_build_summary_path": str(BM25_IMAGE_BUILD_PATH),
    "input_sync_summary_path": str(BM25_INPUT_SYNC_PATH),
    "pre_cleanup_same_label": None,
    "create_attempts": [],
    "created_from_offer": None,
    "create_error": None,
}

bm25_api_probe = vast_api_request("GET", "/users/current/", timeout=60)
bm25_image_build = load_json_if_exists(BM25_IMAGE_BUILD_PATH) or {}
bm25_input_sync = load_json_if_exists(BM25_INPUT_SYNC_PATH) or {}

if not bm25_instance_create["image_remote_ref_ok"]:
    bm25_instance_create["create_error"] = (
        f"BM25_TEST_IMAGE nie wygląda na zdalny ref obrazu: {BM25_TEST_IMAGE!r}. "
        "Vast.ai nie pobierze obrazu lokalnego."
    )
elif not bm25_image_build.get("build_ok"):
    bm25_instance_create["create_error"] = (
        "Obraz 3.4 nie został poprawnie zbudowany. "
        f"Sprawdź artefakt: {BM25_IMAGE_BUILD_PATH}"
    )
elif not bm25_image_build.get("push_ok"):
    bm25_instance_create["create_error"] = (
        "Obraz 3.4 nie został poprawnie wypchnięty do rejestru. "
        f"Sprawdź artefakt: {BM25_IMAGE_BUILD_PATH}"
    )
elif not bm25_input_sync.get("uploads"):
    bm25_instance_create["create_error"] = (
        "Nie znaleziono podsumowania synchronizacji wejść do MinIO. "
        f"Sprawdź artefakt: {BM25_INPUT_SYNC_PATH}"
    )
elif bm25_api_probe.get("ok"):
    market_search = search_market_offers(VAST_SEARCH_BODIES_3_4)
    combined_sorted = market_search["combined_sorted"]

    bm25_offer_search["offers_found_total"] = len(combined_sorted)
    bm25_offer_search["offers_found_by_type"] = {
        market_type: block["offers_found"]
        for market_type, block in market_search["per_type"].items()
    }
    bm25_offer_search["search_response_meta"] = {
        market_type: block["response_meta"]
        for market_type, block in market_search["per_type"].items()
    }
    bm25_offer_search["offers_preview"] = market_search["combined_preview"]
    bm25_offer_search["candidate_offers"] = [summarize_offer(x) for x in combined_sorted[:12]]

    if combined_sorted:
        bm25_offer_search["selected_offer"] = summarize_offer(combined_sorted[0])
        bm25_offer_search["search_ok"] = True

    bm25_instance_create["pre_cleanup_same_label"] = cleanup_instances_with_same_label(BM25_TEST_INSTANCE_LABEL)

    for idx, offer in enumerate(combined_sorted[:12], 1):
        offer_id = safe_int(offer.get("id"))
        if offer_id is None:
            continue

        create_body = {
            "image": BM25_TEST_IMAGE,
            "label": BM25_TEST_INSTANCE_LABEL,
            "disk": BM25_TEST_DISK_GB,
            "runtype": "ssh_direct",
            "target_state": "running",
            "cancel_unavail": True,
            "onstart": BM25_ONSTART_CMD,
        }
        if str(offer.get("_market_type") or "").lower() == "bid":
            create_body["price"] = offer.get("_bid_price_to_use") or round(
                safe_float(offer.get("dph_total"), default=0.0), 6
            )

        create_resp = vast_api_request("PUT", f"/asks/{offer_id}/", json_body=create_body, timeout=120)
        create_json_raw = create_resp.get("json") or {}
        create_json_masked = sanitize_instance_create_json(create_json_raw)
        instance_id = safe_int(create_json_raw.get("new_contract"))

        attempt = {
            "attempt_no": idx,
            "offer": summarize_offer(offer),
            "create_body": {
                **create_body,
                "onstart": mask_many(create_body["onstart"], [CONFIG["minio"]["access_key"], CONFIG["minio"]["secret_key"], BM25_TEST_TOKEN]),
            },
            "response": {
                "ok": create_resp.get("ok"),
                "status_code": create_resp.get("status_code"),
                "body_preview": (create_resp.get("text") or "")[:1200],
                "json": create_json_masked,
            },
            "instance_id": instance_id,
        }

        if create_resp.get("ok") and create_json_raw.get("success") is True and instance_id is not None:
            attach_resp = attach_vast_ssh_key_to_instance(int(instance_id), BM25_SSH_PUBLIC_KEY_TEXT)
            instance_keys_resp = get_instance_ssh_keys(int(instance_id))
            instance_keys = instance_keys_resp.get("keys") or []

            attempt["attach_ssh_key_response"] = attach_resp
            attempt["instance_ssh_keys"] = {
                "count": len(instance_keys),
                "target_public_key_present": any(
                    ssh_public_key_matches(row, BM25_SSH_PUBLIC_KEY_TEXT) for row in instance_keys
                ),
                "keys_preview": [
                    {
                        "id": row.get("id"),
                        "created_at": row.get("created_at"),
                        "key_masked": mask_secret(str(row.get("key") or row.get("public_key") or ""), keep_start=20, keep_end=12),
                    }
                    for row in instance_keys[:10]
                ],
            }

            bm25_instance_create["create_attempts"].append(attempt)
            bm25_instance_create["instance_id"] = instance_id
            bm25_instance_create["create_ok"] = True
            bm25_instance_create["created_from_offer"] = summarize_offer(offer)
            break

        bm25_instance_create["create_attempts"].append(attempt)
else:
    bm25_instance_create["create_error"] = "Autoryzacja do API nie powiodła się."

write_json(BM25_OFFER_SEARCH_PATH, bm25_offer_search)
write_json(BM25_INSTANCE_CREATE_PATH, bm25_instance_create)
print("=== bm25_offer_search ===")
print(json.dumps(bm25_offer_search, ensure_ascii=False, indent=2))
print("\n=== bm25_instance_create ===")
print(json.dumps(bm25_instance_create, ensure_ascii=False, indent=2))

if bm25_instance_create["create_ok"]:
    print("\n[OK] Instancja została utworzona dla sekcji 3.4.")
else:
    print("\n[INFO] Nie udało się utworzyć instancji z dostępnych najtańszych ofert.")

# %% [markdown]
# #### 3.4.5 Oczekiwanie na `running`, pobranie artefaktu JSON i walidacja BM25 + KILT

# %%
# %%
# 3.4.5 Status instancji + pobranie artefaktu JSON i walidacja testu BM25/KILT
BM25_POST_RUNNING_GRACE_S = env_float("VAST_SECTION_3_4_POST_RUNNING_GRACE_S", 20.0)
BM25_SSH_RETRIES = env_int("VAST_SECTION_3_4_SSH_RETRIES", 90)
BM25_SSH_SLEEP_S = env_float("VAST_SECTION_3_4_SSH_SLEEP_S", 10.0)
BM25_FILE_RETRIES = env_int("VAST_SECTION_3_4_FILE_RETRIES", 120)
BM25_FILE_SLEEP_S = env_float("VAST_SECTION_3_4_FILE_SLEEP_S", 15.0)

bm25_instance_status = {
    "instance_id": bm25_instance_create.get("instance_id"),
    "wait_result": None,
    "running_ok": False,
    "instance_details": None,
    "ssh_connection": None,
    "ssh_ready": None,
    "ssh_ready_ok": False,
    "timing": {
        "post_running_grace_s": BM25_POST_RUNNING_GRACE_S,
        "ssh_retries": BM25_SSH_RETRIES,
        "ssh_sleep_s": BM25_SSH_SLEEP_S,
        "file_retries": BM25_FILE_RETRIES,
        "file_sleep_s": BM25_FILE_SLEEP_S,
    },
}

bm25_remote_validation = {
    "instance_id": bm25_instance_create.get("instance_id"),
    "remote_result_path": BM25_RESULT_REMOTE_PATH,
    "local_result_path": str(BM25_RESULT_LOCAL_PATH),
    "result_file_present": False,
    "result_json_valid": False,
    "wait_for_remote_file": None,
    "fetch_result": None,
    "ssh_cat_fallback": None,
    "remote_debug_probe": None,
    "result_json_read": None,
    "result_json": None,
    "validation": None,
    "instance_detail_after_ssh_timeout": None,
    "logs_debug": None,
    "logs_artifact": str(BM25_LOGS_PATH),
}

instance_id = bm25_instance_create.get("instance_id")
if instance_id is not None:
    wait_result = wait_for_instance_running(int(instance_id), timeout_s=300, sleep_s=5.0)
    bm25_instance_status["wait_result"] = {
        "ok": wait_result.get("ok"),
        "elapsed_s": wait_result.get("elapsed_s"),
        "instance_summary": wait_result.get("instance_summary"),
        "history": wait_result.get("history"),
    }

    if wait_result.get("instance"):
        inst = wait_result["instance"]
        bm25_instance_status["instance_details"] = summarize_instance(inst)
        bm25_instance_status["running_ok"] = bool(wait_result.get("ok"))

        access = extract_instance_access(inst)
        bm25_instance_status["ssh_connection"] = access

        if access["ssh_host"] and access["ssh_port"]:
            if BM25_POST_RUNNING_GRACE_S > 0:
                print(f"[3.4.5] Dodatkowe oczekiwanie po stanie running: {BM25_POST_RUNNING_GRACE_S} s")
                time.sleep(BM25_POST_RUNNING_GRACE_S)

            ssh_ready = wait_for_ssh_ready(
                access["ssh_host"],
                int(access["ssh_port"]),
                ssh_user=VAST_SSH_USER,
                ssh_key_path=VAST_SSH_PRIVATE_KEY,
                retries=BM25_SSH_RETRIES,
                sleep_s=BM25_SSH_SLEEP_S,
            )
            bm25_instance_status["ssh_ready"] = ssh_ready
            bm25_instance_status["ssh_ready_ok"] = bool(ssh_ready.get("ok"))

            if bm25_instance_status["ssh_ready_ok"]:
                wait_file = wait_for_remote_file(
                    access["ssh_host"],
                    int(access["ssh_port"]),
                    BM25_RESULT_REMOTE_PATH,
                    ssh_user=VAST_SSH_USER,
                    ssh_key_path=VAST_SSH_PRIVATE_KEY,
                    retries=BM25_FILE_RETRIES,
                    sleep_s=BM25_FILE_SLEEP_S,
                )
                bm25_remote_validation["wait_for_remote_file"] = wait_file

                remote_debug = ssh_exec(
                    access["ssh_host"],
                    int(access["ssh_port"]),
                    "bash -lc 'ls -lah /workspace || true; echo ---STATUS---; test -f "
                    + shlex.quote(BM25_STATUS_REMOTE_PATH)
                    + " && cat "
                    + shlex.quote(BM25_STATUS_REMOTE_PATH)
                    + " || true; echo ---RESULT---; test -f "
                    + shlex.quote(BM25_RESULT_REMOTE_PATH)
                    + " && cat "
                    + shlex.quote(BM25_RESULT_REMOTE_PATH)
                    + " || true'",
                    ssh_user=VAST_SSH_USER,
                    ssh_key_path=VAST_SSH_PRIVATE_KEY,
                    timeout=120,
                )
                bm25_remote_validation["remote_debug_probe"] = {
                    "returncode": remote_debug.get("returncode"),
                    "stdout_preview": remote_debug.get("stdout", "")[-4000:],
                    "stderr_preview": remote_debug.get("stderr", "")[-1500:],
                }

                fetch_result = scp_fetch_instance_file_with_retry(
                    ssh_host=access["ssh_host"],
                    ssh_port=int(access["ssh_port"]),
                    remote_path=BM25_RESULT_REMOTE_PATH,
                    local_dir=BM25_FETCH_DIR,
                    ssh_user=VAST_SSH_USER,
                    ssh_key_path=VAST_SSH_PRIVATE_KEY,
                    retries=12,
                    sleep_s=3.0,
                )
                bm25_remote_validation["fetch_result"] = {
                    "ok": fetch_result.get("ok"),
                    "attempt": fetch_result.get("attempt"),
                    "local_dir": fetch_result.get("local_dir"),
                    "local_file_path": fetch_result.get("local_file_path"),
                    "ssh_host": fetch_result.get("ssh_host"),
                    "ssh_port": fetch_result.get("ssh_port"),
                    "history": fetch_result.get("history", [])[-12:],
                }

                local_result_path = Path(fetch_result.get("local_file_path", str(BM25_RESULT_LOCAL_PATH)))
                if not fetch_result.get("ok"):
                    fallback = ssh_cat_remote_file(
                        access["ssh_host"],
                        int(access["ssh_port"]),
                        BM25_RESULT_REMOTE_PATH,
                        ssh_user=VAST_SSH_USER,
                        ssh_key_path=VAST_SSH_PRIVATE_KEY,
                    )
                    bm25_remote_validation["ssh_cat_fallback"] = {
                        "returncode": fallback.get("returncode"),
                        "stdout_preview": (fallback.get("stdout") or "")[:4000],
                        "stderr_preview": (fallback.get("stderr") or "")[:1500],
                    }
                    if fallback.get("returncode") == 0 and (fallback.get("stdout") or "").strip():
                        local_result_path.write_text(fallback["stdout"], encoding="utf-8")

                if local_result_path.exists():
                    bm25_remote_validation["result_file_present"] = True
                    parsed = read_json_file_safe(local_result_path)
                    bm25_remote_validation["result_json_read"] = {
                        "path": parsed["path"],
                        "exists": parsed["exists"],
                        "ok": parsed["ok"],
                        "error": parsed["error"],
                    }
                    if parsed["ok"]:
                        payload = parsed["json"] or {}
                        bm25_remote_validation["result_json"] = payload
                        bm25_remote_validation["result_json_valid"] = True
                        validation = {
                            "test_ok": payload.get("test") == "bm25-kilt-minio",
                            "ok_flag": payload.get("ok") is True,
                            "token_ok": payload.get("token") == BM25_TEST_TOKEN,
                            "downloads_ok": (payload.get("validation") or {}).get("downloads_ok") is True,
                            "index_created": (payload.get("validation") or {}).get("index_created") is True,
                            "predictions_written": (payload.get("validation") or {}).get("predictions_written") is True,
                            "metrics_written": (payload.get("validation") or {}).get("metrics_written") is True,
                            "outputs_uploaded": (payload.get("validation") or {}).get("outputs_uploaded") is True,
                            "metrics_present": bool((payload.get("retrieval") or {}).get("metrics_python") or (payload.get("retrieval") or {}).get("metrics_external", {}).get("metrics")),
                            "rprec_present": "Rprec" in ((payload.get("retrieval") or {}).get("metrics_python") or {}),
                            "minio_output_prefix_ok": (payload.get("inputs") or {}).get("output_prefix") == BM25_OUTPUT_PREFIX,
                            "minio_bucket_ok": (payload.get("inputs") or {}).get("bucket") == CONFIG["minio"]["bucket"],
                        }
                        bm25_remote_validation["validation"] = validation
            else:
                bm25_remote_validation["instance_detail_after_ssh_timeout"] = get_instance_details(int(instance_id))

        logs_debug = collect_instance_logs_debug(int(instance_id), tail=300)
        bm25_remote_validation["logs_debug"] = {
            "returncode": logs_debug.get("returncode"),
            "stdout_preview": (logs_debug.get("stdout") or "")[-6000:],
            "stderr_preview": (logs_debug.get("stderr") or "")[-2000:],
        }
        write_text(
            BM25_LOGS_PATH,
            (logs_debug.get("stdout") or "")
            + ("\n[stderr]\n" + logs_debug.get("stderr", "") if logs_debug.get("stderr") else ""),
        )

write_json(BM25_INSTANCE_STATUS_PATH, bm25_instance_status)
write_json(BM25_REMOTE_VALIDATION_PATH, bm25_remote_validation)
print("=== bm25_instance_status ===")
print(json.dumps(bm25_instance_status, ensure_ascii=False, indent=2))
print("\n=== bm25_remote_validation ===")
print(json.dumps(bm25_remote_validation, ensure_ascii=False, indent=2))

if (bm25_remote_validation.get("validation") or {}).get("ok_flag"):
    print("\n[OK] Zdalny test BM25/KILT zakończył się sukcesem.")
elif bm25_instance_status.get("running_ok"):
    print("\n[INFO] Instancja działała, ale walidacja wyniku wymaga sprawdzenia artefaktów.")
else:
    print("\n[INFO] Nie udało się potwierdzić zakończenia testu BM25/KILT.")

# %% [markdown]
# #### 3.4.6 Sprzątanie instancji i końcowy werdykt sekcji 3.4

# %%
# 3.4.6 Destroy instancji + końcowe podsumowanie sekcji 3.4
bm25_cleanup = {
    "instance_id": bm25_instance_create.get("instance_id"),
    "keep_instance": BM25_TEST_KEEP_INSTANCE,
    "destroy_response": None,
    "destroy_ok": False,
    "confirmed_gone": False,
}

instance_id = bm25_instance_create.get("instance_id")
if instance_id is not None and not BM25_TEST_KEEP_INSTANCE:
    destroy_result = destroy_instance_and_wait(int(instance_id), timeout_s=180, sleep_s=5.0)
    bm25_cleanup["destroy_response"] = destroy_result["delete_response"]
    bm25_cleanup["destroy_ok"] = bool(destroy_result["delete_response"].get("ok"))
    bm25_cleanup["confirmed_gone"] = bool(destroy_result.get("confirmed_gone"))
    bm25_cleanup["destroy_verification"] = {
        "elapsed_s": destroy_result.get("elapsed_s"),
        "history": destroy_result.get("history"),
        "final_detail": destroy_result.get("final_detail", {}).get("instance_summary"),
        "final_list_count": len((destroy_result.get("final_list") or {}).get("instances", [])),
    }
elif instance_id is not None and BM25_TEST_KEEP_INSTANCE:
    bm25_cleanup["destroy_response"] = {
        "ok": False,
        "status_code": None,
        "json": {"success": False, "msg": "VAST_KEEP_INSTANCE=true — instancja celowo nie została usunięta."},
        "body_preview": "Tryb debugowania aktywny — brak destroy.",
    }
else:
    bm25_cleanup["destroy_response"] = {
        "ok": False,
        "status_code": None,
        "json": None,
        "body_preview": "Nie było instancji do usunięcia.",
    }

bm25_validation = bm25_remote_validation.get("validation") or {}
input_sync = load_json_if_exists(BM25_INPUT_SYNC_PATH) or {}
image_build = load_json_if_exists(BM25_IMAGE_BUILD_PATH) or {}

section_3_4_summary = {
    "criterion_1_api_auth_ok": bm25_api_probe.get("ok") is True,
    "criterion_2_account_ssh_key_present": bm25_ssh_setup.get("account_key_present") is True,
    "criterion_3_input_sync_done": bool((input_sync.get("uploads") or {})),
    "criterion_4_image_built": image_build.get("build_ok") is True,
    "criterion_5_image_pushed": image_build.get("push_ok") is True,
    "criterion_6_offer_found": bm25_offer_search.get("offers_found_total", 0) > 0,
    "criterion_7_instance_created": bm25_instance_create.get("create_ok") is True,
    "criterion_8_instance_running": bm25_instance_status.get("running_ok") is True,
    "criterion_9_ssh_ready": bm25_instance_status.get("ssh_ready_ok") is True,
    "criterion_10_result_file_present": bm25_remote_validation.get("result_file_present") is True,
    "criterion_11_result_json_valid": bm25_remote_validation.get("result_json_valid") is True,
    "criterion_12_downloads_ok": bm25_validation.get("downloads_ok") is True,
    "criterion_13_index_created": bm25_validation.get("index_created") is True,
    "criterion_14_predictions_written": bm25_validation.get("predictions_written") is True,
    "criterion_15_metrics_written": bm25_validation.get("metrics_written") is True,
    "criterion_16_metrics_present": bm25_validation.get("metrics_present") is True,
    "criterion_17_outputs_uploaded": bm25_validation.get("outputs_uploaded") is True,
    "criterion_18_minio_prefix_ok": bm25_validation.get("minio_output_prefix_ok") is True,
    "criterion_19_instance_destroyed": bm25_cleanup.get("destroy_ok") is True,
    "criterion_20_instance_absent_after_destroy": bm25_cleanup.get("confirmed_gone") is True,
    "criterion_21_no_debug_keep_instance": BM25_TEST_KEEP_INSTANCE is False,
    "artifacts": {
        "config": str(BM25_CFG_PATH),
        "input_sync": str(BM25_INPUT_SYNC_PATH),
        "image_build": str(BM25_IMAGE_BUILD_PATH),
        "ssh_setup": str(BM25_SSH_SETUP_PATH),
        "offer_search": str(BM25_OFFER_SEARCH_PATH),
        "instance_create": str(BM25_INSTANCE_CREATE_PATH),
        "instance_status": str(BM25_INSTANCE_STATUS_PATH),
        "remote_validation": str(BM25_REMOTE_VALIDATION_PATH),
        "cleanup": str(BM25_CLEANUP_PATH),
        "summary": str(BM25_SUMMARY_PATH),
        "result_json": str(BM25_RESULT_LOCAL_PATH),
        "logs_debug": str(BM25_LOGS_PATH),
        "cli_helper": str(BM25_CLI_HELPER_PATH),
    },
}
section_3_4_summary["passed"] = all([
    section_3_4_summary["criterion_1_api_auth_ok"],
    section_3_4_summary["criterion_2_account_ssh_key_present"],
    section_3_4_summary["criterion_3_input_sync_done"],
    section_3_4_summary["criterion_4_image_built"],
    section_3_4_summary["criterion_5_image_pushed"],
    section_3_4_summary["criterion_6_offer_found"],
    section_3_4_summary["criterion_7_instance_created"],
    section_3_4_summary["criterion_8_instance_running"],
    section_3_4_summary["criterion_9_ssh_ready"],
    section_3_4_summary["criterion_10_result_file_present"],
    section_3_4_summary["criterion_11_result_json_valid"],
    section_3_4_summary["criterion_12_downloads_ok"],
    section_3_4_summary["criterion_13_index_created"],
    section_3_4_summary["criterion_14_predictions_written"],
    section_3_4_summary["criterion_15_metrics_written"],
    section_3_4_summary["criterion_16_metrics_present"],
    section_3_4_summary["criterion_17_outputs_uploaded"],
    section_3_4_summary["criterion_18_minio_prefix_ok"],
    section_3_4_summary["criterion_19_instance_destroyed"],
    section_3_4_summary["criterion_20_instance_absent_after_destroy"],
    section_3_4_summary["criterion_21_no_debug_keep_instance"],
])

write_json(BM25_CLEANUP_PATH, bm25_cleanup)
write_json(BM25_SUMMARY_PATH, section_3_4_summary)
print("=== bm25_cleanup ===")
print(json.dumps(bm25_cleanup, ensure_ascii=False, indent=2))
print("\n=== section_3_4_summary ===")
print(json.dumps(section_3_4_summary, ensure_ascii=False, indent=2))

if section_3_4_summary["passed"]:
    print("\n=== WYNIK 3.4: ZALICZONE ===")
else:
    print("\n=== WYNIK 3.4: DO WERYFIKACJI ===")
    if BM25_TEST_KEEP_INSTANCE:
        print("Uwaga: VAST_KEEP_INSTANCE=true — tryb debugowania uniemożliwia zaliczenie kryterium pełnego sprzątania.")

# %% [markdown]
# **Interpretacja oczekiwanego wyniku sekcji 3.4**
# 
# Po poprawnym wykonaniu wszystkich komórek sekcji 3.4 w pliku `section_3_4_summary.json` pole `passed` powinno mieć wartość `true`. Oznacza to, że:
# - wejścia wymagane do testu BM25 (`passages.jsonl`, `test.jsonl`, `statistics.json`) zostały zsynchronizowane do MinIO,
# - kontener uruchomiony na Vast.ai pobrał dane z MinIO i zbudował indeks Lucene BM25,
# - wykonano retrieval dla `test.jsonl` w schemacie zgodnym z `notebook_1`,
# - powstały artefakty `bm25.test.jsonl`, `bm25.test.metrics.txt` i `bm25.test.metrics.json`,
# - artefakty wynikowe oraz pliki indeksu zostały zapisane z powrotem do MinIO,
# - lokalny plik `bm25_probe_result.json` potwierdza sukces pipeline'u,
# - a instancja Vast.ai została na końcu usunięta.

# %% [markdown]
# ## 4. ANALIZA WYNIKÓW
# 
# *(Szkielet sekcji — analiza na konkretnych wynikach zostanie uzupełniona po realizacji kolejnych zadań.)*
# 

# %% [markdown]
# ## 5. WNIOSKI
# 
# *(Szkielet sekcji — wnioski końcowe zostaną uzupełnione po realizacji kolejnych zadań.)*
# 


