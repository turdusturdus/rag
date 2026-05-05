# %% [markdown]
# \setcounter{secnumdepth}{0}

# %% [markdown]
# # Notebook 1
# Autor: Łukasz Kowalewski 

# %% [markdown]
# ## 1. TREŚCI ZADAŃ
# 
# **0) Założenia / przygotowanie środowiska**
# - Zakładamy gotowe środowisko Python (.venv) oraz katalogi:
#   - `./data`
#   - `./notebooks/notebook_1`
# - Pracujemy z danymi hostowanymi w Hugging Face (HF) i pobieramy je bezpośrednio z HF.
# 
# **1) Pobranie danych (`./data`)**
# - Pobierz z HF pliki:
#   - `kilt_knowledgesource.jsonl`
#   - `nq-train-kilt.jsonl`
#   - `nq-dev-kilt.jsonl`
# - Zapisz je w katalogu: `./data`
# 
# **2) Wstępna obróbka KS (`./data`)**
# - Na podstawie `kilt_knowledgesource.jsonl` przygotuj:
#   - `kilt_knowledgesource_preprocessed.jsonl`
# - Wymagania dla każdego rekordu:
#   - `wikipedia_id` i `wikipedia_title`: stringi oczyszczone z białych znaków na brzegach (`strip`)
#   - `text`: zawsze typu `str` (None/braki → `""`, inne typy → `str`)
#   - `text`: znormalizowany whitespace (`\n`, `\t`, wielokrotne spacje → pojedyncza spacja; dodatkowo `strip`)
#   - pomiń rekordy, w których `text` jest pusty po normalizacji
# - Raport:
#   - porównaj rozmiar pliku wejściowego i wynikowego
#   - oszacuj, ile tekstu usunięto w wyniku obróbki (np. w bajtach i w %)
# 
# **3) Przygotowanie `psgs_w100` (`./data`)**
# - Na podstawie `kilt_knowledgesource_preprocessed.jsonl` przygotuj:
#   - `psgs_w100.jsonl`
# - Dla każdego rekordu:
#   - podziel `text` na kolejne fragmenty po 100 słów
#   - każdy fragment zapisz jako osobny rekord z polami:
#     - `id`: `<wikipedia_id>_<chunk_id>`
#     - `wikipedia_id`
#     - `chunk_id`
#     - `title`
#     - `text`
#   - pomiń fragmenty krótsze niż 20 słów
# - Raport:
#   - podstawowe statystyki pliku (liczba rekordów, liczba unikalnych artykułów, rozkład długości fragmentów, rozmiar pliku)
# 
# **4) Przygotowanie `nq-test-kilt` i `nq-train-kilt` (`./data`)**
# - Przygotuj pliki `nq-test-kilt.jsonl` i `nq-train-kilt.jsonl` tak, aby:
#   - `nq-train-kilt.jsonl` miał usunięte wszystkie pytania bez provenance
#   - `nq-test-kilt.jsonl` miał taką samą liczbę pytań jak `nq-dev-kilt.jsonl`
#   - `nq-test-kilt.jsonl` powstał przez wycięcie pytań z `nq-train-kilt.jsonl` (bez duplikatów względem dev)
# - Raport:
#   - statystyki train/dev/test (liczba pytań, liczba rekordów provenance, itp.)
#   - pokrycie artykułów KS (unikalne `wikipedia_id`) dla każdego splitu oraz łącznie
# 
# **5) Generator paczki datasetu (bundle)**
# 
# Stwórz skrypt przygotowujący pakiet danych w katalogu:
# 
# - `dataset_ks_<mb_size>MB__tasks_<percentage_of_target_articles_in_KS>pct/`
# 
# Pakiet ma zawierać:
# 
# - `passages.jsonl`
# - `train.jsonl`
# - `dev.jsonl`
# - `test.jsonl`
# - `statistics.json`
# 
# Parametry skryptu:
# 
# - `ks_size` (MB): docelowy rozmiar `passages.jsonl`; dobór odbywa się na poziomie całych artykułów, czyli wszystkich pasaży o tym samym `wikipedia_id`,
# - `perc_of_tasks` (domyślnie 3%): procent artykułów w utworzonym KS, które są artykułami targetowymi, czyli artykułami będącymi obiektem pytań ze splitów `train/dev/test`.
# 
# Wymagania:
# 
# - KS ma mieć rozmiar możliwie bliski zadanemu `ks_size`.
# - Około `perc_of_tasks` procent unikalnych artykułów w KS ma być artykułami targetowymi.
# - Pozostałe artykuły w KS mają pełnić rolę tła/distractorów.
# - Splity `train.jsonl`, `dev.jsonl`, `test.jsonl` w paczce mają zawierać wyłącznie pytania, dla których co najmniej jeden gold `wikipedia_id` znajduje się w utworzonym KS.
# - Nie wolno zapisać do splitów pytań nieodpowiadalnych w ramach utworzonego KS.
# 
# Obsługa błędów:
# 
# - skrypt ma zgłosić czytelny błąd, jeśli nie da się dobrać artykułów tak, aby jednocześnie spełnić wymagania dotyczące rozmiaru KS, proporcji artykułów targetowych oraz odpowiedzialności pytań.
# 
# Testy:
# 
# - sprawdź spójność plików w paczce,
# - sprawdź rozmiar `passages.jsonl`,
# - sprawdź realną proporcję artykułów targetowych w KS,
# - sprawdź, że każde pytanie w splitach ma co najmniej jeden gold `wikipedia_id` w KS.
# 
# **6) Indeks BM25 (Lucene) i test KILT**
# - Zbuduj indeks Lucene na `passages.jsonl` (dla `ks_size=100MB`) używając `pyserini.index.lucene`.
# - Uruchom retrieval BM25 i ewaluację w formacie KILT, raportując metryki.
# 
# 

# %% [markdown]
# ## 2. PRZYGOTOWANIE
# 
# W tej części: środowisko, ścieżki, pomocnicze funkcje do pobierania danych i raportowania.

# %%
# 2.1 Środowisko i biblioteki
import os, sys, platform, datetime, random, json
from pathlib import Path

SEED = 42
random.seed(SEED)

print("Data uruchomienia:", datetime.datetime.now().isoformat(timespec="seconds"))
print("Python :", sys.version.split()[0])
print("Platform:", platform.platform())

# (opcjonalnie) wersje kluczowych bibliotek
def _ver(modname: str) -> str:
    try:
        m = __import__(modname)
        return getattr(m, "__version__", "unknown")
    except Exception:
        return "not-installed"

for m in ["numpy", "pandas", "tqdm", "requests", "huggingface_hub"]:
    print(f"{m:14s}:", _ver(m))


# %%
# 2.2 Ścieżki projektu (staramy się automatycznie znaleźć root projektu)
from pathlib import Path

def find_project_root(start: Path, max_up: int = 8) -> Path:
    start = start.resolve()
    cur = start
    for _ in range(max_up + 1):
        # heurystyka: katalog projektu ma podkatalogi data/ oraz notebooks/
        if (cur / "data").is_dir() and (cur / "notebooks").is_dir():
            return cur
        # alternatywnie: pyproject.toml / .git
        if (cur / "pyproject.toml").is_file() or (cur / ".git").exists():
            return cur
        if cur.parent == cur:
            break
        cur = cur.parent
    # fallback: bieżący katalog
    return start

PROJECT_ROOT = find_project_root(Path.cwd())
DATA_DIR = PROJECT_ROOT / "data"
NOTEBOOK_DIR = PROJECT_ROOT / "notebooks" / "notebook_1"

DATA_DIR.mkdir(parents=True, exist_ok=True)
NOTEBOOK_DIR.mkdir(parents=True, exist_ok=True)

print("PROJECT_ROOT:", PROJECT_ROOT)
print("DATA_DIR     :", DATA_DIR)
print("NOTEBOOK_DIR :", NOTEBOOK_DIR)


# %%
# 2.3 Funkcje pomocnicze (pobieranie z paskiem postępu + proste raportowanie)
import os
import hashlib
from pathlib import Path
from typing import Optional, Dict, Any

# tqdm/requests są "miękkimi" zależnościami — jeśli ich nie ma, notebook wyświetli czytelną informację.
try:
    import requests
except Exception as e:
    raise ImportError(
        "Brak biblioteki 'requests'. Zainstaluj: pip install requests"
    ) from e

try:
    from tqdm.auto import tqdm
except Exception as e:
    raise ImportError(
        "Brak biblioteki 'tqdm'. Zainstaluj: pip install tqdm"
    ) from e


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


def get_remote_size(url: str, timeout: int = 30) -> Optional[int]:
    try:
        r = requests.head(url, allow_redirects=True, timeout=timeout)
        r.raise_for_status()
        cl = r.headers.get("Content-Length")
        return int(cl) if cl is not None else None
    except Exception:
        return None


def download_stream(
    url: str,
    out_path: Path,
    *,
    chunk_size: int = 8 * 1024 * 1024,
    timeout: int = 60,
    overwrite: bool = False,
    show_progress: bool = True,
) -> Dict[str, Any]:
    """Ściąga plik po HTTP z obsługą wznawiania (Range) i paskiem postępu.
    Zwraca statystyki (m.in. bajty, tryb: skip/resume/fresh).
    """
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    remote_size = get_remote_size(url)
    mode = "fresh"

    if out_path.exists() and not overwrite:
        local_size = out_path.stat().st_size
        if remote_size is not None and local_size == remote_size:
            return {"status": "skipped", "mode": "skip", "bytes": local_size, "remote_bytes": remote_size, "path": str(out_path)}
        # spróbuj wznawiania, jeśli mamy cokolwiek
        if local_size > 0:
            mode = "resume"
        else:
            mode = "fresh"

    headers = {}
    local_size = out_path.stat().st_size if out_path.exists() else 0
    if mode == "resume" and local_size > 0:
        headers["Range"] = f"bytes={local_size}-"

    with requests.get(url, stream=True, headers=headers, timeout=timeout, allow_redirects=True) as r:
        r.raise_for_status()

        # jeśli serwer zignorował Range, zaczynamy od zera
        if mode == "resume" and r.status_code != 206:
            mode = "fresh"
            local_size = 0

        # total do paska: jeśli mamy content-length odpowiedzi + lokalny offset
        resp_len = r.headers.get("Content-Length")
        resp_len = int(resp_len) if resp_len is not None else None
        total = None
        if remote_size is not None:
            total = remote_size
        elif resp_len is not None:
            total = local_size + resp_len

        pbar = None
        if show_progress:
            pbar = tqdm(
                total=total,
                initial=local_size if total is not None else 0,
                unit="B",
                unit_scale=True,
                unit_divisor=1024,
                desc=f"download: {out_path.name}",
                mininterval=0.5,
            )

        # zapis: append przy resume, write przy fresh
        fmode = "ab" if mode == "resume" and local_size > 0 else "wb"
        bytes_written = 0
        with open(out_path, fmode) as f:
            for chunk in r.iter_content(chunk_size=chunk_size):
                if not chunk:
                    continue
                f.write(chunk)
                bytes_written += len(chunk)
                if pbar is not None:
                    pbar.update(len(chunk))

        if pbar is not None:
            pbar.close()

    final_size = out_path.stat().st_size if out_path.exists() else 0
    return {
        "status": "ok",
        "mode": mode,
        "bytes": final_size,
        "remote_bytes": remote_size,
        "path": str(out_path),
    }


def preview_jsonl(path: Path, n: int = 2) -> None:
    """Wypisuje pierwsze n niepustych linii (bez wczytywania całego pliku)."""
    path = Path(path)
    print(f"--- preview: {path} ---")
    shown = 0
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for ln in f:
            ln = ln.strip()
            if not ln:
                continue
            print(ln[:500] + (" ..." if len(ln) > 500 else ""))
            shown += 1
            if shown >= n:
                break
    print("---")


# %% [markdown]
# ## 3. REALIZACJA ZADAŃ

# %% [markdown]
# ### 3.1 Zadanie 1 — Pobranie danych

# %%
# Zadanie 1: pobranie 3 plików do ./data
#
# Preferowane: pobranie z HF (repo z plikami .jsonl), jeśli podasz HF_DATA_REPO.
# Fallback: oficjalny mirror KILT (dl.fbaipublicfiles.com) — tylko jeśli plików nie ma na HF.
#
# Jeśli masz własny mirror na HF, ustaw np.:
#   export HF_DATA_REPO="twoj_login/twoj_dataset"
# albo ustaw zmienną poniżej.
HF_DATA_REPO = os.environ.get("HF_DATA_REPO", "").strip()
HF_REVISION = os.environ.get("HF_DATA_REVISION", "").strip() or None

FILES = [
    "kilt_knowledgesource.jsonl",
    "nq-train-kilt.jsonl",
    "nq-dev-kilt.jsonl",
]

# Oficjalne źródła KILT (fallback)
KILT_URLS = {
    "kilt_knowledgesource.jsonl": "https://dl.fbaipublicfiles.com/KILT/kilt_knowledgesource.json",
    "nq-train-kilt.jsonl": "https://dl.fbaipublicfiles.com/KILT/nq-train-kilt.jsonl",
    "nq-dev-kilt.jsonl": "https://dl.fbaipublicfiles.com/KILT/nq-dev-kilt.jsonl",
}

def try_hf_download(filename: str, out_path: Path) -> bool:
    """Zwraca True jeśli pobrano z HF, False jeśli brak repo/plik nie istnieje."""
    if not HF_DATA_REPO:
        return False
    try:
        from huggingface_hub import hf_hub_download
    except Exception:
        print("[warn] huggingface_hub nie jest zainstalowane -> pomijam pobieranie z HF.")
        return False

    try:
        cache_path = hf_hub_download(
            repo_id=HF_DATA_REPO,
            filename=filename,
            revision=HF_REVISION,
        )
    except Exception as e:
        print(f"[hf] brak pliku w repo lub błąd pobierania: {filename} ({e})")
        return False

    # kopiujemy do ./data (żeby ścieżki były zgodne z zadaniem)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if not out_path.exists() or out_path.stat().st_size != Path(cache_path).stat().st_size:
        # kopiowanie z paskiem postępu
        total = Path(cache_path).stat().st_size
        with open(cache_path, "rb") as src, open(out_path, "wb") as dst:
            pbar = tqdm(total=total, unit="B", unit_scale=True, unit_divisor=1024, desc=f"copy: {filename}", mininterval=0.5)
            while True:
                chunk = src.read(8 * 1024 * 1024)
                if not chunk:
                    break
                dst.write(chunk)
                pbar.update(len(chunk))
            pbar.close()
    return True


results = []

for fname in FILES:
    out_path = DATA_DIR / fname

    print(f"\n=== {fname} ===")
    got_from_hf = try_hf_download(fname, out_path)

    if got_from_hf:
        print(f"[ok] pobrano z HF -> {out_path} ({human_bytes(out_path.stat().st_size)})")
        results.append({"file": fname, "source": "huggingface_hub", "path": str(out_path), "bytes": out_path.stat().st_size})
        continue

    # fallback: bezpośredni download z oficjalnego źródła KILT
    url = KILT_URLS[fname]
    stat = download_stream(url, out_path, overwrite=False, show_progress=True)
    print(f"[ok] pobrano z URL -> {out_path} | mode={stat['mode']} | size={human_bytes(stat['bytes'])}")
    results.append({"file": fname, "source": "kilt_cdn", "url": url, "path": stat["path"], "bytes": stat["bytes"], "remote_bytes": stat.get("remote_bytes")})

# --- Wyniki (Zadanie 1) ---
print("\n\nWyniki (Zadanie 1):")
for r in results:
    src = r["source"]
    size = human_bytes(r.get("bytes"))
    print(f" - {r['file']}: {size}  [{src}] -> {r['path']}")

# szybki podgląd (uwaga: nie wyświetlamy wiedzy źródłowej — jest ogromna; podgląd 1 linii)
for fname in ["nq-train-kilt.jsonl", "nq-dev-kilt.jsonl"]:
    preview_jsonl(DATA_DIR / fname, n=2)

# KS: tylko 1 linia (żeby nie spamować)
preview_jsonl(DATA_DIR / "kilt_knowledgesource.jsonl", n=1)


# --- Wnioski do zadania (Zadanie 1) ---
# (na tym etapie: wnioski "techniczne" — czy pliki są dostępne i poprawnie zapisane)
print("\nWnioski do zadania 1:")
print(" - Wszystkie wymagane pliki zostały zapisane w katalogu ./data.")
print(" - Podgląd pierwszych linii sugeruje poprawny format JSONL (po jednym obiekcie JSON na linię).")


# %% [markdown]
# ### 3.2 Zadanie 2 — Wstępna obróbka KS
# 
# W tym zadaniu przygotowujemy plik `kilt_knowledgesource_preprocessed.jsonl` na bazie
# `kilt_knowledgesource.jsonl`.
# 
# **Wymagania (dla każdego rekordu):**
# - `wikipedia_id` i `wikipedia_title`: stringi oczyszczone z białych znaków na brzegach (`strip`)
# - `text`: zawsze typu `str` (`None`/braki → `""`, inne typy → `str(...)`; lista → złączenie)
# - `text`: znormalizowany whitespace (`\n`, `\t`, wielokrotne spacje → pojedyncza spacja; dodatkowo `strip`)
# - pomijamy rekordy, w których `text` jest pusty po normalizacji

# %%
# Zadanie 2: wstępna obróbka KS (streaming, z paskiem postępu)
import re
import json
import datetime
from pathlib import Path

KS_IN  = DATA_DIR / "kilt_knowledgesource.jsonl"
KS_OUT = DATA_DIR / "kilt_knowledgesource_preprocessed.jsonl"
TASK2_STATS = NOTEBOOK_DIR / "task2_stats.json"

FORCE_REBUILD = False        # ustaw True, jeśli chcesz wymusić ponowne przetwarzanie
COMPUTE_TEXT_BYTES = True    # ustaw False, jeśli chcesz przyspieszyć (bez liczenia bajtów pola 'text')

WS_RE = re.compile(r"\s+")

def _to_text(x) -> str:
    """Zamienia dowolne pole 'text' na string zgodnie z wymaganiami."""
    if x is None:
        return ""
    if isinstance(x, str):
        return x
    # KILT KS często ma list[str]
    if isinstance(x, (list, tuple)):
        parts = []
        for it in x:
            if it is None:
                continue
            parts.append(it if isinstance(it, str) else str(it))
        return "".join(parts)
    return str(x)

def normalize_ws(s: str) -> str:
    # \s+ obejmuje spacje, taby, nowe linie itd.
    return WS_RE.sub(" ", s).strip()

def _load_json_bytes(b: bytes):
    # orjson (jeśli jest) jest zwykle szybsze i działa na bytes bez decode
    try:
        import orjson  # type: ignore
        return orjson.loads(b)
    except Exception:
        return json.loads(b.decode("utf-8", errors="replace"))

def _dump_json_bytes(obj) -> bytes:
    try:
        import orjson  # type: ignore
        return orjson.dumps(obj)
    except Exception:
        return json.dumps(obj, ensure_ascii=False).encode("utf-8")

def enrich_task2_stats(stats: dict) -> dict:
    """Dopisuje pochodne statystyki wyjaśniające, skąd bierze się spadek rozmiaru pliku."""
    stats = dict(stats)

    inp = int(stats.get("input_size_bytes") or 0)
    out = int(stats.get("output_size_bytes") or 0)
    raw_text = stats.get("raw_text_bytes_utf8")
    clean_text = stats.get("clean_text_bytes_utf8")
    removed_text = stats.get("removed_text_bytes_utf8")

    if raw_text is None or clean_text is None:
        return stats

    raw_text = int(raw_text)
    clean_text = int(clean_text)
    removed_text = int(removed_text if removed_text is not None else max(0, raw_text - clean_text))

    input_overhead = max(0, inp - raw_text)
    output_overhead = max(0, out - clean_text)
    removed_overhead = max(0, input_overhead - output_overhead)
    total_delta = max(0, inp - out)
    explained_delta = removed_overhead + removed_text

    stats.update({
        "input_overhead_bytes_est": int(input_overhead),
        "output_overhead_bytes_est": int(output_overhead),
        "removed_overhead_bytes_est": int(removed_overhead),
        "input_text_share_pct": float(100.0 * raw_text / inp) if inp else None,
        "input_overhead_share_pct": float(100.0 * input_overhead / inp) if inp else None,
        "output_text_share_pct": float(100.0 * clean_text / out) if out else None,
        "output_overhead_share_pct": float(100.0 * output_overhead / out) if out else None,
        "removed_overhead_pct_vs_file_delta": float(100.0 * removed_overhead / total_delta) if total_delta else None,
        "removed_text_pct_vs_file_delta": float(100.0 * removed_text / total_delta) if total_delta else None,
        "explained_file_delta_bytes_est": int(explained_delta),
        "explained_file_delta_pct_est": float(100.0 * explained_delta / total_delta) if total_delta else None,
    })
    return stats

def first_nonempty_line(path: Path) -> bytes:
    with open(path, "rb") as f:
        for ln in f:
            if ln.strip():
                return ln.rstrip(b"\n")
    raise RuntimeError(f"Nie znaleziono niepustej linii w pliku: {path}")

def preprocess_ks(in_path: Path, out_path: Path, stats_path: Path, *, compute_text_bytes: bool) -> dict:
    in_path = Path(in_path)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    stats_path.parent.mkdir(parents=True, exist_ok=True)

    input_size = in_path.stat().st_size

    n_seen = 0
    n_written = 0
    n_skipped_empty = 0

    # „ile tekstu usunięto” liczymy na poziomie sumy bajtów UTF-8 w polu text
    raw_text_bytes = 0 if compute_text_bytes else None
    clean_text_bytes = 0 if compute_text_bytes else None

    t0 = datetime.datetime.now().isoformat(timespec="seconds")

    pbar = tqdm(
        total=input_size,
        unit="B",
        unit_scale=True,
        unit_divisor=1024,
        desc="Preprocess KS (bytes)",
        mininterval=0.5,
    )

    with open(in_path, "rb") as fin, open(out_path, "wb", buffering=8 * 1024 * 1024) as fout:
        for line in fin:
            if not line.strip():
                pbar.update(len(line))
                continue

            n_seen += 1
            pbar.update(len(line))

            obj = _load_json_bytes(line)

            wid = str(obj.get("wikipedia_id", "")).strip()
            title = str(obj.get("wikipedia_title", "")).strip()

            raw_txt = _to_text(obj.get("text", ""))
            clean_txt = normalize_ws(raw_txt)

            # zliczanie bajtów (opcjonalne — kosztuje CPU)
            if compute_text_bytes:
                raw_text_bytes += len(raw_txt.encode("utf-8", errors="ignore"))       # type: ignore[operator]
                clean_text_bytes += len(clean_txt.encode("utf-8", errors="ignore"))   # type: ignore[operator]

            if not clean_txt:
                n_skipped_empty += 1
                continue

            rec = {
                "wikipedia_id": wid,
                "wikipedia_title": title,
                "text": clean_txt,
            }

            # zapis JSONL (preferuj orjson jeśli jest)
            try:
                import orjson  # type: ignore
                fout.write(orjson.dumps(rec) + b"\n")
            except Exception:
                fout.write((json.dumps(rec, ensure_ascii=False) + "\n").encode("utf-8"))

            n_written += 1

            if n_written % 200000 == 0:
                pbar.set_postfix(written=n_written, skipped=n_skipped_empty)

    pbar.close()

    output_size = out_path.stat().st_size if out_path.exists() else 0

    # tekst usunięty (opcjonalnie)
    removed_text_bytes = None
    removed_text_pct = None
    if compute_text_bytes and raw_text_bytes is not None and clean_text_bytes is not None and raw_text_bytes > 0:
        removed_text_bytes = max(0, raw_text_bytes - clean_text_bytes)
        removed_text_pct = 100.0 * removed_text_bytes / raw_text_bytes

    file_delta_bytes = input_size - output_size
    file_delta_pct = (100.0 * file_delta_bytes / input_size) if input_size else 0.0

    stats = {
        "started_at": t0,
        "input_path": str(in_path),
        "output_path": str(out_path),
        "input_size_bytes": int(input_size),
        "output_size_bytes": int(output_size),
        "file_size_delta_bytes": int(file_delta_bytes),
        "file_size_delta_pct": float(file_delta_pct),
        "records_seen": int(n_seen),
        "records_written": int(n_written),
        "records_skipped_empty_text": int(n_skipped_empty),
        "compute_text_bytes": bool(compute_text_bytes),
        "raw_text_bytes_utf8": int(raw_text_bytes) if raw_text_bytes is not None else None,
        "clean_text_bytes_utf8": int(clean_text_bytes) if clean_text_bytes is not None else None,
        "removed_text_bytes_utf8": int(removed_text_bytes) if removed_text_bytes is not None else None,
        "removed_text_pct_vs_raw_text": float(removed_text_pct) if removed_text_pct is not None else None,
    }
    stats = enrich_task2_stats(stats)

    tmp = stats_path.with_suffix(stats_path.suffix + ".tmp")
    tmp.write_text(json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(stats_path)

    return stats

# --- uruchom (albo wczytaj wyniki jeśli już są) ---
if KS_OUT.exists() and TASK2_STATS.exists() and not FORCE_REBUILD:
    print("[info] Plik wynikowy i statystyki już istnieją -> pomijam ponowne przetwarzanie.")
    stats = json.loads(TASK2_STATS.read_text(encoding="utf-8"))
else:
    if KS_OUT.exists() and FORCE_REBUILD:
        try:
            KS_OUT.unlink()
        except Exception:
            pass
    stats = preprocess_ks(KS_IN, KS_OUT, TASK2_STATS, compute_text_bytes=COMPUTE_TEXT_BYTES)

stats = enrich_task2_stats(stats)

# --- Raport / wyniki ---
print("\nWyniki (Zadanie 2):")
print(f" - input : {KS_IN}  | {human_bytes(stats['input_size_bytes'])}")
print(f" - output: {KS_OUT} | {human_bytes(stats['output_size_bytes'])}")
print(f" - różnica rozmiaru pliku: {human_bytes(stats['file_size_delta_bytes'])}  ({stats['file_size_delta_pct']:.2f}%)")
print(f" - rekordy: seen={stats['records_seen']:,}  written={stats['records_written']:,}  skipped_empty_text={stats['records_skipped_empty_text']:,}")

if stats.get("compute_text_bytes") and stats.get("raw_text_bytes_utf8") is not None:
    print("\nSzacunek usuniętego tekstu (na polu 'text', UTF-8):")
    print(f" - raw_text_bytes   : {human_bytes(stats['raw_text_bytes_utf8'])}")
    print(f" - clean_text_bytes : {human_bytes(stats['clean_text_bytes_utf8'])}")
    print(f" - removed_text     : {human_bytes(stats['removed_text_bytes_utf8'])}  ({stats['removed_text_pct_vs_raw_text']:.2f}%)")

    print("\nSkąd wynika prawie 50% zmniejszenie wielkości pliku?")
    print(f" - wejście  = tekst + narzut struktury JSON/meta")
    print(f"            tekst                : {human_bytes(stats['raw_text_bytes_utf8'])}  ({stats['input_text_share_pct']:.2f}% pliku wejściowego)")
    print(f"            narzut JSON/meta     : {human_bytes(stats['input_overhead_bytes_est'])}  ({stats['input_overhead_share_pct']:.2f}% pliku wejściowego)")
    print(f" - wyjście  = tekst + mały narzut JSON/meta")
    print(f"            tekst                : {human_bytes(stats['clean_text_bytes_utf8'])}  ({stats['output_text_share_pct']:.2f}% pliku wynikowego)")
    print(f"            narzut JSON/meta     : {human_bytes(stats['output_overhead_bytes_est'])}  ({stats['output_overhead_share_pct']:.2f}% pliku wynikowego)")
    print(f" - z całej redukcji {human_bytes(stats['file_size_delta_bytes'])}:")
    print(f"            usunięty narzut      : {human_bytes(stats['removed_overhead_bytes_est'])}  ({stats['removed_overhead_pct_vs_file_delta']:.2f}% całej redukcji)")
    print(f"            usunięte znaki textu : {human_bytes(stats['removed_text_bytes_utf8'])}  ({stats['removed_text_pct_vs_file_delta']:.4f}% całej redukcji)")
    print(' - Wniosek: spadek rozmiaru nie wynika z "wycięcia" treści artykułów,')
    print("   tylko prawie w całości ze zmiany reprezentacji danych:")
    print("   • pole 'text' było listą wielu stringów JSON, a po obróbce jest jednym stringiem,")
    print("   • znikają nawiasy listy, przecinki, cudzysłowy i część escape'ów,")
    print("   • usuwane jest też redundantne pole '_id' (duplikujące wikipedia_id).")
else:
    print("\nSzacunek usuniętego tekstu (pole 'text'): pominięty (COMPUTE_TEXT_BYTES=False).")
    print(" - W razie potrzeby ustaw COMPUTE_TEXT_BYTES=True i uruchom ponownie (może być wolniejsze).")

print(f"\n[ok] zapisano statystyki: {TASK2_STATS}")

# podgląd 1 rekordu z wyniku
preview_jsonl(KS_OUT, n=1)

# mały przykład na 1 rekordzie: narzut reprezentacji listy vs jednego stringa
try:
    raw_line = first_nonempty_line(KS_IN)
    out_line = first_nonempty_line(KS_OUT)

    raw_obj = _load_json_bytes(raw_line)
    raw_text_field = raw_obj.get("text", "")
    raw_text_joined = _to_text(raw_text_field)
    clean_text = normalize_ws(raw_text_joined)

    print("\nPrzykład 1 rekordu (intuicyjnie, skąd bierze się narzut):")
    print(f" - długość całej linii wejściowej : {human_bytes(len(raw_line))}")
    print(f" - długość całej linii wyjściowej : {human_bytes(len(out_line))}")
    print(f" - typ pola 'text' w wejściu      : {type(raw_text_field).__name__}")

    if isinstance(raw_text_field, (list, tuple)):
        list_json_bytes = len(_dump_json_bytes(raw_text_field))
        str_json_bytes = len(_dump_json_bytes(raw_text_joined))
        print(f" - liczba elementów listy 'text'  : {len(raw_text_field):,}")
        print(f" - 'text' jako lista JSON         : {human_bytes(list_json_bytes)}")
        print(f" - ten sam tekst jako 1 string    : {human_bytes(str_json_bytes)}")
        print(f" - różnica tylko w reprezentacji  : {human_bytes(max(0, list_json_bytes - str_json_bytes))}")

    print(f" - bajty tekstu przed normalizacją : {human_bytes(len(raw_text_joined.encode('utf-8', errors='ignore')))}")
    print(f" - bajty tekstu po normalizacji    : {human_bytes(len(clean_text.encode('utf-8', errors='ignore')))}")
except Exception as e:
    print(f"\n[warn] Nie udało się przygotować przykładu 1 rekordu: {e}")

# --- Wnioski (auto-szkic) ---
print("\nWnioski do zadania 2 (auto-szkic):")
kept_pct = (100.0 * stats['records_written'] / stats['records_seen']) if stats['records_seen'] else 0.0
print(f" - Po normalizacji zapisano {stats['records_written']:,}/{stats['records_seen']:,} rekordów ({kept_pct:.2f}%).")
if stats.get('removed_text_pct_vs_raw_text') is not None:
    print(f" - Z samego pola 'text' usunięto tylko {stats['removed_text_pct_vs_raw_text']:.2f}% bajtów, więc spadek rozmiaru pliku nie wynika z utraty treści.")
if stats.get('removed_overhead_pct_vs_file_delta') is not None:
    print(f" - Około {stats['removed_overhead_pct_vs_file_delta']:.2f}% redukcji rozmiaru pochodzi z usunięcia narzutu reprezentacji JSON/meta, a nie z czyszczenia tekstu.")
print(" - Plik wynikowy jest mniejszy, co ułatwia dalszą obróbkę (dzielenie na pasaże w zadaniu 3).")

# %% [markdown]
# **Wyniki (Zadanie 2)** oraz **wnioski (auto-szkic)** pojawią się w output komórki powyżej
# (po uruchomieniu notebooka). Dodatkowo statystyki są zapisane do pliku
# `notebooks/notebook_1/task2_stats.json`, żeby łatwo przenieść liczby do sprawozdania.
# 

# %% [markdown]
# ### 3.3 Zadanie 3 — Przygotowanie psgs_w100

# %%
# Zadanie 3: przygotowanie psgs_w100.jsonl (streaming + multiprocessing + tqdm po bajtach)
import os
import json
import datetime
import multiprocessing as mp
from pathlib import Path

KS_PREP = DATA_DIR / "kilt_knowledgesource_preprocessed.jsonl"
PSGS_OUT = DATA_DIR / "psgs_w100.jsonl"
TASK3_STATS = NOTEBOOK_DIR / "task3_stats.json"

FORCE_REBUILD_3 = False

WORDS_PER_CHUNK = 100
MIN_WORDS = 20

# Równoległość (CPU)
NUM_WORKERS_3 = min(4, os.cpu_count() or 1)
CHUNKSIZE_3 = 16   # IPC vs throughput (spróbuj 32/64 jeśli chcesz)

# Debug / szybki test:
LIMIT_PAGES = 0    # 0=całość; np. 10000 dla szybkiego testu

# --- worker globals ---
_W3_ORJSON = None
_W3_JSON = json
_W3_WORDS_PER_CHUNK = WORDS_PER_CHUNK
_W3_MIN_WORDS = MIN_WORDS

# histogram bins dla WORDS_PER_CHUNK=100:
# 20-29, 30-39, 40-49, 50-59, 60-69, 70-79, 80-89, 90-99, 100
_H3_BIN_LABELS = ["20-29","30-39","40-49","50-59","60-69","70-79","80-89","90-99","100"]
_H3_BIN_N = len(_H3_BIN_LABELS)

def _w3_init(words_per_chunk: int, min_words: int):
    global _W3_ORJSON, _W3_WORDS_PER_CHUNK, _W3_MIN_WORDS
    _W3_WORDS_PER_CHUNK = int(words_per_chunk)
    _W3_MIN_WORDS = int(min_words)
    try:
        import orjson  # type: ignore
        _W3_ORJSON = orjson
    except Exception:
        _W3_ORJSON = None

def _w3_load(b: bytes):
    if _W3_ORJSON is not None:
        return _W3_ORJSON.loads(b)
    return _W3_JSON.loads(b.decode("utf-8", errors="replace"))

def _w3_dump_jsonl(obj) -> bytes:
    if _W3_ORJSON is not None:
        return _W3_ORJSON.dumps(obj) + b"\n"
    return (_W3_JSON.dumps(obj, ensure_ascii=False) + "\n").encode("utf-8")

def _w3_bin_idx(word_count: int) -> int:
    # Dopasowane do WORDS_PER_CHUNK=100 i MIN_WORDS=20 (jak w zadaniu).
    if word_count >= 100:
        return 8
    # 20..99 -> 0..7
    return max(0, min(7, (word_count - 20) // 10))

def _w3_process_page(line: bytes):
    """Przetwarza 1 stronę -> zwraca (blob_bytes_or_None, n_passages, page_has_any, sum_words, hist_list)."""
    obj = _w3_load(line)

    wid = str(obj.get("wikipedia_id", "")).strip()
    title = str(obj.get("wikipedia_title", "")).strip()
    text = obj.get("text", "")
    if text is None:
        text = ""
    if not isinstance(text, str):
        text = str(text)

    toks = text.split()
    if not toks:
        return (None, 0, 0, 0, [0]*_H3_BIN_N)

    out_lines = []
    n_pass = 0
    sum_words = 0
    hist = [0] * _H3_BIN_N

    chunk_id = 0
    wpc = _W3_WORDS_PER_CHUNK
    for i in range(0, len(toks), wpc):
        chunk = toks[i:i+wpc]
        if len(chunk) < _W3_MIN_WORDS:
            chunk_id += 1
            continue

        chunk_text = " ".join(chunk)
        rec = {
            "id": f"{wid}_{chunk_id}",
            "wikipedia_id": wid,
            "chunk_id": int(chunk_id),
            "title": title,
            "text": chunk_text,
        }
        out_lines.append(_w3_dump_jsonl(rec))
        n_pass += 1
        wc = len(chunk)
        sum_words += wc
        hist[_w3_bin_idx(wc)] += 1
        chunk_id += 1

    if not out_lines:
        return (None, 0, 0, 0, hist)

    blob = b"".join(out_lines)
    return (blob, n_pass, 1, sum_words, hist)

def build_psgs_w100(in_path: Path, out_path: Path, stats_path: Path) -> dict:
    in_path = Path(in_path)
    out_path = Path(out_path)
    stats_path = Path(stats_path)

    in_size = in_path.stat().st_size
    t0 = datetime.datetime.now().isoformat(timespec="seconds")

    # liczniki
    pages_seen = 0
    pages_with_any = 0
    passages_written = 0
    sum_words = 0
    hist_total = [0]*_H3_BIN_N

    # progress: po bajtach wejścia (ETA bez liczenia linii)
    pbar = tqdm(
        total=in_size,
        unit="B",
        unit_scale=True,
        unit_divisor=1024,
        desc=f"Task3: KS->psgs_w100 (workers={NUM_WORKERS_3})",
        mininterval=0.5,
    )

    # Linux/Jupyter: fork jest najprostszy
    ctx = mp.get_context("fork")

    def iter_lines(fin):
        nonlocal pages_seen
        for ln in fin:
            pbar.update(len(ln))
            if not ln.strip():
                continue
            pages_seen += 1
            yield ln
            if LIMIT_PAGES and pages_seen >= LIMIT_PAGES:
                break

    out_path.parent.mkdir(parents=True, exist_ok=True)
    stats_path.parent.mkdir(parents=True, exist_ok=True)

    with open(in_path, "rb") as fin, open(out_path, "wb", buffering=16*1024*1024) as fout:
        with ctx.Pool(
            processes=NUM_WORKERS_3,
            initializer=_w3_init,
            initargs=(WORDS_PER_CHUNK, MIN_WORDS),
        ) as pool:
            for blob, n_pass, page_has_any, sw, hist in pool.imap(
                _w3_process_page,
                iter_lines(fin),
                chunksize=CHUNKSIZE_3,
            ):
                if blob is not None:
                    fout.write(blob)
                passages_written += int(n_pass)
                pages_with_any += int(page_has_any)
                sum_words += int(sw)
                # hist
                for i, v in enumerate(hist):
                    hist_total[i] += int(v)

                if passages_written and passages_written % 500000 == 0:
                    pbar.set_postfix(pages=pages_seen, passages=passages_written)

    pbar.close()

    out_size = out_path.stat().st_size if out_path.exists() else 0
    avg_words = (sum_words / passages_written) if passages_written else 0.0

    stats = {
        "started_at": t0,
        "input_path": str(in_path),
        "output_path": str(out_path),
        "input_size_bytes": int(in_size),
        "output_size_bytes": int(out_size),
        "pages_seen": int(pages_seen),
        "pages_with_any_passage": int(pages_with_any),
        "passages_written": int(passages_written),
        "words_per_chunk": int(WORDS_PER_CHUNK),
        "min_words": int(MIN_WORDS),
        "avg_words_per_passage": float(avg_words),
        "hist_word_counts": {
            "labels": _H3_BIN_LABELS,
            "counts": hist_total,
        },
        "parallel": {
            "num_workers": int(NUM_WORKERS_3),
            "chunksize": int(CHUNKSIZE_3),
            "start_method": "fork",
        },
        "limit_pages": int(LIMIT_PAGES),
    }

    tmp = stats_path.with_suffix(stats_path.suffix + ".tmp")
    tmp.write_text(json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(stats_path)

    return stats

# --- uruchom / wczytaj jeśli istnieje ---
if PSGS_OUT.exists() and TASK3_STATS.exists() and not FORCE_REBUILD_3 and (LIMIT_PAGES == 0):
    print("[info] psgs_w100.jsonl i task3_stats.json istnieją -> pomijam ponowne generowanie.")
    stats3 = json.loads(TASK3_STATS.read_text(encoding="utf-8"))
else:
    if PSGS_OUT.exists() and FORCE_REBUILD_3:
        try:
            PSGS_OUT.unlink()
        except Exception:
            pass
    stats3 = build_psgs_w100(KS_PREP, PSGS_OUT, TASK3_STATS)

# --- Raport / wyniki (Task 3) ---
print("\nWyniki (Zadanie 3):")
print(f" - input : {KS_PREP}  | {human_bytes(stats3['input_size_bytes'])}")
print(f" - output: {PSGS_OUT} | {human_bytes(stats3['output_size_bytes'])}")
print(f" - pages_seen={stats3['pages_seen']:,}  pages_with_any_passage={stats3['pages_with_any_passage']:,}")
print(f" - passages_written={stats3['passages_written']:,}  avg_words_per_passage={stats3['avg_words_per_passage']:.2f}")
print(f" - parallel: workers={stats3['parallel']['num_workers']} chunksize={stats3['parallel']['chunksize']} start={stats3['parallel']['start_method']}")
print(f" - stats saved: {TASK3_STATS}")

# histogram jako tabela
try:
    import pandas as pd
    try:
        from IPython.display import display  # type: ignore
    except Exception:
        display = None
    df_hist = pd.DataFrame({
        "words_range": stats3["hist_word_counts"]["labels"],
        "count": stats3["hist_word_counts"]["counts"],
    })
    total = df_hist["count"].sum()
    df_hist["pct"] = (100.0 * df_hist["count"] / total) if total else 0.0
    print(df_hist.to_string(index=False)) if display is None else display(df_hist)
except Exception:
    print("Histogram (counts):", list(zip(stats3["hist_word_counts"]["labels"], stats3["hist_word_counts"]["counts"])))

# podgląd 2 rekordów z wyjścia
preview_jsonl(PSGS_OUT, n=2)

print("\nWnioski do zadania 3 (auto-szkic):")
print(" - Tekst z każdej strony podzielono na fragmenty po 100 słów (z odrzuceniem fragmentów < 20 słów).")
print(" - Dane zapisano w formacie JSONL (1 pasaż na linię), co jest wygodne do budowy indeksów (BM25/DPR) w kolejnych zadaniach.")


# %% [markdown]
# Statystyki zapisują się do `notebooks/notebook_1/task3_stats.json`.

# %% [markdown]
# ### 3.4 Zadanie 4 — Przygotowanie `nq-train-kilt` i `nq-test-kilt`
# 
# W tym zadaniu najpierw filtrujemy `nq-train-kilt.jsonl`, usuwając wszystkie pytania bez provenance, a następnie deterministycznie wycinamy z tak przygotowanego zbioru split testowy o liczności równej `nq-dev-kilt.jsonl` (bez duplikatów względem `dev`).
# 

# %%
# Zadanie 4: przygotowanie nq-train-kilt.jsonl i nq-test-kilt.jsonl
# 1) filtrujemy train: usuwamy pytania bez provenance
# 2) z przefiltrowanego train losujemy deterministycznie test o liczności dev
# 3) zapisujemy test oraz finalny train po "wycięciu" pytań testowych
#
# Wersja poprawiona:
# - zawsze preferuje backup oryginalnego train jako źródło do rebuildu,
# - waliduje JSONL z numerem błędnej linii,
# - zapisuje rekordy ponownie jako kanoniczny JSONL (nie kopiuje surowych linii),
# - dzięki temu nie przenosi ewentualnych uszkodzonych / sklejonych rekordów.

import json
import random
import shutil
from pathlib import Path

try:
    from tqdm.auto import tqdm
except Exception:
    def tqdm(x, **kwargs):
        return x

TRAIN_PATH = DATA_DIR / "nq-train-kilt.jsonl"
TRAIN_BACKUP_PATH = DATA_DIR / "nq-train-kilt.original.jsonl"
DEV_PATH = DATA_DIR / "nq-dev-kilt.jsonl"
TEST_PATH = DATA_DIR / "nq-test-kilt.jsonl"
TASK4_STATS = NOTEBOOK_DIR / "task4_stats.json"

# Ustawione na True, bo obecny train został uszkodzony i trzeba go odbudować.
# Po poprawnym przebudowaniu możesz zmienić z powrotem na False.
FORCE_REBUILD_4 = True
KEEP_TRAIN_BACKUP = True

def _load_json_bytes(b: bytes):
    try:
        import orjson  # type: ignore
        return orjson.loads(b)
    except Exception:
        return json.loads(b.decode("utf-8", errors="replace"))

def _dump_jsonl_bytes(obj) -> bytes:
    try:
        import orjson  # type: ignore
        return orjson.dumps(obj) + b"\n"
    except Exception:
        return (json.dumps(obj, ensure_ascii=False) + "\n").encode("utf-8")

def iter_jsonl_bytes(path: Path):
    with open(path, "rb") as f:
        for ln in f:
            if ln.strip():
                yield ln

def iter_jsonl_records(path: Path):
    with open(path, "rb") as f:
        for lineno, ln in enumerate(f, 1):
            if not ln.strip():
                continue
            try:
                ex = _load_json_bytes(ln)
            except Exception as e:
                preview = ln[:500].decode("utf-8", errors="replace")
                raise ValueError(
                    f"Niepoprawny JSONL w pliku {path} w linii {lineno}: {e}\n"
                    f"Podgląd: {preview}"
                ) from e
            if not isinstance(ex, dict):
                raise ValueError(f"Rekord w {path}, linia {lineno}, nie jest obiektem JSON.")
            yield lineno, ex

def validate_kilt_jsonl(path: Path, *, require_full_kilt: bool = True) -> None:
    checked = 0
    for lineno, ex in iter_jsonl_records(path):
        checked += 1
        if require_full_kilt:
            if "id" not in ex or "input" not in ex:
                preview = json.dumps(ex, ensure_ascii=False)[:500]
                raise ValueError(
                    f"Plik {path} nie wygląda na poprawny KILT JSONL. "
                    f"Linia {lineno} nie zawiera pełnego rekordu ('id' i 'input'). "
                    f"Podgląd: {preview}"
                )
    print(f"[ok] validate_jsonl: {path} | records={checked:,}")

def extract_gold_wids(ex: dict):
    gold = set()
    outs = ex.get("output") or []
    if not isinstance(outs, list):
        return gold, 0
    prov_total = 0
    for out in outs:
        if not isinstance(out, dict):
            continue
        provs = out.get("provenance") or []
        if not isinstance(provs, list):
            continue
        prov_total += len(provs)
        for p in provs:
            if not isinstance(p, dict):
                continue
            wid = p.get("wikipedia_id")
            if wid is None:
                continue
            try:
                gold.add(int(wid))
            except Exception:
                try:
                    gold.add(int(str(wid)))
                except Exception:
                    pass
    return gold, prov_total

def has_any_provenance(ex: dict) -> bool:
    _, prov_total = extract_gold_wids(ex)
    return prov_total > 0

def compute_split_stats(path: Path):
    n = 0
    n_with_any_prov = 0
    prov_records = 0
    wids = set()
    for _, ex in iter_jsonl_records(path):
        n += 1
        gold, prov_n = extract_gold_wids(ex)
        prov_records += prov_n
        if prov_n > 0:
            n_with_any_prov += 1
        wids.update(gold)
    return {
        "path": str(path),
        "questions": int(n),
        "questions_with_any_provenance": int(n_with_any_prov),
        "provenance_records_total": int(prov_records),
        "unique_gold_wikipedia_id": int(len(wids)),
        "wids_set": wids,  # do dalszych obliczeń; nie zapisujemy do JSON
    }

def choose_train_source(train_path: Path, backup_path: Path) -> Path:
    # Zawsze preferujemy backup jako źródło prawdy do rebuildów.
    if backup_path.exists():
        print(f"[info] używam backupu train jako źródła: {backup_path}")
        return backup_path

    if KEEP_TRAIN_BACKUP:
        shutil.copy2(train_path, backup_path)
        print(f"[info] backup oryginalnego train zapisano do: {backup_path}")
        return backup_path

    print(f"[warn] backup wyłączony -> używam bieżącego pliku train jako źródła: {train_path}")
    return train_path

# --- uruchom / wczytaj jeśli istnieje ---
if TRAIN_PATH.exists() and TEST_PATH.exists() and TASK4_STATS.exists() and not FORCE_REBUILD_4:
    print("[info] nq-train-kilt.jsonl, nq-test-kilt.jsonl i task4_stats.json istnieją -> pomijam ponowne generowanie.")
    stats4 = json.loads(TASK4_STATS.read_text(encoding="utf-8"))
else:
    train_source_path = choose_train_source(TRAIN_PATH, TRAIN_BACKUP_PATH)

    # Walidacja wejścia przed przebudową
    validate_kilt_jsonl(train_source_path, require_full_kilt=True)
    validate_kilt_jsonl(DEV_PATH, require_full_kilt=True)

    # 1) wczytaj dev ids + policz N
    dev_ids = set()
    dev_n = 0
    for _, ex in iter_jsonl_records(DEV_PATH):
        qid = str(ex.get("id", "")).strip()
        if not qid:
            continue
        dev_ids.add(qid)
        dev_n += 1
    print(f"[dev] questions={dev_n:,} unique_ids={len(dev_ids):,}")

    # 2) reservoir sampling testu z przefiltrowanego train
    rng = random.Random(SEED)
    reservoir = []
    seen_train_ids = set()

    source_questions_total = 0
    source_questions_with_any_provenance = 0
    removed_no_provenance = 0
    eligible_after_filtering_dev = 0
    duplicate_train_ids_skipped_for_sampling = 0

    for _, ex in tqdm(
        iter_jsonl_records(train_source_path),
        desc="Task4: sampling test from filtered train",
        unit="q",
        mininterval=0.5,
    ):
        source_questions_total += 1

        if not has_any_provenance(ex):
            removed_no_provenance += 1
            continue

        source_questions_with_any_provenance += 1

        qid = str(ex.get("id", "")).strip()
        if not qid:
            continue
        if qid in dev_ids:
            continue
        if qid in seen_train_ids:
            duplicate_train_ids_skipped_for_sampling += 1
            continue

        seen_train_ids.add(qid)
        eligible_after_filtering_dev += 1

        if len(reservoir) < dev_n:
            reservoir.append(ex)
        else:
            j = rng.randrange(eligible_after_filtering_dev)
            if j < dev_n:
                reservoir[j] = ex

    if len(reservoir) < dev_n:
        raise RuntimeError(
            f"Za mało przykładów w train po odfiltrowaniu pytań bez provenance i dev: "
            f"got={len(reservoir)}, need={dev_n}"
        )

    sampled_test_ids = {str(ex.get("id", "")).strip() for ex in reservoir if str(ex.get("id", "")).strip()}
    if len(sampled_test_ids) != dev_n:
        raise RuntimeError(
            f"Niespójny test: oczekiwano {dev_n} unikalnych id, otrzymano {len(sampled_test_ids)}"
        )

    # 3) zapis test — zawsze jako świeżo serializowany JSONL
    test_tmp = TEST_PATH.with_suffix(TEST_PATH.suffix + ".tmp")
    with open(test_tmp, "wb", buffering=8 * 1024 * 1024) as out:
        for ex in reservoir:
            out.write(_dump_jsonl_bytes(ex))
    test_tmp.replace(TEST_PATH)
    print(f"[ok] wrote: {TEST_PATH} (questions={len(reservoir):,})")

    # 4) zapis finalnego train = oryginalny train bez pytań bez provenance i bez pytań testowych
    #    Uwaga: zapisujemy _dump_jsonl_bytes(ex), a nie surowe linie wejściowe.
    train_tmp = TRAIN_PATH.with_suffix(TRAIN_PATH.suffix + ".tmp")
    train_written = 0
    removed_to_test = 0

    with open(train_tmp, "wb", buffering=8 * 1024 * 1024) as out:
        for _, ex in tqdm(
            iter_jsonl_records(train_source_path),
            desc="Task4: rewrite filtered train",
            unit="q",
            mininterval=0.5,
        ):
            if not has_any_provenance(ex):
                continue

            qid = str(ex.get("id", "")).strip()
            if qid and qid in sampled_test_ids:
                removed_to_test += 1
                continue

            out.write(_dump_jsonl_bytes(ex))
            train_written += 1

    train_tmp.replace(TRAIN_PATH)
    print(f"[ok] wrote: {TRAIN_PATH} (questions={train_written:,})")

    # Walidacja wyjścia po przebudowie
    validate_kilt_jsonl(TRAIN_PATH, require_full_kilt=True)
    validate_kilt_jsonl(TEST_PATH, require_full_kilt=True)

    # 5) statystyki splitów (train/dev/test)
    train_s = compute_split_stats(TRAIN_PATH)
    dev_s = compute_split_stats(DEV_PATH)
    test_s = compute_split_stats(TEST_PATH)

    w_train = train_s["wids_set"]
    w_dev = dev_s["wids_set"]
    w_test = test_s["wids_set"]
    w_union = w_train | w_dev | w_test

    for s in (train_s, dev_s, test_s):
        s.pop("wids_set", None)

    stats4 = {
        "seed": int(SEED),
        "dev_questions_target": int(dev_n),
        "paths": {
            "train_source_original_or_backup": str(train_source_path),
            "train": str(TRAIN_PATH),
            "dev": str(DEV_PATH),
            "test": str(TEST_PATH),
            "train_backup": str(TRAIN_BACKUP_PATH) if TRAIN_BACKUP_PATH.exists() else None,
        },
        "filtering": {
            "source_questions_total": int(source_questions_total),
            "source_questions_with_any_provenance": int(source_questions_with_any_provenance),
            "removed_no_provenance": int(removed_no_provenance),
            "removed_no_provenance_pct": float(100.0 * removed_no_provenance / source_questions_total) if source_questions_total else 0.0,
        },
        "sampling": {
            "train_eligible_after_filtering_dev": int(eligible_after_filtering_dev),
            "duplicate_train_ids_skipped_for_sampling": int(duplicate_train_ids_skipped_for_sampling),
            "sampled_test_questions": int(len(reservoir)),
            "removed_from_train_to_test": int(removed_to_test),
        },
        "splits": {
            "train": train_s,
            "dev": dev_s,
            "test": test_s,
        },
        "coverage_unique_wikipedia_id": {
            "train": int(len(w_train)),
            "dev": int(len(w_dev)),
            "test": int(len(w_test)),
            "union": int(len(w_union)),
        },
        "overlaps_unique_wikipedia_id": {
            "train_dev": int(len(w_train & w_dev)),
            "train_test": int(len(w_train & w_test)),
            "dev_test": int(len(w_dev & w_test)),
        },
    }

    tmp = TASK4_STATS.with_suffix(TASK4_STATS.suffix + ".tmp")
    tmp.write_text(json.dumps(stats4, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(TASK4_STATS)

# --- raport / wyniki ---
print("\nWyniki (Zadanie 4):")
if "filtering" in stats4:
    print(
        f" - train source total={stats4['filtering']['source_questions_total']:,} | "
        f"with_provenance={stats4['filtering']['source_questions_with_any_provenance']:,} | "
        f"removed_no_provenance={stats4['filtering']['removed_no_provenance']:,} "
        f"({stats4['filtering']['removed_no_provenance_pct']:.2f}%)"
    )
if "sampling" in stats4:
    print(f" - eligible after filtering dev: {stats4['sampling']['train_eligible_after_filtering_dev']:,}")
    print(f" - sampled test questions: {stats4['sampling']['sampled_test_questions']:,}")
    print(f" - removed from final train to test: {stats4['sampling']['removed_from_train_to_test']:,}")

print(f" - final train questions: {stats4['splits']['train']['questions']:,}")
print(f" - dev questions: {stats4['splits']['dev']['questions']:,}")
print(f" - test questions: {stats4['splits']['test']['questions']:,} (powinno == dev)")
print(f" - zapisano: {TRAIN_PATH} oraz {TEST_PATH}")
print(f" - stats saved: {TASK4_STATS}")

# tabelka porównawcza (jeśli pandas jest)
try:
    import pandas as pd
    try:
        from IPython.display import display  # type: ignore
    except Exception:
        display = None

    rows = []
    for name in ["train", "dev", "test"]:
        s = stats4["splits"][name]
        rows.append({
            "split": name,
            "questions": s["questions"],
            "questions_with_any_provenance": s["questions_with_any_provenance"],
            "provenance_records_total": s["provenance_records_total"],
            "unique_gold_wikipedia_id": s["unique_gold_wikipedia_id"],
        })
    df = pd.DataFrame(rows)
    print(df.to_string(index=False)) if display is None else display(df)

    cov = stats4["coverage_unique_wikipedia_id"].copy()
    print("Coverage (unikalne wikipedia_id):", cov)
    print("Overlaps (unikalne wikipedia_id):", stats4["overlaps_unique_wikipedia_id"])
except Exception:
    pass

# podgląd 2 rekordów z test
preview_jsonl(TEST_PATH, n=2)

print("\nWnioski do zadania 4 (auto-szkic):")
print(" - Najpierw usunięto z train wszystkie pytania bez provenance, a dopiero potem przygotowano split test.")
print(" - Zbudowano test o liczności równej dev przez deterministyczne losowanie z przefiltrowanego train.")
print(" - Finalny nq-train-kilt.jsonl nie zawiera pytań testowych, więc train i test są rozłączne po id.")
print(" - Rekordy train/test zostały zapisane ponownie jako poprawny JSONL, co eliminuje problem sklejonych lub uszkodzonych linii.")
print(" - Wyliczono podstawowe statystyki splitów oraz pokrycie (unikalne wikipedia_id) dla train/dev/test i ich sumy.")

# %% [markdown]
# Statystyki z zadania 4 są zapisane w `notebooks/notebook_1/task4_stats.json`

# %% [markdown]
# ### 3.5 Zadanie 5 — Generator paczki datasetu

# %% [markdown]
# W tej części tworzymy generator paczki datasetu, który buduje katalog:
# 
# `dataset_ks_<mb_size>MB__tasks_<percentage_of_target_articles_in_KS>pct/`
# 
# Pakiet zawiera:
# - `passages.jsonl`
# - `train.jsonl`
# - `dev.jsonl`
# - `test.jsonl`
# - `statistics.json`
# 
# Interpretacja parametru `perc_of_tasks` w tym notebooku:
# 
# - `ks_size_mb` oznacza docelowy rozmiar pliku `passages.jsonl`, np. `100 MB`.
# - `perc_of_tasks` oznacza procent artykułów w KS, które są artykułami targetowymi,
#   czyli mają co najmniej jedno pytanie w splitach KILT/NQ.
# 
# Przykład:
# 
# `ks_size_mb=100`, `perc_of_tasks=3`
# 
# oznacza:
# 
# - zbuduj KS o rozmiarze około 100 MB,
# - około 3% unikalnych artykułów w tym KS ma być artykułami targetowymi,
# - pozostałe około 97% artykułów to tło/distractory,
# - splity `train/dev/test` zawierają wyłącznie pytania, których co najmniej jeden
#   gold `wikipedia_id` znajduje się w utworzonym KS.
# 
# Jeśli nie da się spełnić rozmiaru KS, proporcji artykułów targetowych albo warunku
# odpowiedzialności pytań w ramach KS, generator kończy działanie czytelnym błędem.

# %%
# Zadanie 5: generator paczki datasetu (bundle) — tworzymy skrypt CLI

import os
from pathlib import Path

SCRIPTS_DIR = PROJECT_ROOT / "scripts"
SCRIPTS_DIR.mkdir(parents=True, exist_ok=True)
SCRIPT_PATH = SCRIPTS_DIR / "build_dataset_bundle.py"

script = r'''#!/usr/bin/env python3
from __future__ import annotations

import argparse
import bisect
import hashlib
import json
import math
import os
import shutil
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

try:
    from tqdm import tqdm  # type: ignore
except Exception:
    tqdm = None  # type: ignore

try:
    import orjson  # type: ignore
except Exception:
    orjson = None  # type: ignore


SPLITS = ("train", "dev", "test")


# -----------------------
# Utils
# -----------------------
def h64(seed: int, s: str) -> int:
    key = str(seed).encode("utf-8")
    b = s.encode("utf-8")
    d = hashlib.blake2b(b, digest_size=8, key=key).digest()
    return int.from_bytes(d, "big", signed=False)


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


def json_loads_bytes(b: bytes) -> Any:
    if orjson is not None:
        return orjson.loads(b)
    return json.loads(b.decode("utf-8", errors="replace"))


def json_dumps_bytes(obj: Any) -> bytes:
    if orjson is not None:
        return orjson.dumps(obj) + b"\n"
    return (json.dumps(obj, ensure_ascii=False) + "\n").encode("utf-8")


def pct_tag(pct: float) -> str:
    return str(pct).rstrip("0").rstrip(".").replace(".", "p")


# -----------------------
# KILT helpers
# -----------------------
def extract_gold_wids(ex: Dict[str, Any]) -> Set[str]:
    gold: Set[str] = set()
    outs = ex.get("output") or []
    if not isinstance(outs, list):
        return gold

    for out in outs:
        if not isinstance(out, dict):
            continue
        provs = out.get("provenance") or []
        if not isinstance(provs, list):
            continue
        for p in provs:
            if not isinstance(p, dict):
                continue
            wid = p.get("wikipedia_id")
            if wid is None:
                continue
            gold.add(str(wid).strip())

    return {w for w in gold if w}


def load_task_graph(split_paths: Dict[str, Path]) -> Dict[str, Any]:
    split_total_questions: Dict[str, int] = {s: 0 for s in SPLITS}
    split_with_gold: Dict[str, int] = {s: 0 for s in SPLITS}

    # wid -> split -> qids
    wid_to_qids: Dict[str, Dict[str, Set[str]]] = defaultdict(lambda: {s: set() for s in SPLITS})
    qid_to_gold: Dict[str, Set[str]] = {}

    for split, path in split_paths.items():
        with open(path, "rb") as f:
            for lineno, line in enumerate(f, 1):
                if not line.strip():
                    continue

                split_total_questions[split] += 1

                try:
                    ex = json_loads_bytes(line)
                except Exception as e:
                    raise ValueError(
                        f"Invalid JSONL in {path} at line {lineno}: {e}\n"
                        f"Preview: {line[:500]!r}"
                    ) from e

                qid = str(ex.get("id", "")).strip()
                if not qid:
                    continue

                gold = extract_gold_wids(ex)
                qid_to_gold[qid] = gold

                if gold:
                    split_with_gold[split] += 1
                    for wid in gold:
                        wid_to_qids[wid][split].add(qid)

    relevant_wids = set(wid_to_qids.keys())

    return {
        "split_total_questions": split_total_questions,
        "split_with_gold": split_with_gold,
        "wid_to_qids": wid_to_qids,
        "qid_to_gold": qid_to_gold,
        "relevant_wids": relevant_wids,
    }


# -----------------------
# Passages helpers
# -----------------------
_WID_RE = None


def extract_wid_fast(line: bytes) -> Optional[str]:
    global _WID_RE
    if _WID_RE is None:
        import re
        _WID_RE = re.compile(br'"wikipedia_id"\s*:\s*"([^"]+)"')

    m = _WID_RE.search(line)
    if not m:
        return None

    return m.group(1).decode("utf-8", errors="replace").strip()


def collect_article_sizes(passages_in: Path) -> Dict[str, Any]:
    """
    Skanuje cały psgs_w100.jsonl i liczy rozmiar każdego artykułu po wikipedia_id.

    To jest celowo pełny skan, bo do poprawnej konstrukcji KS potrzebujemy:
    - artykułów targetowych,
    - artykułów tła,
    - realnych rozmiarów artykułów w bajtach.
    """
    total_size = passages_in.stat().st_size
    bytes_by_wid: Dict[str, int] = {}
    passages_by_wid: Dict[str, int] = {}

    n_lines = 0
    n_lines_without_wid = 0

    pbar = None
    if tqdm is not None:
        pbar = tqdm(
            total=total_size,
            unit="B",
            unit_scale=True,
            unit_divisor=1024,
            desc="scan passages: article sizes",
            mininterval=0.5,
        )

    with open(passages_in, "rb") as fin:
        for line in fin:
            if pbar is not None:
                pbar.update(len(line))

            if not line.strip():
                continue

            n_lines += 1
            wid = extract_wid_fast(line)
            if not wid:
                n_lines_without_wid += 1
                continue

            bytes_by_wid[wid] = bytes_by_wid.get(wid, 0) + len(line)
            passages_by_wid[wid] = passages_by_wid.get(wid, 0) + 1

    if pbar is not None:
        pbar.close()

    return {
        "bytes_by_wid": bytes_by_wid,
        "passages_by_wid": passages_by_wid,
        "passages_in_lines": n_lines,
        "passages_in_lines_without_wid": n_lines_without_wid,
        "article_count": len(bytes_by_wid),
    }


def build_prefix_sizes(wids: List[str], bytes_by_wid: Dict[str, int]) -> List[int]:
    out = [0]
    cur = 0
    for wid in wids:
        cur += int(bytes_by_wid[wid])
        out.append(cur)
    return out


def select_target_order(
    *,
    candidate_target_wids: Set[str],
    wid_to_qids: Dict[str, Dict[str, Set[str]]],
    split_total_questions: Dict[str, int],
    bytes_by_wid: Dict[str, int],
    seed: int,
) -> List[str]:
    """
    Układa artykuły targetowe w deterministycznej kolejności.

    Optymalizacja:
    - preferujemy artykuły, które pokrywają pytania,
    - normalizujemy wkład splitów, żeby train nie zdominował dev/test,
    - preferujemy więcej pytań na bajt.
    """
    rows = []

    for wid in candidate_target_wids:
        b = int(bytes_by_wid.get(wid, 0))
        if b <= 0:
            continue

        by_split = wid_to_qids.get(wid, {})
        raw_gain = 0
        normalized_gain = 0.0

        for split in SPLITS:
            qids = by_split.get(split, set())
            c = len(qids)
            raw_gain += c
            normalized_gain += c / max(1, int(split_total_questions.get(split, 0)))

        if raw_gain <= 0:
            continue

        score = normalized_gain / max(1, b)

        rows.append((
            -score,
            -raw_gain,
            b,
            h64(seed, wid),
            wid,
        ))

    rows.sort()
    return [wid for *_rest, wid in rows]


def select_background_order(
    *,
    candidate_background_wids: Set[str],
    bytes_by_wid: Dict[str, int],
    seed: int,
) -> List[str]:
    """
    Artykuły tła wybieramy deterministycznie po hashu.
    Nie optymalizujemy ich pod pytania, bo z definicji nie mają pytań.
    """
    rows = []
    for wid in candidate_background_wids:
        b = int(bytes_by_wid.get(wid, 0))
        if b <= 0:
            continue
        rows.append((h64(seed, wid), wid))

    rows.sort()
    return [wid for _h, wid in rows]


def choose_bundle_composition(
    *,
    target_order: List[str],
    background_order: List[str],
    bytes_by_wid: Dict[str, int],
    budget_bytes: int,
    target_article_ratio_pct: float,
    ratio_tolerance_pct: float,
    size_tolerance_bytes: int,
) -> Dict[str, Any]:
    """
    Wybiera liczby:
    - T = liczba target_articles,
    - B = liczba background_articles,

    tak aby:
    - T / (T + B) ~= target_article_ratio_pct,
    - rozmiar artykułów <= budget_bytes,
    - rozmiar był możliwie blisko budget_bytes.
    """
    if target_article_ratio_pct <= 0 or target_article_ratio_pct >= 100:
        raise ValueError("target_article_ratio_pct musi być w zakresie (0, 100).")

    low = max(0.000001, target_article_ratio_pct - ratio_tolerance_pct)
    high = min(99.999999, target_article_ratio_pct + ratio_tolerance_pct)

    target_prefix = build_prefix_sizes(target_order, bytes_by_wid)
    background_prefix = build_prefix_sizes(background_order, bytes_by_wid)

    best = None

    for t in range(1, len(target_order) + 1):
        target_bytes = target_prefix[t]
        if target_bytes > budget_bytes:
            break

        # ratio = 100 * T / (T + B)
        # ratio >= low  => B <= T * (100 / low - 1)
        # ratio <= high => B >= T * (100 / high - 1)
        b_min_ratio = int(math.ceil(t * (100.0 / high - 1.0)))
        b_max_ratio = int(math.floor(t * (100.0 / low - 1.0)))

        b_min_ratio = max(0, b_min_ratio)
        b_max_ratio = min(len(background_order), b_max_ratio)

        if b_min_ratio > b_max_ratio:
            continue

        remaining = budget_bytes - target_bytes

        # największa liczba background articles, która mieści się w pozostałym budżecie
        b_max_size = bisect.bisect_right(background_prefix, remaining) - 1
        b_max_size = max(0, min(b_max_size, len(background_order)))

        b = min(b_max_ratio, b_max_size)

        if b < b_min_ratio:
            continue

        total_bytes = target_bytes + background_prefix[b]
        total_articles = t + b
        ratio = 100.0 * t / total_articles if total_articles else 0.0
        missing = budget_bytes - total_bytes

        if missing < 0:
            continue

        candidate = {
            "target_articles": t,
            "background_articles": b,
            "total_articles": total_articles,
            "target_article_ratio_pct": ratio,
            "target_bytes": target_bytes,
            "background_bytes": background_prefix[b],
            "total_bytes": total_bytes,
            "missing_to_budget_bytes": missing,
        }

        # wybierz najbliżej budżetu, potem z większą liczbą targetów
        key = (missing, -t, -total_articles)
        if best is None or key < best["_key"]:
            candidate["_key"] = key
            best = candidate

    if best is None:
        raise SystemExit(
            "[ERROR] Nie da się dobrać KS dla zadanej proporcji target/background.\n"
            f"  budget={human_bytes(budget_bytes)}\n"
            f"  target_article_ratio_pct={target_article_ratio_pct}\n"
            f"  ratio_tolerance_pct={ratio_tolerance_pct}\n"
            f"  target_candidates={len(target_order)}\n"
            f"  background_candidates={len(background_order)}\n"
        )

    if best["missing_to_budget_bytes"] > size_tolerance_bytes:
        raise SystemExit(
            "[ERROR] Udało się dobrać proporcję artykułów, ale KS jest za daleko od zadanego rozmiaru.\n"
            f"  target={human_bytes(budget_bytes)}\n"
            f"  achieved={human_bytes(best['total_bytes'])}\n"
            f"  missing={human_bytes(best['missing_to_budget_bytes'])}\n"
            f"  allowed_missing={human_bytes(size_tolerance_bytes)}\n"
            "  Rozwiązanie: zwiększ size_tolerance_mb albo zmień ks_size_mb / perc_of_tasks."
        )

    best.pop("_key", None)
    return best


def write_passages_subset(
    *,
    passages_in: Path,
    passages_out: Path,
    selected_target_wids: Set[str],
    selected_background_wids: Set[str],
) -> Dict[str, Any]:
    selected_all_wids = selected_target_wids | selected_background_wids

    passages_out.parent.mkdir(parents=True, exist_ok=True)
    tmp = passages_out.with_suffix(passages_out.suffix + ".tmp")

    total_size = passages_in.stat().st_size

    in_lines = 0
    out_lines = 0
    out_bytes = 0

    seen_target: Set[str] = set()
    seen_background: Set[str] = set()

    pbar = None
    if tqdm is not None:
        pbar = tqdm(
            total=total_size,
            unit="B",
            unit_scale=True,
            unit_divisor=1024,
            desc="write passages subset",
            mininterval=0.5,
        )

    with open(passages_in, "rb") as fin, open(tmp, "wb", buffering=16 * 1024 * 1024) as fout:
        for line in fin:
            if pbar is not None:
                pbar.update(len(line))

            if not line.strip():
                continue

            in_lines += 1
            wid = extract_wid_fast(line)
            if not wid or wid not in selected_all_wids:
                continue

            fout.write(line)
            out_lines += 1
            out_bytes += len(line)

            if wid in selected_target_wids:
                seen_target.add(wid)
            elif wid in selected_background_wids:
                seen_background.add(wid)

    if pbar is not None:
        pbar.close()

    tmp.replace(passages_out)

    return {
        "passages_in_lines": in_lines,
        "passages_out_lines": out_lines,
        "passages_out_bytes_written": out_bytes,
        "target_articles_written": len(seen_target),
        "background_articles_written": len(seen_background),
        "unique_articles_written": len(seen_target | seen_background),
    }


def write_answerable_split(
    *,
    in_path: Path,
    out_path: Path,
    selected_ks_wids: Set[str],
) -> Dict[str, Any]:
    """
    Zapisuje tylko pytania, które mają co najmniej jeden gold wikipedia_id w KS.
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(out_path.suffix + ".tmp")

    total = 0
    written = 0
    skipped_no_gold = 0
    skipped_not_answerable_in_ks = 0

    used_gold_wids: Set[str] = set()

    with open(in_path, "rb") as fin, open(tmp, "wb", buffering=8 * 1024 * 1024) as fout:
        for lineno, line in enumerate(fin, 1):
            if not line.strip():
                continue

            total += 1

            try:
                ex = json_loads_bytes(line)
            except Exception as e:
                raise ValueError(
                    f"Invalid JSONL in {in_path} at line {lineno}: {e}\n"
                    f"Preview: {line[:500]!r}"
                ) from e

            gold = extract_gold_wids(ex)
            if not gold:
                skipped_no_gold += 1
                continue

            hit = gold & selected_ks_wids
            if not hit:
                skipped_not_answerable_in_ks += 1
                continue

            used_gold_wids.update(hit)
            fout.write(json_dumps_bytes(ex))
            written += 1

    tmp.replace(out_path)

    return {
        "input_questions": total,
        "written_questions": written,
        "skipped_no_gold": skipped_no_gold,
        "skipped_not_answerable_in_ks": skipped_not_answerable_in_ks,
        "used_gold_wikipedia_id_count": len(used_gold_wids),
        "used_gold_wikipedia_ids": sorted(used_gold_wids),
    }


def validate_split_coverage(
    *,
    split_path: Path,
    selected_ks_wids: Set[str],
) -> Dict[str, Any]:
    n = 0
    ok = 0

    with open(split_path, "rb") as f:
        for lineno, line in enumerate(f, 1):
            if not line.strip():
                continue

            n += 1

            try:
                ex = json_loads_bytes(line)
            except Exception as e:
                raise ValueError(
                    f"Invalid JSONL in {split_path} at line {lineno}: {e}\n"
                    f"Preview: {line[:500]!r}"
                ) from e

            gold = extract_gold_wids(ex)
            if gold & selected_ks_wids:
                ok += 1

    return {
        "questions": n,
        "questions_with_any_gold_in_ks": ok,
        "coverage_pct": 100.0 * ok / n if n else 0.0,
    }


# -----------------------
# Main
# -----------------------
def main() -> None:
    ap = argparse.ArgumentParser()

    ap.add_argument("--passages_in", required=True, help="np. data/psgs_w100.jsonl")
    ap.add_argument("--train", required=True)
    ap.add_argument("--dev", required=True)
    ap.add_argument("--test", required=True)

    ap.add_argument("--ks_size_mb", type=int, required=True)

    # Zostawiamy starą nazwę argumentu, żeby katalog dalej nazywał się tasks_3pct,
    # ale semantycznie jest to target_article_ratio_pct.
    ap.add_argument("--perc_of_tasks", type=float, default=3.0)

    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out_dir", default="")

    ap.add_argument("--ratio_tolerance_pct", type=float, default=0.25)
    ap.add_argument("--size_tolerance_mb", type=float, default=2.0)

    args = ap.parse_args()

    passages_in = Path(args.passages_in)
    train_path = Path(args.train)
    dev_path = Path(args.dev)
    test_path = Path(args.test)

    if not passages_in.is_file():
        raise SystemExit(f"[ERROR] passages_in not found: {passages_in}")

    for p in [train_path, dev_path, test_path]:
        if not p.is_file():
            raise SystemExit(f"[ERROR] task split not found: {p}")

    target_article_ratio_pct = float(args.perc_of_tasks)
    budget_bytes = int(args.ks_size_mb) * 1024 * 1024
    size_tolerance_bytes = int(float(args.size_tolerance_mb) * 1024 * 1024)

    if args.out_dir:
        out_dir = Path(args.out_dir)
    else:
        out_dir = Path(f"dataset_ks_{args.ks_size_mb}MB__tasks_{pct_tag(target_article_ratio_pct)}pct")

    out_dir.mkdir(parents=True, exist_ok=True)

    passages_out = out_dir / "passages.jsonl"
    out_train = out_dir / "train.jsonl"
    out_dev = out_dir / "dev.jsonl"
    out_test = out_dir / "test.jsonl"
    out_stats = out_dir / "statistics.json"

    split_paths = {
        "train": train_path,
        "dev": dev_path,
        "test": test_path,
    }

    print("[info] loading task graph ...")
    graph = load_task_graph(split_paths)

    print("[info] scanning passages/article sizes ...")
    article_scan = collect_article_sizes(passages_in)

    bytes_by_wid: Dict[str, int] = article_scan["bytes_by_wid"]
    all_wids = set(bytes_by_wid.keys())

    relevant_wids = set(graph["relevant_wids"])
    candidate_target_wids = relevant_wids & all_wids

    # background = wyłącznie artykuły bez pytań
    candidate_background_wids = all_wids - relevant_wids

    if not candidate_target_wids:
        raise SystemExit("[ERROR] Brak artykułów targetowych w passages_in.")

    if not candidate_background_wids:
        raise SystemExit("[ERROR] Brak artykułów tła. Nie da się zbudować proporcji target/background.")

    print("[info] selecting target/background article order ...")
    target_order = select_target_order(
        candidate_target_wids=candidate_target_wids,
        wid_to_qids=graph["wid_to_qids"],
        split_total_questions=graph["split_total_questions"],
        bytes_by_wid=bytes_by_wid,
        seed=args.seed,
    )

    background_order = select_background_order(
        candidate_background_wids=candidate_background_wids,
        bytes_by_wid=bytes_by_wid,
        seed=args.seed,
    )

    if not target_order:
        raise SystemExit("[ERROR] Nie udało się ułożyć żadnych target_articles.")

    print("[info] choosing bundle composition ...")
    composition = choose_bundle_composition(
        target_order=target_order,
        background_order=background_order,
        bytes_by_wid=bytes_by_wid,
        budget_bytes=budget_bytes,
        target_article_ratio_pct=target_article_ratio_pct,
        ratio_tolerance_pct=float(args.ratio_tolerance_pct),
        size_tolerance_bytes=size_tolerance_bytes,
    )

    t = int(composition["target_articles"])
    b = int(composition["background_articles"])

    selected_target_wids = set(target_order[:t])
    selected_background_wids = set(background_order[:b])
    selected_ks_wids = selected_target_wids | selected_background_wids

    print("[info] selected composition:")
    print("  target articles    :", t)
    print("  background articles:", b)
    print("  all articles       :", t + b)
    print("  target ratio       :", f"{composition['target_article_ratio_pct']:.4f}%")
    print("  estimated size     :", human_bytes(composition["total_bytes"]))
    print("  target size        :", human_bytes(composition["target_bytes"]))
    print("  background size    :", human_bytes(composition["background_bytes"]))

    print("[info] writing passages.jsonl ...")
    passages_meta = write_passages_subset(
        passages_in=passages_in,
        passages_out=passages_out,
        selected_target_wids=selected_target_wids,
        selected_background_wids=selected_background_wids,
    )

    print("[info] writing answerable train/dev/test ...")
    train_meta = write_answerable_split(
        in_path=train_path,
        out_path=out_train,
        selected_ks_wids=selected_ks_wids,
    )
    dev_meta = write_answerable_split(
        in_path=dev_path,
        out_path=out_dev,
        selected_ks_wids=selected_ks_wids,
    )
    test_meta = write_answerable_split(
        in_path=test_path,
        out_path=out_test,
        selected_ks_wids=selected_ks_wids,
    )

    cov_train = validate_split_coverage(split_path=out_train, selected_ks_wids=selected_ks_wids)
    cov_dev = validate_split_coverage(split_path=out_dev, selected_ks_wids=selected_ks_wids)
    cov_test = validate_split_coverage(split_path=out_test, selected_ks_wids=selected_ks_wids)

    actual_size = passages_out.stat().st_size
    actual_ratio = (
        100.0 * passages_meta["target_articles_written"] / passages_meta["unique_articles_written"]
        if passages_meta["unique_articles_written"]
        else 0.0
    )

    all_written_questions_have_gold_in_ks = (
        cov_train["questions"] == cov_train["questions_with_any_gold_in_ks"]
        and cov_dev["questions"] == cov_dev["questions_with_any_gold_in_ks"]
        and cov_test["questions"] == cov_test["questions_with_any_gold_in_ks"]
    )

    ratio_ok = abs(actual_ratio - target_article_ratio_pct) <= float(args.ratio_tolerance_pct)
    size_ok = abs(budget_bytes - actual_size) <= size_tolerance_bytes

    if not all_written_questions_have_gold_in_ks:
        raise SystemExit("[ERROR] Walidacja nie przeszła: w splitach są pytania bez gold wikipedia_id w KS.")

    if not ratio_ok:
        raise SystemExit(
            "[ERROR] Walidacja nie przeszła: realna proporcja target_articles poza tolerancją.\n"
            f"  expected={target_article_ratio_pct:.4f}% +/- {args.ratio_tolerance_pct:.4f}%\n"
            f"  actual={actual_ratio:.4f}%"
        )

    if not size_ok:
        raise SystemExit(
            "[ERROR] Walidacja nie przeszła: realny rozmiar KS poza tolerancją.\n"
            f"  expected={human_bytes(budget_bytes)} +/- {human_bytes(size_tolerance_bytes)}\n"
            f"  actual={human_bytes(actual_size)}"
        )

    stats = {
        "created_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "out_dir": str(out_dir.resolve()),
        "params": {
            "ks_size_mb": int(args.ks_size_mb),
            "perc_of_tasks": float(args.perc_of_tasks),
            "perc_of_tasks_semantics": "percentage_of_articles_in_KS_that_are_target_articles_with_questions",
            "seed": int(args.seed),
            "ratio_tolerance_pct": float(args.ratio_tolerance_pct),
            "size_tolerance_mb": float(args.size_tolerance_mb),
        },
        "paths": {
            "passages_in": str(passages_in.resolve()),
            "train_in": str(train_path.resolve()),
            "dev_in": str(dev_path.resolve()),
            "test_in": str(test_path.resolve()),
            "passages_out": str(passages_out.resolve()),
            "train_out": str(out_train.resolve()),
            "dev_out": str(out_dev.resolve()),
            "test_out": str(out_test.resolve()),
            "statistics_json": str(out_stats.resolve()),
        },
        "article_scan": {
            "passages_in_size_bytes": int(passages_in.stat().st_size),
            "passages_in_lines": int(article_scan["passages_in_lines"]),
            "passages_in_lines_without_wid": int(article_scan["passages_in_lines_without_wid"]),
            "all_articles_in_passages": int(article_scan["article_count"]),
            "candidate_target_articles": int(len(candidate_target_wids)),
            "candidate_background_articles": int(len(candidate_background_wids)),
        },
        "selection": {
            "method": "target_article_ratio_with_background_fill",
            "target_passages_bytes_est": int(budget_bytes),
            "selected_target_articles": int(t),
            "selected_background_articles": int(b),
            "selected_total_articles": int(t + b),
            "target_article_ratio_pct_est": float(composition["target_article_ratio_pct"]),
            "target_article_ratio_pct_actual": float(actual_ratio),
            "estimated_total_bytes": int(composition["total_bytes"]),
            "actual_passages_bytes": int(actual_size),
            "missing_to_budget_bytes_est": int(composition["missing_to_budget_bytes"]),
        },
        "passages": {
            "file_size_bytes": int(actual_size),
            **passages_meta,
        },
        "tasks": {
            "total_in": graph["split_total_questions"],
            "questions_with_any_gold_in_input": graph["split_with_gold"],
            "selected_written": {
                "train": int(train_meta["written_questions"]),
                "dev": int(dev_meta["written_questions"]),
                "test": int(test_meta["written_questions"]),
            },
            "split_write_details": {
                "train": {k: v for k, v in train_meta.items() if k != "used_gold_wikipedia_ids"},
                "dev": {k: v for k, v in dev_meta.items() if k != "used_gold_wikipedia_ids"},
                "test": {k: v for k, v in test_meta.items() if k != "used_gold_wikipedia_ids"},
            },
            "coverage_in_selected": {
                "train": cov_train,
                "dev": cov_dev,
                "test": cov_test,
            },
        },
        "sanity_checks": {
            "passages_size_ok": bool(size_ok),
            "target_article_ratio_ok": bool(ratio_ok),
            "all_selected_questions_have_any_gold_in_ks": bool(all_written_questions_have_gold_in_ks),
            "no_unanswerable_questions_written": bool(all_written_questions_have_gold_in_ks),
        },
    }

    tmp = out_stats.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(out_stats)

    print("\n[ok] bundle created:", out_dir)
    print(" passages:", passages_out, "|", human_bytes(actual_size))
    print(" articles:", f"target={t}", f"background={b}", f"ratio={actual_ratio:.4f}%")
    print(" tasks   :", stats["tasks"]["selected_written"])
    print(" stats   :", out_stats)


if __name__ == "__main__":
    main()
'''

SCRIPT_PATH.write_text(script, encoding="utf-8")
try:
    os.chmod(SCRIPT_PATH, 0o755)
except Exception:
    pass

print("[ok] zapisano skrypt:", SCRIPT_PATH)
print("Uruchomienie przykład:")
print(
    f"  python {SCRIPT_PATH} "
    f"--passages_in data/psgs_w100.jsonl "
    f"--train data/nq-train-kilt.jsonl "
    f"--dev data/nq-dev-kilt.jsonl "
    f"--test data/nq-test-kilt.jsonl "
    f"--ks_size_mb 100 "
    f"--perc_of_tasks 3 "
    f"--seed {SEED}"
)

# %%
# Zadanie 5: uruchomienie generatora bundle + testy spójności
import sys, json, subprocess
from pathlib import Path

PASSAGES_IN = DATA_DIR / "psgs_w100.jsonl"
TRAIN_IN = DATA_DIR / "nq-train-kilt.jsonl"
DEV_IN   = DATA_DIR / "nq-dev-kilt.jsonl"
TEST_IN  = DATA_DIR / "nq-test-kilt.jsonl"

assert PASSAGES_IN.exists(), f"Brak {PASSAGES_IN} (wykonaj zadanie 3)."
assert TRAIN_IN.exists() and DEV_IN.exists() and TEST_IN.exists(), "Brak train/dev/test (wykonaj zadanie 4)."

# Docelowa konfiguracja zgodna z nową logiką zadania:
# - 100 MB KS
# - 3% unikalnych artykułów w KS to artykuły targetowe
KS_SIZE_MB = 100
PERC_TARGET_ARTICLES_MAIN = 3.0

# Dodatkowe konfiguracje testowe.
# Uwaga: to nadal procent artykułów targetowych w KS, a nie procent pytań.
EXTRA_TARGET_ARTICLE_PCT = [1.0, 5.0]

RUN_TASK5 = True

# Tolerancje:
# - ratio_tolerance_pct: dopuszczalne odchylenie procentu target_articles
# - size_tolerance_mb: dopuszczalne odchylenie rozmiaru passages.jsonl od ks_size_mb
RATIO_TOLERANCE_PCT = 0.25
SIZE_TOLERANCE_MB = 2.0


def pct_tag(pct: float) -> str:
    return str(pct).rstrip("0").rstrip(".").replace(".", "p")


def bundle_name(ks_mb: int, pct: float) -> str:
    return f"dataset_ks_{ks_mb}MB__tasks_{pct_tag(pct)}pct"


def run_bundle(ks_mb: int, target_article_pct: float) -> Path:
    out_dir = PROJECT_ROOT / bundle_name(ks_mb, target_article_pct)

    cmd = [
        sys.executable, str(SCRIPT_PATH),
        "--passages_in", str(PASSAGES_IN),
        "--train", str(TRAIN_IN),
        "--dev", str(DEV_IN),
        "--test", str(TEST_IN),
        "--ks_size_mb", str(ks_mb),
        "--perc_of_tasks", str(target_article_pct),
        "--seed", str(SEED),
        "--ratio_tolerance_pct", str(RATIO_TOLERANCE_PCT),
        "--size_tolerance_mb", str(SIZE_TOLERANCE_MB),
        "--out_dir", str(out_dir),
    ]

    print("\n$ " + " ".join(cmd))
    subprocess.run(cmd, check=True)
    return out_dir


def count_jsonl_lines(path: Path) -> int:
    with open(path, "rb") as f:
        return sum(1 for line in f if line.strip())


def validate_bundle(out_dir: Path) -> dict:
    stats_path = out_dir / "statistics.json"
    assert stats_path.exists(), f"Brak {stats_path}"

    stats = json.loads(stats_path.read_text(encoding="utf-8"))

    for fn in ["passages.jsonl", "train.jsonl", "dev.jsonl", "test.jsonl", "statistics.json"]:
        p = out_dir / fn
        assert p.exists(), f"Brak pliku w bundlu: {p}"

    w_train = count_jsonl_lines(out_dir / "train.jsonl")
    w_dev   = count_jsonl_lines(out_dir / "dev.jsonl")
    w_test  = count_jsonl_lines(out_dir / "test.jsonl")

    assert w_train == stats["tasks"]["selected_written"]["train"]
    assert w_dev   == stats["tasks"]["selected_written"]["dev"]
    assert w_test  == stats["tasks"]["selected_written"]["test"]

    assert stats["sanity_checks"]["passages_size_ok"] is True
    assert stats["sanity_checks"]["target_article_ratio_ok"] is True
    assert stats["sanity_checks"]["all_selected_questions_have_any_gold_in_ks"] is True
    assert stats["sanity_checks"]["no_unanswerable_questions_written"] is True

    return {
        "bundle": str(out_dir),
        "passages_size": human_bytes(stats["passages"]["file_size_bytes"]),
        "target_articles": stats["selection"]["selected_target_articles"],
        "background_articles": stats["selection"]["selected_background_articles"],
        "total_articles": stats["selection"]["selected_total_articles"],
        "target_article_ratio_pct_actual": stats["selection"]["target_article_ratio_pct_actual"],
        "tasks_written": {
            "train": w_train,
            "dev": w_dev,
            "test": w_test,
        },
        "coverage_train_pct": stats["tasks"]["coverage_in_selected"]["train"]["coverage_pct"],
        "coverage_dev_pct": stats["tasks"]["coverage_in_selected"]["dev"]["coverage_pct"],
        "coverage_test_pct": stats["tasks"]["coverage_in_selected"]["test"]["coverage_pct"],
        "size_ok": stats["sanity_checks"]["passages_size_ok"],
        "ratio_ok": stats["sanity_checks"]["target_article_ratio_ok"],
        "coverage_ok": stats["sanity_checks"]["all_selected_questions_have_any_gold_in_ks"],
    }


if RUN_TASK5:
    report = []

    # 1) Główny bundle: 100 MB, 3% artykułów targetowych
    main_dir = run_bundle(KS_SIZE_MB, PERC_TARGET_ARTICLES_MAIN)
    report.append(validate_bundle(main_dir))

    # 2) Dodatkowe bundle testowe
    for pct in EXTRA_TARGET_ARTICLE_PCT:
        d = run_bundle(KS_SIZE_MB, pct)
        report.append(validate_bundle(d))

    print("\nWyniki (Zadanie 5) — walidacja bundli:")
    for r in report:
        print(" -", r["bundle"])
        print("   passages:", r["passages_size"])
        print(
            "   articles:",
            f"target={r['target_articles']}",
            f"background={r['background_articles']}",
            f"total={r['total_articles']}",
            f"target_ratio={r['target_article_ratio_pct_actual']:.4f}%"
        )
        print("   tasks:", r["tasks_written"])
        print(
            "   coverage train/dev/test:",
            f"{r['coverage_train_pct']:.1f}%",
            f"{r['coverage_dev_pct']:.1f}%",
            f"{r['coverage_test_pct']:.1f}%"
        )
        print(
            "   checks:",
            f"size_ok={r['size_ok']}",
            f"ratio_ok={r['ratio_ok']}",
            f"coverage_ok={r['coverage_ok']}"
        )
else:
    print("[info] RUN_TASK5=False -> pomijam generowanie bundli. Skrypt jest gotowy do uruchomienia.")


# %% [markdown]
# Wnioski do zadania 5:
# - Generator tworzy paczkę danych w katalogu `dataset_ks_<MB>MB__tasks_<pct>pct/`,
#   gdzie `pct` oznacza procent artykułów targetowych w utworzonym KS.
# - Dobór korpusu odbywa się na poziomie całych artykułów (`wikipedia_id`), a nie pojedynczych pasaży.
# - Artykuły targetowe to artykuły, których `wikipedia_id` występuje w gold provenance pytań KILT/NQ.
# - Pozostałe artykuły są tłem/distractorami i nie występują jako gold provenance w pytaniach.
# - Dla konfiguracji `ks_size_mb=100` i `perc_of_tasks=3` oczekujemy KS o rozmiarze około 100 MB,
#   w którym około 3% unikalnych artykułów jest powiązanych z pytaniami.
# - Splity `train/dev/test` zawierają wyłącznie pytania odpowiedzialne w ramach utworzonego KS,
#   czyli takie, które mają co najmniej jeden gold `wikipedia_id` obecny w `passages.jsonl`.
# - `statistics.json` raportuje realny rozmiar KS, liczbę artykułów targetowych,
#   liczbę artykułów tła, realną proporcję targetów i liczbę zapisanych pytań.
# - Jeśli nie da się spełnić wymagań rozmiaru, proporcji albo odpowiedzialności pytań,
#   generator kończy działanie czytelnym błędem.
# 

# %% [markdown]
# ### 3.6 Zadanie 6 — Indeks BM25 (Lucene) i test KILT

# %%
# Zadanie 6: konfiguracja ścieżek (bundle 100MB, 3% target articles) + sanity checks
import os, sys, json, shutil, subprocess
from pathlib import Path

# Sanity: wymagane pakiety
try:
    import pyserini  # type: ignore
    print("pyserini:", getattr(pyserini, "__version__", "unknown"))
except Exception as e:
    raise ImportError("Brak 'pyserini'. Zainstaluj: pip install pyserini") from e

try:
    import kilt  # type: ignore
    print("kilt:", getattr(kilt, "__version__", "unknown"))
except Exception as e:
    raise ImportError(
        "Brak pakietu 'kilt'. Upewnij się, że zainstalowałeś zależność projektu, np. pip install -e ."
    ) from e


# Zgodnie z główną konfiguracją Zadania 5:
# - KS_SIZE_MB_TARGET = 100
# - PCT_PREFERRED = 3.0 oznacza 3% artykułów targetowych w KS
KS_SIZE_MB_TARGET = 100
PCT_PREFERRED = 3.0


def _tag_pct(pct: float) -> str:
    return str(pct).rstrip("0").rstrip(".").replace(".", "p")


preferred_dir = PROJECT_ROOT / f"dataset_ks_{KS_SIZE_MB_TARGET}MB__tasks_{_tag_pct(float(PCT_PREFERRED))}pct"


def find_bundle_dir() -> Path:
    if preferred_dir.is_dir() and (preferred_dir / "passages.jsonl").exists():
        return preferred_dir

    cands = []
    for p in sorted(PROJECT_ROOT.glob(f"dataset_ks_{KS_SIZE_MB_TARGET}MB__tasks_*pct")):
        if not p.is_dir():
            continue
        if not (p / "passages.jsonl").exists():
            continue

        sp = p / "statistics.json"
        if sp.exists():
            try:
                st = json.loads(sp.read_text(encoding="utf-8"))
                ks_mb = int(st.get("params", {}).get("ks_size_mb", KS_SIZE_MB_TARGET))
                if ks_mb != KS_SIZE_MB_TARGET:
                    continue
            except Exception:
                pass

        cands.append(p)

    if not cands:
        raise FileNotFoundError(
            f"Nie znaleziono bundla dataset_ks_{KS_SIZE_MB_TARGET}MB__tasks_*pct z passages.jsonl. "
            f"Uruchom Zadanie 5 dla ks_size_mb={KS_SIZE_MB_TARGET} i perc_of_tasks={PCT_PREFERRED}."
        )

    return cands[0]


BUNDLE_DIR = find_bundle_dir()
PASSAGES_JSONL = BUNDLE_DIR / "passages.jsonl"
TASK_TEST = BUNDLE_DIR / "test.jsonl"

BM25_DIR = BUNDLE_DIR / "bm25"
LUCENE_INDEX_DIR = BM25_DIR / "lucene.psgs_w100"
PRED_DIR = BUNDLE_DIR / "predictions"

PRED_DIR.mkdir(parents=True, exist_ok=True)
BM25_DIR.mkdir(parents=True, exist_ok=True)

assert PASSAGES_JSONL.exists(), f"Brak {PASSAGES_JSONL}"
assert TASK_TEST.exists(), f"Brak {TASK_TEST} (bundle powinien zawierać test.jsonl)"
assert shutil.which("java") is not None, "Brak 'java' w PATH (Pyserini/Lucene wymaga Javy)."

print("BUNDLE_DIR:", BUNDLE_DIR)
print("PASSAGES :", PASSAGES_JSONL, "|", human_bytes(PASSAGES_JSONL.stat().st_size))
print("TEST     :", TASK_TEST, "|", human_bytes(TASK_TEST.stat().st_size))
print("LUCENE_INDEX_DIR:", LUCENE_INDEX_DIR)


# %%
# Zadanie 6: upewnij się, że passages mają pole 'contents' (wymagane przez␣ JsonCollection/DefaultLuceneDocumentGenerator)
import json
from pathlib import Path

def first_json_keys(jsonl_path: Path) -> set[str]:
    with open(jsonl_path, "r", encoding="utf-8", errors="replace") as f:
        for ln in f:
            ln = ln.strip()
            if not ln:
                continue
            obj = json.loads(ln)
            return set(obj.keys())
    return set()

keys = first_json_keys(PASSAGES_JSONL)
print("Klucze w pierwszym rekordzie passages:", sorted(list(keys))[:25], "..." if len(keys) > 25 else "")

COLL_DIR = BUNDLE_DIR / "_lucene_collection"
COLL_DIR.mkdir(exist_ok=True)
PASSAGES_FOR_INDEX = COLL_DIR / "passages.jsonl"

def ensure_contents(in_path: Path, out_path: Path) -> None:
    # streaming; progress po bajtach
    total = in_path.stat().st_size
    pbar = tqdm(total=total, unit="B", unit_scale=True, unit_divisor=1024, desc="Add contents (bytes)", mininterval=0.5)

    # szybkie dumpy jeśli orjson
    try:
        import orjson  # type: ignore
        dumps = lambda o: orjson.dumps(o).decode("utf-8")
        loads = lambda s: orjson.loads(s)
    except Exception:
        dumps = lambda o: json.dumps(o, ensure_ascii=False)
        loads = lambda s: json.loads(s)

    with open(in_path, "rb") as fin, open(out_path, "w", encoding="utf-8", buffering=8*1024*1024) as fout:
        for raw in fin:
            pbar.update(len(raw))
            if not raw.strip():
                continue
            obj = loads(raw)
            if "contents" not in obj or not isinstance(obj.get("contents"), str) or not obj.get("contents"):
                title = str(obj.get("title") or obj.get("wikipedia_title") or "").strip()
                text = str(obj.get("text") or "").strip()
                contents = (title + "\n" + text).strip() if title else text
                obj["contents"] = contents
            fout.write(dumps(obj) + "\n")

    pbar.close()

# Przygotuj plik kolekcji do indeksowania w osobnym katalogu (żeby nie indeksować train/dev/test jsonl z bundla)
if PASSAGES_FOR_INDEX.exists():
    print("[info] PASSAGES_FOR_INDEX już istnieje:", PASSAGES_FOR_INDEX)
else:
    if "contents" in keys:
        # spróbuj symlinka (szybko); fallback do kopii
        try:
            os.symlink(PASSAGES_JSONL.resolve(), PASSAGES_FOR_INDEX)
            print("[ok] Utworzono symlink:", PASSAGES_FOR_INDEX, "->", PASSAGES_JSONL)
        except Exception:
            print("[warn] Symlink nieudany -> kopiuję plik passages ...")
            # kopiuj z paskiem postępu
            total = PASSAGES_JSONL.stat().st_size
            pbar = tqdm(total=total, unit="B", unit_scale=True, unit_divisor=1024, desc="Copy passages", mininterval=0.5)
            with open(PASSAGES_JSONL, "rb") as src, open(PASSAGES_FOR_INDEX, "wb") as dst:
                while True:
                    chunk = src.read(8 * 1024 * 1024)
                    if not chunk:
                        break
                    dst.write(chunk)
                    pbar.update(len(chunk))
            pbar.close()
            print("[ok] Skopiowano:", PASSAGES_FOR_INDEX)
    else:
        print("[info] Brak pola 'contents' -> tworzę PASSAGES_FOR_INDEX z dodanym 'contents' ...")
        ensure_contents(PASSAGES_JSONL, PASSAGES_FOR_INDEX)
        print("[ok] Zapisano:", PASSAGES_FOR_INDEX)

print("COLL_DIR:", COLL_DIR)
print("PASSAGES_FOR_INDEX:", PASSAGES_FOR_INDEX, "|", human_bytes(PASSAGES_FOR_INDEX.stat().st_size))


# %%
# Zadanie 6: BM25 retrieval na indeksie + zapis predykcji KILT (auto-build indeksu Lucene, jeśli brakuje)
import os, sys, json, subprocess, shutil
from pathlib import Path
from pyserini.search.lucene import LuceneSearcher

try:
    from tqdm.auto import tqdm  # type: ignore
except Exception:
    def tqdm(x, **kwargs):
        return x

# --- sanity checks (żeby komunikaty były czytelne) ---
assert "BUNDLE_DIR" in globals(), "Brak BUNDLE_DIR (uruchom komórkę konfiguracji Zadania 6)."
assert "COLL_DIR" in globals(), "Brak COLL_DIR (uruchom komórkę przygotowania kolekcji do indeksowania)."
assert "LUCENE_INDEX_DIR" in globals(), "Brak LUCENE_INDEX_DIR (uruchom komórkę konfiguracji Zadania 6)."
assert "TASK_TEST" in globals(), "Brak TASK_TEST (uruchom komórkę konfiguracji Zadania 6)."
assert "PRED_DIR" in globals(), "Brak PRED_DIR (uruchom komórkę konfiguracji Zadania 6)."

def lucene_index_exists(idx: Path) -> bool:
    if not idx.is_dir():
        return False
    # typowy plik w katalogu indeksu Lucene
    return any(p.name.startswith("segments_") for p in idx.iterdir())

# 1) Zbuduj indeks, jeśli go nie ma
if not lucene_index_exists(LUCENE_INDEX_DIR):
    print("[info] Brak indeksu Lucene -> buduję:", LUCENE_INDEX_DIR)
    if LUCENE_INDEX_DIR.exists():
        shutil.rmtree(LUCENE_INDEX_DIR)

    cmd = [
        sys.executable, "-m", "pyserini.index.lucene",
        "--collection", "JsonCollection",
        "--input", str(COLL_DIR),
        "--index", str(LUCENE_INDEX_DIR),
        "--generator", "DefaultLuceneDocumentGenerator",
        "--threads", "4",
        "--storePositions",
        "--storeDocvectors",
        "--storeRaw",
    ]
    env = os.environ.copy()
    env.setdefault("JAVA_TOOL_OPTIONS", "-Xms1g -Xmx4g")

    print("\n$ " + " ".join(cmd))
    subprocess.run(cmd, check=True, env=env)

    if not lucene_index_exists(LUCENE_INDEX_DIR):
        raise RuntimeError(f"Indeksowanie zakończyło się, ale nie widzę poprawnego indeksu w: {LUCENE_INDEX_DIR}")
    print("[ok] Indeks gotowy:", LUCENE_INDEX_DIR)
else:
    print("[info] Indeks Lucene już istnieje:", LUCENE_INDEX_DIR)

# 2) BM25 retrieval + zapis predykcji w formacie KILT
K_PAGES = 100
K_PASSAGES = 1000
K1 = 0.9
B = 0.4

PRED_PATH = PRED_DIR / "bm25.test.jsonl"
METRICS_PATH = BUNDLE_DIR / "bm25.test.metrics.txt"

def wid_from_docid(docid: str) -> str:
    return docid.split("_", 1)[0] if "_" in docid else docid

def unique_in_order(items):
    seen = set()
    out = []
    for x in items:
        if x in seen:
            continue
        seen.add(x)
        out.append(x)
    return out

def count_lines_fast(path: Path) -> int:
    with open(path, "rb") as f:
        return sum(1 for ln in f if ln.strip())

total_q = count_lines_fast(TASK_TEST)
print("Liczba pytań (test):", total_q)

searcher = LuceneSearcher(str(LUCENE_INDEX_DIR))
searcher.set_bm25(k1=K1, b=B)

pbar = tqdm(total=total_q, desc="BM25 retrieval (test)", unit="q", mininterval=0.5)

with open(TASK_TEST, "r", encoding="utf-8") as fin, open(PRED_PATH, "w", encoding="utf-8") as fout:
    for ln in fin:
        ln = ln.strip()
        if not ln:
            continue
        ex = json.loads(ln)
        qid = ex.get("id")
        q = ex.get("input", "") or ""

        hits = searcher.search(q, k=K_PASSAGES)
        wids = unique_in_order([wid_from_docid(h.docid) for h in hits])[:K_PAGES]

        # UWAGA: walidator KILT oczekuje w provenance pól:
        # - wikipedia_id: str
        # - title: str
        # title może być pusty (metryki retrieval i tak domyślnie rankują po wikipedia_id)
        prov = [{"wikipedia_id": str(w), "title": ""} for w in wids]

        pred = {
            "id": qid,
            "input": q,
            "output": [{"answer": "", "provenance": prov}],
        }
        fout.write(json.dumps(pred, ensure_ascii=False) + "\n")
        pbar.update(1)

pbar.close()
print("[ok] zapisano predykcje:", PRED_PATH)


# 3) Ewaluacja KILT (retrieval metrics) + zapis do pliku
cmd = [sys.executable, "-m", "kilt.eval_retrieval", str(PRED_PATH), str(TASK_TEST), "--ks", "1,20,100"]
print("\n$ " + " ".join(cmd))

res = subprocess.run(cmd, capture_output=True, text=True)
print(res.stdout)
if res.stderr:
    # tu zwykle jest właściwy powód, jeśli coś padnie
    print(res.stderr)
res.check_returncode()

METRICS_PATH.write_text(res.stdout, encoding="utf-8")
print("[ok] zapisano metryki:", METRICS_PATH)


# %% [markdown]
# 4. ANALIZA WYNIKÓW
# 
# W tej sekcji zbieramy w jednym miejscu najważniejsze liczby z zadań 2–6 oraz krótko je interpretujemy:
# 
# - **Zadanie 2**: skąd wynika redukcja rozmiaru pliku KS po preprocessingu.
# - **Zadanie 3**: statystyki pasaży po podziale artykułów na fragmenty po 100 słów.
# - **Zadanie 4**: statystyki splitów `train/dev/test` oraz liczba artykułów występujących w provenance.
# - **Zadanie 5**: parametry wygenerowanego bundla:
#   - rozmiar `passages.jsonl`,
#   - liczba artykułów targetowych,
#   - liczba artykułów tła,
#   - realny procent artykułów targetowych w KS,
#   - liczba pytań zapisanych w splitach po odfiltrowaniu pytań nieodpowiadalnych w ramach KS.
# - **Zadanie 6**: jakość retrieval BM25 na utworzonym KS.
# 
# Ważne: w tym notebooku `perc_of_tasks` oznacza procent artykułów targetowych w KS,
# a nie procent pytań.
# Liczba pytań w `train/dev/test` wynika z tego, ile pytań ma co najmniej jeden
# gold `wikipedia_id` obecny w utworzonym KS.
# 

# %% [markdown]
# #### 4.1 Zbiorcze statystyki (Task 2–4)
# 

# %%
import json
from pathlib import Path

def _load_json(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception as e:
        print(f"[warn] nie mogę wczytać {path}: {e}")
        return None

def _maybe(path: Path, label: str):
    if path.exists():
        print(f"[ok] {label}: {path}")
        return _load_json(path)
    print(f"[warn] brak {label}: {path}")
    return None

task2 = _maybe(NOTEBOOK_DIR / "task2_stats.json", "task2_stats")
task3 = _maybe(NOTEBOOK_DIR / "task3_stats.json", "task3_stats")
task4 = _maybe(NOTEBOOK_DIR / "task4_stats.json", "task4_stats")

print("\nSkrót (Task 2):")
if task2:
    print(" - input  :", human_bytes(task2.get("input_size_bytes")))
    print(" - output :", human_bytes(task2.get("output_size_bytes")))
    print(" - delta  :", human_bytes(task2.get("file_size_delta_bytes")), f"({task2.get('file_size_delta_pct', 0):.2f}%)")
    if task2.get("removed_overhead_pct_vs_file_delta") is not None:
        print(" - redukcja głównie z narzutu JSON/meta:",
              f"{task2['removed_overhead_pct_vs_file_delta']:.2f}%")
    if task2.get("removed_text_pct_vs_raw_text") is not None:
        print(" - usunięto bajtów z pola 'text':",
              f"{task2['removed_text_pct_vs_raw_text']:.3f}%")

print("\nSkrót (Task 3):")
if task3:
    print(" - pages_seen:", f"{task3.get('pages_seen', 0):,}")
    print(" - pages_with_any_passage:", f"{task3.get('pages_with_any_passage', 0):,}")
    print(" - passages_written:", f"{task3.get('passages_written', 0):,}")
    print(" - avg_words_per_passage:", f"{task3.get('avg_words_per_passage', 0):.2f}")

print("\nSkrót (Task 4):")
if task4:
    for split in ["train", "dev", "test"]:
        s = task4["splits"][split]
        print(f" - {split:5s}: q={s['questions']:,} prov_total={s['provenance_records_total']:,} unique_wid={s['unique_gold_wikipedia_id']:,}")
    print(" - union unique_wikipedia_id:", f"{task4['coverage_unique_wikipedia_id']['union']:,}")


# %% [markdown]
# #### 4.2 Pasaże (Task 3): rozkład długości
# 

# %%
# Analiza Task 3: histogram długości pasaży + prosty wykres (opcjonalnie)
try:
    import pandas as pd
    from IPython.display import display  # type: ignore
except Exception:
    pd = None
    display = None

if task3 and pd is not None:
    df_hist = pd.DataFrame({
        "words_range": task3["hist_word_counts"]["labels"],
        "count": task3["hist_word_counts"]["counts"],
    })
    df_hist["pct"] = 100.0 * df_hist["count"] / df_hist["count"].sum()
    display(df_hist)

    # Wykres (matplotlib) — bez ustawiania kolorów
    try:
        import matplotlib.pyplot as plt
        plt.figure(figsize=(10,4))
        plt.bar(df_hist["words_range"], df_hist["count"])
        plt.xticks(rotation=45, ha="right")
        plt.title("Rozkład długości pasaży (Task 3)")
        plt.ylabel("Liczba pasaży")
        plt.tight_layout()
        plt.show()
    except Exception as e:
        print("[warn] nie udało się narysować wykresu:", e)
elif task3:
    print("Histogram:", list(zip(task3['hist_word_counts']['labels'], task3['hist_word_counts']['counts'])))


# %% [markdown]
# #### 4.3 Bundle (Task 5): parametry utworzonego KS
# 
# W tej części analizujemy wygenerowane bundle `dataset_ks_*`.
# 
# Dla każdego bundla sprawdzamy:
# 
# - rozmiar pliku `passages.jsonl`,
# - liczbę unikalnych artykułów w KS,
# - liczbę artykułów targetowych,
# - liczbę artykułów tła,
# - realny procent artykułów targetowych,
# - liczbę pytań zapisanych w splitach `train/dev/test`,
# - czy wszystkie zapisane pytania mają co najmniej jeden gold `wikipedia_id` obecny w KS.
# 
# Bundle jest poprawny dopiero wtedy, gdy spełnia jednocześnie:
# 
# - warunek rozmiaru KS,
# - warunek proporcji artykułów targetowych,
# - warunek braku pytań nieodpowiadalnych w splitach.
# 

# %%
# Analiza Task 5: znajdź wszystkie wygenerowane bundle i porównaj parametry
from pathlib import Path
import re
import json

bundle_re = re.compile(r"dataset_ks_(\d+)MB__tasks_(.+)pct$")

bundles = []
for p in sorted(PROJECT_ROOT.glob("dataset_ks_*MB__tasks_*pct")):
    if not p.is_dir():
        continue

    st_path = p / "statistics.json"
    if not st_path.exists():
        continue

    try:
        st = json.loads(st_path.read_text(encoding="utf-8"))
    except Exception:
        continue

    m = bundle_re.search(p.name)
    ks_mb = int(m.group(1)) if m else None
    pct_tag_from_name = m.group(2) if m else None

    bundles.append((p, ks_mb, pct_tag_from_name, st))

if not bundles:
    print("[warn] nie znalazłem żadnego bundla (dataset_ks_*). Uruchom Task 5.")
else:
    print(f"[ok] znaleziono bundli: {len(bundles)}")

    rows = []
    for p, ks_mb, pct_tag_from_name, st in bundles:
        rows.append({
            "bundle": p.name,
            "ks_mb": ks_mb,
            "pct_tag": pct_tag_from_name,
            "pct_semantics": st.get("params", {}).get("perc_of_tasks_semantics", ""),
            "passages_size": human_bytes(st["passages"]["file_size_bytes"]),
            "target_articles": st["selection"]["selected_target_articles"],
            "background_articles": st["selection"]["selected_background_articles"],
            "total_articles": st["selection"]["selected_total_articles"],
            "target_ratio_actual_pct": st["selection"]["target_article_ratio_pct_actual"],
            "train_q": st["tasks"]["selected_written"]["train"],
            "dev_q": st["tasks"]["selected_written"]["dev"],
            "test_q": st["tasks"]["selected_written"]["test"],
            "size_ok": st["sanity_checks"]["passages_size_ok"],
            "ratio_ok": st["sanity_checks"]["target_article_ratio_ok"],
            "coverage_ok": st["sanity_checks"]["all_selected_questions_have_any_gold_in_ks"],
            "no_unanswerable": st["sanity_checks"]["no_unanswerable_questions_written"],
        })

    try:
        import pandas as pd
        from IPython.display import display  # type: ignore

        df = pd.DataFrame(rows).sort_values(["ks_mb", "pct_tag", "bundle"])
        display(df)
    except Exception:
        for r in rows:
            print(r)


# %% [markdown]
# #### 4.4 BM25 (Task 6): metryki + diagnoza per pytanie
# 

# %%
# Analiza Task 6: metryki BM25 + diagnoza per pytanie (bez zależności od kilt.eval_retrieval)
from pathlib import Path

def _read_jsonl(path: Path):
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for ln in f:
            ln = ln.strip()
            if ln:
                yield json.loads(ln)

def _gold_wids(ex: dict) -> set[str]:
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

def eval_retrieval(pred_path: Path, gold_path: Path, ks=(1,5,10,20,100)):
    gold_by_id = {}
    for ex in _read_jsonl(gold_path):
        qid = str(ex.get("id","")).strip()
        if qid:
            gold_by_id[qid] = _gold_wids(ex)

    preds = list(_read_jsonl(pred_path))
    n = len(preds)
    out = {}
    rprec_sum = 0.0

    for k in ks:
        prec_sum = 0.0
        rec_sum = 0.0
        succ = 0
        for pr in preds:
            qid = str(pr.get("id","")).strip()
            gold = gold_by_id.get(qid,set())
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
        qid = str(pr.get("id","")).strip()
        gold = gold_by_id.get(qid,set())
        R = max(1, len(gold))
        prov = (pr.get("output") or [{}])[0].get("provenance") or []
        ranked = [str(p.get("wikipedia_id")) for p in prov if isinstance(p, dict)]
        topR = ranked[:R]
        hits = sum(1 for x in topR if x in gold)
        rprec_sum += hits / R
    out["Rprec"] = rprec_sum / n if n else 0.0
    return out

def first_gold_rank(ranked: list[str], gold: set[str]) -> int | None:
    for i,w in enumerate(ranked, 1):
        if w in gold:
            return i
    return None

if "BUNDLE_DIR" in globals():
    pred_path = (BUNDLE_DIR / "predictions" / "bm25.test.jsonl")
    gold_path = (BUNDLE_DIR / "test.jsonl")
    if pred_path.exists() and gold_path.exists():
        m = eval_retrieval(pred_path, gold_path)
        print("BM25 (python eval):", m)

        rows = []
        pred_map = {}
        for pr in _read_jsonl(pred_path):
            qid = str(pr.get("id","")).strip()
            prov = (pr.get("output") or [{}])[0].get("provenance") or []
            ranked = [str(p.get("wikipedia_id")) for p in prov if isinstance(p, dict)]
            pred_map[qid] = ranked

        for ex in _read_jsonl(gold_path):
            qid = str(ex.get("id","")).strip()
            q = ex.get("input","") or ""
            gold = _gold_wids(ex)
            ranked = pred_map.get(qid, [])
            rows.append({
                "id": qid,
                "question": q[:120],
                "gold_wids": sorted(list(gold))[:5],
                "rank_first_gold": first_gold_rank(ranked, gold),
                "top5_pred": ranked[:5],
            })

        if 'pd' in globals() and pd is not None:
            display(pd.DataFrame(rows))
        else:
            for r in rows:
                print(r)
    else:
        print("[warn] brak plików do ewaluacji BM25:", pred_path, gold_path)
else:
    print("[warn] BUNDLE_DIR nie jest ustawiony — uruchom najpierw sekcję Task 6.")


# %% [markdown]
# ## 5. WNIOSKI
# 
# Poniżej zebrano najważniejsze wnioski z realizacji zadań 1–6 (pipeline przygotowania danych + BM25 na Lucene + ewaluacja KILT).
# 
# ### 5.1 Dane i preprocessing (Zadanie 1–2)
# - Pliki źródłowe KILT/NQ zostały poprawnie pobrane i zapisane jako JSONL, co umożliwiło streamingowe przetwarzanie bez ładowania całości do RAM.
# - Wstępna obróbka **kilt_knowledgesource** znacząco zmniejszyła rozmiar pliku, ale zasadniczo nie usuwała treści merytorycznej artykułów.
# - Redukcja rozmiaru wynika głównie z:
#   - zamiany `text` z listy stringów na pojedynczy string,
#   - normalizacji whitespace,
#   - redukcji narzutu JSON/meta.
# - Kluczowe praktyki, które okazały się istotne dla stabilności pipeline’u: streaming po bajtach, walidacja JSONL i czytelne komunikaty błędów.
# 
# ### 5.2 Pasaże psgs_w100 (Zadanie 3)
# - Podział artykułów na fragmenty po 100 słów tworzy korpus dogodny do dalszego indeksowania i retrievalu.
# - Odrzucenie fragmentów krótszych niż 20 słów ogranicza liczbę bardzo krótkich, mało informacyjnych pasaży.
# - Format JSONL z jednym pasażem na linię dobrze nadaje się zarówno do BM25, jak i do późniejszych eksperymentów z DPR/RAG.
# 
# ### 5.3 Przygotowanie splitów NQ (Zadanie 4)
# - Z `nq-train-kilt.jsonl` usunięto pytania bez provenance, dzięki czemu dalsze etapy operują wyłącznie na pytaniach posiadających gold evidence.
# - Split test został zbudowany deterministycznie i rozłącznie względem dev.
# - Ponowna kanoniczna serializacja rekordów eliminuje ryzyko pozostawienia uszkodzonych lub sklejonych linii JSONL.
# 
# ### 5.4 Generator bundla (Zadanie 5)
# - Generator bundla tworzy katalog `dataset_ks_<MB>MB__tasks_<pct>pct/`
#   z wymaganymi plikami: `passages.jsonl`, `train.jsonl`, `dev.jsonl`, `test.jsonl`, `statistics.json`.
# - W tym zadaniu `pct` oznacza procent artykułów targetowych w utworzonym KS,
#   a nie procent pytań.
# - Dobór KS odbywa się na poziomie całych artykułów (`wikipedia_id`).
#   Jeśli artykuł zostanie wybrany, do `passages.jsonl` trafiają wszystkie jego pasaże.
# - Artykuły targetowe są wybierane spośród artykułów występujących w gold provenance pytań KILT/NQ.
# - Pozostałe artykuły są dobierane jako tło/distractory, aby osiągnąć zadany rozmiar KS
#   i wymaganą proporcję artykułów targetowych.
# - Dla konfiguracji `ks_size_mb=100`, `perc_of_tasks=3` poprawny wynik to KS
#   o rozmiarze około 100 MB, w którym około 3% unikalnych artykułów jest powiązanych z pytaniami.
# - Splity `train/dev/test` są tworzone dopiero po zbudowaniu KS.
# - Do splitów trafiają wyłącznie pytania, które mają co najmniej jeden gold `wikipedia_id`
#   w utworzonym KS.
# - Dzięki temu w paczce nie ma pytań bez odpowiedzi w ramach dostępnej wiedzy źródłowej.
# - `statistics.json` pełni rolę raportu kontrolnego: zawiera realny rozmiar KS,
#   liczbę artykułów targetowych, liczbę artykułów tła, realną proporcję targetów
#   oraz liczbę zapisanych pytań.
# - Jeśli dla zadanych parametrów nie da się zbudować spójnej paczki,
#   generator zgłasza błąd zamiast tworzyć dataset niespełniający założeń.
# 
# ### 5.5 BM25 (Lucene) + KILT retrieval (Zadanie 6)
# - Indeks Lucene budowany jest na `passages.jsonl` z polem `contents`, a następnie wykorzystywany przez `LuceneSearcher` do wyszukiwania BM25.
# - Jakość retrieval należy interpretować w kontekście utworzonego KS:
#   zależy ona zarówno od rozmiaru korpusu, jak i od udziału artykułów targetowych wśród distractorów.
# - Dla mniejszego udziału artykułów targetowych zadanie retrieval staje się trudniejsze,
#   ponieważ poprawne artykuły występują rzadziej w tle niepowiązanych dokumentów.
# - Ewaluacja KILT pozwala sprawdzić, czy BM25 odnajduje właściwe `wikipedia_id`
#   w top-k wyników dla pytań zapisanych w bundlu.
# 
# ### 5.6 Rekomendacje na dalsze eksperymenty
# - Przetestować kilka wartości `ks_size_mb`, np. 100 MB, 500 MB, 1000 MB,
#   aby sprawdzić wpływ rozmiaru KS na jakość retrieval.
# - Przetestować różne wartości procentu artykułów targetowych w KS,
#   np. 1%, 3%, 5%, 10%.
# - Im mniejszy procent artykułów targetowych, tym trudniejsze zadanie retrieval,
#   ponieważ właściwe artykuły są rzadsze wśród distractorów.
# - Im większy KS, tym bardziej realistyczne zadanie, ale też większy koszt indeksowania i wyszukiwania.
# - Dla BM25 warto sprawdzić wpływ parametrów `k1` i `b` oraz warianty pola `contents`,
#   np. `title + text` albo samo `text`.
# - Dla dalszych zadań RAG warto analizować nie tylko trafienie na poziomie `wikipedia_id`,
#   ale też trafienie konkretnego pasażu (`docid`), ponieważ generator odpowiedzi korzysta z fragmentów tekstu,
#   a nie z całych artykułów.
# 


