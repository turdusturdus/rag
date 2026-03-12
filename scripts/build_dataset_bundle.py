#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

# -----------------------
# Optional deps
# -----------------------
try:
    from tqdm import tqdm  # type: ignore
except Exception:
    tqdm = None  # type: ignore

try:
    import orjson  # type: ignore
except Exception:
    orjson = None  # type: ignore


# -----------------------
# Utils
# -----------------------
def h64(seed: int, s: str) -> int:
    # deterministyczny 64-bit hash (stabilny między uruchomieniami)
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

def count_lines_fast(path: Path) -> int:
    with open(path, "rb") as f:
        return sum(1 for line in f if line.strip())

def json_loads_bytes(b: bytes) -> Any:
    if orjson is not None:
        return orjson.loads(b)
    return json.loads(b.decode("utf-8", errors="replace"))

def json_dumps_bytes(obj: Any) -> bytes:
    if orjson is not None:
        return orjson.dumps(obj) + b"\n"
    return (json.dumps(obj, ensure_ascii=False) + "\n").encode("utf-8")

def ensure_symlink_or_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    try:
        os.symlink(os.path.abspath(src), dst)
    except Exception:
        # fallback: copy (może być wolne, ale działa wszędzie)
        with open(src, "rb") as fsrc, open(dst, "wb") as fdst:
            while True:
                chunk = fsrc.read(8 * 1024 * 1024)
                if not chunk:
                    break
                fdst.write(chunk)


# -----------------------
# KILT helpers (gold wids)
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
            gold.add(str(wid))
    return gold


# -----------------------
# Selection rule (article-level) via hash threshold
# -----------------------
def make_wid_selector(*, seed: int, passages_in_size: int, ks_size_mb: int) -> Tuple[float, int]:
    target_bytes = int(ks_size_mb) * 1024 * 1024
    if passages_in_size <= 0:
        p = 0.0
    else:
        p = min(1.0, target_bytes / float(passages_in_size))
    thr = int(p * ((1 << 64) - 1))
    return p, thr

def wid_selected(wid: str, *, seed: int, threshold: int) -> bool:
    return h64(seed, wid) <= threshold


# -----------------------
# Passages building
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
    try:
        return m.group(1).decode("utf-8", errors="replace")
    except Exception:
        return None

def build_passages_subset(
    *,
    passages_in: Path,
    passages_out: Path,
    seed: int,
    threshold: int,
) -> Dict[str, Any]:
    passages_out.parent.mkdir(parents=True, exist_ok=True)

    in_size = passages_in.stat().st_size
    n_in = 0
    n_out = 0
    bytes_out = 0
    unique_wids_out = 0
    prev_wid_in_file: Optional[str] = None

    pbar = None
    if tqdm is not None:
        pbar = tqdm(
            total=in_size,
            unit="B",
            unit_scale=True,
            unit_divisor=1024,
            desc="passages subset (bytes)",
            mininterval=0.5,
        )

    with open(passages_in, "rb") as fin, open(passages_out, "wb", buffering=16 * 1024 * 1024) as fout:
        for line in fin:
            if pbar is not None:
                pbar.update(len(line))
            if not line.strip():
                continue

            n_in += 1
            wid = extract_wid_fast(line)
            if wid is None:
                continue

            take = wid_selected(wid, seed=seed, threshold=threshold)

            # policz unikalne artykuły *w output* bez set() (zakładamy grupowanie po wikipedia_id)
            if wid != prev_wid_in_file:
                prev_wid_in_file = wid
                if take:
                    unique_wids_out += 1

            if not take:
                continue

            rec = json_loads_bytes(line)

            # ujednolicenie minimalnych pól dla późniejszego indeksowania
            title = rec.get("title") or rec.get("wikipedia_title") or ""
            text = rec.get("text") or ""
            if "contents" not in rec:
                rec["contents"] = f"{title}\n{text}".strip() if title else str(text).strip()
            if "title" not in rec:
                rec["title"] = title

            out_line = json_dumps_bytes(rec)
            fout.write(out_line)
            n_out += 1
            bytes_out += len(out_line)

            if pbar is not None and n_out % 200000 == 0:
                pbar.set_postfix(out=n_out, pages=unique_wids_out)

    if pbar is not None:
        pbar.close()

    return {
        "passages_in_lines": n_in,
        "passages_out_lines": n_out,
        "passages_out_bytes_written": bytes_out,
        "passages_out_unique_wikipedia_id_est": unique_wids_out,
    }


# -----------------------
# Task selection (hash-topN among answerable)
# -----------------------
import heapq

def pick_answerable_qids(
    *,
    split_path: Path,
    desired_n: int,
    seed: int,
    threshold: int,
) -> Tuple[Set[str], Dict[str, Any]]:
    # max-heap po score (trzymamy NAJMNIEJSZE hash'e)
    heap: List[Tuple[int, str]] = []  # (-score, qid)
    answerable = 0
    total = 0
    with open(split_path, "rb") as f:
        for lineno, line in enumerate(f, 1):
            if not line.strip():
                continue
            total += 1
            try:
                ex = json_loads_bytes(line)
            except Exception as e:
                raise ValueError(
                    f"Invalid JSONL in {split_path} at line {lineno}: {e}\n"
                    f"Preview: {line[:500]!r}"
                ) from e

            qid = str(ex.get("id", "")).strip()
            if not qid:
                continue

            gold = extract_gold_wids(ex)
            if not gold:
                continue

            ok = any(wid_selected(w, seed=seed, threshold=threshold) for w in gold)
            if not ok:
                continue

            answerable += 1
            score = h64(seed, qid)
            item = (-score, qid)
            if len(heap) < desired_n:
                heapq.heappush(heap, item)
            else:
                # heap[0] ma najmniejsze (-score) => największy score (najgorszy)
                if item > heap[0]:
                    heapq.heapreplace(heap, item)

    selected = {qid for (_neg, qid) in heap}
    info = {
        "split_path": str(split_path),
        "total_questions_in_file": total,
        "answerable_questions": answerable,
        "desired_selected": desired_n,
        "selected": len(selected),
    }
    return selected, info

def write_selected_split(
    *,
    in_path: Path,
    out_path: Path,
    selected_qids: Set[str],
) -> int:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    with open(in_path, "rb") as fin, open(out_path, "wb", buffering=8 * 1024 * 1024) as fout:
        for lineno, line in enumerate(fin, 1):
            if not line.strip():
                continue
            try:
                ex = json_loads_bytes(line)
            except Exception as e:
                raise ValueError(
                    f"Invalid JSONL in {in_path} at line {lineno}: {e}\n"
                    f"Preview: {line[:500]!r}"
                ) from e

            qid = str(ex.get("id", "")).strip()
            if qid and qid in selected_qids:
                fout.write(json_dumps_bytes(ex))
                written += 1
    return written

def validate_coverage(split_out: Path, *, seed: int, threshold: int) -> Dict[str, Any]:
    n = 0
    n_ok = 0
    with open(split_out, "rb") as f:
        for lineno, line in enumerate(f, 1):
            if not line.strip():
                continue
            n += 1
            try:
                ex = json_loads_bytes(line)
            except Exception as e:
                raise ValueError(
                    f"Invalid JSONL in {split_out} at line {lineno}: {e}\n"
                    f"Preview: {line[:500]!r}"
                ) from e

            gold = extract_gold_wids(ex)
            ok = any(wid_selected(w, seed=seed, threshold=threshold) for w in gold) if gold else False
            if ok:
                n_ok += 1
    return {
        "questions": n,
        "questions_with_any_gold_in_ks": n_ok,
        "coverage_pct": (100.0 * n_ok / n) if n else 0.0,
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
    ap.add_argument("--perc_of_tasks", type=float, default=3.0)
    ap.add_argument("--seed", type=int, default=42)

    ap.add_argument("--out_dir", default="", help="Jeśli puste: nazwa wg schematu dataset_ks_<MB>MB__tasks_<pct>pct/")
    ap.add_argument("--reuse_passages_from", default="", help="(opcjonalnie) podaj istniejące passages.jsonl i zrób link zamiast budować od zera")
    ap.add_argument("--skip_passages", action="store_true", help="Nie twórz passages.jsonl (wymaga --reuse_passages_from albo istniejącego pliku w out_dir)")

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

    pct_tag = str(args.perc_of_tasks).rstrip("0").rstrip(".").replace(".", "p")
    if not args.out_dir:
        out_dir = Path(f"dataset_ks_{args.ks_size_mb}MB__tasks_{pct_tag}pct")
    else:
        out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    passages_out = out_dir / "passages.jsonl"
    out_train = out_dir / "train.jsonl"
    out_dev = out_dir / "dev.jsonl"
    out_test = out_dir / "test.jsonl"
    out_stats = out_dir / "statistics.json"

    # selection rule derived from input size
    in_size = passages_in.stat().st_size
    p, thr = make_wid_selector(seed=args.seed, passages_in_size=in_size, ks_size_mb=args.ks_size_mb)

    # 1) passages
    passages_meta: Dict[str, Any] = {}
    reused = False
    if args.reuse_passages_from:
        src = Path(args.reuse_passages_from)
        if not src.is_file():
            raise SystemExit(f"[ERROR] reuse_passages_from not found: {src}")
        ensure_symlink_or_copy(src, passages_out)
        reused = True
    elif args.skip_passages:
        if not passages_out.is_file():
            raise SystemExit("[ERROR] --skip_passages set but passages.jsonl does not exist (provide --reuse_passages_from or create it first).")
        reused = True

    if not reused:
        passages_meta = build_passages_subset(
            passages_in=passages_in,
            passages_out=passages_out,
            seed=args.seed,
            threshold=thr,
        )
    else:
        passages_meta = {
            "passages_out_lines": None,
            "passages_out_unique_wikipedia_id_est": None,
        }

    # 2) tasks selection sizes (proporcje splitów przez selekcję per-split)
    n_train = count_lines_fast(train_path)
    n_dev = count_lines_fast(dev_path)
    n_test = count_lines_fast(test_path)

    def want(n: int) -> int:
        return max(1, int(math.ceil(n * (args.perc_of_tasks / 100.0))))

    want_train = want(n_train)
    want_dev = want(n_dev)
    want_test = want(n_test)

    # 3) pick qids
    sel_train, info_train = pick_answerable_qids(split_path=train_path, desired_n=want_train, seed=args.seed, threshold=thr)
    sel_dev, info_dev = pick_answerable_qids(split_path=dev_path, desired_n=want_dev, seed=args.seed, threshold=thr)
    sel_test, info_test = pick_answerable_qids(split_path=test_path, desired_n=want_test, seed=args.seed, threshold=thr)

    # errors if insufficient answerable
    errors = []
    for name, info in [("train", info_train), ("dev", info_dev), ("test", info_test)]:
        if info["selected"] < info["desired_selected"]:
            errors.append(f" - {name}: need={info['desired_selected']} answerable={info['answerable_questions']} selected={info['selected']}")
    if errors:
        msg = ["[ERROR] Nie da się spełnić perc_of_tasks dla podanego KS (za mało pytań z gold w KS):"] + errors
        raise SystemExit("\n".join(msg))

    # 4) write split files
    w_train = write_selected_split(in_path=train_path, out_path=out_train, selected_qids=sel_train)
    w_dev = write_selected_split(in_path=dev_path, out_path=out_dev, selected_qids=sel_dev)
    w_test = write_selected_split(in_path=test_path, out_path=out_test, selected_qids=sel_test)

    # 5) coverage validation
    cov_train = validate_coverage(out_train, seed=args.seed, threshold=thr)
    cov_dev = validate_coverage(out_dev, seed=args.seed, threshold=thr)
    cov_test = validate_coverage(out_test, seed=args.seed, threshold=thr)

    # 6) stats
    stats = {
        "created_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "out_dir": str(out_dir.resolve()),
        "params": {
            "ks_size_mb": int(args.ks_size_mb),
            "perc_of_tasks": float(args.perc_of_tasks),
            "seed": int(args.seed),
        },
        "selection": {
            "method": "hash_threshold_on_wikipedia_id",
            "passages_in_size_bytes": int(in_size),
            "target_passages_bytes_est": int(args.ks_size_mb) * 1024 * 1024,
            "p_expected": float(p),
            "threshold_u64": int(thr),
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
        "passages": {
            "reused": bool(reused),
            "file_size_bytes": int(passages_out.stat().st_size) if passages_out.exists() else None,
            **passages_meta,
        },
        "tasks": {
            "total_in": {"train": n_train, "dev": n_dev, "test": n_test},
            "desired_selected": {"train": want_train, "dev": want_dev, "test": want_test},
            "selected_written": {"train": w_train, "dev": w_dev, "test": w_test},
            "answerable_scan": {"train": info_train, "dev": info_dev, "test": info_test},
            "coverage_in_selected": {"train": cov_train, "dev": cov_dev, "test": cov_test},
        },
        "sanity_checks": {
            "all_selected_questions_have_any_gold_in_ks": bool(
                cov_train["questions"] == cov_train["questions_with_any_gold_in_ks"]
                and cov_dev["questions"] == cov_dev["questions_with_any_gold_in_ks"]
                and cov_test["questions"] == cov_test["questions_with_any_gold_in_ks"]
            )
        },
    }

    tmp = out_stats.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(out_stats)

    print("[ok] bundle created:", out_dir)
    print(" passages:", passages_out, "|", human_bytes(passages_out.stat().st_size) if passages_out.exists() else "n/a", "| reused=", reused)
    print(" tasks   :", f"train={w_train} dev={w_dev} test={w_test} (perc={args.perc_of_tasks}%)")
    print(" stats   :", out_stats)

if __name__ == "__main__":
    main()
