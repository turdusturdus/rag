#!/usr/bin/env python3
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
