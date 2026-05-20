#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import os
import hashlib
import heapq
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

def h64(seed: int, s: str) -> int:
    key = str(seed).encode("utf-8")
    b = s.encode("utf-8")
    d = hashlib.blake2b(b, digest_size=8, key=key).digest()
    return int.from_bytes(d, "big", signed=False)

def count_lines_fast(path: str) -> int:
    with open(path, "rb") as f:
        return sum(1 for _ in f)

def iter_jsonl(path: str) -> Iterable[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        for ln in f:
            ln = ln.strip()
            if not ln:
                continue
            yield json.loads(ln)

def load_wids_txt(path: str) -> Set[int]:
    out: Set[int] = set()
    with open(path, "r", encoding="utf-8") as f:
        for ln in f:
            ln = ln.strip()
            if not ln:
                continue
            out.add(int(ln))
    return out

def write_json(path: str, obj: Any) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
        f.write("\n")
    os.replace(tmp, path)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ks", required=True, help="KS jsonl with wikipedia_id")
    ap.add_argument("--splits_root", required=True, help="data/splits/nq_seed42")
    ap.add_argument("--out_root", required=True, help="data/ks/nq_seed42")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--ratios", required=True, help="64,512,4096")
    ap.add_argument("--no_count", action="store_true", help="skip counting total KS pages (no perfect target)")
    args = ap.parse_args()

    ratios = [int(x) for x in args.ratios.split(",") if x.strip()]
    assert ratios == sorted(ratios)

    os.makedirs(args.out_root, exist_ok=True)

    # load gold sets per ratio from splits_root
    gold_sets: Dict[int, Set[int]] = {}
    for R in ratios:
        gpath = os.path.join(args.splits_root, f"split_1over{R}", "gold_wids_union.txt")
        gold_sets[R] = load_wids_txt(gpath)

    # total pages for target sizes
    total_pages: Optional[int] = None
    if not args.no_count:
        total_pages = count_lines_fast(args.ks)

    # compute target sizes + need extras
    targets: Dict[int, int] = {}
    need_extra: Dict[int, int] = {}
    for R in ratios:
        if total_pages is None:
            # fallback: target = gold only (still valid)
            targets[R] = len(gold_sets[R])
        else:
            targets[R] = max(int(math.ceil(total_pages / R)), len(gold_sets[R]))
        need_extra[R] = max(0, targets[R] - len(gold_sets[R]))

    # bottom-k heaps per ratio (store worst on top as negative? We'll store as (-score, wid) to use min-heap)
    # easier: use max-heap by storing (-score, wid) and keeping size K; compare by score
    heaps: Dict[int, List[Tuple[int, int]]] = {R: [] for R in ratios}

    found_gold: Dict[int, Set[int]] = {R: set() for R in ratios}

    # fast json dumps (optional)
    try:
        import orjson  # type: ignore
        def dumps(o: Any) -> str:
            return orjson.dumps(o).decode("utf-8")
    except Exception:
        def dumps(o: Any) -> str:
            return json.dumps(o, ensure_ascii=False, separators=(",", ":"))

    # pass 1: scan KS to build heaps and track gold presence
    n_seen = 0
    for obj in iter_jsonl(args.ks):
        n_seen += 1
        wid = obj.get("wikipedia_id")
        if wid is None:
            continue
        try:
            wid_i = int(wid)
        except Exception:
            continue

        for R in ratios:
            if wid_i in gold_sets[R]:
                found_gold[R].add(wid_i)
                continue

            k = need_extra[R]
            if k <= 0:
                continue

            score = h64(args.seed, str(wid_i))
            # store (-score, wid) so smallest score = biggest -score? Actually more negative is smaller score.
            # We'll keep heap as min-heap on (-score), effectively max-heap on score.
            hp = heaps[R]
            item = (-score, wid_i)
            if len(hp) < k:
                heapq.heappush(hp, item)
            else:
                # current worst has smallest (-score) => largest score
                if item > hp[0]:
                    # item has larger (-score) => smaller score => replace worst
                    heapq.heapreplace(hp, item)

    # assert gold coverage
    for R in ratios:
        missing = sorted(gold_sets[R] - found_gold[R])
        if missing:
            sample = missing[:20]
            raise SystemExit(
                f"[ERROR] KS missing {len(missing)} gold wikipedia_id for ratio 1/{R}. "
                f"First 20 missing: {sample}"
            )

    # build selected ids sets
    selected: Dict[int, Set[int]] = {}
    for R in ratios:
        extras = {wid for (_negscore, wid) in heaps[R]}
        selected[R] = set(gold_sets[R]) | set(extras)

    # nesting assert: 4096 ⊂ 512 ⊂ 64 (by set inclusion)
    for i in range(len(ratios)-1):
        A = ratios[i]      # 64
        B = ratios[i+1]    # 512
        assert selected[B].issubset(selected[A]), f"KS nesting violated: ks_1over{B} not subset ks_1over{A}"

    # write manifests
    for R in ratios:
        out_dir = os.path.join(args.out_root, f"ks_1over{R}")
        os.makedirs(out_dir, exist_ok=True)
        man_path = os.path.join(out_dir, "selected_wids.txt")
        with open(man_path, "w", encoding="utf-8") as f:
            for wid in sorted(selected[R]):
                f.write(f"{wid}\n")

    # pass 2: write wiki_pages.jsonl for each ratio in one scan
    out_fps = {}
    for R in ratios:
        out_dir = os.path.join(args.out_root, f"ks_1over{R}")
        out_fps[R] = open(os.path.join(out_dir, "wiki_pages.jsonl"), "w", encoding="utf-8", buffering=8*1024*1024)

    written = {R: 0 for R in ratios}
    for obj in iter_jsonl(args.ks):
        wid = obj.get("wikipedia_id")
        if wid is None:
            continue
        try:
            wid_i = int(wid)
        except Exception:
            continue

        for R in ratios:
            if wid_i in selected[R]:
                out_fps[R].write(dumps(obj) + "\n")
                written[R] += 1

    for fp in out_fps.values():
        fp.close()

    # stats
    for R in ratios:
        out_dir = os.path.join(args.out_root, f"ks_1over{R}")
        stats = {
            "seed": args.seed,
            "ratio": R,
            "ks_input": args.ks,
            "total_pages_counted": total_pages,
            "target_pages": targets[R],
            "gold_unique_required": len(gold_sets[R]),
            "gold_found_in_ks": len(found_gold[R]),
            "need_extra": need_extra[R],
            "selected_pages_total": len(selected[R]),
            "written_pages_jsonl": written[R],
            "paths": {
                "selected_wids": os.path.join(out_dir, "selected_wids.txt"),
                "wiki_pages_jsonl": os.path.join(out_dir, "wiki_pages.jsonl"),
            },
        }
        write_json(os.path.join(out_dir, "stats.json"), stats)

    print(f"[ok] wrote KS subsets under: {args.out_root}")

if __name__ == "__main__":
    main()
