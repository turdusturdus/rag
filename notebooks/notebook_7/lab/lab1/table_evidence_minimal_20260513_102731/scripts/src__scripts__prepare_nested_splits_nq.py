#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import hashlib
from typing import Dict, Iterable, List, Set, Tuple, Any, Optional

def h64(seed: int, s: str) -> int:
    key = str(seed).encode("utf-8")
    b = s.encode("utf-8")
    d = hashlib.blake2b(b, digest_size=8, key=key).digest()
    return int.from_bytes(d, "big", signed=False)

def extract_gold_wids(ex: Dict[str, Any]) -> List[int]:
    gold: Set[int] = set()
    outs = ex.get("output") or []
    if not isinstance(outs, list):
        return []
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
            try:
                gold.add(int(wid))
            except Exception:
                continue
    return sorted(gold)

def iter_jsonl(path: str) -> Iterable[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        for ln in f:
            ln = ln.strip()
            if not ln:
                continue
            yield json.loads(ln)

def write_json(path: str, obj: Any) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
        f.write("\n")
    os.replace(tmp, path)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True)
    ap.add_argument("--dev", required=True)
    ap.add_argument("--out_root", required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--ratios", required=True, help="np. 64,512,4096")
    args = ap.parse_args()

    ratios = [int(x) for x in args.ratios.split(",") if x.strip()]
    assert ratios == sorted(ratios), "ratios must be sorted ascending, e.g. 64,512,4096"

    out_root = args.out_root
    os.makedirs(out_root, exist_ok=True)

    pool_path = os.path.join(out_root, "pool_filtered.jsonl")
    manifest_path = os.path.join(out_root, "manifest_all.jsonl")

    # --- pass: build filtered pool + collect qids + gold map ---
    qids: List[str] = []
    qid_to_source: Dict[str, str] = {}
    qid_to_gold: Dict[str, List[int]] = {}

    def handle_file(path: str, source: str, fout_pool, fout_manifest):
        nonlocal qids, qid_to_source, qid_to_gold
        for ex in iter_jsonl(path):
            qid = str(ex.get("id", "")).strip()
            if not qid:
                continue
            gold = extract_gold_wids(ex)
            if not gold:
                continue  # filter no-provenance
            # keep original record as-is in pool
            fout_pool.write(json.dumps(ex, ensure_ascii=False) + "\n")

            # manifest record
            mrec = {
                "question_id": qid,
                "source": source,   # "train" or "dev" from original file
                "gold_wikipedia_id": gold,
                "n_gold_pages": len(gold),
            }
            fout_manifest.write(json.dumps(mrec, ensure_ascii=False) + "\n")

            qids.append(qid)
            qid_to_source[qid] = source
            qid_to_gold[qid] = gold

    with open(pool_path, "w", encoding="utf-8") as fout_pool, open(manifest_path, "w", encoding="utf-8") as fout_manifest:
        handle_file(args.train, "train", fout_pool, fout_manifest)
        handle_file(args.dev, "dev", fout_pool, fout_manifest)

    # --- deterministic base split 80/10/10 on the FULL pool ---
    # order qids by stable hash
    qids_sorted = sorted(set(qids), key=lambda q: (h64(args.seed, q), q))
    n_total = len(qids_sorted)
    n_train = int(math.floor(0.8 * n_total))
    n_dev = int(math.floor(0.1 * n_total))
    n_test = n_total - n_train - n_dev

    base_train = qids_sorted[:n_train]
    base_dev = qids_sorted[n_train:n_train+n_dev]
    base_test = qids_sorted[n_train+n_dev:]

    # sanity
    assert len(set(base_train) & set(base_dev)) == 0
    assert len(set(base_train) & set(base_test)) == 0
    assert len(set(base_dev) & set(base_test)) == 0
    assert len(base_train) + len(base_dev) + len(base_test) == n_total

    # --- build nested subsets per split ---
    # split_1overR uses prefixes within each base split => nesting holds per split and overall
    version_qids: Dict[int, Dict[str, List[str]]] = {}
    for R in ratios:
        def take_prefix(xs: List[str]) -> List[str]:
            k = max(1, int(math.ceil(len(xs) / R)))
            return xs[:k]
        tr = take_prefix(base_train)
        dv = take_prefix(base_dev)
        ts = take_prefix(base_test)
        version_qids[R] = {"train": tr, "dev": dv, "test": ts}

    # nesting asserts
    for i in range(len(ratios)-1):
        R_big = ratios[i]      # e.g. 64 (bigger subset)
        R_small = ratios[i+1]  # e.g. 512 (smaller subset)
        for split in ("train","dev","test"):
            a = set(version_qids[R_big][split])
            b = set(version_qids[R_small][split])
            assert b.issubset(a), f"Nested split violated: 1/{R_small} not subset of 1/{R_big} for {split}"

    # --- write qid lists, union gold wid lists, and stats ---
    # also we will use qid membership to route pool -> split jsonl
    # open all output files at once (9 files: 3 ratios * 3 splits)
    out_files = {}
    qid_sets = {}

    for R in ratios:
        vdir = os.path.join(out_root, f"split_1over{R}")
        os.makedirs(vdir, exist_ok=True)

        # write qid txt
        for split in ("train","dev","test"):
            qpath = os.path.join(vdir, f"qids.{split}.txt")
            with open(qpath, "w", encoding="utf-8") as f:
                for qid in version_qids[R][split]:
                    f.write(qid + "\n")

        # union gold wids
        gold_union: Set[int] = set()
        gold_dist = {"1": 0, "2": 0, "3plus": 0}
        for split in ("train","dev","test"):
            for qid in version_qids[R][split]:
                g = qid_to_gold.get(qid, [])
                gold_union.update(g)
                if len(g) == 1:
                    gold_dist["1"] += 1
                elif len(g) == 2:
                    gold_dist["2"] += 1
                else:
                    gold_dist["3plus"] += 1

        gw_path = os.path.join(vdir, "gold_wids_union.txt")
        with open(gw_path, "w", encoding="utf-8") as f:
            for wid in sorted(gold_union):
                f.write(f"{wid}\n")

        # stats placeholder (filled after routing JSONL)
        stats = {
            "seed": args.seed,
            "ratio": R,
            "counts_qids": {s: len(version_qids[R][s]) for s in ("train","dev","test")},
            "gold_pages_distribution": gold_dist,
            "unique_gold_wikipedia_id_union": len(gold_union),
            "paths": {
                "train_jsonl": os.path.join(vdir, "train.jsonl"),
                "dev_jsonl": os.path.join(vdir, "dev.jsonl"),
                "test_jsonl": os.path.join(vdir, "test.jsonl"),
                "qid_lists": {s: os.path.join(vdir, f"qids.{s}.txt") for s in ("train","dev","test")},
                "gold_wids_union": gw_path,
            },
        }
        write_json(os.path.join(vdir, "stats.json"), stats)

        # prepare membership sets
        qid_sets[(R,"train")] = set(version_qids[R]["train"])
        qid_sets[(R,"dev")] = set(version_qids[R]["dev"])
        qid_sets[(R,"test")] = set(version_qids[R]["test"])

        # open output jsonl files
        out_files[(R,"train")] = open(os.path.join(vdir, "train.jsonl"), "w", encoding="utf-8")
        out_files[(R,"dev")]   = open(os.path.join(vdir, "dev.jsonl"), "w", encoding="utf-8")
        out_files[(R,"test")]  = open(os.path.join(vdir, "test.jsonl"), "w", encoding="utf-8")

    # --- route pool_filtered.jsonl into 3*3 split files ---
    written_counts = {(R,s): 0 for R in ratios for s in ("train","dev","test")}
    with open(pool_path, "r", encoding="utf-8") as f:
        for ln in f:
            ex = json.loads(ln)
            qid = str(ex.get("id","")).strip()
            if not qid:
                continue
            for R in ratios:
                for split in ("train","dev","test"):
                    if qid in qid_sets[(R,split)]:
                        out_files[(R,split)].write(json.dumps(ex, ensure_ascii=False) + "\n")
                        written_counts[(R,split)] += 1
                        break  # qid belongs to exactly one split per ratio

    for fp in out_files.values():
        fp.close()

    # --- update stats with written counts + disjointness checks ---
    for R in ratios:
        vdir = os.path.join(out_root, f"split_1over{R}")

        # disjointness
        tr = qid_sets[(R,"train")]
        dv = qid_sets[(R,"dev")]
        ts = qid_sets[(R,"test")]
        assert tr.isdisjoint(dv)
        assert tr.isdisjoint(ts)
        assert dv.isdisjoint(ts)

        # exact written counts should match qid counts
        assert written_counts[(R,"train")] == len(tr)
        assert written_counts[(R,"dev")] == len(dv)
        assert written_counts[(R,"test")] == len(ts)

        stats_path = os.path.join(vdir, "stats.json")
        with open(stats_path, "r", encoding="utf-8") as f:
            stats = json.load(f)
        stats["written_jsonl"] = {s: written_counts[(R,s)] for s in ("train","dev","test")}
        stats["checks"] = {
            "disjoint_splits": True,
            "nested_wrt_previous_ratio": True,
        }
        write_json(stats_path, stats)

    # write root meta
    meta = {
        "seed": args.seed,
        "ratios": ratios,
        "pool_filtered_jsonl": pool_path,
        "manifest_all_jsonl": manifest_path,
        "base_counts_full_pool": {"total": n_total, "train": len(base_train), "dev": len(base_dev), "test": len(base_test)},
    }
    write_json(os.path.join(out_root, "meta.json"), meta)

    print(f"[ok] wrote splits under: {out_root}")
    print(f"[ok] pool: {pool_path}")
    print(f"[ok] manifest: {manifest_path}")

if __name__ == "__main__":
    main()
