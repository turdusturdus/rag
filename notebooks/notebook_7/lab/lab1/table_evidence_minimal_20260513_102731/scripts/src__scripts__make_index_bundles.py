#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import shutil
from typing import Any, Dict, List, Tuple, Optional

def safe_mkdir(p: str) -> None:
    os.makedirs(p, exist_ok=True)

def rm_any(path: str) -> None:
    if not os.path.lexists(path):
        return
    if os.path.islink(path) or os.path.isfile(path):
        os.remove(path)
        return
    if os.path.isdir(path):
        shutil.rmtree(path)
        return
    try:
        os.remove(path)
    except Exception:
        pass

def symlink_force_dir(src_dir: str, dst_link: str) -> None:
    src_abs = os.path.abspath(src_dir)
    dst_abs = os.path.abspath(dst_link)

    rm_any(dst_abs)
    safe_mkdir(os.path.dirname(dst_abs) or ".")
    os.symlink(src_abs, dst_abs)

    resolved = os.path.realpath(dst_abs)
    if not os.path.isdir(resolved):
        raise RuntimeError(
            f"Broken bundle link:\n"
            f"  dst: {dst_abs}\n"
            f"  ->  {src_abs}\n"
            f"  resolved: {resolved} (not a directory)"
        )

def write_json(path: str, obj: Any) -> None:
    safe_mkdir(os.path.dirname(path) or ".")
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
        f.write("\n")
    os.replace(tmp, path)

def parse_csv_ints(s: str) -> List[int]:
    return [int(x.strip()) for x in s.split(",") if x.strip()]

def parse_extra_pairs(s: str) -> List[Tuple[int, int]]:
    """
    format: "64:512,64:4096"
    -> [(64,512),(64,4096)]
    """
    pairs: List[Tuple[int, int]] = []
    if not s.strip():
        return pairs
    for part in s.split(","):
        part = part.strip()
        if not part:
            continue
        if ":" not in part:
            raise SystemExit(f"[ERROR] bad --extra_pairs item: {part} (expected split:ks)")
        a, b = part.split(":", 1)
        pairs.append((int(a), int(b)))
    return pairs

def parse_extra_splits(s: str) -> List[Dict[str, Any]]:
    """
    format:
      "ans4096like512:data/splits/nq_seed42/split_ans_ks4096_like512:4096,foo:/abs/split_dir:512"

    returns list of:
      {"label": str, "split_dir": str, "ks_ratio": int}
    """
    out: List[Dict[str, Any]] = []
    if not s.strip():
        return out
    for part in s.split(","):
        part = part.strip()
        if not part:
            continue
        pieces = part.split(":")
        if len(pieces) < 3:
            raise SystemExit(
                "[ERROR] bad --extra_splits item: "
                f"{part} (expected label:split_dir:ks_ratio)"
            )
        label = pieces[0].strip()
        ks_ratio = int(pieces[-1].strip())
        split_dir = ":".join(pieces[1:-1]).strip()  # allow ':' in paths (rare)
        if not label:
            raise SystemExit(f"[ERROR] empty label in --extra_splits item: {part}")
        out.append({"label": label, "split_dir": split_dir, "ks_ratio": ks_ratio})
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle_root", required=True)
    ap.add_argument("--bm25_root", required=True)
    ap.add_argument("--dpr_root", required=True)
    ap.add_argument("--splits_root", required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--splits", required=True, help="np. 64,512,4096")
    ap.add_argument("--kss", required=True, help="np. 64,512,4096")
    ap.add_argument(
        "--extra_pairs",
        default="",
        help="Dodatkowe (split:ks) do dorzucenia nawet jeśli łamią regułę, np. '64:512,64:4096'",
    )
    ap.add_argument(
        "--extra_splits",
        default="",
        help="Dodatkowe bundle z niestandardowym split_dir: "
             "format 'label:split_dir:ks_ratio', np. "
             "'ans4096like512:data/splits/nq_seed42/split_ans_ks4096_like512:4096'",
    )
    ap.add_argument("--clean_bundle_root", action="store_true", help="delete bundle_root before creating bundles")
    args = ap.parse_args()

    split_rs = parse_csv_ints(args.splits)
    ks_rs = parse_csv_ints(args.kss)
    extra_pairs = parse_extra_pairs(args.extra_pairs)
    extra_splits = parse_extra_splits(args.extra_splits)

    if args.clean_bundle_root and os.path.isdir(args.bundle_root):
        shutil.rmtree(args.bundle_root)

    safe_mkdir(args.bundle_root)

    combos: List[Tuple[str, Optional[int], int]] = []
    # combos items:
    #  - normal: (split_label, split_ratio, ks_ratio) where split_label like "split_1over64"
    #  - extra:  (split_label, None, ks_ratio) where split_label is custom label

    # standard bundles
    for sr in split_rs:
        for kr in ks_rs:
            if sr >= kr:
                combos.append((f"split_1over{sr}", sr, kr))

    # add extra_pairs
    for (sr, kr) in extra_pairs:
        key = (f"split_1over{sr}", sr, kr)
        if key not in combos:
            combos.append(key)

    # add extra_splits (custom)
    for es in extra_splits:
        combos.append((es["label"], None, es["ks_ratio"]))

    # stable sort: normal first by ratio then ks; custom last by label then ks
    def sort_key(x: Tuple[str, Optional[int], int]):
        label, sr, kr = x
        if sr is None:
            return (1, label, kr)
        return (0, sr, kr)

    combos = sorted(combos, key=sort_key)

    # index.json content
    index_combos: List[Dict[str, Any]] = []

    for split_label, sr, kr in combos:
        if sr is None:
            # custom split
            es = next(e for e in extra_splits if e["label"] == split_label and e["ks_ratio"] == kr)
            split_src = es["split_dir"]
            split_name_for_bundle = split_label
        else:
            split_src = os.path.join(args.splits_root, f"split_1over{sr}")
            split_name_for_bundle = f"split_1over{sr}"

        bname = f"{split_name_for_bundle}__ks_1over{kr}"
        bdir = os.path.join(args.bundle_root, bname)
        safe_mkdir(bdir)

        bm25_src = os.path.join(args.bm25_root, f"ks_1over{kr}", "lucene.psgs_w100")
        dpr_src  = os.path.join(args.dpr_root,  f"ks_1over{kr}", "faiss.dpr_flatip")

        # sanity checks
        if not os.path.isdir(bm25_src):
            raise SystemExit(f"[ERROR] BM25 index missing or not dir: {bm25_src}")
        if not os.path.isdir(dpr_src):
            raise SystemExit(f"[ERROR] DPR index missing or not dir: {dpr_src}")
        if not os.path.isdir(split_src):
            raise SystemExit(f"[ERROR] Split dir missing or not dir: {split_src}")

        safe_mkdir(os.path.join(bdir, "bm25"))
        safe_mkdir(os.path.join(bdir, "dpr"))
        safe_mkdir(os.path.join(bdir, "splits"))

        symlink_force_dir(bm25_src, os.path.join(bdir, "bm25", "lucene.psgs_w100"))
        symlink_force_dir(dpr_src,  os.path.join(bdir, "dpr",  "faiss.dpr_flatip"))
        symlink_force_dir(split_src, os.path.join(bdir, "splits", os.path.basename(split_src)))

        bundle = {
            "seed": args.seed,
            "split_label": split_name_for_bundle,     # e.g. split_1over64 OR custom label
            "split_ratio": sr,                        # int for standard, null for custom
            "ks_ratio": kr,
            "paths": {
                "bm25_lucene": os.path.abspath(os.path.join(bdir, "bm25", "lucene.psgs_w100")),
                "dpr_faiss": os.path.abspath(os.path.join(bdir, "dpr", "faiss.dpr_flatip")),
                "split_dir": os.path.abspath(os.path.join(bdir, "splits", os.path.basename(split_src))),
            },
        }
        write_json(os.path.join(bdir, "bundle.json"), bundle)

        index_combos.append({
            "bundle_name": bname,
            "split_label": split_name_for_bundle,
            "split_ratio": sr,
            "ks_ratio": kr,
        })

    write_json(os.path.join(args.bundle_root, "index.json"), {
        "seed": args.seed,
        "bundle_root": os.path.abspath(args.bundle_root),
        "combos": index_combos,
    })

    print(f"[ok] bundles: {len(index_combos)} under {args.bundle_root}")

if __name__ == "__main__":
    main()
