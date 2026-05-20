#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
from typing import Dict, Any, List

def read_json(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

def parse_splits(s: str) -> List[str]:
    out = [x.strip() for x in s.split(",") if x.strip()]
    allowed = {"train", "dev", "test"}
    bad = [x for x in out if x not in allowed]
    if bad:
        raise SystemExit(f"[ERROR] bad --splits_to_run items: {bad}. Allowed: train,dev,test")
    # stable order: train,dev,test (if provided)
    order = {"train": 0, "dev": 1, "test": 2}
    out = sorted(dict.fromkeys(out), key=lambda x: order[x])
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, help="runs/grid/run_all_retrieval.sh")
    ap.add_argument("--bundle_root", required=True)
    ap.add_argument("--k_pages", type=int, default=100)
    ap.add_argument("--k_passages", type=int, default=1000)
    ap.add_argument("--dpr_device", default="cpu")
    ap.add_argument(
        "--splits_to_run",
        default="dev,test",
        help="comma-separated: train,dev,test (default: dev,test)",
    )
    args = ap.parse_args()

    splits_to_run = parse_splits(args.splits_to_run)

    idx = read_json(os.path.join(args.bundle_root, "index.json"))
    combos = idx["combos"]

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)

    lines: List[str] = []
    lines.append("#!/usr/bin/env bash")
    lines.append("set -euo pipefail")
    lines.append("")
    lines.append('ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"')
    lines.append('cd "$ROOT"')
    lines.append('mkdir -p predictions/grid eval/grid logs/pipeline')
    lines.append("")
    lines.append(f'echo "[grid] splits_to_run: {" ".join(splits_to_run)}"')
    lines.append("K_PAGES=%d" % args.k_pages)
    lines.append("K_PASSAGES=%d" % args.k_passages)
    lines.append(f"DPR_DEVICE={args.dpr_device}")
    lines.append("")

    for c in combos:
        bname = c.get("bundle_name")
        if not bname:
            raise SystemExit("[ERROR] index.json combos entries must include bundle_name")

        bdir = os.path.join(args.bundle_root, bname)

        lines.append(f'echo "=== BUNDLE: {bname} ==="')
        lines.append(f'BUNDLE="{bdir}"')
        lines.append('BM25_LUCENE="$BUNDLE/bm25/lucene.psgs_w100"')
        lines.append('DPR_FAISS="$BUNDLE/dpr/faiss.dpr_flatip"')
        # bundle has exactly one split dir symlink inside $BUNDLE/splits/
        lines.append('SPLIT_DIR="$BUNDLE/splits/$(ls -1 "$BUNDLE/splits" | head -n 1)"')
        lines.append("")

        for split in splits_to_run:
            lines.append(f'echo "--- split: {split} ---"')
            lines.append(f'TASK="$SPLIT_DIR/{split}.jsonl"')
            lines.append(f'OUT_BASE="grid/nq_seed42/{bname}/{split}"')
            lines.append('mkdir -p "predictions/$OUT_BASE" "eval/$OUT_BASE"')
            lines.append("")

            # BM25
            lines.append('echo "[BM25] retrieval..."')
            lines.append('python src/scripts/run_bm25_retrieval_kilt.py \\')
            lines.append('  --task "$TASK" \\')
            lines.append('  --lucene "$BM25_LUCENE" \\')
            lines.append('  --out "predictions/$OUT_BASE/bm25.jsonl" \\')
            lines.append('  --k_pages "$K_PAGES" --k_passages "$K_PASSAGES" \\')
            lines.append('  --k1 0.9 --b 0.4')
            lines.append('echo "[BM25] eval..."')
            lines.append('python -m kilt.eval_retrieval \\')
            lines.append('  "predictions/$OUT_BASE/bm25.jsonl" \\')
            lines.append('  "$TASK" | tee "eval/$OUT_BASE/bm25.metrics.txt"')
            lines.append("")

            # DPR
            lines.append('echo "[DPR] retrieval..."')
            lines.append('python src/scripts/run_dpr_retrieval_kilt.py \\')
            lines.append('  --task "$TASK" \\')
            lines.append('  --faiss "$DPR_FAISS" \\')
            lines.append('  --out "predictions/$OUT_BASE/dpr.jsonl" \\')
            lines.append('  --k_pages "$K_PAGES" --k_passages "$K_PASSAGES" \\')
            lines.append('  --device "$DPR_DEVICE"')
            lines.append('echo "[DPR] eval..."')
            lines.append('python -m kilt.eval_retrieval \\')
            lines.append('  "predictions/$OUT_BASE/dpr.jsonl" \\')
            lines.append('  "$TASK" | tee "eval/$OUT_BASE/dpr.metrics.txt"')
            lines.append("")

        lines.append("")

    with open(args.out, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    os.chmod(args.out, 0o755)
    print(f"[ok] wrote: {args.out}")

if __name__ == "__main__":
    main()
