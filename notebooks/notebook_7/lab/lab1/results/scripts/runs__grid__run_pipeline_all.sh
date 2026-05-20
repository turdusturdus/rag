#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

SEED=42
RATIOS_ALL="64,512,4096"
SMOKE=0

if [[ "${1:-}" == "--smoke" ]]; then
  SMOKE=1
fi

if [[ "$SMOKE" == "1" ]]; then
  RATIOS="4096"
  echo "### SMOKE MODE: only 1/4096 ###"
else
  RATIOS="$RATIOS_ALL"
  echo "### FULL MODE: 1/64, 1/512, 1/4096 ###"
fi

# inputs
TASK_TRAIN="data/tasks/nq-train-kilt.jsonl"
TASK_DEV="data/tasks/nq-dev-kilt.jsonl"
KS_IN="data/kilt_knowledgesource.dpr_fields.jsonl"

# outputs
SPLITS_ROOT="data/splits/nq_seed42"
KS_ROOT="data/ks/nq_seed42"
BM25_ROOT="indexes/bm25/nq_seed42"
DPR_ROOT="indexes/dpr/nq_seed42"
BUNDLE_ROOT="indexes/grid/nq_seed42"
RUNS_DIR="runs/grid"
LOG_DIR="logs/pipeline"
mkdir -p "$RUNS_DIR" "$LOG_DIR"

echo
echo "== STEP 1A: nested splits =="

python src/scripts/prepare_nested_splits_nq.py \
  --train "$TASK_TRAIN" \
  --dev   "$TASK_DEV" \
  --out_root "$SPLITS_ROOT" \
  --seed "$SEED" \
  --ratios "$RATIOS"

echo
echo "== STEP 1B: nested knowledge source (KS) =="

python src/scripts/build_nested_ks.py \
  --ks "$KS_IN" \
  --splits_root "$SPLITS_ROOT" \
  --out_root "$KS_ROOT" \
  --seed "$SEED" \
  --ratios "$RATIOS"

echo
echo "== STEP 1C: passages + indexes per KS =="

# helper: iterate ratios in bash-friendly way
if [[ "$SMOKE" == "1" ]]; then
  RS=(4096)
else
  RS=(64 512 4096)
fi

for R in "${RS[@]}"; do
  echo
  echo "---- KS 1/${R}: passages (psgs_w100) ----"
  mkdir -p "$KS_ROOT/ks_1over${R}/psgs_w100"
  python src/scripts/make_psgs_w100_local.py \
    --input  "$KS_ROOT/ks_1over${R}/wiki_pages.jsonl" \
    --output "$KS_ROOT/ks_1over${R}/psgs_w100/psgs_w100.jsonl" \
    --words 100

  echo
  echo "---- KS 1/${R}: BM25 Lucene index ----"
  mkdir -p "$BM25_ROOT/ks_1over${R}"
  python -m pyserini.index.lucene \
    --collection JsonCollection \
    --input "$KS_ROOT/ks_1over${R}/psgs_w100" \
    --index "$BM25_ROOT/ks_1over${R}/lucene.psgs_w100" \
    --generator DefaultLuceneDocumentGenerator \
    --threads 16 \
    --storePositions --storeDocvectors --storeRaw

  echo
  echo "---- KS 1/${R}: DPR FAISS index (ETA) ----"
  mkdir -p "$DPR_ROOT/ks_1over${R}"
  # jeśli chcesz ETA bez liczenia linii: dodaj --no_count --progress_mode bytes
  python src/scripts/build_faiss_dpr_index.py \
    --corpus "$KS_ROOT/ks_1over${R}/psgs_w100/psgs_w100.jsonl" \
    --out_dir "$DPR_ROOT/ks_1over${R}/faiss.dpr_flatip" \
    --device cpu \
    --batch_size 16 \
    --num_threads 4 \
    --interop_threads 1
done

echo
echo "== STEP 1D: make bundle dirs (6 combos in FULL, 1 combo in SMOKE) =="

if [[ "$SMOKE" == "1" ]]; then
  python src/scripts/make_index_bundles.py \
    --bundle_root "$BUNDLE_ROOT" \
    --bm25_root "$BM25_ROOT" \
    --dpr_root  "$DPR_ROOT" \
    --splits_root "$SPLITS_ROOT" \
    --seed "$SEED" \
    --splits "4096" \
    --kss    "4096"
else
  python src/scripts/make_index_bundles.py \
    --bundle_root "$BUNDLE_ROOT" \
    --bm25_root "$BM25_ROOT" \
    --dpr_root  "$DPR_ROOT" \
    --splits_root "$SPLITS_ROOT" \
    --seed "$SEED" \
    --splits "64,512,4096" \
    --kss    "64,512,4096"
fi

echo
echo "== STEP 1E: generate & run retrieval grid (BM25 + DPR, dev+test) =="

python src/scripts/gen_retrieval_grid_sh.py \
  --out "$RUNS_DIR/run_all_retrieval.sh" \
  --bundle_root "$BUNDLE_ROOT" \
  --splits_root "$SPLITS_ROOT" \
  --dpr_device cpu

bash "$RUNS_DIR/run_all_retrieval.sh"

echo
echo "== DONE =="
echo "predictions: predictions/grid/"
echo "eval       : eval/grid/"
