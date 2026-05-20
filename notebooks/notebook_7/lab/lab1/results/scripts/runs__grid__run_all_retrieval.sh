#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
mkdir -p predictions/grid eval/grid logs/pipeline

echo "[grid] splits_to_run: train dev"
K_PAGES=100
K_PASSAGES=1000
DPR_DEVICE=cpu

echo "=== BUNDLE: split_1over64__ks_1over64 ==="
BUNDLE="indexes/grid/nq_seed42/split_1over64__ks_1over64"
BM25_LUCENE="$BUNDLE/bm25/lucene.psgs_w100"
DPR_FAISS="$BUNDLE/dpr/faiss.dpr_flatip"
SPLIT_DIR="$BUNDLE/splits/$(ls -1 "$BUNDLE/splits" | head -n 1)"

echo "--- split: train ---"
TASK="$SPLIT_DIR/train.jsonl"
OUT_BASE="grid/nq_seed42/split_1over64__ks_1over64/train"
mkdir -p "predictions/$OUT_BASE" "eval/$OUT_BASE"

echo "[BM25] retrieval..."
python src/scripts/run_bm25_retrieval_kilt.py \
  --task "$TASK" \
  --lucene "$BM25_LUCENE" \
  --out "predictions/$OUT_BASE/bm25.jsonl" \
  --k_pages "$K_PAGES" --k_passages "$K_PASSAGES" \
  --k1 0.9 --b 0.4
echo "[BM25] eval..."
python -m kilt.eval_retrieval \
  "predictions/$OUT_BASE/bm25.jsonl" \
  "$TASK" | tee "eval/$OUT_BASE/bm25.metrics.txt"

echo "[DPR] retrieval..."
python src/scripts/run_dpr_retrieval_kilt.py \
  --task "$TASK" \
  --faiss "$DPR_FAISS" \
  --out "predictions/$OUT_BASE/dpr.jsonl" \
  --k_pages "$K_PAGES" --k_passages "$K_PASSAGES" \
  --device "$DPR_DEVICE"
echo "[DPR] eval..."
python -m kilt.eval_retrieval \
  "predictions/$OUT_BASE/dpr.jsonl" \
  "$TASK" | tee "eval/$OUT_BASE/dpr.metrics.txt"

echo "--- split: dev ---"
TASK="$SPLIT_DIR/dev.jsonl"
OUT_BASE="grid/nq_seed42/split_1over64__ks_1over64/dev"
mkdir -p "predictions/$OUT_BASE" "eval/$OUT_BASE"

echo "[BM25] retrieval..."
python src/scripts/run_bm25_retrieval_kilt.py \
  --task "$TASK" \
  --lucene "$BM25_LUCENE" \
  --out "predictions/$OUT_BASE/bm25.jsonl" \
  --k_pages "$K_PAGES" --k_passages "$K_PASSAGES" \
  --k1 0.9 --b 0.4
echo "[BM25] eval..."
python -m kilt.eval_retrieval \
  "predictions/$OUT_BASE/bm25.jsonl" \
  "$TASK" | tee "eval/$OUT_BASE/bm25.metrics.txt"

echo "[DPR] retrieval..."
python src/scripts/run_dpr_retrieval_kilt.py \
  --task "$TASK" \
  --faiss "$DPR_FAISS" \
  --out "predictions/$OUT_BASE/dpr.jsonl" \
  --k_pages "$K_PAGES" --k_passages "$K_PASSAGES" \
  --device "$DPR_DEVICE"
echo "[DPR] eval..."
python -m kilt.eval_retrieval \
  "predictions/$OUT_BASE/dpr.jsonl" \
  "$TASK" | tee "eval/$OUT_BASE/dpr.metrics.txt"


echo "=== BUNDLE: split_1over512__ks_1over64 ==="
BUNDLE="indexes/grid/nq_seed42/split_1over512__ks_1over64"
BM25_LUCENE="$BUNDLE/bm25/lucene.psgs_w100"
DPR_FAISS="$BUNDLE/dpr/faiss.dpr_flatip"
SPLIT_DIR="$BUNDLE/splits/$(ls -1 "$BUNDLE/splits" | head -n 1)"

echo "--- split: train ---"
TASK="$SPLIT_DIR/train.jsonl"
OUT_BASE="grid/nq_seed42/split_1over512__ks_1over64/train"
mkdir -p "predictions/$OUT_BASE" "eval/$OUT_BASE"

echo "[BM25] retrieval..."
python src/scripts/run_bm25_retrieval_kilt.py \
  --task "$TASK" \
  --lucene "$BM25_LUCENE" \
  --out "predictions/$OUT_BASE/bm25.jsonl" \
  --k_pages "$K_PAGES" --k_passages "$K_PASSAGES" \
  --k1 0.9 --b 0.4
echo "[BM25] eval..."
python -m kilt.eval_retrieval \
  "predictions/$OUT_BASE/bm25.jsonl" \
  "$TASK" | tee "eval/$OUT_BASE/bm25.metrics.txt"

echo "[DPR] retrieval..."
python src/scripts/run_dpr_retrieval_kilt.py \
  --task "$TASK" \
  --faiss "$DPR_FAISS" \
  --out "predictions/$OUT_BASE/dpr.jsonl" \
  --k_pages "$K_PAGES" --k_passages "$K_PASSAGES" \
  --device "$DPR_DEVICE"
echo "[DPR] eval..."
python -m kilt.eval_retrieval \
  "predictions/$OUT_BASE/dpr.jsonl" \
  "$TASK" | tee "eval/$OUT_BASE/dpr.metrics.txt"

echo "--- split: dev ---"
TASK="$SPLIT_DIR/dev.jsonl"
OUT_BASE="grid/nq_seed42/split_1over512__ks_1over64/dev"
mkdir -p "predictions/$OUT_BASE" "eval/$OUT_BASE"

echo "[BM25] retrieval..."
python src/scripts/run_bm25_retrieval_kilt.py \
  --task "$TASK" \
  --lucene "$BM25_LUCENE" \
  --out "predictions/$OUT_BASE/bm25.jsonl" \
  --k_pages "$K_PAGES" --k_passages "$K_PASSAGES" \
  --k1 0.9 --b 0.4
echo "[BM25] eval..."
python -m kilt.eval_retrieval \
  "predictions/$OUT_BASE/bm25.jsonl" \
  "$TASK" | tee "eval/$OUT_BASE/bm25.metrics.txt"

echo "[DPR] retrieval..."
python src/scripts/run_dpr_retrieval_kilt.py \
  --task "$TASK" \
  --faiss "$DPR_FAISS" \
  --out "predictions/$OUT_BASE/dpr.jsonl" \
  --k_pages "$K_PAGES" --k_passages "$K_PASSAGES" \
  --device "$DPR_DEVICE"
echo "[DPR] eval..."
python -m kilt.eval_retrieval \
  "predictions/$OUT_BASE/dpr.jsonl" \
  "$TASK" | tee "eval/$OUT_BASE/dpr.metrics.txt"


echo "=== BUNDLE: split_1over512__ks_1over512 ==="
BUNDLE="indexes/grid/nq_seed42/split_1over512__ks_1over512"
BM25_LUCENE="$BUNDLE/bm25/lucene.psgs_w100"
DPR_FAISS="$BUNDLE/dpr/faiss.dpr_flatip"
SPLIT_DIR="$BUNDLE/splits/$(ls -1 "$BUNDLE/splits" | head -n 1)"

echo "--- split: train ---"
TASK="$SPLIT_DIR/train.jsonl"
OUT_BASE="grid/nq_seed42/split_1over512__ks_1over512/train"
mkdir -p "predictions/$OUT_BASE" "eval/$OUT_BASE"

echo "[BM25] retrieval..."
python src/scripts/run_bm25_retrieval_kilt.py \
  --task "$TASK" \
  --lucene "$BM25_LUCENE" \
  --out "predictions/$OUT_BASE/bm25.jsonl" \
  --k_pages "$K_PAGES" --k_passages "$K_PASSAGES" \
  --k1 0.9 --b 0.4
echo "[BM25] eval..."
python -m kilt.eval_retrieval \
  "predictions/$OUT_BASE/bm25.jsonl" \
  "$TASK" | tee "eval/$OUT_BASE/bm25.metrics.txt"

echo "[DPR] retrieval..."
python src/scripts/run_dpr_retrieval_kilt.py \
  --task "$TASK" \
  --faiss "$DPR_FAISS" \
  --out "predictions/$OUT_BASE/dpr.jsonl" \
  --k_pages "$K_PAGES" --k_passages "$K_PASSAGES" \
  --device "$DPR_DEVICE"
echo "[DPR] eval..."
python -m kilt.eval_retrieval \
  "predictions/$OUT_BASE/dpr.jsonl" \
  "$TASK" | tee "eval/$OUT_BASE/dpr.metrics.txt"

echo "--- split: dev ---"
TASK="$SPLIT_DIR/dev.jsonl"
OUT_BASE="grid/nq_seed42/split_1over512__ks_1over512/dev"
mkdir -p "predictions/$OUT_BASE" "eval/$OUT_BASE"

echo "[BM25] retrieval..."
python src/scripts/run_bm25_retrieval_kilt.py \
  --task "$TASK" \
  --lucene "$BM25_LUCENE" \
  --out "predictions/$OUT_BASE/bm25.jsonl" \
  --k_pages "$K_PAGES" --k_passages "$K_PASSAGES" \
  --k1 0.9 --b 0.4
echo "[BM25] eval..."
python -m kilt.eval_retrieval \
  "predictions/$OUT_BASE/bm25.jsonl" \
  "$TASK" | tee "eval/$OUT_BASE/bm25.metrics.txt"

echo "[DPR] retrieval..."
python src/scripts/run_dpr_retrieval_kilt.py \
  --task "$TASK" \
  --faiss "$DPR_FAISS" \
  --out "predictions/$OUT_BASE/dpr.jsonl" \
  --k_pages "$K_PAGES" --k_passages "$K_PASSAGES" \
  --device "$DPR_DEVICE"
echo "[DPR] eval..."
python -m kilt.eval_retrieval \
  "predictions/$OUT_BASE/dpr.jsonl" \
  "$TASK" | tee "eval/$OUT_BASE/dpr.metrics.txt"


echo "=== BUNDLE: split_1over4096__ks_1over64 ==="
BUNDLE="indexes/grid/nq_seed42/split_1over4096__ks_1over64"
BM25_LUCENE="$BUNDLE/bm25/lucene.psgs_w100"
DPR_FAISS="$BUNDLE/dpr/faiss.dpr_flatip"
SPLIT_DIR="$BUNDLE/splits/$(ls -1 "$BUNDLE/splits" | head -n 1)"

echo "--- split: train ---"
TASK="$SPLIT_DIR/train.jsonl"
OUT_BASE="grid/nq_seed42/split_1over4096__ks_1over64/train"
mkdir -p "predictions/$OUT_BASE" "eval/$OUT_BASE"

echo "[BM25] retrieval..."
python src/scripts/run_bm25_retrieval_kilt.py \
  --task "$TASK" \
  --lucene "$BM25_LUCENE" \
  --out "predictions/$OUT_BASE/bm25.jsonl" \
  --k_pages "$K_PAGES" --k_passages "$K_PASSAGES" \
  --k1 0.9 --b 0.4
echo "[BM25] eval..."
python -m kilt.eval_retrieval \
  "predictions/$OUT_BASE/bm25.jsonl" \
  "$TASK" | tee "eval/$OUT_BASE/bm25.metrics.txt"

echo "[DPR] retrieval..."
python src/scripts/run_dpr_retrieval_kilt.py \
  --task "$TASK" \
  --faiss "$DPR_FAISS" \
  --out "predictions/$OUT_BASE/dpr.jsonl" \
  --k_pages "$K_PAGES" --k_passages "$K_PASSAGES" \
  --device "$DPR_DEVICE"
echo "[DPR] eval..."
python -m kilt.eval_retrieval \
  "predictions/$OUT_BASE/dpr.jsonl" \
  "$TASK" | tee "eval/$OUT_BASE/dpr.metrics.txt"

echo "--- split: dev ---"
TASK="$SPLIT_DIR/dev.jsonl"
OUT_BASE="grid/nq_seed42/split_1over4096__ks_1over64/dev"
mkdir -p "predictions/$OUT_BASE" "eval/$OUT_BASE"

echo "[BM25] retrieval..."
python src/scripts/run_bm25_retrieval_kilt.py \
  --task "$TASK" \
  --lucene "$BM25_LUCENE" \
  --out "predictions/$OUT_BASE/bm25.jsonl" \
  --k_pages "$K_PAGES" --k_passages "$K_PASSAGES" \
  --k1 0.9 --b 0.4
echo "[BM25] eval..."
python -m kilt.eval_retrieval \
  "predictions/$OUT_BASE/bm25.jsonl" \
  "$TASK" | tee "eval/$OUT_BASE/bm25.metrics.txt"

echo "[DPR] retrieval..."
python src/scripts/run_dpr_retrieval_kilt.py \
  --task "$TASK" \
  --faiss "$DPR_FAISS" \
  --out "predictions/$OUT_BASE/dpr.jsonl" \
  --k_pages "$K_PAGES" --k_passages "$K_PASSAGES" \
  --device "$DPR_DEVICE"
echo "[DPR] eval..."
python -m kilt.eval_retrieval \
  "predictions/$OUT_BASE/dpr.jsonl" \
  "$TASK" | tee "eval/$OUT_BASE/dpr.metrics.txt"


echo "=== BUNDLE: split_1over4096__ks_1over512 ==="
BUNDLE="indexes/grid/nq_seed42/split_1over4096__ks_1over512"
BM25_LUCENE="$BUNDLE/bm25/lucene.psgs_w100"
DPR_FAISS="$BUNDLE/dpr/faiss.dpr_flatip"
SPLIT_DIR="$BUNDLE/splits/$(ls -1 "$BUNDLE/splits" | head -n 1)"

echo "--- split: train ---"
TASK="$SPLIT_DIR/train.jsonl"
OUT_BASE="grid/nq_seed42/split_1over4096__ks_1over512/train"
mkdir -p "predictions/$OUT_BASE" "eval/$OUT_BASE"

echo "[BM25] retrieval..."
python src/scripts/run_bm25_retrieval_kilt.py \
  --task "$TASK" \
  --lucene "$BM25_LUCENE" \
  --out "predictions/$OUT_BASE/bm25.jsonl" \
  --k_pages "$K_PAGES" --k_passages "$K_PASSAGES" \
  --k1 0.9 --b 0.4
echo "[BM25] eval..."
python -m kilt.eval_retrieval \
  "predictions/$OUT_BASE/bm25.jsonl" \
  "$TASK" | tee "eval/$OUT_BASE/bm25.metrics.txt"

echo "[DPR] retrieval..."
python src/scripts/run_dpr_retrieval_kilt.py \
  --task "$TASK" \
  --faiss "$DPR_FAISS" \
  --out "predictions/$OUT_BASE/dpr.jsonl" \
  --k_pages "$K_PAGES" --k_passages "$K_PASSAGES" \
  --device "$DPR_DEVICE"
echo "[DPR] eval..."
python -m kilt.eval_retrieval \
  "predictions/$OUT_BASE/dpr.jsonl" \
  "$TASK" | tee "eval/$OUT_BASE/dpr.metrics.txt"

echo "--- split: dev ---"
TASK="$SPLIT_DIR/dev.jsonl"
OUT_BASE="grid/nq_seed42/split_1over4096__ks_1over512/dev"
mkdir -p "predictions/$OUT_BASE" "eval/$OUT_BASE"

echo "[BM25] retrieval..."
python src/scripts/run_bm25_retrieval_kilt.py \
  --task "$TASK" \
  --lucene "$BM25_LUCENE" \
  --out "predictions/$OUT_BASE/bm25.jsonl" \
  --k_pages "$K_PAGES" --k_passages "$K_PASSAGES" \
  --k1 0.9 --b 0.4
echo "[BM25] eval..."
python -m kilt.eval_retrieval \
  "predictions/$OUT_BASE/bm25.jsonl" \
  "$TASK" | tee "eval/$OUT_BASE/bm25.metrics.txt"

echo "[DPR] retrieval..."
python src/scripts/run_dpr_retrieval_kilt.py \
  --task "$TASK" \
  --faiss "$DPR_FAISS" \
  --out "predictions/$OUT_BASE/dpr.jsonl" \
  --k_pages "$K_PAGES" --k_passages "$K_PASSAGES" \
  --device "$DPR_DEVICE"
echo "[DPR] eval..."
python -m kilt.eval_retrieval \
  "predictions/$OUT_BASE/dpr.jsonl" \
  "$TASK" | tee "eval/$OUT_BASE/dpr.metrics.txt"


echo "=== BUNDLE: split_1over4096__ks_1over4096 ==="
BUNDLE="indexes/grid/nq_seed42/split_1over4096__ks_1over4096"
BM25_LUCENE="$BUNDLE/bm25/lucene.psgs_w100"
DPR_FAISS="$BUNDLE/dpr/faiss.dpr_flatip"
SPLIT_DIR="$BUNDLE/splits/$(ls -1 "$BUNDLE/splits" | head -n 1)"

echo "--- split: train ---"
TASK="$SPLIT_DIR/train.jsonl"
OUT_BASE="grid/nq_seed42/split_1over4096__ks_1over4096/train"
mkdir -p "predictions/$OUT_BASE" "eval/$OUT_BASE"

echo "[BM25] retrieval..."
python src/scripts/run_bm25_retrieval_kilt.py \
  --task "$TASK" \
  --lucene "$BM25_LUCENE" \
  --out "predictions/$OUT_BASE/bm25.jsonl" \
  --k_pages "$K_PAGES" --k_passages "$K_PASSAGES" \
  --k1 0.9 --b 0.4
echo "[BM25] eval..."
python -m kilt.eval_retrieval \
  "predictions/$OUT_BASE/bm25.jsonl" \
  "$TASK" | tee "eval/$OUT_BASE/bm25.metrics.txt"

echo "[DPR] retrieval..."
python src/scripts/run_dpr_retrieval_kilt.py \
  --task "$TASK" \
  --faiss "$DPR_FAISS" \
  --out "predictions/$OUT_BASE/dpr.jsonl" \
  --k_pages "$K_PAGES" --k_passages "$K_PASSAGES" \
  --device "$DPR_DEVICE"
echo "[DPR] eval..."
python -m kilt.eval_retrieval \
  "predictions/$OUT_BASE/dpr.jsonl" \
  "$TASK" | tee "eval/$OUT_BASE/dpr.metrics.txt"

echo "--- split: dev ---"
TASK="$SPLIT_DIR/dev.jsonl"
OUT_BASE="grid/nq_seed42/split_1over4096__ks_1over4096/dev"
mkdir -p "predictions/$OUT_BASE" "eval/$OUT_BASE"

echo "[BM25] retrieval..."
python src/scripts/run_bm25_retrieval_kilt.py \
  --task "$TASK" \
  --lucene "$BM25_LUCENE" \
  --out "predictions/$OUT_BASE/bm25.jsonl" \
  --k_pages "$K_PAGES" --k_passages "$K_PASSAGES" \
  --k1 0.9 --b 0.4
echo "[BM25] eval..."
python -m kilt.eval_retrieval \
  "predictions/$OUT_BASE/bm25.jsonl" \
  "$TASK" | tee "eval/$OUT_BASE/bm25.metrics.txt"

echo "[DPR] retrieval..."
python src/scripts/run_dpr_retrieval_kilt.py \
  --task "$TASK" \
  --faiss "$DPR_FAISS" \
  --out "predictions/$OUT_BASE/dpr.jsonl" \
  --k_pages "$K_PAGES" --k_passages "$K_PASSAGES" \
  --device "$DPR_DEVICE"
echo "[DPR] eval..."
python -m kilt.eval_retrieval \
  "predictions/$OUT_BASE/dpr.jsonl" \
  "$TASK" | tee "eval/$OUT_BASE/dpr.metrics.txt"


echo "=== BUNDLE: ans4096like512__ks_1over4096 ==="
BUNDLE="indexes/grid/nq_seed42/ans4096like512__ks_1over4096"
BM25_LUCENE="$BUNDLE/bm25/lucene.psgs_w100"
DPR_FAISS="$BUNDLE/dpr/faiss.dpr_flatip"
SPLIT_DIR="$BUNDLE/splits/$(ls -1 "$BUNDLE/splits" | head -n 1)"

echo "--- split: train ---"
TASK="$SPLIT_DIR/train.jsonl"
OUT_BASE="grid/nq_seed42/ans4096like512__ks_1over4096/train"
mkdir -p "predictions/$OUT_BASE" "eval/$OUT_BASE"

echo "[BM25] retrieval..."
python src/scripts/run_bm25_retrieval_kilt.py \
  --task "$TASK" \
  --lucene "$BM25_LUCENE" \
  --out "predictions/$OUT_BASE/bm25.jsonl" \
  --k_pages "$K_PAGES" --k_passages "$K_PASSAGES" \
  --k1 0.9 --b 0.4
echo "[BM25] eval..."
python -m kilt.eval_retrieval \
  "predictions/$OUT_BASE/bm25.jsonl" \
  "$TASK" | tee "eval/$OUT_BASE/bm25.metrics.txt"

echo "[DPR] retrieval..."
python src/scripts/run_dpr_retrieval_kilt.py \
  --task "$TASK" \
  --faiss "$DPR_FAISS" \
  --out "predictions/$OUT_BASE/dpr.jsonl" \
  --k_pages "$K_PAGES" --k_passages "$K_PASSAGES" \
  --device "$DPR_DEVICE"
echo "[DPR] eval..."
python -m kilt.eval_retrieval \
  "predictions/$OUT_BASE/dpr.jsonl" \
  "$TASK" | tee "eval/$OUT_BASE/dpr.metrics.txt"

echo "--- split: dev ---"
TASK="$SPLIT_DIR/dev.jsonl"
OUT_BASE="grid/nq_seed42/ans4096like512__ks_1over4096/dev"
mkdir -p "predictions/$OUT_BASE" "eval/$OUT_BASE"

echo "[BM25] retrieval..."
python src/scripts/run_bm25_retrieval_kilt.py \
  --task "$TASK" \
  --lucene "$BM25_LUCENE" \
  --out "predictions/$OUT_BASE/bm25.jsonl" \
  --k_pages "$K_PAGES" --k_passages "$K_PASSAGES" \
  --k1 0.9 --b 0.4
echo "[BM25] eval..."
python -m kilt.eval_retrieval \
  "predictions/$OUT_BASE/bm25.jsonl" \
  "$TASK" | tee "eval/$OUT_BASE/bm25.metrics.txt"

echo "[DPR] retrieval..."
python src/scripts/run_dpr_retrieval_kilt.py \
  --task "$TASK" \
  --faiss "$DPR_FAISS" \
  --out "predictions/$OUT_BASE/dpr.jsonl" \
  --k_pages "$K_PAGES" --k_passages "$K_PASSAGES" \
  --device "$DPR_DEVICE"
echo "[DPR] eval..."
python -m kilt.eval_retrieval \
  "predictions/$OUT_BASE/dpr.jsonl" \
  "$TASK" | tee "eval/$OUT_BASE/dpr.metrics.txt"


