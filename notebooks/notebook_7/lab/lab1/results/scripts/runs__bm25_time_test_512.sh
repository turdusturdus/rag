#!/usr/bin/env bash
set -euo pipefail

ROOT="$HOME/Studia/magisterka/rag"
cd "$ROOT"

KS_ROOT="data/ks/nq_seed42"
BM25_ROOT="indexes/bm25/nq_seed42"
LOG_DIR="logs/bm25_time_test"
mkdir -p "$LOG_DIR"

RS=(64 512 4096)

for R in "${RS[@]}"; do
  echo
  echo "=============================="
  echo "[bm25-time-test] KS=1/${R}"
  echo "=============================="

  mkdir -p "$BM25_ROOT/ks_1over${R}"

  echo "[bm25-time-test] docs:"
  wc -l "$KS_ROOT/ks_1over${R}/psgs_w100/psgs_w100.jsonl" | tee "$LOG_DIR/psgs_lines_1over${R}.txt"

  BM25_LOG="$LOG_DIR/bm25_index_1over${R}.log"
  BM25_TIME="$LOG_DIR/bm25_index_1over${R}.time.txt"

  # żeby pomiar był uczciwy (pełna budowa)
  rm -rf "$BM25_ROOT/ks_1over${R}/lucene.psgs_w100"

  echo "[bm25-time-test] start: $(date -Iseconds)"
  { /usr/bin/time -v python -m pyserini.index.lucene \
      --collection JsonCollection \
      --input "$KS_ROOT/ks_1over${R}/psgs_w100" \
      --index "$BM25_ROOT/ks_1over${R}/lucene.psgs_w100" \
      --generator DefaultLuceneDocumentGenerator \
      --threads 4 \
      --storePositions --storeDocvectors --storeRaw \
    ; } 2> >(tee "$BM25_TIME" >&2) | tee "$BM25_LOG"
  echo "[bm25-time-test] end:   $(date -Iseconds)"
done
