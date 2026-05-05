#!/usr/bin/env bash
set -euo pipefail

: "${VAST_API_KEY:?Ustaw zmienną VAST_API_KEY}"

echo "[1/5] sprawdzenie konta"
vastai show user

echo "[2/5] obraz zdalny do użycia"
echo turdusturdus/rag-minio-client:latest

echo "[3/5] wyszukanie ofert"
vastai search offers 'num_gpus=1 rented=False rentable=True verified=True direct_port_count>=1' --type on-demand --raw || true
vastai search offers 'num_gpus=1 rented=False rentable=True verified=True direct_port_count>=1' --type bid --raw || true

echo "[4/5] uruchomienie instancji (podstaw OFFER_ID)"
echo vastai create instance OFFER_ID --image turdusturdus/rag-minio-client:latest --disk 25 --label rag-notebook-3-minio-basic --onstart-cmd 'bash -lc '"'"'set -euo pipefail
mkdir -p /workspace
export MINIO_ENDPOINT_URL=http://217.154.250.152:9010
export MINIO_HEALTH_URL=http://217.154.250.152:9010/minio/health/live
export MINIO_ACCESS_KEY=ragminio-3997b71f
export MINIO_SECRET_KEY=bWOnkiGvNsVOVFJUKq5nSajeKqciDxkC
export MINIO_BUCKET=rag-test-vast-32-a805f77a
export MINIO_TOKEN=MINIO_OK_1dc9b6fe5a7b
export MINIO_RESULT_PATH=/workspace/minio_probe_result.json
export MINIO_STATUS_PATH=/workspace/minio_probe_status.txt
python3 /opt/rag/minio_probe.py
test -f /workspace/minio_probe_result.json || printf '"'"'"'"'"'"'"'"'%s'"'"'"'"'"'"'"'"' '"'"'"'"'"'"'"'"'{"all_basic_ops_ok": false, "bootstrap_error": "result_file_missing"}'"'"'"'"'"'"'"'"' > /workspace/minio_probe_result.json
test -f /workspace/minio_probe_status.txt || printf '"'"'"'"'"'"'"'"'ERROR'"'"'"'"'"'"'"'"' > /workspace/minio_probe_status.txt
sync'"'"'' --ssh --direct --raw

echo "[5/5] zniszczenie instancji po teście"
echo vastai destroy instance INSTANCE_ID --raw
