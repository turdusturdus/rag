#!/usr/bin/env bash
set -euo pipefail

: "${VAST_API_KEY:?Ustaw zmienną VAST_API_KEY}"

echo "[1/5] lock użyty do rekonstrukcji"
echo /home/suduvis/Studia/magisterka/rag/notebooks/notebook_3/artifacts/section_3_3_requirements.lock

echo "[2/5] obraz zdalny do użycia"
echo turdusturdus/rag-venv:latest

echo "[3/5] wyszukanie ofert"
vastai search offers 'num_gpus=1 rented=False rentable=True verified=True direct_port_count>=1' --type on-demand --raw || true
vastai search offers 'num_gpus=1 rented=False rentable=True verified=True direct_port_count>=1' --type bid --raw || true

echo "[4/5] uruchomienie instancji (podstaw OFFER_ID)"
echo vastai create instance OFFER_ID --image turdusturdus/rag-venv:latest --disk 25 --label rag-notebook-3-venv-lock --onstart-cmd 'bash -lc '"'"'set -euo pipefail
mkdir -p /workspace
export VENV_TEST_TOKEN=VENV_OK_5676ab2dca1e
export VENV_TEST_LIBRARY=numpy
export VENV_RESULT_PATH=/workspace/venv_probe_result.json
export VENV_STATUS_PATH=/workspace/venv_probe_status.txt
export VENV_INSTANCE_LABEL=rag-notebook-3-venv-lock
export VENV_CONTAINER_IMAGE=turdusturdus/rag-venv:latest
export VENV_EXPECTED_KERNEL_DIR=/root/Studia/magisterka/rag/.venv/share/jupyter/kernels/python3
/root/Studia/magisterka/rag/.venv/bin/python /opt/rag/venv_probe.py
test -f /workspace/venv_probe_result.json || printf '"'"'"'"'"'"'"'"'%s'"'"'"'"'"'"'"'"' '"'"'"'"'"'"'"'"'{"library_ok": false, "bootstrap_error": "result_file_missing"}'"'"'"'"'"'"'"'"' > /workspace/venv_probe_result.json
test -f /workspace/venv_probe_status.txt || printf '"'"'"'"'"'"'"'"'ERROR'"'"'"'"'"'"'"'"' > /workspace/venv_probe_status.txt
sync'"'"'' --ssh --direct --raw

echo "[5/5] po teście usuń instancję"
echo vastai destroy instance INSTANCE_ID --raw
