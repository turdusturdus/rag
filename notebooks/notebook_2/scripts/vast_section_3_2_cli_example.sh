#!/usr/bin/env bash
set -euo pipefail

: "${VAST_API_KEY:?Ustaw zmienną VAST_API_KEY z kluczem API Vast.ai}"

echo "[1/7] Weryfikacja klucza API"
vastai show user

echo "[2/7] Lista kluczy SSH w koncie"
vastai show ssh-keys --raw || true

echo "[3/7] Dodanie klucza publicznego do konta (jeśli trzeba)"
echo vastai create ssh-key "$(cat /home/suduvis/.ssh/id_ed25519_vast.pub)"

echo "[4/7] Szukanie najtańszych ofert w całym marketplace"
vastai search offers 'reliability >= 0.0 num_gpus=1 rented=False rentable=True verified=True direct_port_count>=1' --type on-demand --raw || true
vastai search offers 'reliability >= 0.0 num_gpus=1 rented=False rentable=True verified=True direct_port_count>=1' --type bid --raw || true

echo "[5/7] Utworzenie instancji (po podstawieniu OFFER_ID)"
echo vastai create instance OFFER_ID --image nvidia/cuda:12.4.1-runtime-ubuntu22.04 --disk 25 --label rag-notebook-2-echo-cheapest --onstart-cmd 'bash -lc '"'"'set -euo pipefail
mkdir -p /workspace
cat >/tmp/vast_echo_test.py <<'"'"'"'"'"'"'"'"'PY'"'"'"'"'"'"'"'"'
import datetime
import json
import os
import socket
import traceback

result_path = '"'"'"'"'"'"'"'"'/workspace/echo_result.json'"'"'"'"'"'"'"'"'
status_path = '"'"'"'"'"'"'"'"'/workspace/echo_status.txt'"'"'"'"'"'"'"'"'

payload = {
    "test": "echo",
    "ok": True,
    "token": '"'"'"'"'"'"'"'"'VAST_ECHO_OK_d9be6869b81e'"'"'"'"'"'"'"'"',
    "instance_label": '"'"'"'"'"'"'"'"'rag-notebook-2-echo-cheapest'"'"'"'"'"'"'"'"',
    "timestamp": datetime.datetime.utcnow().isoformat(timespec="seconds") + "Z",
    "hostname": socket.gethostname(),
}

try:
    os.makedirs(os.path.dirname(result_path), exist_ok=True)
    with open(result_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
        f.write("\n")
    with open(status_path, "w", encoding="utf-8") as f:
        f.write("OK\n")
    print("VAST_ECHO_RESULT_WRITTEN", flush=True)
except Exception:
    payload["ok"] = False
    payload["error"] = traceback.format_exc()
    with open(result_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
        f.write("\n")
    with open(status_path, "w", encoding="utf-8") as f:
        f.write("ERROR\n")
    print("VAST_ECHO_RESULT_FAILED", flush=True)
    raise
PY
python3 /tmp/vast_echo_test.py
sync
'"'"'' --ssh --direct --raw

echo "[6/7] Pobranie pliku wynikowego przez SCP"
echo scp -i /home/suduvis/.ssh/id_ed25519_vast -P SSH_PORT -o StrictHostKeyChecking=no root@SSH_HOST:/workspace/echo_result.json /tmp/vast_echo_fetch/

echo "[7/7] Zniszczenie instancji"
echo vastai destroy instance INSTANCE_ID --raw
