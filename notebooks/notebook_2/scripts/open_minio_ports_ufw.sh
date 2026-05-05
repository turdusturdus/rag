#!/usr/bin/env bash
set -euo pipefail

if ! command -v ufw >/dev/null 2>&1; then
  echo "[INFO] ufw nie jest zainstalowany - pomijam konfigurację firewalla."
  exit 0
fi

UFW_STATUS="$(sudo ufw status 2>/dev/null | head -n 1 || true)"
if [[ "$UFW_STATUS" == *"inactive"* ]]; then
  echo "[INFO] ufw jest nieaktywny - nie ma czego otwierać."
  exit 0
fi

echo "[INFO] Otwieram porty MinIO w UFW (9010/tcp, 9011/tcp)..."
sudo ufw allow 9010/tcp
sudo ufw allow 9011/tcp
sudo ufw status numbered
