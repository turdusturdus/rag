#!/usr/bin/env bash
set -euo pipefail

MINIO_BIN=/home/suduvis/Studia/magisterka/rag/minio/bin/minio
SERVICE_SRC=/home/suduvis/Studia/magisterka/rag/minio/minio-rag.service
SERVICE_DST=/etc/systemd/system/minio-rag.service
DATA_DIR=/home/suduvis/Studia/magisterka/rag/minio/data
CONFIG_DIR=/home/suduvis/Studia/magisterka/rag/minio/config
LOG_DIR=/home/suduvis/Studia/magisterka/rag/minio/logs
BIN_DIR=/home/suduvis/Studia/magisterka/rag/minio/bin
SERVICE_USER=suduvis
HEALTH_URL=http://127.0.0.1:9010/minio/health/live

if [[ "$EUID" -eq 0 ]]; then
  SUDO=""
elif command -v sudo >/dev/null 2>&1; then
  SUDO="sudo"
else
  echo "[ERROR] Ten skrypt wymaga uprawnień root lub dostępnego polecenia sudo." >&2
  exit 1
fi

mkdir -p "$BIN_DIR" "$DATA_DIR" "$CONFIG_DIR" "$LOG_DIR"

if [[ ! -x "$MINIO_BIN" ]]; then
  echo "[INFO] Pobieram binarkę MinIO..."
  curl -fsSL https://dl.min.io/server/minio/release/linux-amd64/minio -o "$MINIO_BIN"
  chmod +x "$MINIO_BIN"
else
  echo "[INFO] Binarka MinIO już istnieje: $MINIO_BIN"
fi

echo "[INFO] Ustawiam właściciela katalogów MinIO na użytkownika usługi..."
$SUDO chown -R "$SERVICE_USER:$SERVICE_USER" /home/suduvis/Studia/magisterka/rag/minio

echo "[INFO] Instaluję usługę systemd..."
$SUDO install -m 0644 "$SERVICE_SRC" "$SERVICE_DST"

echo "[INFO] Przeładowuję systemd i uruchamiam usługę..."
$SUDO systemctl daemon-reload
$SUDO systemctl enable --now minio-rag.service

echo "[INFO] Czekam na gotowość endpointu health..."
READY=0
for i in $(seq 1 30); do
  if curl -fsS "$HEALTH_URL" >/dev/null 2>&1; then
    READY=1
    break
  fi
  sleep 1
done

echo "[INFO] is-enabled:"
$SUDO systemctl is-enabled minio-rag.service || true

echo "[INFO] is-active:"
$SUDO systemctl is-active minio-rag.service || true

echo "[INFO] Status usługi:"
$SUDO systemctl --no-pager --full status minio-rag.service || true

echo "[INFO] Ostatnie logi:"
$SUDO journalctl -u minio-rag.service -n 40 --no-pager || true

if [[ "$READY" != "1" ]]; then
  echo "[ERROR] Endpoint health MinIO nie odpowiedział w oczekiwanym czasie." >&2
  exit 1
fi

echo "[OK] MinIO uruchomione i odpowiada na health-check."
