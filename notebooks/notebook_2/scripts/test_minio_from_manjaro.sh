#!/usr/bin/env bash
set -euo pipefail

: "${MINIO_PUBLIC_URL:?missing MINIO_PUBLIC_URL}"
: "${MINIO_HEALTH_URL:?missing MINIO_HEALTH_URL}"
: "${MINIO_ALIAS_NAME:?missing MINIO_ALIAS_NAME}"
: "${MINIO_ACCESS_KEY:?missing MINIO_ACCESS_KEY}"
: "${MINIO_SECRET_KEY:?missing MINIO_SECRET_KEY}"
: "${MINIO_BUCKET_NAME:?missing MINIO_BUCKET_NAME}"

if ! command -v curl >/dev/null 2>&1; then
  echo "[ERROR] Brak curl na hoście zdalnym."
  exit 10
fi

MC_BIN=""
if command -v mc >/dev/null 2>&1; then
  MC_BIN="mc"
elif command -v mcli >/dev/null 2>&1; then
  MC_BIN="mcli"
else
  echo "[ERROR] Brak narzędzia mc/mcli na hoście zdalnym."
  echo "[INFO] Na Manjaro/Arch doinstaluj: sudo pacman -S minio-client"
  exit 11
fi

TMP_MC_DIR="$(mktemp -d /tmp/mc-minio-test.XXXXXX)"
TMP_FILE="/tmp/minio_remote_test_$(date +%s).txt"
trap 'rm -rf "$TMP_MC_DIR" "$TMP_FILE"' EXIT

export MC_CONFIG_DIR="$TMP_MC_DIR"

echo "[INFO] Używam klienta MinIO: $MC_BIN"
echo "[1/5] Sprawdzam endpoint health przez publiczny adres..."
curl -fsS "$MINIO_HEALTH_URL" >/dev/null
echo "[OK] Endpoint health odpowiada."

echo "[2/5] Konfiguruję alias klienta..."
"$MC_BIN" alias set "$MINIO_ALIAS_NAME" "$MINIO_PUBLIC_URL" "$MINIO_ACCESS_KEY" "$MINIO_SECRET_KEY" >/dev/null

echo "[3/5] Tworzę bucket testowy (jeśli nie istnieje)..."
"$MC_BIN" mb --ignore-existing "$MINIO_ALIAS_NAME/$MINIO_BUCKET_NAME" >/dev/null

echo "remote-manjaro-test $(date -Iseconds)" > "$TMP_FILE"

echo "[4/5] Wysyłam plik testowy do MinIO..."
"$MC_BIN" cp "$TMP_FILE" "$MINIO_ALIAS_NAME/$MINIO_BUCKET_NAME/" >/dev/null

echo "[5/5] Lista obiektów w buckecie:"
"$MC_BIN" ls "$MINIO_ALIAS_NAME/$MINIO_BUCKET_NAME"

echo "[OK] REMOTE_MINIO_TEST_PASSED"
