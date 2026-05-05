#!/usr/bin/env bash
set -euo pipefail

IMAGE_LOCAL="rag-echo:latest"
IMAGE_REMOTE="${1:-docker.io/turdusturdus/rag-echo:latest}"
CTX_DIR="/home/suduvis/Studia/magisterka/rag/notebooks/notebook_2/docker/echo"

echo "[1/3] docker build"
docker build --pull -t "$IMAGE_LOCAL" "$CTX_DIR"

echo "[2/3] docker tag"
docker tag "$IMAGE_LOCAL" "$IMAGE_REMOTE"

echo "[3/3] docker push"
docker push "$IMAGE_REMOTE"
