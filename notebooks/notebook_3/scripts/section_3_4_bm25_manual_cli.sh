#!/usr/bin/env bash
set -euo pipefail

IMAGE_LOCAL=rag-bm25:latest
IMAGE_REMOTE="${1:-turdusturdus/rag-bm25:latest}"
CTX_DIR=/home/suduvis/Studia/magisterka/rag/notebooks/notebook_3/docker/bm25

docker build -t "$IMAGE_LOCAL" "$CTX_DIR"
docker tag "$IMAGE_LOCAL" "$IMAGE_REMOTE"
docker push "$IMAGE_REMOTE"
