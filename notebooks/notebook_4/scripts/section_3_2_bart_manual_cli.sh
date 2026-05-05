#!/usr/bin/env bash
set -euo pipefail

IMAGE_LOCAL=rag-bart:latest
IMAGE_REMOTE="${1:-turdusturdus/rag-bart:latest}"
CTX_DIR=/home/suduvis/Studia/magisterka/rag/notebooks/notebook_4/docker/bart

docker build --progress=plain -t "$IMAGE_LOCAL" "$CTX_DIR"
docker tag "$IMAGE_LOCAL" "$IMAGE_REMOTE"
docker push "$IMAGE_REMOTE"
