#!/usr/bin/env bash
set -euo pipefail

IMAGE_LOCAL=rag6-h1-train:latest
IMAGE_REMOTE="${1:-turdusturdus/rag6-h1-train:h1-dfa3bd2d0f2c}"
CTX_DIR=/home/suduvis/Studia/magisterka/rag/notebooks/notebook_6/docker/rag_sequence_train/h1_epochs

H1_CODE_HASH="$(sha256sum "$CTX_DIR/Dockerfile" "$CTX_DIR/rag_h1_experiments.py" "$CTX_DIR/.dockerignore" | sha256sum | awk '{print $1}')"

echo "H1_CODE_HASH=$H1_CODE_HASH"
echo "IMAGE_LOCAL=$IMAGE_LOCAL"
echo "IMAGE_REMOTE=$IMAGE_REMOTE"

docker build \
  --progress=plain \
  --build-arg H1_CODE_HASH="$H1_CODE_HASH" \
  -t "$IMAGE_LOCAL" \
  "$CTX_DIR"

docker tag "$IMAGE_LOCAL" "$IMAGE_REMOTE"
docker push "$IMAGE_REMOTE"
