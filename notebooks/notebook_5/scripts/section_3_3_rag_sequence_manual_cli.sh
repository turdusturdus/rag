#!/usr/bin/env bash
    set -euo pipefail

    IMAGE_LOCAL=rag-sequence:latest
    IMAGE_REMOTE="${1:-turdusturdus/rag-sequence:latest}"
    CTX_DIR=/home/suduvis/Studia/magisterka/rag/notebooks/notebook_5/docker/rag_sequence

    docker build --progress=plain -t "$IMAGE_LOCAL" "$CTX_DIR"
    docker tag "$IMAGE_LOCAL" "$IMAGE_REMOTE"
    docker push "$IMAGE_REMOTE"
