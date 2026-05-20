#!/usr/bin/env bash
    set -euo pipefail

    IMAGE_LOCAL=rag6-retriever:latest
    IMAGE_REMOTE="${1:-turdusturdus/rag6-retriever:latest}"
    CTX_DIR=/home/suduvis/Studia/magisterka/rag/notebooks/notebook_6/docker/rag_retriever

    docker build --progress=plain -t "$IMAGE_LOCAL" "$CTX_DIR"
    docker tag "$IMAGE_LOCAL" "$IMAGE_REMOTE"
    docker push "$IMAGE_REMOTE"
