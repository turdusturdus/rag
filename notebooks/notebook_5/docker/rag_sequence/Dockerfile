FROM nvidia/cuda:12.8.1-cudnn-runtime-ubuntu22.04

    ENV DEBIAN_FRONTEND=noninteractive
    ENV PYTHONUNBUFFERED=1
    ENV TRANSFORMERS_NO_ADVISORY_WARNINGS=1
    ENV HF_HOME=/workspace/.cache/huggingface
    ENV PIP_DISABLE_PIP_VERSION_CHECK=1
    ENV VIRTUAL_ENV=/opt/venv
    ENV PATH=/opt/venv/bin:/usr/local/cuda/bin:$PATH
    ENV TOKENIZERS_PARALLELISM=false

    RUN apt-get update && apt-get install -y --no-install-recommends         bash         ca-certificates         curl         git         openssh-client         openssh-server         procps         python3         python3-pip         python3-venv         tmux         && rm -rf /var/lib/apt/lists/*

    RUN python3 -m venv "$VIRTUAL_ENV" &&         "$VIRTUAL_ENV/bin/python" -m pip install --no-cache-dir --upgrade pip setuptools wheel

    RUN "$VIRTUAL_ENV/bin/python" -m pip install --no-cache-dir         --index-url https://download.pytorch.org/whl/cu128         --extra-index-url https://pypi.org/simple         torch==2.7.0

    RUN "$VIRTUAL_ENV/bin/python" -m pip install --no-cache-dir         faiss-cpu         minio         datasets         transformers         sentencepiece         accelerate         tqdm         numpy         pyarrow         safetensors

    RUN "$VIRTUAL_ENV/bin/python" - <<'PY'
import torch
print("torch.__version__ =", torch.__version__)
print("torch.version.cuda =", getattr(torch.version, "cuda", None))
print("torch.cuda.is_available() at build time =", torch.cuda.is_available())
PY

    WORKDIR /app
    COPY rag_sequence_train.py /app/rag_sequence_train.py

    CMD ["python", "/app/rag_sequence_train.py"]
