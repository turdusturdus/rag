FROM nvidia/cuda:12.8.1-cudnn-runtime-ubuntu22.04

    ENV DEBIAN_FRONTEND=noninteractive
    ENV PYTHONUNBUFFERED=1
    ENV TRANSFORMERS_NO_ADVISORY_WARNINGS=1
    ENV HF_HOME=/workspace/.cache/huggingface
    ENV PIP_DISABLE_PIP_VERSION_CHECK=1
    ENV PYTHONPATH=/opt/KILT
    ENV VIRTUAL_ENV=/opt/venv
    ENV PATH=/opt/venv/bin:/usr/local/cuda/bin:$PATH
    ENV NLTK_DATA=/opt/nltk_data

    RUN apt-get update && apt-get install -y --no-install-recommends \
        bash \
        ca-certificates \
        curl \
        git \
        openssh-client \
        openssh-server \
        procps \
        python3 \
        python3-pip \
        python3-venv \
        tmux \
        && rm -rf /var/lib/apt/lists/*

    RUN python3 -m venv "$VIRTUAL_ENV" && \
        "$VIRTUAL_ENV/bin/python" -m pip install --no-cache-dir --upgrade pip setuptools wheel

    RUN "$VIRTUAL_ENV/bin/python" -m pip install --no-cache-dir \
        --index-url https://download.pytorch.org/whl/cu128 \
        --extra-index-url https://pypi.org/simple \
        torch==2.7.0

    RUN "$VIRTUAL_ENV/bin/python" -m pip install --no-cache-dir \
        faiss-cpu \
        minio \
        "transformers<5" \
        sentencepiece \
        accelerate \
        tqdm \
        orjson \
        jsonlines \
        prettytable \
        rouge \
        nltk

    RUN "$VIRTUAL_ENV/bin/python" - <<'PY'
import nltk
for pkg in ["punkt", "punkt_tab", "stopwords"]:
    try:
        nltk.download(pkg, download_dir="/opt/nltk_data", quiet=True)
    except Exception as e:
        print(f"[warn] nltk download failed for {pkg}: {e}")
PY

    RUN git clone https://github.com/facebookresearch/KILT.git /opt/KILT

    RUN "$VIRTUAL_ENV/bin/python" - <<'PY'
import torch
print("torch.__version__ =", torch.__version__)
print("torch.version.cuda =", getattr(torch.version, "cuda", None))
try:
    archs = sorted(set(torch.cuda.get_arch_list()))
except Exception as e:
    archs = [f"<unavailable: {e}>"]
print("torch.cuda.get_arch_list() =", archs)
cuda_ver = str(getattr(torch.version, "cuda", None) or "")
assert cuda_ver.startswith("12.8"), f"Nieoczekiwana wersja CUDA w torch: {cuda_ver}"
PY

    WORKDIR /app
    COPY dpr_probe.py /app/dpr_probe.py
    CMD ["python", "/app/dpr_probe.py"]
