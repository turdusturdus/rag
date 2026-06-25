# RAG — open-domain QA

Repozytorium zawiera kod i notebooki do eksperymentów z systemami RAG dla zadań pytanie–odpowiedź na danych KILT / Natural Questions.

## Zakres

- przygotowanie danych KILT/NQ,
- budowa pasaży Wikipedii `psgs_w100`,
- generowanie paczek `dataset_ks_*`,
- retrieval BM25 na Lucene/Pyserini,
- dense retrieval DPR,
- trening i ewaluacja BART oraz RAG-Sequence,
- obsługa artefaktów przez MinIO.

## Struktura

```text
.
├── data/                 # dane źródłowe i pliki pośrednie
├── dataset_ks_*/          # paczki danych, indeksy, predykcje, metryki
├── notebooks/             # główne eksperymenty
├── scripts/               # skrypty pomocnicze
├── minio/                 # lokalne dane i konfiguracja MinIO
├── docker/                # pliki do uruchomień kontenerowych
├── vast_ai/               # pliki do uruchomień na Vast.ai
└── requirements.txt       # zależności Python
```

## Najważniejsze pliki danych

```text
data/kilt_knowledgesource.jsonl              # oryginalny KS KILT
data/kilt_knowledgesource_preprocessed.jsonl # oczyszczony KS
data/psgs_w100.jsonl                         # pasaże po 100 słów
data/nq-train-kilt.jsonl                     # train
data/nq-dev-kilt.jsonl                       # dev
data/nq-test-kilt.jsonl                      # test
```

Typowa paczka datasetu:

```text
dataset_ks_100MB__tasks_3pct/
├── passages.jsonl
├── train.jsonl
├── dev.jsonl
├── test.jsonl
└── statistics.json
```

Paczki z BM25 zawierają dodatkowo `bm25/`, `predictions/` i `*.metrics.txt`.

## Notebooki

| Notebook | Zakres |
|---|---|
| `notebooks/notebook_1/` | pobranie danych, preprocessing, pasaże, splity, paczki datasetu, BM25 |
| `notebooks/notebook_3/` | środowisko, BM25, uruchomienia zdalne |
| `notebooks/notebook_4/` | DPR, BART, retrieval dense, ewaluacja |
| `notebooks/notebook_5/` | RAG retriever, FAISS, BART, RAG-Sequence |
| `notebooks/notebook_6/` | stabilizacja RAG-Sequence i analiza parametrów |
| `notebooks/notebook_7/` | analizy, tabele, wykresy, raporty |

## Instalacja

```bash
git clone https://github.com/turdusturdus/rag.git
cd rag

python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
python -m ipykernel install --user --name rag --display-name "Python (rag)"
```

Wymagane narzędzia systemowe:

- Python 3.10+,
- Java 11+ dla Pyserini/Lucene,
- Docker,
- JupyterLab albo Jupyter Notebook,
- CUDA/GPU dla DPR, BART i RAG-Sequence.

Sprawdzenie środowiska:

```bash
python --version
java -version
python - <<'PY'
import torch
print(torch.__version__)
print(torch.cuda.is_available())
PY
```

## Główne biblioteki

- dane i analiza: `numpy`, `pandas`, `scipy`, `scikit-learn`, `matplotlib`, `tqdm`,
- notebooki: `jupyterlab`, `notebook`, `ipykernel`,
- dane zewnętrzne: `requests`, `datasets`, `huggingface_hub`,
- retrieval: `pyserini`, `pyjnius`, `kilt`, `rouge`,
- modele: `torch`, `transformers`, `tokenizers`, `sentencepiece`, `safetensors`,
- storage: `minio`, `boto3`, `docker`, `python-dotenv`, `PyYAML`.

FAISS:

```bash
pip install faiss-cpu
```

Dla GPU zainstaluj wariant FAISS zgodny z używaną wersją CUDA.

## Zmienne środowiskowe

Utwórz `.env` w katalogu głównym:

```env
HF_DATA_REPO=
HF_DATA_REVISION=

MINIO_ENDPOINT=localhost:9000
MINIO_ACCESS_KEY=minioadmin
MINIO_SECRET_KEY=minioadmin
MINIO_BUCKET=rag-test

VAST_API_KEY=
DOCKERHUB_USERNAME=
```

## Przepływ pracy

1. `notebooks/notebook_1/notebook_1.ipynb` — przygotowanie danych.
2. `scripts/build_dataset_bundle.py` — budowa paczki `dataset_ks_*`.
3. `notebooks/notebook_3/` — BM25 i indeks Lucene.
4. `notebooks/notebook_4/notebook_4_3.ipynb` — DPR i BART.
5. `notebooks/notebook_5/notebook_5_4.ipynb` — RAG-Sequence.
6. `notebooks/notebook_6/notebook_6_3.ipynb` — stabilizacja treningu.
7. `notebooks/notebook_7/` — analiza wyników.

## Budowa paczki datasetu

```bash
python scripts/build_dataset_bundle.py \
  --passages_in data/psgs_w100.jsonl \
  --train data/nq-train-kilt.jsonl \
  --dev data/nq-dev-kilt.jsonl \
  --test data/nq-test-kilt.jsonl \
  --ks_size_mb 100 \
  --perc_of_tasks 3 \
  --seed 42
```