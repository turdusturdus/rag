## TFIDF

cd ~/Studia/magisterka/rag/external/KILT
rm -rf data models predictions
ln -s ../../data data
ln -s ../../models models
ln -s ../../predictions predictions
ln -s ../../indexes indexes

PYTHONPATH=. python scripts/execute_retrieval.py \
  --test_config ../../configs/dev_nq_only.json \
  -m drqa \
  -o predictions/tfidf/v0

mkdir -p ../../eval/tfidf/v0
python -m kilt.eval_retrieval \
  predictions/tfidf/v0/nq-dev-kilt.jsonl \
  data/tasks/nq-dev-kilt.jsonl \
  | tee ../../eval/tfidf/v0/nq-dev.retrieval.metrics.txt


## BM25

python - << 'PY'
from pyserini.search.lucene import LuceneSearcher
searcher = LuceneSearcher.from_prebuilt_index('wikipedia-kilt-doc')
print("INDEX_DIR =", searcher.index_dir)
PY

cd /home/suduvis/Studia/magisterka/rag/external/KILT
PYTHONPATH=. python scripts/execute_retrieval.py \
  --test_config ../../configs/dev_nq_only.json \
  -m bm25 \
  -o predictions/bm25/v0

mkdir -p ../../eval/bm25/v0
python -m kilt.eval_retrieval \
  predictions/bm25/v0/nq-dev-kilt.jsonl \
  data/tasks/nq-dev-kilt.jsonl \
  | tee ../../eval/bm25/v0/nq-dev.retrieval.metrics.txt

## Pyserini index

python src/scriptsmake_mini_ks_from_jsonl.py   --ks data/kilt_knowledgesource.dpr_fields.jsonl   --task data/tasks/nq-dev-kilt.jsonl   --outdir data/mini/wiki_1of512_nqdev_seed42   --ratio 512 --seed 42

mkdir -p data/mini/wiki_1of512_nqdev_seed42/psgs_w100

python src/scriptsmake_psgs_w100.py \
  --in  data/mini/wiki_1of512_nqdev_seed42/mini_knowledgesource.jsonl \
  --out data/mini/wiki_1of512_nqdev_seed42/psgs_w100/psgs_w100.jsonl \
  --words 100 \
  --min_words 20 \
  --drop_title_line

python src/scriptsrun_encode_with_threads.py \
  input  --corpus data/mini/wiki_1of512_nqdev_seed42/psgs_w100 --fields title text --docid-field id \
  encoder --encoder facebook/dpr-ctx_encoder-single-nq-base --encoder-class dpr --device cpu --batch-size 8 --max-length 160 \
  output --embeddings indexes/faiss.mini-dpr-psgs_w100 --to-faiss

## BM25 mini

python src/scripts/run_bm25_retrieval_kilt.py   --task data/tasks/nq-dev-kilt.jsonl   --lucene indexes/dpr/v0/lucene.mini-psgs_w100.1of512   --out predictions/bm25_mini/v0/nq-dev-kilt.jsonl   --k_pages 100 --k_passages 1000   --k1 0.9 --b 0.4

python -m kilt.eval_retrieval   predictions/bm25_mini/v0/nq-dev-kilt.jsonl   data/tasks/nq-dev-kilt.jsonl   | tee eval/bm25_mini/v0/nq-dev.retrieval.metrics.txt

## DPR v0

### Encode passages -> FAISS
python src/scripts/run_encode_with_threads.py \
  input  --corpus data/mini/wiki_1of512_nqdev_seed42/psgs_w100 --fields title text --docid-field id \
  encoder --encoder facebook/dpr-ctx_encoder-single-nq-base --encoder-class dpr --device cpu --batch-size 8 --max-length 160 \
  output --embeddings indexes/dpr/v0/faiss.mini-dpr-psgs_w100 --to-faiss

mkdir -p predictions/dpr/v0
mkdir -p eval/dpr/v0

### Retrieval
python src/scripts/run_dpr_retrieval_kilt.py \
  --task data/tasks/nq-dev-kilt.jsonl \
  --faiss indexes/dpr/v0/faiss.mini-dpr-psgs_w100 \
  --out predictions/dpr/v0/nq-dev-kilt.jsonl \
  --k_pages 100 --k_passages 1000 --device cpu

### Eval
python -m kilt.eval_retrieval \
  predictions/dpr/v0/nq-dev-kilt.jsonl \
  data/tasks/nq-dev-kilt.jsonl \
  | tee eval/dpr/v0/nq-dev.retrieval.metrics.txt

## DPR x BART (v0)

python src/predict.py \
  --task data/tasks/nq-dev-kilt.jsonl \
  --faiss indexes/dpr/v0/faiss.mini-dpr-psgs_w100 \
  --lucene indexes/dpr/v0/lucene.mini-psgs_w100.1of512 \
  --out predictions/dpr_bart/v0/nq-dev-kilt.jsonl \
  --device cpu \
  --num_shards 3 \
  --print_config \
  --num_beams 1 \
  --max_new_tokens 16 \
  --k_passages 1 \
  --max_input_len 512 \
  --model bart-base

python src/predict.py \
  --task data/tasks/nq-dev-kilt.jsonl \
  --faiss indexes/dpr/v0/faiss.mini-dpr-psgs_w100 \
  --lucene indexes/dpr/v0/lucene.mini-psgs_w100.1of512 \
  --out predictions/dpr_bart_large/v0/nq-dev-kilt.jsonl \
  --device cpu \
  --num_shards 3 \
  --print_config \
  --model bart-large 


## DPR x BART learning (v0) - BART learning

python src/predict.py \
  --task data/tasks/nq-dev-kilt.jsonl \
  --faiss indexes/dpr/v0/faiss.mini-dpr-psgs_w100 \
  --lucene indexes/dpr/v0/lucene.mini-psgs_w100.1of512 \
  --out predictions/dpr_bart_base/v0/nq-dev-kilt.jsonl \
  --device cpu \
  --num_shards 3 \
  --print_config \
  --model bart-base

python -m kilt.eval_downstream \
  predictions/dpr_bart_base/v0/nq-dev-kilt.jsonl \
  data/tasks/nq-dev-kilt.jsonl \
  | tee eval/dpr_bart_base/v0/nq-dev.downstream.metrics.txt

python src/scripts/build_retrieved_seq2seq_dataset.py   --task data/tasks/nq-train-kilt.jsonl   --faiss indexes/dpr/v0/faiss.mini-dpr-psgs_w100   --lucene indexes/dpr/v0/lucene.mini-psgs_w100.1of512   --out data/ft/bart_base_retrieved_only/v0/train.jsonl   --k_passages 1   --num_shards 4   --device cpu   --limit 20000   --print_config

### SMOKE

python src/scripts/train_bart_retrieved_only.py   --train data/ft/bart_base_retrieved_only/v0/train.jsonl   --valid data/ft/bart_base_retrieved_only/v0/dev.jsonl   --model facebook/bart-base   --out_dir models/bart_retrieved_only/bart-base-smoke   --max_source_len 128   --max_target_len 16   --epochs 1   --per_device_train_batch_size 2   --grad_accum 8   --lr 3e-5   --save_steps 999999   --eval_steps 999999   --logging_steps 10   --max_train_samples 500   --max_valid_samples 200   --torch_threads 4

python src/predict.py   --task data/tasks/nq-dev-kilt.jsonl   --faiss indexes/dpr/v0/faiss.mini-dpr-psgs_w100   --lucene indexes/dpr/v0/lucene.mini-psgs_w100.1of512   --out predictions/dpr_bart_base_ft_smoke/v0/nq-dev-kilt.jsonl   --device cpu   --num_shards 3   --print_config   --model bart-base   --hf_model models/bart_retrieved_only/bart-base-smoke

python -m kilt.eval_downstream   predictions/dpr_bart_base_ft_smoke/v0/nq-dev-kilt.jsonl   data/tasks/nq-dev-kilt.jsonl   | tee eval/dpr_bart_base_ft_smoke/v0/nq-dev.downstream.metrics.txt

### BASE

python src/scripts/train_bart_retrieved_only.py \
  --train data/ft/bart_base_retrieved_only/v0/train.jsonl \
  --valid data/ft/bart_base_retrieved_only/v0/dev.jsonl \
  --model facebook/bart-base \
  --out_dir models/bart_retrieved_only/bart-base-v0 \
  --max_source_len 512 \
  --max_target_len 32 \
  --epochs 1 \
  --per_device_train_batch_size 2 \
  --grad_accum 8 \
  --lr 3e-5 \
  --save_steps 1000 \
  --eval_steps 1000 \
  --torch_threads 4


## DPR x FiD (v0)

mkdir -p predictions/dpr_fid/v0
mkdir -p eval/dpr_fid/v0

python src/scripts/run_dpr_bart_generate_kilt.py \
  --task data/tasks/nq-dev-kilt.jsonl \
  --faiss indexes/dpr/v0/faiss.mini-dpr-psgs_w100 \
  --lucene indexes/dpr/v0/lucene.mini-psgs_w100.1of512 \
  --out predictions/dpr_fid/v0/nq-dev-kilt.jsonl \
  --device cpu \
  --num_shards 3 \
  --model intel-fid

python -m kilt.eval_downstream \
  predictions/dpr_fid/v0/nq-dev-kilt.jsonl \
  data/tasks/nq-dev-kilt.jsonl \
  | tee eval/dpr_fid/v0/nq-dev.downstream.metrics.txt