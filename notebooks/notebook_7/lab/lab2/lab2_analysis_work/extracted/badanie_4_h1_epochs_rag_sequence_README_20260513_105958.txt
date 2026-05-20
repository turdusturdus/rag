Paczka do analizy notebook_6: eksperyment H1 / wpływ liczby epok na RAG-Sequence
Utworzono: 2026-05-13T10:59:58
Project root: /home/suduvis/Studia/magisterka/rag
Notebook dir: /home/suduvis/Studia/magisterka/rag/notebooks/notebook_6
Analysis fetch root: /home/suduvis/Studia/magisterka/rag/notebooks/notebook_6/artifacts/analysis_fetch_h1_latest

Zawartość celowana:
- najnowszy run H1 / section_3_3 pobrany z MinIO, jeśli dostępny,
- raport H1, experiment_results.csv/json, metryki, predykcje, logi i statusy,
- lokalne konfiguracje, walidacje, summary i skrypty notebook_6,
- dataset dev/test/statistics, jeśli istnieją lokalnie.

Celowo pominięto:
- checkpointy/model weights, archiwa modeli, indeksy FAISS/DPR, cache,
- pełne korpusy passages.jsonl/jsonl.gz, train oraz train/dev retrieved,
- logi docker build/tag/push.
