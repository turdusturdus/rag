Paczka do analizy Badania 3: DPR+BART vs RAG-Sequence
Utworzono: 2026-05-13T10:51:12
Project root: /home/suduvis/Studia/magisterka/rag
Analysis fetch root: /home/suduvis/Studia/magisterka/rag/notebooks/notebook_5/artifacts/analysis_fetch

Zawartość celowana:
- ostatni run z notebook_4 oraz dwa ostatnie runy z notebook_5 pobrane z MinIO, jeśli dostępne,
- raporty JSON, walidacje z MinIO/Vast, konfiguracje uruchomień, koszty/instancje,
- pliki metryk downstream/retrieval, predykcje testowe, logi treningu/ewaluacji,
- test set/gold answers oraz statystyki datasetu, jeśli istnieją lokalnie,
- raw retrieval/top-k/passage-level dumps, jeśli zostały zapisane lokalnie lub pobrane z remote.

Celowo pominięto:
- checkpointy/model weights, indeksy FAISS/DPR, cache,
- pełne korpusy passages.jsonl/jsonl.gz, train/dev oraz train/dev retrieved,
- logi docker build/tag/push.

Uwaga diagnostyczna:
- Do policzenia passage-level gold density@10 potrzebny jest per-query retrieval dump:
  example_id/question -> lista raw top-k passages.
- Pliki passages.rag_format.jsonl są tylko korpusem/słownikiem passages i same nie wystarczą.
- Same predykcje KILT z provenance={wikipedia_id} nie wystarczą, bo są page-level i często po deduplikacji.
