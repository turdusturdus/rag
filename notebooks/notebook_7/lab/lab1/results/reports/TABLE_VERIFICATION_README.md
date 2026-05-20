# Minimal table evidence bundle

Ten bundle zawiera tylko pliki potrzebne do potwierdzenia tabeli KS/BM25/DPR.

## Najważniejsze raporty

- `reports/table_values_summary.tsv` — główny skrót wartości do tabeli.
- `reports/metrics_extracted.tsv` — precision@1 z właściwych plików train metrics.
- `reports/sizes.tsv` — rozmiary passages, DPR oraz BM25.
- `reports/bm25_build_times_and_sizes.tsv` — czas BM25 i rozmiar BM25 z GNU time `File system outputs`.
- `reports/dpr_build_times.tsv` — czas DPR z `meta.json`.
- `reports/estimated_sizes_from_1over64.tsv` — estymacje KS 1/8 i KS 1/1.

## Uwaga o DPR 1/64

Jeżeli wcześniejsza tabela miała DPR build time `14:09:50`, a `dpr_meta/ks_1over64.meta.json`
pokazuje `14:01:07`, to za źródło prawdy w tym bundle należy uznać `meta.json`.
Najprawdopodobniej `14:09:50` było błędnym ręcznym przepisaniem albo pochodziło z innego runu.

## Uwaga o BM25 size

Katalogi BM25 nie muszą istnieć w tym repo. Rozmiary BM25 są odtworzone z plików
`logs/bm25_time_test/bm25_index_1overR.time.txt`, z pola `File system outputs`.

W GNU time `File system outputs` jest liczone w blokach 512 bajtów, więc:

`BM25 size bytes = File system outputs * 512`
