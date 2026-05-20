### Badanie 3: porównanie DPR + BART z RAG-Sequence

**Cel:** porównać jakość dwóch podejść do generowania odpowiedzi w zadaniu QA: klasycznego pipeline’u `DPR + BART` oraz modelu `RAG-Sequence`.

**Porównywane systemy:**

| System       | Retriever           | Generator    |
| ------------ | ------------------- | ------------ |
| DPR + BART   | DPR                 | BART         |
| RAG-Sequence | DPR / retriever RAG | RAG-Sequence |

**Stałe warunki porównania:**

* ten sam Knowledge Store,
* ten sam train split,
* ten sam eval set,
* ta sama liczba dokumentów, np. `n_docs = 10`,
* ta sama maksymalna długość odpowiedzi,
* podobne parametry generacji, np. beam size, max length,
* ten sam seed, jeśli możliwe.

**Mierzymy:**

* wynik eval,
* czas generowania odpowiedzi,
* koszt treningu,
* ewentualnie jakość odpowiedzi jakościowo na wybranych przykładach.

**Pytanie badawcze:** czy zintegrowany model RAG-Sequence daje lepsze wyniki niż pipeline DPR + BART przy możliwie podobnych warunkach działania.