### Badanie 1: porównanie efektywności BM25 i DPR

**Cel:** porównać skuteczność oraz koszt wykorzystania dwóch metod wyszukiwania informacji: `BM25` i `DPR`.

**Hipoteza:** `DPR` osiąga wyższą trafność wyszukiwania niż `BM25`, jednak wymaga większych zasobów obliczeniowych i pamięciowych.

**Porównywane metody:**

| Metoda | Charakterystyka                                                                     |
| ------ | ----------------------------------------------------------------------------------- |
| BM25   | szybka i mniej kosztowna metoda wyszukiwania oparta na dopasowaniu słów             |
| DPR    | metoda wyszukiwania semantycznego, potencjalnie trafniejsza, ale bardziej kosztowna |

**Mierzone aspekty:**

* trafność wyszukiwania,
* rozmiar indeksu,
* czas przygotowania indeksu.

**Pytanie badawcze:** czy poprawa trafności uzyskana przez `DPR` uzasadnia jego większy koszt względem `BM25`.

### Badanie 2: stabilizacja treningu RAG-Sequence

**Cel:** sprawdzić, kiedy dalsze zwiększanie parametrów treningu przestaje poprawiać wynik eval.

**Hipoteza:** po pewnym punkcie większa liczba epok, większe `n_docs` lub inny learning rate nie poprawiają już istotnie jakości, a głównie zwiększają koszt.

**Stałe warunki:**

* ten sam seed,
* ten sam Knowledge Store,
* ten sam train split,
* ten sam eval set,
* ten sam model bazowy.

**Zmienne parametry:**

| Parametr      |                     Wartości | Cel                                                |
| ------------- | ---------------------------: | -------------------------------------------------- |
| liczba epok   |                1, 2, 3, 5, 8 | sprawdzić, kiedy dalszy trening traci sens         |
| `n_docs`      |           5, 10, 20, 50, 100 | sprawdzić wpływ liczby dokumentów na jakość        |
| learning rate | 5e-6, 1e-5, 2e-5, 3e-5, 5e-5 | sprawdzić wpływ tempa uczenia na stabilność modelu |

**Mierzymy:**

* wynik eval,
* czas treningu,
* czas inferencji,
* metryki retrieval.

**Pytanie badawcze:** przy jakich wartościach `epochs`, `n_docs` i learning rate model osiąga stabilny wynik.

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