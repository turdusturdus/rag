### Badanie: porównanie efektywności BM25 i DPR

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
