## Badania

### Badanie: stabilizacja treningu RAG-Sequence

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