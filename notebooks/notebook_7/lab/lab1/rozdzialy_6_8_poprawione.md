# 6. Środowisko i infrastruktura badawcza

Badania zrealizowano w środowisku hybrydowym. Lokalna maszyna służyła do przygotowania danych, konfiguracji, notebooków oraz analizy artefaktów. Etapy wymagające akceleracji, w szczególności budowa indeksów wektorowych i trening modeli RAG-Sequence, uruchamiano w kontenerach na zdalnych instancjach GPU. Taki podział pozwalał oddzielić część organizacyjną i analityczną od kosztownych etapów obliczeniowych.

Wspólnym założeniem infrastrukturalnym była możliwość odtworzenia przebiegu eksperymentów na podstawie zapisanych danych wejściowych, konfiguracji, logów i wyników. Szczegóły konstrukcji zbiorów danych oraz Knowledge Store opisano w rozdziale 7.2, natomiast w tym rozdziale skupiono się wyłącznie na środowisku wykonawczym.

## 6.1. Platforma obliczeniowa

Platforma badawcza obejmowała trzy warstwy:

| Warstwa | Rola w badaniach |
|---|---|
| Środowisko lokalne | przygotowanie notebooków, generowanie konfiguracji, walidacja plików, analiza wyników |
| Zdalne instancje GPU | budowa kosztownych artefaktów i trening modeli wymagających akceleracji |
| Magazyn artefaktów | wymiana danych, konfiguracji, logów i wyników między środowiskiem lokalnym i zdalnym |

Zdalne obliczenia realizowano na instancjach Vast.ai uruchamianych tylko na czas danego etapu eksperymentu. Oferty filtrowano pod kątem zgodności z CUDA, dostępności wymaganej karty GPU, przepustowości sieci oraz relacji wydajności do kosztu. Po zakończeniu zadań instancje były usuwane, co ograniczało koszt utrzymania środowiska.

Do wymiany artefaktów wykorzystano MinIO jako magazyn obiektowy. Przechowywano w nim dane wejściowe, konfiguracje, logi, statusy zakończenia zadań, indeksy, modele oraz raporty. Dzięki temu analiza wyników mogła być wykonywana lokalnie bez powtarzania kosztownych etapów obliczeniowych.

## 6.2. Wykorzystany sprzęt

Lokalne środowisko deweloperskie działało na systemie Linux i było wykorzystywane głównie do orkiestracji, przygotowania danych oraz analizy wyników. Zadania wymagające GPU uruchamiano na instancji z kartą **NVIDIA GeForce RTX 5090** i pamięcią **32 GB VRAM**.

Konfiguracja GPU była wspólna dla eksperymentów wymagających akceleracji. W kontenerach używano PyTorch `2.7.0+cu128` oraz CUDA `12.8`. Wyszukiwanie wektorowe oparto na indeksach FAISS dla reprezentacji o wymiarze `768`.

## 6.3. Środowisko programistyczne i biblioteki

Notebooki oraz skrypty uruchamiano w środowisku Python. Dla etapów zdalnych przygotowano obrazy Docker oparte na `nvidia/cuda:12.8.1-cudnn-runtime-ubuntu22.04`, rozszerzone o biblioteki potrzebne do pracy z danymi, modelami neuronowymi i indeksami wektorowymi.

| Komponent | Rola w projekcie |
|---|---|
| Python | główne środowisko wykonawcze notebooków i skryptów |
| NumPy | obliczenia numeryczne i operacje na tablicach |
| pandas | analiza tabelaryczna wyników |
| Docker SDK for Python | automatyzacja pracy z kontenerami |
| MinIO Python SDK | zapis i odczyt artefaktów |
| PyTorch | trening i uruchamianie modeli neuronowych |
| transformers | obsługa DPR, BART i RAG-Sequence |
| datasets | przygotowanie danych w formacie Hugging Face |
| faiss-cpu | indeksowanie i wyszukiwanie wektorowe |
| sentencepiece | tokenizacja modeli generatywnych |
| accelerate | uruchamianie treningu w środowisku GPU |
| safetensors | bezpieczny zapis wag modeli |

Szczegółowe modele wykorzystywane w poszczególnych eksperymentach wymieniono w rozdziale 7.1, ponieważ stanowią część konfiguracji badawczej, a nie ogólnego opisu środowiska programistycznego.

## 6.4. Zarządzanie danymi i artefaktami

Dane eksperymentalne organizowano w katalogach projektu w postaci paczek datasetowych. Każda paczka zawierała Knowledge Store, splity zadania oraz plik statystyk. Artefakty pochodne, takie jak reprezentacje dokumentów, indeksy FAISS, indeksy BM25, logi treningu, predykcje i raporty ewaluacyjne, zapisywano osobno. Pozwalało to rozróżnić dane wejściowe od wyników kolejnych etapów przetwarzania.

W praktyce najważniejsze artefakty dzielono na cztery grupy:

| Typ artefaktu | Przykłady |
|---|---|
| Dane wejściowe | `passages.jsonl`, `train.jsonl`, `dev.jsonl`, `test.jsonl`, `statistics.json` |
| Artefakty retrievalu | indeks BM25, embeddingi dokumentów, indeks FAISS |
| Artefakty treningu | konfiguracje JSON, checkpointy, logi, statusy zakończenia |
| Artefakty ewaluacji | predykcje KILT, metryki, tabele wyników, wykresy |

Ten podział ograniczał ryzyko pomieszania danych źródłowych z danymi przetworzonymi oraz ułatwiał ponowne wykorzystanie indeksów i modeli w kolejnych uruchomieniach.

## 6.5. Konteneryzacja i reprodukowalność

Eksperymenty uruchamiano w kontenerach Docker. Dla głównych etapów przygotowywano osobne obrazy, między innymi dla budowy retrievera, treningu BART-a oraz eksperymentów RAG-Sequence. Obrazy były tagowane i publikowane w zewnętrznym rejestrze, co umożliwiało uruchamianie tego samego kodu na zdalnych instancjach GPU.

Reprodukowanie eksperymentów wspierały następujące mechanizmy:

1. stały seed eksperymentalny równy `42`;
2. zapis konfiguracji do plików JSON;
3. przechowywanie logów, statusów i raportów jako artefaktów;
4. użycie niezmiennych paczek danych dla porównywanych konfiguracji;
5. ponowne wykorzystywanie zamrożonych indeksów i embeddingów dokumentów;
6. wersjonowanie obrazów Docker przez tagi i skróty kodu;
7. oddzielne prefiksy MinIO dla wejść i wyjść każdego etapu.

W eksperymentach RAG szczególnie istotne było oddzielenie pamięci nieparametrycznej od trenowanych parametrów modelu. Indeks FAISS, embeddingi dokumentów oraz reprezentacje przygotowane przez DPR context encoder tworzono raz, a następnie wykorzystywano bez zmian w porównywanych konfiguracjach. Dzięki temu różnice wyników można było wiązać przede wszystkim z ustawieniami treningu i generacji, a nie z przebudową Knowledge Store albo zmianą indeksu.

# 7. Badania eksperymentalne

## 7.1. Konfiguracja eksperymentów

Część eksperymentalną podzielono na trzy badania odpowiadające kolejnym etapom budowy systemu open-domain question answering. Pierwsze badanie dotyczyło retrievalu, drugie stabilizacji treningu RAG-Sequence, a trzecie porównania prostszego potoku DPR + BART z architekturą RAG-Sequence. Wszystkie eksperymenty opierały się na kontrolowanym źródle wiedzy, czyli przygotowanych wariantach Knowledge Store.

| Obszar | Badanie 1 | Badanie 2 | Badanie 3 |
|---|---|---|---|
| Główny cel | porównanie BM25 i DPR | stabilizacja treningu RAG-Sequence | porównanie DPR + BART i RAG-Sequence |
| Typ zadania | retrieval | retrieval + generacja | retrieval + generacja |
| Główny zbiór | warianty `1/64`, `1/512`, `1/4096` | `dataset_ks_100MB__tasks_3pct` | `dataset_ks_100MB__tasks_3pct` |
| Split podstawowy | `train` | `train` do treningu, `dev` do ewaluacji | `train` do treningu, `dev`/`test` do ewaluacji |
| Środowisko | CPU / środowisko lokalne | GPU / kontener Docker | GPU / kontener Docker |
| Główne modele | BM25, DPR | RAG-Sequence | DPR + BART, RAG-Sequence |

Stałe elementy konfiguracji zostały ograniczone do minimum, aby wyniki badań można było porównywać w obrębie tej samej pamięci nieparametrycznej. Dla eksperymentów RAG stosowano następujące modele i klasy bibliotek:

| Element | Wartość |
|---|---|
| DPR context encoder | `facebook/dpr-ctx_encoder-single-nq-base` |
| DPR question encoder | `facebook/dpr-question_encoder-single-nq-base` |
| Generator | `facebook/bart-base` |
| Bazowy retriever RAG | `facebook/rag-sequence-nq` |
| Klasa modelu | `transformers.RagSequenceForGeneration` |
| Klasa retrievera | `transformers.RagRetriever` |

W badaniu pierwszym BM25 pełnił funkcję klasycznej metody bazowej opartej na dopasowaniu leksykalnym. Parametry ustawiono na `k1 = 0.9` oraz `b = 0.4`. Dla DPR użyto reprezentacji o wymiarze `768` oraz indeksu FAISS `IndexFlatIP`. Budowa indeksu DPR w tym badaniu była wykonywana na CPU, co uwzględniono przy interpretacji kosztu.

W badaniu stabilizacji RAG-Sequence przyjęto konfigurację bazową `epochs = 1`, `n_docs = 10` oraz `learning_rate = 3e-5`. Plan badania zakładał sekwencyjne testowanie trzech grup parametrów:

| Hipoteza | Badany parametr | Wartości planowane |
|---|---|---|
| H1 | liczba epok | `1`, `2`, `3`, `5`, `8` |
| H2 | liczba dokumentów `n_docs` | `5`, `10`, `20`, `50`, `100` |
| H3 | learning rate | `5e-6`, `1e-5`, `2e-5`, `3e-5`, `5e-5` |

Plan miał charakter sekwencyjny, a nie postać pełnej siatki wszystkich kombinacji. Po analizie jednej grupy parametrów wybierano wartość stabilną lub kosztowo uzasadnioną i dopiero na niej opierano dalsze kroki. Takie podejście ograniczało koszt obliczeniowy, ponieważ pełna siatka `epochs × n_docs × learning_rate` wymagałaby znacznie większej liczby uruchomień treningu.

Wspólne ustawienia treningu RAG-Sequence obejmowały: batch size na urządzenie równy `1`, akumulację gradientu równą `8`, `warmup_ratio = 0.06`, `weight_decay = 0.01`, `max_grad_norm = 1.0`, obliczenia w trybie `bf16`, maksymalną długość pytania `128`, maksymalną długość pasażu `256` oraz maksymalną długość połączonego wejścia `512`. Podczas generacji stosowano `max_new_tokens = 32`, `num_beams = 4` i `no_repeat_ngram_size = 3`.

W badaniu trzecim porównano dwa sposoby wykorzystania pobranego kontekstu. W potoku DPR + BART pobrane pasaże były łączone z pytaniem i przekazywane do generatora. W RAG-Sequence dokumenty zwrócone przez retriever były natomiast traktowane jako zmienna ukryta, a model marginalizował predykcje względem dokumentów z top `k`. Porównanie miało sprawdzić, czy architektura RAG daje przewagę nad prostszym schematem sklejania pytania z kontekstem.

## 7.2. Przygotowanie danych i Knowledge Store

Punktem wyjścia był zasób KILT oraz zadanie Natural Questions w wariancie zgodnym z formatem KILT. Dane sprowadzono do reprezentacji JSONL, w której każda linia odpowiada jednemu rekordowi. W Knowledge Store rekord reprezentował pasaż tekstowy, natomiast w splitach zadania rekord reprezentował pytanie wraz z listą dopuszczalnych odpowiedzi i informacją o dokumentach gold z pola provenance.

Przygotowanie danych przebiegało etapowo. Najpierw oczyszczono źródłowy plik `kilt_knowledgesource.jsonl`: identyfikatory `wikipedia_id`, tytuły oraz teksty sprowadzono do spójnej postaci tekstowej, usunięto nadmiarowe białe znaki i pominięto rekordy bez treści. Następnie z oczyszczonego zasobu utworzono plik `psgs_w100.jsonl`, w którym artykuły podzielono na fragmenty po 100 słów. Fragmenty krótsze niż 20 słów były pomijane.

W wyniku tej operacji uzyskano `28156179` pasaży pochodzących z `5727483` artykułów, przy średniej długości około `92,34` słowa na pasaż.

Kolejnym krokiem było przygotowanie splitów zadania. Z danych treningowych usunięto pytania bez provenance, ponieważ nie dało się dla nich jednoznacznie określić dokumentów gold. Ze źródłowego treningu wydzielono również split testowy o tej samej liczbie pytań co split dev. Po tej operacji dostępne były trzy splity wejściowe:

| Split wejściowy | Liczba pytań | Liczba rekordów provenance | Liczba unikalnych gold `wikipedia_id` |
|---|---:|---:|---:|
| `train` | 74108 | 142501 | 36298 |
| `dev` | 2837 | 13554 | 4274 |
| `test` | 2837 | 5401 | 2614 |

Na tej podstawie budowano paczki datasetowe. Generator paczki przyjmował dwa parametry: docelowy rozmiar Knowledge Store oraz procentowy udział artykułów docelowych wśród wszystkich artykułów KS. Artykuł docelowy oznaczał artykuł występujący jako gold provenance dla co najmniej jednego pytania. Dobór odbywał się na poziomie całych artykułów, a nie pojedynczych pasaży, aby nie rozdzielać fragmentów tego samego hasła Wikipedii między różne warianty korpusu.

Najważniejsza paczka użyta w badaniach RAG miała nazwę `dataset_ks_100MB__tasks_3pct`. Oznaczenie to należy czytać jako paczkę z Knowledge Store o docelowym rozmiarze około 100 MiB, w której około 3% artykułów stanowią artykuły docelowe powiązane z pytaniami.

| Właściwość paczki `dataset_ks_100MB__tasks_3pct` | Wartość |
|---|---:|
| Rozmiar `passages.jsonl` | `104857541` B, około 100 MiB |
| Liczba pasaży | `148102` |
| Liczba artykułów w KS | `31441` |
| Liczba artykułów docelowych | `1013` |
| Liczba artykułów tła | `30428` |
| Rzeczywisty udział artykułów docelowych | `3,22%` |
| Seed doboru | `42` |

Relacja między splitami a Knowledge Store była kontrolowana przez warunek odpowiedzialności pytania. Do końcowego splitu paczki zapisywano wyłącznie pytania, dla których co najmniej jeden gold `wikipedia_id` znajdował się w wybranym KS. Oznacza to, że każde pytanie miało przynajmniej jeden dokument referencyjny obecny w pamięci nieparametrycznej systemu. Nie oznaczało to jednak, że retriever musiał ten dokument znaleźć — to było przedmiotem ewaluacji.

| Split w paczce | Liczba pytań | Pokrycie gold w KS |
|---|---:|---:|
| `train` | 2432 | 100% |
| `dev` | 669 | 100% |
| `test` | 439 | 100% |

W badaniach stosowano dwa zapisy rozmiaru Knowledge Store. Notacja `1/n KS` była używana głównie w porównaniu BM25 i DPR. Oznaczała zagnieżdżony wariant korpusu odpowiadający ułamkowi większej puli danych, co ułatwiało analizę skalowania indeksów.

| Notacja `1/n KS` | Udział względem pełnej puli | Rozmiar pliku pasaży w badaniu 1 |
|---|---:|---:|
| `1/64 KS` | około `1,56%` | `469 MB` |
| `1/512 KS` | około `0,20%` | `58 MB` |
| `1/4096 KS` | około `0,024%` | `6,9 MB` |

Zapis `NMB__tasks_Mpct` był natomiast stosowany w paczkach datasetowych dla RAG. Wskazywał docelowy rozmiar pliku `passages.jsonl` oraz planowany udział artykułów docelowych w Knowledge Store. Taka notacja jest czytelniejsza w eksperymentach generatywnych, ponieważ opisuje zarówno wielkość pamięci nieparametrycznej, jak i gęstość pytań obsługiwanych przez dany KS.

## 7.3. Metryki ewaluacyjne i zasady pomiaru kosztu

Ewaluację podzielono na ocenę jakości wyszukiwania oraz ocenę jakości generowanych odpowiedzi. W systemach RAG końcowy wynik zależy od obu komponentów: retriever musi dostarczyć użyteczny kontekst, a generator musi na jego podstawie utworzyć poprawną odpowiedź.

W ocenie retrievalu sprawdzano, czy wśród zwróconych wyników znajduje się co najmniej jeden dokument zgodny z gold provenance danego pytania.

| Metryka | Sposób obliczania | Interpretacja |
|---|---|---|
| `Precision@1` / `P@1` | udział pytań, dla których pierwszy wynik jest trafny | skuteczność najlepszego wyniku retrievera |
| `Recall@k` / `Hit@k` | udział pytań, dla których dokument gold występuje w top `k` | szansa, że generator otrzyma użyteczny kontekst |
| `R-Precision` | precyzja w pierwszych `R` wynikach, gdzie `R` to liczba dokumentów gold | jakość rankingu przy zmiennej liczbie referencji |

Dla `Precision@1` pojedyncze pytanie dawało wynik `1`, jeżeli pierwszy zwrócony dokument lub pasaż był zgodny z jednym z dokumentów gold, oraz `0` w przeciwnym przypadku. Wynik końcowy był średnią po wszystkich pytaniach. Dla `Recall@k` liczono udział pytań, w których co najmniej jeden dokument gold znalazł się w pierwszych `k` wynikach.

W ocenie generacji odpowiedzi stosowano metryki porównujące predykcję modelu z listą dopuszczalnych odpowiedzi referencyjnych. Przed porównaniem odpowiedzi normalizowano, między innymi przez ujednolicenie wielkości liter i uproszczenie białych znaków. Jeżeli pytanie miało więcej niż jedną dopuszczalną odpowiedź, przyjmowano najlepsze dopasowanie.

| Metryka | Sposób obliczania | Interpretacja |
|---|---|---|
| `Exact Match` / `EM` | identyczność znormalizowanej predykcji z jedną z odpowiedzi gold | rygorystyczna poprawność odpowiedzi |
| `Accuracy` | udział predykcji uznanych za poprawne w ewaluacji KILT | ogólna poprawność odpowiedzi tekstowej |
| `F1` | harmoniczna średnia precyzji i recall liczonych na tokenach | częściowe dopasowanie odpowiedzi |
| `ROUGE-L` | podobieństwo oparte na najdłuższym wspólnym podciągu | zgodność sekwencyjna odpowiedzi |
| `eval_loss` | średnia strata na zbiorze ewaluacyjnym | jakość modelu w trakcie treningu |

Koszt eksperymentów mierzono oddzielnie od jakości. W badaniu retrievalu obejmował on głównie czas budowy indeksu, rozmiar indeksu i rozmiar korpusu. W badaniach RAG uwzględniano czas treningu, czas inferencji, liczbę kroków, liczbę epok, `n_docs`, użycie pamięci GPU oraz rozmiar artefaktów. Koszt finansowy instancji nie był traktowany jako główna metryka porównawcza, ponieważ zależy od chwilowej oferty platformy.

| Typ kosztu | Przykładowe pola pomiarowe | Znaczenie |
|---|---|---|
| Koszt indeksowania | czas budowy indeksu, rozmiar indeksu, liczba pasaży | ocena przygotowania retrievera |
| Koszt treningu | `training_time_s`, `train_steps`, `epochs`, użycie GPU | nakład potrzebny do dostrojenia modelu |
| Koszt inferencji | `inference_time_s`, `n_docs`, liczba predykcji | koszt generowania odpowiedzi |
| Koszt przechowywania | rozmiar korpusu, indeksu i artefaktów | wymagania dyskowe |

W analizie wyników nie oceniano wyłącznie najwyższej jakości, lecz również relację jakości do kosztu. Konfiguracja była uznawana za korzystniejszą, jeżeli dalsze zwiększanie nakładu obliczeniowego nie dawało już istotnej poprawy metryk.

## 7.4. Badanie 1: Porównanie efektywności BM25 i DPR

Celem pierwszego badania było empiryczne porównanie dwóch metod wyszukiwania pasaży: klasycznego retrievera leksykalnego **BM25** oraz retrievera gęstego **DPR**. Badanie miało wskazać, który retriever powinien być traktowany jako silniejszy komponent wejściowy dla kolejnych eksperymentów z modelami generującymi odpowiedzi.

BM25 reprezentował podejście oparte na dopasowaniu słów i indeksie odwróconym. DPR reprezentował podejście neuronowe, w którym pytania i pasaże są kodowane do przestrzeni wektorowej, a ranking wynika z podobieństwa ich reprezentacji.

**Hipoteza H1:** DPR osiąga wyższą trafność pierwszego zwróconego pasażu niż BM25, ale wymaga większego kosztu przygotowania indeksu i większej przestrzeni dyskowej.

Pytania badawcze były następujące:

1. Która metoda osiąga wyższe `Precision@1` dla tych samych pytań i tego samego Knowledge Store?
2. Czy przewaga DPR nad BM25 utrzymuje się dla różnych rozmiarów KS?
3. Jak duża jest różnica kosztu między metodami, mierzona rozmiarem indeksu oraz czasem jego budowy?
4. Czy wzrost jakości DPR uzasadnia użycie go w dalszych eksperymentach generatywnych?

Eksperyment przeprowadzono na wariantach `1/64`, `1/512` i `1/4096`, opisanych w rozdziale 7.2. Dla każdego wariantu przygotowano spójny zestaw plików: pasaże Knowledge Store, splity pytań, indeks BM25 oraz indeks DPR. Splity zawierały wyłącznie pytania spełniające warunek odpowiedzialności, czyli mające co najmniej jeden dokument gold w danym wariancie KS.

| Wariant KS | Strony w KS | Pasaże | Train/dev/test | Rozmiar pasaży |
|---:|---:|---:|---:|---:|
| `1/64` | 92 243 | 387 527 | 998 / 125 / 125 | 492.2 MB |
| `1/512` | 11 531 | 47 728 | 125 / 16 / 16 | 60.5 MB |
| `1/4096` | 1 442 | 5 722 | 16 / 2 / 2 | 7.2 MB |

Plan realizacji badania obejmował:

1. przygotowanie zagnieżdżonych wariantów Knowledge Store przy seedzie `42`;
2. zbudowanie indeksu BM25 dla każdego wariantu;
3. zbudowanie reprezentacji DPR i indeksu FAISS;
4. uruchomienie retrievalu BM25 i DPR na tych samych pytaniach;
5. obliczenie metryk jakościowych w formacie zgodnym z ewaluacją KILT;
6. zestawienie jakości z kosztem budowy i przechowywania indeksów.

Dla obu metod zachowano te same limity pobierania: `K_PAGES = 100` oraz `K_PASSAGES = 1000`. Właściwe porównanie jakości wykonano na splicie `train`, ponieważ dla niego dostępne były kompletne artefakty metryczne w paczce wynikowej badania. Splity `dev` i `test` potwierdzały poprawność konstrukcji danych, ale nie były podstawą głównego zestawienia wyników w tym raporcie.

## 7.5. Badanie 2: Stabilizacja treningu RAG-Sequence

Drugie badanie dotyczyło stabilizacji treningu modelu RAG-Sequence. Jego celem było określenie, w którym punkcie dalsze zwiększanie kosztu treningu przestaje przynosić proporcjonalną poprawę jakości. Badanie koncentrowało się więc nie na samym osiągnięciu najwyższego możliwego wyniku, lecz na relacji między jakością, czasem treningu i złożonością konfiguracji.

**Hipoteza H2:** po przekroczeniu pewnego poziomu dalsze zwiększanie liczby epok, liczby dokumentów `n_docs` lub zmiana learning rate nie poprawia istotnie jakości ewaluacyjnej, a przede wszystkim zwiększa koszt obliczeniowy.

Pytania badawcze były następujące:

1. Czy zwiększanie liczby epok poprawia wynik ewaluacyjny RAG-Sequence?
2. Czy większe `n_docs` zwiększa szansę poprawnej odpowiedzi, czy głównie podnosi koszt inferencji i zużycie pamięci?
3. Czy zmiana learning rate wpływa na stabilność treningu?
4. Która konfiguracja daje najlepszy kompromis między jakością i kosztem?

Badanie zaplanowano sekwencyjnie. Najpierw analizowano liczbę epok przy stałych pozostałych parametrach, następnie wpływ `n_docs`, a na końcu learning rate. Pełna siatka wszystkich kombinacji została odrzucona ze względu na zbyt wysoki koszt obliczeniowy. Rezygnacja z pełnego przeszukiwania przestrzeni parametrów była uzasadniona tym, że każdy dodatkowy wariant wymagał osobnego treningu lub inferencji na GPU, a celem pracy było porównanie zachowania metod w kontrolowanym środowisku, a nie wyczerpująca optymalizacja hiperparametrów.

Eksperyment wykonano na paczce `dataset_ks_100MB__tasks_3pct`. Stałymi elementami były Knowledge Store, indeks FAISS, embeddingi dokumentów oraz reprezentacje przygotowane przez DPR context encoder. Trenowane były parametry DPR question encodera oraz generatora BART w ramach modelu RAG-Sequence. Wyniki zapisywano jako artefakty obejmujące konfigurację, logi treningu, metryki ewaluacyjne i raport kosztowy.

## 7.6. Badanie 3: Porównanie DPR + BART z RAG-Sequence

Trzecie badanie porównywało dwa sposoby połączenia retrievalu z generacją odpowiedzi: potok **DPR + BART** oraz model **RAG-Sequence**. Oba podejścia korzystały z tego samego źródła wiedzy i tego samego typu retrievera, ale różniły się sposobem włączenia pobranych dokumentów do procesu generacji.

W wariancie DPR + BART retriever najpierw pobierał konteksty dla pytania, a następnie pytanie i pobrane fragmenty były łączone w pojedyncze wejście modelu generatywnego. W RAG-Sequence dokumenty pobrane przez retriever były częścią modelu probabilistycznego: generator tworzył odpowiedź z uwzględnieniem dokumentów z top `k`, a wynik był marginalizowany względem pobranych pasaży.

**Hipoteza H3:** RAG-Sequence powinien lepiej wykorzystywać retrieved context niż prosty potok DPR + BART, ponieważ integruje retriever i generator w jednej architekturze. Jednocześnie może być kosztowniejszy obliczeniowo i bardziej wrażliwy na konfigurację treningu.

Pytania badawcze były następujące:

1. Czy RAG-Sequence osiąga lepsze metryki generacji niż DPR + BART przy tym samym Knowledge Store?
2. Czy prosty schemat sklejenia pytania z kontekstem jest wystarczającym baseline’em dla zadania QA?
3. Jak różnią się koszty treningu i inferencji obu podejść?
4. Czy słabszy wynik RAG-Sequence, jeżeli wystąpi, można wiązać z architekturą, konfiguracją treningu czy przygotowaniem generatora?

Badanie wykonano na `dataset_ks_100MB__tasks_3pct`. W obu wariantach wykorzystywano ten sam zasób wiedzy i te same splity danych. Dla DPR + BART przygotowywano konteksty pobrane przez retriever, a następnie trenowano lub ewaluowano generator na wejściach złożonych z pytania i kontekstu. Dla RAG-Sequence używano tego samego retrievera jako pamięci nieparametrycznej modelu.

Porównanie miało charakter praktyczny: sprawdzało, czy bardziej złożona architektura RAG przynosi przewagę nad prostszym i łatwiejszym do kontrolowania pipeline’em. Z tego powodu obok metryk jakościowych analizowano również koszt uruchomienia, stabilność eksperymentu oraz łatwość interpretacji błędów.

## 7.7. Przebieg eksperymentów

Eksperymenty realizowano zgodnie z kolejnością wynikającą z zależności między komponentami systemu. Najpierw porównano retrievery, ponieważ jakość wyszukiwania warunkuje późniejszą jakość generacji. Następnie analizowano stabilizację RAG-Sequence, aby ograniczyć liczbę kosztownych wariantów treningowych. Na końcu porównano RAG-Sequence z prostszym potokiem DPR + BART.

W toku badań najważniejsze były trzy zasady. Po pierwsze, porównania wykonywano na kontrolowanych wariantach Knowledge Store. Po drugie, koszt obliczeniowy traktowano jako część wyniku, a nie wyłącznie jako ograniczenie techniczne. Po trzecie, wnioski z wcześniejszych etapów wykorzystywano do zawężania przestrzeni kolejnych eksperymentów. Dzięki temu praca zachowała spójny przebieg: od retrievalu, przez trening RAG, po porównanie architektur generatywnych.

# 8. Analiza wyników badań

## 8.1. Badanie 1: Wyniki

W badaniu pierwszym porównano jakość pierwszego wyniku zwracanego przez BM25 i DPR oraz koszt przygotowania indeksów. Wyniki jakościowe przedstawiono w tabeli poniżej.

| Wariant KS | Liczba pytań train | BM25 `P@1` | BM25 top-1 trafienia | DPR `P@1` | DPR top-1 trafienia | Różnica DPR−BM25 |
|---:|---:|---:|---:|---:|---:|---:|
| `1/64` | 998 | 0,7044 | 703/998 | 0,9449 | 943/998 | +24,05 p.p. |
| `1/512` | 125 | 0,8640 | 108/125 | 0,9920 | 124/125 | +12,80 p.p. |
| `1/4096` | 16 | 0,8125 | 13/16 | 1,0000 | 16/16 | +18,75 p.p. |

DPR uzyskał wyższe `P@1` we wszystkich trzech wariantach Knowledge Store. Największa różnica wystąpiła dla wariantu `1/64`, gdzie DPR osiągnął `0,9449`, a BM25 `0,7044`. Oznacza to 240 dodatkowych trafień top-1 na 998 pytaniach.

![Rysunek 8.1. Porównanie BM25 i DPR pod względem precision@1 dla trzech wariantów Knowledge Store.](lab1_bm25_vs_dpr_trafnosc_top1.png)

Koszt przygotowania indeksów przedstawiono jako rozmiar indeksu oraz czas jego budowy.

| Wariant KS | BM25: rozmiar indeksu | DPR: rozmiar indeksu | DPR/BM25 — rozmiar | BM25: czas budowy | DPR: czas budowy | DPR/BM25 — czas |
|---:|---:|---:|---:|---:|---:|---:|
| `1/64` | 375.5 MB | 1195.6 MB | 3.18× | 00:00:42 | 14:01:07 | 1193× |
| `1/512` | 47.0 MB | 147.3 MB | 3.14× | 00:00:08 | 01:44:20 | 825× |
| `1/4096` | 5.9 MB | 17.7 MB | 3.01× | 00:00:03 | 00:12:31 | 263× |

Indeks DPR był około trzykrotnie większy od indeksu BM25, natomiast czas jego budowy był dłuższy o kilka rzędów wielkości. Dla największego wariantu przygotowanie BM25 trwało 42 sekundy, a przygotowanie DPR ponad 14 godzin.

![Rysunek 8.2. Porównanie rozmiaru indeksów BM25 i DPR dla trzech wariantów Knowledge Store.](lab1_bm25_vs_dpr_rozmiar_indeksu.png)

Wyniki pokazują wyraźny kompromis: DPR był lepszy jakościowo, ale znacznie droższy obliczeniowo i pamięciowo. BM25 pozostał szybkim i lekkim baseline’em, lecz w najważniejszym wariancie `1/64` osiągnął zauważalnie niższą trafność pierwszego wyniku.

---

## 8.2. Badanie 1: Analiza

Wyniki potwierdzają hipotezę H1. DPR osiągnął wyższe `P@1` niż BM25 dla każdego wariantu Knowledge Store, ale wymagał większego indeksu i znacznie dłuższego przygotowania. Przewaga DPR dotyczyła więc jakości rankingu, a nie kosztu.

Najbardziej miarodajny jest wariant `1/64`, ponieważ obejmował największą liczbę pytań. W tym ustawieniu BM25 poprawnie wskazał pierwszy pasaż dla 703 pytań, a DPR dla 943 pytań. Różnica 240 pytań jest istotna praktycznie: w systemie generatywnym błędny pierwszy kontekst zwiększa ryzyko odpowiedzi niepopartej właściwym dowodem.

Warianty `1/512` i `1/4096` należy interpretować ostrożniej ze względu na mniejszą liczbę pytań. Wynik DPR równy `1,0000` dla `1/4096` nie oznacza ogólnej bezbłędności metody, lecz poprawne obsłużenie wszystkich 16 pytań w tym konkretnym splicie. Mimo tego mniejsze warianty potwierdzają, że przewaga DPR nie była jednorazowym efektem występującym tylko dla jednego rozmiaru KS.

Różnica jakości wynika z charakteru obu metod. BM25 premiuje zgodność terminów, dlatego najlepiej działa wtedy, gdy pytanie i pasaż używają podobnego słownictwa. DPR dopasowuje pytania i pasaże w przestrzeni reprezentacji gęstych, co pozwala lepiej obsługiwać parafrazy i semantyczne podobieństwo bez pełnej zgodności leksykalnej.

Koszt DPR był jednak bardzo wysoki. Rozmiar indeksu był około `3,0–3,2×` większy niż w BM25, a czas budowy od około `263×` do `1193×` dłuższy. W praktyce oznacza to, że DPR jest uzasadniony wtedy, gdy indeks można zbudować jednorazowo i wykorzystywać w wielu eksperymentach. BM25 lepiej sprawdza się jako szybki baseline, narzędzie diagnostyczne i metoda taniej weryfikacji pipeline’u.

Wyniki kosztowe uzasadniają prowadzenie pierwszego porównania na ułamkowych wariantach Knowledge Store. Ekstrapolacja z wariantu `1/64` wskazuje, że pełny wariant `1/1` wymagałby znacznie większego czasu indeksowania i przestrzeni dyskowej. Choć taka ekstrapolacja jest przybliżona, dobrze pokazuje skalę problemu.

Najważniejszy wniosek dla dalszych badań jest następujący: **DPR należy traktować jako jakościowo silniejszy retriever dla eksperymentów generatywnych, natomiast BM25 pozostaje punktem odniesienia kosztowego i jakościowym baseline’em**.

Ograniczeniem badania jest to, że pełne porównanie metryczne przedstawiono dla splitu `train`, a nie dla niezależnego splitu testowego. Ponadto mniejsze warianty Knowledge Store zawierały niewiele pytań. Badanie mierzyło jakość retrievalu, a nie końcową jakość odpowiedzi generowanych przez model QA. Mimo tych ograniczeń eksperyment spełnia swoją funkcję: uzasadnia wybór DPR jako podstawowego retrievera w dalszych częściach pracy.

## 8.3. Badanie 2: Wyniki

Sekcja wymaga uzupełnienia na podstawie artefaktów badania stabilizacji RAG-Sequence. Aby zachować spójność z wcześniejszym układem, wyniki powinny zostać przedstawione w parach: najpierw tabela metryk jakościowych i kosztowych, następnie krótki opis najważniejszych różnic między konfiguracjami.

Zalecany zakres tej sekcji:

| Element | Co należy przedstawić |
|---|---|
| Liczba epok | `eval_loss`, metryki generacji, czas treningu dla kolejnych wartości `epochs` |
| `n_docs` | wpływ liczby dokumentów na jakość, inferencję i pamięć GPU |
| Learning rate | stabilność treningu i ewentualne pogorszenia jakości |
| Koszt | czas treningu, czas inferencji, liczba kroków, rozmiar artefaktów |

## 8.4. Badanie 2: Analiza

Analiza powinna odpowiedzieć, czy dalsze zwiększanie parametrów treningu dawało istotną poprawę jakości, czy głównie zwiększało koszt. Należy osobno omówić wpływ liczby epok, `n_docs` i learning rate, a następnie wskazać konfigurację najbardziej uzasadnioną kosztowo.

Najważniejszym elementem interpretacji powinno być rozróżnienie między poprawą metryk a kosztem uzyskania tej poprawy. Jeżeli wzrost jakości był niewielki względem wzrostu czasu treningu lub inferencji, należy uzasadnić wybór prostszej konfiguracji jako bardziej racjonalnej eksperymentalnie.

## 8.5. Badanie 3: Wyniki

Sekcja wymaga uzupełnienia na podstawie artefaktów porównania DPR + BART i RAG-Sequence. Wyniki powinny obejmować zarówno metryki generacji, jak i koszt uruchomienia obu podejść.

Zalecany układ tabeli:

| System | EM / Accuracy | F1 | ROUGE-L | Retrieval `Hit@k` | Czas treningu | Czas inferencji |
|---|---:|---:|---:|---:|---:|---:|
| DPR + BART | do uzupełnienia | do uzupełnienia | do uzupełnienia | do uzupełnienia | do uzupełnienia | do uzupełnienia |
| RAG-Sequence | do uzupełnienia | do uzupełnienia | do uzupełnienia | do uzupełnienia | do uzupełnienia | do uzupełnienia |

## 8.6. Badanie 3: Analiza

Analiza powinna wyjaśnić, czy bardziej złożona architektura RAG-Sequence przyniosła praktyczną przewagę nad prostszym wariantem DPR + BART. Należy uwzględnić nie tylko wynik końcowy, ale również stabilność treningu, koszt inferencji oraz łatwość interpretacji błędów.

Jeżeli DPR + BART osiągnął wynik zbliżony do RAG-Sequence, będzie to argument za tym, że proste sklejanie kontekstu stanowi silny baseline w kontrolowanym środowisku. Jeżeli RAG-Sequence uzyskał wyraźną przewagę, należy powiązać ją z mechanizmem marginalizacji po dokumentach oraz lepszą integracją retrievera z generatorem.

## 8.7. Interpretacja rezultatów, ograniczenia i źródła błędów

Całość badań należy interpretować jako sekwencyjną analizę systemu QA opartego na zewnętrznym źródle wiedzy. Badanie 1 rozstrzygało, który retriever lepiej dostarcza kontekst. Badanie 2 miało określić, jaka konfiguracja RAG-Sequence jest uzasadniona kosztowo. Badanie 3 porównywało architekturę RAG z prostszym potokiem generatywnym.

Najważniejsze ograniczenia dotyczą skali danych, kosztu obliczeniowego oraz zakresu przeszukiwania hiperparametrów. Knowledge Store był kontrolowany i mniejszy od pełnej Wikipedii, co ułatwiało eksperymenty, ale ograniczało bezpośrednią generalizację wyników. Pełna optymalizacja hiperparametrów nie została wykonana, ponieważ wymagałaby wielokrotnie większego kosztu GPU. Dodatkowo część wyników retrievalu przedstawiono dla splitu `train`, co należy traktować jako ograniczenie interpretacyjne.

Potencjalne źródła błędów obejmują: nieodnalezienie dokumentu gold przez retriever, przekazanie do generatora kontekstu niepełnego lub mylącego, błędną normalizację odpowiedzi, wariantowość poprawnych odpowiedzi w Natural Questions oraz niestabilność treningu modeli generatywnych. Z tego powodu wyniki należy oceniać łącznie: przez metryki jakościowe, koszt obliczeniowy i analizę ograniczeń każdego wariantu.

W ujęciu ogólnym praca zachowuje spójny kierunek: od klasycznego i neuronowego wyszukiwania, przez kontrolę pamięci nieparametrycznej, po analizę modeli generujących odpowiedzi na podstawie pobranego kontekstu. Taki układ pozwala traktować kolejne eksperymenty nie jako osobne próby, lecz jako etapy budowy i oceny jednego systemu open-domain question answering.
