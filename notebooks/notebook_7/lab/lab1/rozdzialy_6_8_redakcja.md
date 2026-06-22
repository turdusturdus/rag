# 6. Środowisko i infrastruktura badawcza

Badania zrealizowano w środowisku hybrydowym, łączącym lokalne stanowisko deweloperskie, zdalne instancje GPU oraz magazyn artefaktów. Lokalna maszyna służyła do przygotowania danych, konfiguracji eksperymentów, uruchamiania notebooków oraz analizy wyników. Etapy wymagające większej mocy obliczeniowej, takie jak budowa indeksów wektorowych, przygotowanie retrievera i trening modeli RAG-Sequence, wykonywano w kontenerach Docker uruchamianych na zewnętrznej infrastrukturze GPU.

Podstawowym zestawem danych dla eksperymentów RAG był `dataset_ks_100MB__tasks_3pct`. Zawierał on wydzielony Knowledge Store o rozmiarze około 100 MiB oraz splity `train`, `dev` i `test` zapisane w formacie JSONL zgodnym z konwencją KILT. Dane wejściowe, konfiguracje, logi i wyniki były organizowane w katalogach projektu oraz synchronizowane przez MinIO, które pełniło funkcję wspólnego magazynu artefaktów dla środowiska lokalnego i zdalnych instancji obliczeniowych.

## 6.1. Platforma obliczeniowa

Platforma badawcza składała się z trzech warstw: środowiska lokalnego, zdalnych instancji GPU oraz warstwy przechowywania artefaktów. Środowisko lokalne odpowiadało za przygotowanie notebooków, generowanie planów eksperymentów, walidację plików wejściowych i obsługę narzędzi takich jak Docker, Vast.ai CLI, SSH, `rsync` oraz klient MinIO. Zdalne instancje GPU były uruchamiane wyłącznie na czas realizacji konkretnych zadań obliczeniowych i usuwane po zakończeniu pracy.

Eksperymenty wymagające akceleracji GPU realizowano na instancjach Vast.ai. Oferty filtrowano pod kątem dostępności pojedynczej karty RTX 5090, zgodności z CUDA, parametrów sieciowych oraz relacji wydajności do kosztu. MinIO wykorzystywano jako magazyn obiektowy dla danych wejściowych, konfiguracji etapów, logów, statusów zakończenia zadań, raportów i spakowanych artefaktów, w tym indeksów FAISS. Dzięki temu wykonanie eksperymentu na GPU było oddzielone od późniejszej, lokalnej analizy wyników.

## 6.2. Wykorzystany sprzęt

Lokalne środowisko deweloperskie działało na systemie Linux i było wykorzystywane głównie do orkiestracji eksperymentów, przetwarzania pomocniczego oraz analizy artefaktów.

Zadania GPU wykonywano na instancji z kartą **NVIDIA GeForce RTX 5090** i pamięcią **32 GB VRAM**. W kontenerach używano PyTorch `2.7.0+cu128` oraz CUDA `12.8`. Operacje wyszukiwania wektorowego oparto na indeksach FAISS, przy czym dla eksperymentów RAG wykorzystywano reprezentacje dokumentów o wymiarze `768`.

## 6.3. Środowisko programistyczne i biblioteki

Notebooki i skrypty uruchamiano w środowisku Python. Kontenery obliczeniowe bazowały na obrazie `nvidia/cuda:12.8.1-cudnn-runtime-ubuntu22.04`, rozszerzonym o biblioteki potrzebne do pracy z modelami neuronowymi, danymi tabelarycznymi, datasetami Hugging Face i indeksami wektorowymi.

| Komponent | Rola w projekcie |
| --------- | ---------------- |
| Python | główne środowisko wykonawcze notebooków i skryptów |
| NumPy | obliczenia numeryczne i operacje na tablicach |
| pandas | analiza tabelaryczna wyników i statystyk |
| Docker SDK for Python | automatyzacja pracy z kontenerami |
| MinIO Python SDK | zapis i odczyt artefaktów z magazynu obiektowego |
| PyTorch | trening i uruchamianie modeli neuronowych |
| transformers | obsługa modeli DPR, BART i RAG-Sequence |
| datasets | przygotowanie danych w formacie Hugging Face |
| faiss-cpu | indeksowanie i wyszukiwanie wektorowe |
| sentencepiece | tokenizacja modeli generatywnych |
| accelerate | uruchamianie treningu modeli w środowisku GPU |
| safetensors | bezpieczny zapis wag modeli |

W eksperymentach wykorzystywano następujące modele i klasy bibliotek:

| Element | Wartość |
| ------- | ------- |
| DPR context encoder | `facebook/dpr-ctx_encoder-single-nq-base` |
| DPR question encoder | `facebook/dpr-question_encoder-single-nq-base` |
| Generator | `facebook/bart-base` |
| Bazowy retriever RAG | `facebook/rag-sequence-nq` |
| Klasa modelu | `transformers.RagSequenceForGeneration` |
| Klasa retrievera | `transformers.RagRetriever` |

## 6.4. Zarządzanie danymi

Dane eksperymentalne przechowywano w postaci paczek datasetowych. Najważniejszą paczką dla badań RAG był zestaw `dataset_ks_100MB__tasks_3pct`, zawierający pliki `passages.jsonl`, `train.jsonl`, `dev.jsonl`, `test.jsonl` oraz `statistics.json`.

Plik `passages.jsonl` pełnił funkcję Knowledge Store. Zawierał około **100 MiB** danych, **148102 pasaże** pochodzące z **31441 artykułów** oraz około **3,22%** artykułów docelowych powiązanych z pytaniami. Do splitów zadania zapisywano wyłącznie pytania, dla których co najmniej jeden dokument gold znajdował się w przygotowanym Knowledge Store.

| Split | Liczba pytań |
| ----- | ------------ |
| train | 2432 |
| dev | 669 |
| test | 439 |

Dla komponentu wyszukiwania przygotowywano osobne artefakty: dane w formacie wymaganym przez bibliotekę Hugging Face, reprezentacje dokumentów oraz indeks FAISS. Artefakty te były zapisywane w MinIO, aby można było ponownie wykorzystać je w kolejnych uruchomieniach bez przebudowy całego zasobu.

## 6.5. Konteneryzacja i reprodukowalność

Eksperymenty uruchamiano w kontenerach Docker. Dla poszczególnych etapów przygotowywano osobne obrazy, między innymi do budowy retrievera i do eksperymentów RAG-Sequence. Obrazy były tagowane i publikowane w zewnętrznym rejestrze, co umożliwiało uruchamianie tego samego kodu na zdalnych instancjach GPU.

Reprodukowanie eksperymentów wspierały następujące mechanizmy:

1. stały seed eksperymentalny równy **42**;
2. zapis konfiguracji do plików JSON;
3. przechowywanie planów eksperymentów, wyników i raportów w artefaktach;
4. użycie niezmiennego Knowledge Store w porównywanych konfiguracjach;
5. zamrożenie indeksu FAISS i embeddingów dokumentów;
6. zapisywanie logów, statusów i raportów w MinIO;
7. wersjonowanie obrazów Docker przez unikalne tagi i skróty kodu;
8. stosowanie osobnych prefiksów MinIO dla wejść i wyjść każdego etapu.

W przypadku RAG-Sequence kluczowe było oddzielenie pamięci nieparametrycznej od trenowanych parametrów modelu. Indeks FAISS, embeddingi dokumentów oraz reprezentacje przygotowane przez DPR context encoder tworzono raz, a następnie wykorzystywano bez zmian w porównywanych konfiguracjach. Dzięki temu zmiany wyników można było wiązać przede wszystkim z parametrami treningu, takimi jak liczba epok, `n_docs` lub learning rate, a nie z przebudową Knowledge Store albo zmianą indeksu retrievera.

# 7. Badania eksperymentalne

## 7.1. Konfiguracja eksperymentów

Część eksperymentalną podzielono na trzy badania. Pierwsze dotyczyło porównania klasycznego wyszukiwania leksykalnego BM25 z wyszukiwaniem gęstym DPR. Drugie obejmowało analizę stabilizacji treningu modelu RAG-Sequence. Trzecie służyło porównaniu prostszego potoku DPR + BART z modelem RAG-Sequence. Wszystkie badania dotyczyły zadania open-domain question answering, w którym system otrzymuje pytanie i odpowiada na nie na podstawie zewnętrznego zasobu tekstowego.

Wspólnym założeniem eksperymentów była kontrola źródła wiedzy. Modele nie były porównywane na dowolnie zmienianych korpusach, lecz na przygotowanych wcześniej wariantach Knowledge Store. W badaniu pierwszym użyto mniejszych, zagnieżdżonych wariantów KS oznaczonych jako `1/n KS`, natomiast w badaniach drugim i trzecim podstawowym zestawem był `dataset_ks_100MB__tasks_3pct`. We wszystkich eksperymentach stosowano seed równy `42`, a wyniki zapisywano jako artefakty umożliwiające późniejszą analizę.

| Obszar | Badanie 1 | Badanie 2 | Badanie 3 |
| ------ | --------- | --------- | --------- |
| Główny cel | porównanie BM25 i DPR | stabilizacja treningu RAG-Sequence | porównanie DPR + BART i RAG-Sequence |
| Typ zadania | retrieval | retrieval + generacja | retrieval + generacja |
| Główny zbiór | warianty `1/64`, `1/512`, `1/4096` | `dataset_ks_100MB__tasks_3pct` | `dataset_ks_100MB__tasks_3pct` |
| Split podstawowy | `train` | `train` do treningu, `dev` do ewaluacji | `train` do treningu, `dev`/`test` do ewaluacji |
| Środowisko | CPU / środowisko lokalne | GPU / kontener Docker | GPU / kontener Docker |
| Główne modele | BM25, DPR | RAG-Sequence | DPR + BART, RAG-Sequence |

Badanie pierwsze koncentrowało się na retrievalu. BM25 pełnił funkcję metody bazowej opartej na dopasowaniu słów i indeksie odwróconym. Parametry BM25 ustawiono na `k1 = 0.9` oraz `b = 0.4`. Dla DPR wykorzystano modele `facebook/dpr-ctx_encoder-single-nq-base` i `facebook/dpr-question_encoder-single-nq-base`, reprezentacje o wymiarze `768` oraz indeks FAISS `IndexFlatIP`. Budowa indeksu DPR w tym badaniu była wykonywana na CPU, co miało znaczenie przy interpretacji kosztu czasowego.

W badaniach drugim i trzecim korzystano z konfiguracji GPU opisanej w rozdziale 6. Dla RAG-Sequence stałymi elementami były: `facebook/dpr-ctx_encoder-single-nq-base`, `facebook/dpr-question_encoder-single-nq-base`, `facebook/bart-base`, `facebook/rag-sequence-nq`, `transformers.RagSequenceForGeneration` oraz `transformers.RagRetriever`. Indeks FAISS, embeddingi dokumentów i reprezentacje przygotowane przez DPR context encoder traktowano jako stałą pamięć nieparametryczną. Dzięki temu porównania dotyczyły głównie parametrów treningu i generacji, a nie różnic wynikających z przebudowy indeksu.

W badaniu stabilizacji treningu RAG-Sequence przyjęto konfigurację bazową `epochs = 1`, `n_docs = 10` oraz `learning_rate = 3e-5`. Plan badania zakładał sekwencyjne testowanie trzech grup parametrów:

| Hipoteza | Badany parametr | Wartości planowane |
| -------- | --------------- | ------------------ |
| H1 | liczba epok | `1`, `2`, `3`, `5`, `8` |
| H2 | liczba dokumentów `n_docs` | `5`, `10`, `20`, `50`, `100` |
| H3 | learning rate | `5e-6`, `1e-5`, `2e-5`, `3e-5`, `5e-5` |

Plan miał charakter sekwencyjny, a nie pełnej siatki wszystkich kombinacji. Po analizie danej grupy parametrów wybierano wartość stabilną lub kosztowo uzasadnioną i dopiero na niej opierano kolejne kroki. Ograniczało to koszt obliczeniowy, ponieważ pełna siatka `epochs × n_docs × learning_rate` wymagałaby znacznie większej liczby uruchomień treningu.

Dla treningu RAG-Sequence przyjęto ustawienia wspólne: batch size na urządzenie równy `1`, akumulację gradientu równą `8`, `warmup_ratio = 0.06`, `weight_decay = 0.01`, `max_grad_norm = 1.0`, obliczenia w trybie `bf16`, maksymalną długość pytania `128`, maksymalną długość pasażu `256` oraz maksymalną długość połączonego wejścia `512`. Podczas generacji stosowano `max_new_tokens = 32`, `num_beams = 4` i `no_repeat_ngram_size = 3`.

W badaniu trzecim porównano dwa sposoby wykorzystania pobranego kontekstu. W potoku DPR + BART najpierw pobierano konteksty, następnie łączono je z pytaniem i przekazywano do modelu generatywnego BART. W RAG-Sequence dokumenty zwrócone przez retriever były traktowane jako zmienna ukryta modelu, a generator marginalizował predykcje względem dokumentów. Porównanie miało sprawdzić, czy architektura RAG daje przewagę nad prostszym schematem sklejania pytania z kontekstem.

## 7.2. Przygotowanie danych i Knowledge Store

Punktem wyjścia był zasób KILT oraz zadanie Natural Questions w wariancie zgodnym z formatem KILT. Dane sprowadzono do reprezentacji JSONL, w której każda linia odpowiada jednemu rekordowi. W przypadku Knowledge Store rekord reprezentował pasaż tekstowy, a w przypadku splitów zadania — pytanie wraz z listą dopuszczalnych odpowiedzi i dokumentami gold wskazanymi w polu provenance.

Przygotowanie danych przebiegało etapowo. Najpierw oczyszczono źródłowy plik `kilt_knowledgesource.jsonl`: identyfikatory `wikipedia_id`, tytuły i teksty sprowadzono do spójnej postaci tekstowej, usunięto nadmiarowe białe znaki i pominięto rekordy bez treści. Następnie z oczyszczonego zasobu utworzono plik `psgs_w100.jsonl`, dzieląc artykuły na fragmenty po 100 słów i pomijając fragmenty krótsze niż 20 słów. W wyniku tej operacji uzyskano `28156179` pasaży pochodzących z `5727483` artykułów, przy średniej długości około `92,34` słowa na pasaż.

Kolejnym krokiem było przygotowanie splitów zadania. Z danych treningowych usunięto pytania bez provenance, ponieważ nie dało się dla nich jednoznacznie określić dokumentów gold. Ze źródłowego treningu wydzielono również split testowy o tej samej liczbie pytań co split dev. Po tej operacji dostępne były trzy splity wejściowe:

| Split wejściowy | Liczba pytań | Liczba rekordów provenance | Liczba unikalnych gold `wikipedia_id` |
| --------------- | ------------ | -------------------------- | ------------------------------------- |
| `train` | 74108 | 142501 | 36298 |
| `dev` | 2837 | 13554 | 4274 |
| `test` | 2837 | 5401 | 2614 |

Na tej podstawie budowano paczki datasetowe. Generator paczki przyjmował dwa parametry: docelowy rozmiar Knowledge Store oraz procentowy udział artykułów docelowych wśród wszystkich artykułów KS. Artykuł docelowy oznaczał artykuł występujący jako gold provenance dla co najmniej jednego pytania. Dobór prowadzono na poziomie całych artykułów, aby nie rozdzielać fragmentów tego samego hasła Wikipedii pomiędzy różne warianty korpusu.

Najważniejsza paczka użyta w badaniach RAG miała nazwę `dataset_ks_100MB__tasks_3pct`. Oznaczenie to należy czytać jako paczkę z Knowledge Store o docelowym rozmiarze około 100 MiB, w której około 3% artykułów stanowią artykuły docelowe powiązane z pytaniami. Rzeczywisty udział artykułów docelowych wyniósł `3,22%`, ponieważ dobór odbywał się na całych artykułach i musiał jednocześnie spełnić ograniczenie rozmiaru pliku.

| Właściwość paczki `dataset_ks_100MB__tasks_3pct` | Wartość |
| ----------------------------------------------- | ------- |
| Rozmiar `passages.jsonl` | `104857541` B, około 100 MiB |
| Liczba pasaży | `148102` |
| Liczba artykułów w KS | `31441` |
| Liczba artykułów docelowych | `1013` |
| Liczba artykułów tła | `30428` |
| Rzeczywisty udział artykułów docelowych | `3,22%` |
| Seed doboru | `42` |

Relacja pomiędzy splitami a Knowledge Store była kontrolowana przez warunek odpowiedzialności pytania. Do końcowych splitów paczki trafiały wyłącznie pytania, dla których co najmniej jeden gold `wikipedia_id` znajdował się w wybranym KS. Oznacza to, że każde pytanie miało przynajmniej jeden dokument referencyjny obecny w pamięci nieparametrycznej systemu. Nie oznaczało to jednak, że retriever musiał ten dokument znaleźć — ten aspekt był przedmiotem ewaluacji.

| Split w paczce | Liczba pytań | Pokrycie gold w KS |
| -------------- | ------------ | ------------------ |
| `train` | 2432 | 100% |
| `dev` | 669 | 100% |
| `test` | 439 | 100% |

W badaniach stosowano dwa sposoby zapisu rozmiaru Knowledge Store. Notacja `1/n KS`, używana głównie w badaniu BM25 i DPR, oznaczała zagnieżdżony wariant korpusu odpowiadający ułamkowi większej puli danych. Jest ona wygodna przy analizie skalowania indeksów, ponieważ bezpośrednio pokazuje relację wariantu do punktu odniesienia.

| Notacja `1/n KS` | Udział względem pełnej puli | Rozmiar pliku pasaży w badaniu 1 |
| ---------------- | --------------------------- | -------------------------------- |
| `1/64 KS` | około `1,56%` | `469 MB` |
| `1/512 KS` | około `0,20%` | `58 MB` |
| `1/4096 KS` | około `0,024%` | `6,9 MB` |

Notacja `NMB__tasks_Mpct`, stosowana w paczkach datasetowych dla RAG, opisuje natomiast dwa praktyczne parametry konstrukcji paczki: docelowy rozmiar pliku `passages.jsonl` oraz planowany udział artykułów docelowych w KS. Jest bardziej czytelna w eksperymentach generatywnych, ponieważ informuje jednocześnie o wielkości pamięci nieparametrycznej i o gęstości pytań możliwych do obsłużenia w danym zasobie.

## 7.3. Metryki ewaluacyjne i zasady pomiaru kosztu

Ewaluację podzielono na ocenę jakości wyszukiwania oraz ocenę jakości odpowiedzi generowanej przez model. Taki podział był konieczny, ponieważ w systemach RAG końcowy wynik zależy zarówno od retrievera, jak i od generatora. Samo odnalezienie dokumentu gold nie gwarantuje poprawnej odpowiedzi, ale bez odpowiedniego dokumentu generator zwykle nie otrzymuje wystarczającego materiału dowodowego.

W ocenie retrievalu sprawdzano, czy wśród zwróconych wyników znajduje się dokument zgodny z gold provenance. Podstawowe metryki były następujące:

| Metryka | Sposób obliczania | Interpretacja |
| ------- | ----------------- | ------------- |
| `Precision@1` / `P@1` | liczba pytań, dla których pierwszy wynik jest trafny, podzielona przez liczbę pytań | skuteczność najlepszego wyniku retrievera |
| `Recall@k` / `Hit@k` | liczba pytań, dla których co najmniej jeden dokument gold znajduje się w top `k`, podzielona przez liczbę pytań | szansa, że generator otrzyma użyteczny kontekst |
| `R-Precision` | liczba trafnych dokumentów w pierwszych `R` wynikach podzielona przez `R`, gdzie `R` to liczba dokumentów gold dla pytania | jakość rankingu przy zmiennej liczbie dokumentów referencyjnych |

Dla `Precision@1` pojedyncze pytanie dawało wynik `1`, jeżeli pierwszy zwrócony dokument lub pasaż był zgodny z jednym z dokumentów gold, oraz `0` w przeciwnym przypadku. Wartość końcową liczono jako średnią po wszystkich pytaniach:

`P@1 = liczba_trafień_top1 / liczba_pytań`

Dla `Recall@k` sprawdzano, czy co najmniej jeden dokument gold pojawił się wśród pierwszych `k` wyników:

`Recall@k = liczba_pytań_z_co_najmniej_jednym_gold_w_top_k / liczba_pytań`

Metryka ta była szczególnie istotna w badaniach RAG, ponieważ określała, czy do generatora trafił potencjalnie wystarczający materiał dowodowy. W analizach wykorzystywano między innymi progi `@1`, `@20` i `@100`.

Jakość generacji oceniano przez porównanie odpowiedzi modelu z listą dopuszczalnych odpowiedzi referencyjnych. Przed porównaniem odpowiedzi normalizowano, między innymi przez ujednolicenie wielkości liter i uproszczenie białych znaków. Jeżeli pytanie miało więcej niż jedną odpowiedź gold, wynik liczono względem najlepiej dopasowanej referencji.

| Metryka | Sposób obliczania | Interpretacja |
| ------- | ----------------- | ------------- |
| `Exact Match` / `EM` | udział pytań, dla których znormalizowana predykcja jest identyczna z jedną z odpowiedzi gold | rygorystyczna poprawność odpowiedzi |
| `Accuracy` | udział predykcji uznanych za poprawne w formacie ewaluacji KILT | ogólna poprawność odpowiedzi tekstowej |
| `F1` | harmoniczna średnia precyzji i recall liczonych na tokenach odpowiedzi | częściowe dopasowanie odpowiedzi |
| `ROUGE-L` | miara oparta na najdłuższym wspólnym podciągu predykcji i odpowiedzi referencyjnej | podobieństwo sekwencyjne odpowiedzi |
| `eval_loss` | średnia strata modelu na zbiorze ewaluacyjnym | jakość modelu w trakcie treningu |

Dla tokenowego `F1` najpierw liczono precyzję i recall:

`Precision = liczba_wspólnych_tokenów / liczba_tokenów_predykcji`

`Recall = liczba_wspólnych_tokenów / liczba_tokenów_odpowiedzi_gold`

Następnie obliczano:

`F1 = 2 * Precision * Recall / (Precision + Recall)`

Jeżeli nie było wspólnych tokenów albo jedna ze stron była pusta, wynik danego dopasowania wynosił `0`. Przy wielu odpowiedziach referencyjnych przyjmowano najlepszy wynik względem dostępnych wariantów gold.

Koszt eksperymentów mierzono oddzielnie od jakości. W badaniu retrievalu obejmował on głównie czas budowy indeksu, rozmiar indeksu i rozmiar przeszukiwanego korpusu. W badaniach RAG uwzględniano czas treningu, czas inferencji, liczbę kroków treningowych, liczbę epok, wartość `n_docs`, szczytowe użycie pamięci GPU oraz rozmiar artefaktów. Koszt finansowy instancji nie był główną metryką porównawczą, ponieważ zależy od chwilowej oferty platformy, a nie tylko od właściwości metody.

| Typ kosztu | Przykładowe pola pomiarowe | Znaczenie |
| ---------- | -------------------------- | --------- |
| Koszt indeksowania | czas budowy indeksu, rozmiar indeksu, liczba pasaży | ocena przygotowania retrievera |
| Koszt treningu | `training_time_s`, `train_steps`, `epochs`, użycie GPU | ocena nakładu potrzebnego do dostrojenia modelu |
| Koszt inferencji | `inference_time_s`, `n_docs`, liczba predykcji | ocena kosztu generowania odpowiedzi |
| Koszt przechowywania | rozmiar korpusu, indeksu i artefaktów | ocena wymagań dyskowych |

Porównywano tylko konfiguracje uruchamiane na tym samym zbiorze danych i przy tej samej pamięci nieparametrycznej. Czas treningu oraz czas inferencji interpretowano oddzielnie, ponieważ zwiększenie liczby epok wpływa głównie na trening, a zwiększenie `n_docs` może silnie wpływać na inferencję i zużycie pamięci. Za korzystniejszą uznawano konfigurację, w której dalszy wzrost kosztu nie przynosił istotnej poprawy jakości.

## 7.4. Badanie 1: Porównanie efektywności BM25 i DPR

Celem pierwszego badania było empiryczne porównanie dwóch metod wyszukiwania pasaży wykorzystywanych w open-domain question answering: klasycznego retrievera leksykalnego **BM25** oraz retrievera gęstego **DPR**. Badanie miało rozstrzygnąć, który retriever należy traktować jako silniejszy komponent wejściowy dla kolejnych etapów pracy, zwłaszcza dla modeli generujących odpowiedzi na podstawie pobranego kontekstu.

BM25 potraktowano jako metodę bazową reprezentującą rzadkie dopasowanie terminów między pytaniem i dokumentem. DPR potraktowano jako metodę neuronową, w której pytania i pasaże są kodowane do przestrzeni wektorowej, a ranking wynika z podobieństwa reprezentacji. Porównanie obejmowało więc dwie rodziny metod: dopasowanie leksykalne i dopasowanie semantyczne.

**Hipoteza badawcza H1** brzmiała następująco: DPR osiąga wyższą trafność pierwszego zwróconego pasażu niż BM25, ale wymaga większego kosztu przygotowania indeksu i większej przestrzeni dyskowej.

W badaniu przyjęto cztery pytania badawcze:

1. Która metoda osiąga wyższe `precision@1` dla tych samych pytań i tego samego Knowledge Store?
2. Czy przewaga DPR nad BM25 utrzymuje się dla różnych rozmiarów Knowledge Store?
3. Jak duża jest różnica kosztu między BM25 i DPR mierzona rozmiarem indeksu oraz czasem jego budowy?
4. Czy wzrost jakości DPR uzasadnia użycie go w dalszych eksperymentach mimo większego kosztu?

Eksperyment przeprowadzono na wariantach Knowledge Store oznaczonych jako `1/64`, `1/512` i `1/4096`. Notacja ta oznacza ułamkową część pełnego zasobu, a nie rozmiar w megabajtach. Wariant `1/64` odpowiadał największemu badanemu podzbiorowi, natomiast `1/4096` najmniejszemu.

| Wariant KS | Strony w KS | Pasaże | Train/dev/test | Rozmiar pasaży |
|---:|---:|---:|---:|---:|
| 1/64 | 92 243 | 387 527 | 998 / 125 / 125 | 492.2 MB |
| 1/512 | 11 531 | 47 728 | 125 / 16 / 16 | 60.5 MB |
| 1/4096 | 1 442 | 5 722 | 16 / 2 / 2 | 7.2 MB |

Dla każdego wariantu przygotowano spójny zestaw plików: pasaże Knowledge Store, podział pytań na `train`, `dev` i `test`, indeks BM25 oraz indeks DPR. Splity zawierały wyłącznie pytania, dla których co najmniej jeden dokument gold znajdował się w danym wariancie KS. Dzięki temu wynik retrievalu nie był obniżany przez pytania nieodpowiadalne w przygotowanym zasobie.

Plan realizacji badania obejmował przygotowanie zagnieżdżonych wariantów Knowledge Store przy seedzie `42`, zbudowanie indeksów BM25 i DPR, uruchomienie obu metod na tych samych pytaniach oraz zestawienie jakości z kosztem budowy i przechowywania indeksów. Dla BM25 zastosowano parametry `k1=0.9` oraz `b=0.4`. Dla obu metod zachowano limity `K_PAGES=100` i `K_PASSAGES=1000`. W przypadku DPR pasaże kodowano modelem `facebook/dpr-ctx_encoder-single-nq-base`, pytania modelem `facebook/dpr-question_encoder-single-nq-base`, a indeks FAISS oparto na iloczynie skalarnym reprezentacji.

Właściwe porównanie jakości wykonano na splicie `train`, ponieważ dla niego dostępne były kompletne artefakty metryczne w paczce wynikowej badania. Splity `dev` i `test` zostały przygotowane analogicznie, ale w tym raporcie pełnią przede wszystkim funkcję potwierdzenia poprawności konstrukcji wariantów danych.

## 7.5. Badanie 2: Stabilizacja treningu RAG-Sequence

Celem drugiego badania było sprawdzenie, w jakim stopniu zwiększanie kosztu treningu RAG-Sequence przekłada się na poprawę jakości odpowiedzi. Badanie koncentrowało się na stabilizacji modelu, czyli na wskazaniu momentu, w którym dalsze zwiększanie parametrów treningowych przestaje dawać proporcjonalną poprawę wyników.

Hipoteza badawcza zakładała, że po osiągnięciu określonego punktu zwiększanie liczby epok, liczby dokumentów `n_docs` albo zmiana learning rate nie poprawia już istotnie jakości, natomiast nadal zwiększa koszt obliczeniowy. Z tego powodu plan badania miał charakter sekwencyjny. Najpierw analizowano wpływ liczby epok przy stałych pozostałych ustawieniach, a dopiero następnie planowano rozszerzenie eksperymentu na `n_docs` i learning rate.

Badanie przeprowadzano na paczce `dataset_ks_100MB__tasks_3pct`, przy stałym Knowledge Store, stałym indeksie FAISS i niezmienionych embeddingach dokumentów. Trening obejmował parametry DPR question encodera oraz generatora BART, natomiast pamięć nieparametryczna modelu pozostawała zamrożona. Dzięki temu obserwowane zmiany można było wiązać z konfiguracją treningu, a nie z różnicami w zasobie wiedzy.

Raport z tego badania powinien zestawiać metryki jakości, czas treningu, liczbę kroków, użycie GPU oraz rozmiar artefaktów. Szczególnie istotne jest porównanie przyrostu jakości z dodatkowym kosztem, ponieważ głównym celem badania nie jest wskazanie największej możliwej konfiguracji, lecz konfiguracji uzasadnionej kosztowo.

## 7.6. Badanie 3: Porównanie DPR + BART z RAG-Sequence

Celem trzeciego badania było porównanie dwóch podejść do generowania odpowiedzi po etapie wyszukiwania dokumentów. Pierwszym był prostszy potok **DPR + BART**, w którym retriever pobierał konteksty, a następnie pytanie i kontekst były przekazywane do modelu generatywnego. Drugim był **RAG-Sequence**, w którym pobrane dokumenty stanowiły zmienną ukrytą modelu, a predykcja była marginalizowana względem dokumentów zwróconych przez retriever.

Hipoteza badawcza zakładała, że RAG-Sequence może lepiej wykorzystywać dokumenty zwracane przez retriever, ponieważ mechanizm generacji jest bezpośrednio powiązany z rozkładem po dokumentach. Jednocześnie prostszy wariant DPR + BART był istotnym punktem odniesienia, ponieważ pozwalał sprawdzić, czy bardziej złożona architektura RAG daje praktyczną przewagę nad prostym sklejaniem pytania z kontekstem.

Badanie należało przeprowadzić na tym samym zbiorze danych i tej samej pamięci nieparametrycznej co badanie drugie. Wspólne warunki obejmowały `dataset_ks_100MB__tasks_3pct`, stały seed, ten sam retriever, ten sam Knowledge Store i tę samą procedurę ewaluacji. Porównanie powinno obejmować zarówno jakość odpowiedzi, jak i koszt treningu oraz inferencji.

## 7.7. Przebieg eksperymentów

Eksperymenty realizowano etapowo, zaczynając od przygotowania danych i retrievalu, a następnie przechodząc do konfiguracji generatywnych. Taka kolejność była istotna, ponieważ jakość modeli RAG zależy od poprawności wcześniejszych etapów: konstrukcji Knowledge Store, pokrycia dokumentów gold, budowy indeksów i jakości retrievera.

Pierwsze badanie pełniło funkcję diagnostyczną i porównawczą. Pozwoliło ocenić, czy w dalszych eksperymentach warto korzystać z retrievera gęstego DPR mimo jego większego kosztu. Badanie drugie skupiało się na stabilności treningu RAG-Sequence i relacji jakości do kosztu. Badanie trzecie miało natomiast pokazać, czy pełna architektura RAG-Sequence daje przewagę nad prostszym potokiem DPR + BART.

Wspólnym ograniczeniem eksperymentów był koszt obliczeniowy. Z tego powodu nie wszystkie potencjalne kombinacje parametrów były badane w pełnej siatce. Zamiast tego przyjęto podejście sekwencyjne: najpierw oceniano najważniejszy czynnik, a dopiero po jego analizie rozważano rozszerzenie badań. Takie rozwiązanie zmniejszało koszt, a jednocześnie pozwalało zachować kontrolę nad interpretacją wyników.

---

# 8. Analiza wyników badań

## 8.1. Badanie 1: Wyniki

Podstawową metryką jakości w pierwszym badaniu było `precision@1`. Metryka ta informuje, czy pierwszy zwrócony pasaż jest zgodny z dokumentem gold powiązanym z pytaniem. W kontekście modeli generatywnych jest to szczególnie istotne, ponieważ pierwszy lub kilka pierwszych pobranych fragmentów najczęściej stanowi bezpośredni kontekst wejściowy dla generatora.

| Wariant KS | Liczba pytań train | BM25 precision@1 | BM25 top-1 trafienia | DPR precision@1 | DPR top-1 trafienia | Różnica DPR−BM25 |
|---:|---:|---:|---:|---:|---:|---:|
| 1/64 | 998 | 0,7044 | 703/998 | 0,9449 | 943/998 | +24,05 p.p. |
| 1/512 | 125 | 0,8640 | 108/125 | 0,9920 | 124/125 | +12,80 p.p. |
| 1/4096 | 16 | 0,8125 | 13/16 | 1,0000 | 16/16 | +18,75 p.p. |

DPR uzyskał wyższy wynik `precision@1` we wszystkich trzech wariantach Knowledge Store. Największa bezwzględna różnica wystąpiła dla wariantu `1/64`, gdzie DPR osiągnął `0,9449`, a BM25 `0,7044`. Oznacza to przewagę DPR o **24,05 punktu procentowego** i 240 dodatkowych trafień top-1 na 998 pytaniach. Dla wariantu `1/512` przewaga wyniosła **12,80 punktu procentowego**, a dla wariantu `1/4096` **18,75 punktu procentowego**.

![Rysunek 8.1. Porównanie BM25 i DPR pod względem precision@1 dla trzech wariantów Knowledge Store.](lab1_bm25_vs_dpr_trafnosc_top1.png)

Drugim wymiarem porównania był koszt przygotowania indeksu, rozumiany jako jego rozmiar oraz czas budowy. Dla BM25 rozmiar indeksu odtworzono z informacji `File system outputs` z pomiaru GNU time, natomiast dla DPR wykorzystano rozmiary artefaktów FAISS i metadane budowy indeksu.

| Wariant KS | BM25: rozmiar indeksu | DPR: rozmiar indeksu | DPR/BM25 — rozmiar | BM25: czas budowy | DPR: czas budowy | DPR/BM25 — czas |
|---:|---:|---:|---:|---:|---:|---:|
| 1/64 | 375.5 MB | 1195.6 MB | 3.18× | 00:00:42 | 14:01:07 | 1193× |
| 1/512 | 47.0 MB | 147.3 MB | 3.14× | 00:00:08 | 01:44:20 | 825× |
| 1/4096 | 5.9 MB | 17.7 MB | 3.01× | 00:00:03 | 00:12:31 | 263× |

W każdym wariancie indeks DPR był około trzykrotnie większy od indeksu BM25. Jeszcze większa była różnica czasu budowy. Dla wariantu `1/64` przygotowanie indeksu BM25 trwało około 42 sekund, natomiast przygotowanie indeksu DPR około 14 godzin. W mniejszych wariantach bezwzględny czas DPR spadał, ale nadal pozostawał o rzędy wielkości wyższy niż czas BM25.

![Rysunek 8.2. Porównanie rozmiaru indeksów BM25 i DPR dla trzech wariantów Knowledge Store.](lab1_bm25_vs_dpr_rozmiar_indeksu.png)

Wyniki pokazują wyraźny kompromis między jakością a kosztem. DPR był jednoznacznie lepszy jakościowo, ale wymagał większych zasobów obliczeniowych i dyskowych. BM25 pozostał metodą bardzo szybką i lekką, lecz w najważniejszym wariancie `1/64` tracił do DPR prawie jedną czwartą punktów `precision@1`.

## 8.2. Badanie 1: Analiza

Wyniki potwierdzają hipotezę H1 w badanym ustawieniu eksperymentalnym. DPR osiągnął wyższe `precision@1` niż BM25 dla każdego wariantu Knowledge Store, a jednocześnie wymagał większego indeksu i znacznie dłuższego procesu przygotowania. Przewaga DPR nie wynikała więc z niższego kosztu, lecz z wyższej jakości rankingu.

Najbardziej miarodajny jest wariant `1/64`, ponieważ obejmował największą liczbę pytań ewaluacyjnych: 998 przykładów ze splitu `train`. W tym ustawieniu BM25 poprawnie wskazał pierwszy pasaż dla 703 pytań, a DPR dla 943 pytań. Różnica 240 trafień jest istotna praktycznie, ponieważ w systemie generatywnym błędny pierwszy kontekst może prowadzić do odpowiedzi niepopartej właściwym dowodem. Z tego punktu widzenia przewaga DPR zwiększa szansę, że generator otrzyma informację potrzebną do udzielenia odpowiedzi.

Warianty `1/512` i `1/4096` należy interpretować ostrożniej, ponieważ zawierały znacznie mniej pytań. Wynik DPR równy `1,0000` dla wariantu `1/4096` nie oznacza, że metoda jest bezbłędna w sensie ogólnym, lecz że poprawnie obsłużyła wszystkie 16 pytań dostępnych w tym konkretnym splicie. Mimo tego mniejsze warianty są przydatne analitycznie, ponieważ pokazują, że przewaga DPR nie była jednorazowym efektem ograniczonym do jednego rozmiaru Knowledge Store.

Zachowanie BM25 było mniej stabilne. Dla `1/64` metoda osiągnęła `0,7044`, dla `1/512` wzrosła do `0,8640`, a dla `1/4096` spadła do `0,8125`. Taki przebieg można interpretować jako efekt dwóch czynników. Z jednej strony mniejszy Knowledge Store zawiera mniej dystraktorów, co może ułatwiać ranking. Z drugiej strony bardzo małe warianty obejmują niewiele pytań, dlatego pojedyncze błędy silniej wpływają na wynik końcowy. DPR był na te zmiany mniej wrażliwy i dla wszystkich wariantów pozostawał blisko maksimum.

Różnica jakości wynika z charakteru obu metod. BM25 premiuje dopasowanie terminów, dlatego dobrze działa wtedy, gdy pytanie i pasaż używają podobnych słów. W zadaniu Natural Questions pytania są jednak naturalnymi zapytaniami użytkowników, a fragmenty Wikipedii mogą wyrażać tę samą informację innym słownictwem. DPR ma w takim przypadku przewagę, ponieważ dopasowuje pytania i pasaże w przestrzeni reprezentacji gęstych. Pozwala to odnajdywać fragmenty semantycznie powiązane z pytaniem nawet wtedy, gdy zgodność leksykalna nie jest pełna.

Koszt DPR był bardzo wysoki. Rozmiar indeksu był około `3,0–3,2×` większy od indeksu BM25, natomiast czas budowy od około `263×` do około `1193×` dłuższy. Największa różnica wystąpiła dla wariantu `1/64`, gdzie przygotowanie DPR trwało ponad 14 godzin. W praktyce oznacza to, że DPR jest uzasadniony wtedy, gdy koszt budowy indeksu można ponieść jednorazowo i amortyzować w wielu eksperymentach. BM25 pozostaje natomiast użyteczny jako szybki baseline, narzędzie diagnostyczne oraz metoda do taniego sprawdzania poprawności pipeline’u.

Wyniki kosztowe uzasadniają również użycie ułamkowych wariantów Knowledge Store. Liniowa ekstrapolacja z wariantu `1/64` sugeruje, że pełny wariant `1/1` wymagałby około 29 GB pliku pasaży, około 71 GB indeksu DPR oraz około 22 GB indeksu BM25. Nawet jeśli taka ekstrapolacja jest tylko przybliżeniem, dobrze pokazuje skalę problemu i uzasadnia prowadzenie pierwszego porównania na mniejszych, kontrolowanych wariantach.

Z perspektywy dalszych badań najważniejszy wniosek jest następujący: **DPR powinien być traktowany jako jakościowo silniejszy retriever dla kolejnych eksperymentów generatywnych**, natomiast **BM25 powinien pozostać punktem odniesienia kosztowego i jakościowym baseline’em**. Jeżeli celem jest maksymalizacja szansy, że model generujący otrzyma poprawny dowód w pierwszych pobranych pasażach, wyniki przemawiają za DPR. Jeżeli celem jest szybkie uruchomienie eksperymentu, kontrola poprawności danych lub tania analiza porównawcza, BM25 jest rozwiązaniem znacznie bardziej ekonomicznym.

Ograniczeniem badania jest to, że pełne porównanie metryczne przedstawiono dla splitu `train`, a nie dla niezależnego splitu testowego. Ponadto mniejsze warianty Knowledge Store zawierały niewielką liczbę pytań, dlatego ich wyniki należy traktować jako pomocnicze względem wariantu `1/64`. Badanie mierzyło jakość retrievalu, a nie końcową jakość odpowiedzi generowanych przez model QA. Mimo tych ograniczeń eksperyment spełnia swoją rolę: pokazuje, że w przygotowanym środowisku DPR daje wyraźnie lepszy ranking pierwszego pasażu niż BM25, ale wymaga znacznie większych nakładów obliczeniowych.

## 8.3. Badanie 2: Wyniki

## 8.4. Badanie 2: Analiza

## 8.5. Badanie 3: Wyniki

## 8.6. Badanie 3: Analiza

## 8.7. Interpretacja rezultatów, ograniczenia i źródła błędów
