# 6. Środowisko i infrastruktura badawcza

W badaniach wykorzystano środowisko hybrydowe, łączące lokalne środowisko deweloperskie z wynajmowanymi instancjami GPU. Lokalna maszyna służyła przede wszystkim do przygotowania danych, budowy paczek eksperymentalnych, generowania konfiguracji, uruchamiania notebooków jupyter oraz zarządzania artefaktami. Obliczeniowo najcięższe etapy, obejmujące budowę indeksów wektorowych, przygotowanie retrievera oraz trening modeli RAG-Sequence, wykonywano w kontenerach uruchamianych na zewnętrznej infrastrukturze GPU. Szczegółowy opis danych i Knowledge Store znajduje się w rozdziale 7.2.

## 6.1. Platforma obliczeniowa

Platforma badawcza składała się z trzech głównych warstw: środowiska lokalnego, zdalnych instancji GPU oraz warstwy przechowywania artefaktów. Środowisko lokalne było wykorzystywane do przygotowania notebooków, generowania planów eksperymentów, walidacji plików wejściowych oraz obsługi narzędzi takich jak Docker, Vast.ai CLI, SSH, `rsync` i klient MinIO. Zdalne instancje GPU były uruchamiane tylko na czas realizacji konkretnych etapów obliczeniowych, a po zakończeniu pracy usuwane.

MinIO pełniło funkcję magazynu obiektowego dla danych wejściowych, konfiguracji, logów i artefaktów wynikowych. Dzięki temu zdalne wykonanie eksperymentu było rozdzielone od lokalnej analizy wyników.

## 6.2. Wykorzystany sprzęt

Lokalne środowisko deweloperskie działało na systemie Linux. Zadania wymagające akceleracji wykonywano na wynajmowanej instancji Vast.ai z kartą **NVIDIA GeForce RTX 5090** i pamięcią **32 GB** VRAM.

Wspólną podstawą programową dla zadań GPU były PyTorch `2.7.0+cu128` oraz CUDA `12.8`.

## 6.3. Środowisko programistyczne i biblioteki

Notebooki uruchamiano w środowisku Python. W kontenerach obliczeniowych stosowano obraz bazowy `nvidia/cuda:12.8.1-cudnn-runtime-ubuntu22.04`, rozszerzony o biblioteki potrzebne do pracy z modelami neuronowymi, danymi i indeksem wektorowym.

| Komponent             | Rola w projekcie                                   |
| --------------------- | -------------------------------------------------- |
| Python                | główne środowisko wykonawcze notebooków i skryptów |
| NumPy                 | obliczenia numeryczne i operacje na tablicach      |
| pandas                | analiza tabelaryczna wyników i statystyk           |
| Docker SDK for Python | automatyzacja pracy z kontenerami                  |
| MinIO Python SDK      | zapis i odczyt artefaktów z magazynu obiektowego   |
| PyTorch               | trening i uruchamianie modeli neuronowych          |
| transformers          | obsługa modeli DPR, BART i RAG-Sequence            |
| datasets              | przygotowanie danych w formacie Hugging Face       |
| faiss-cpu             | indeksowanie i wyszukiwanie wektorowe              |
| sentencepiece         | tokenizacja modeli generatywnych                   |
| accelerate            | uruchamianie treningu modeli w środowisku GPU      |
| safetensors           | bezpieczny zapis wag modeli                        |

Konkretne modele i klasy wykorzystane w poszczególnych badaniach opisano w rozdziale 7.1.

## 6.4. Zarządzanie danymi

Dane eksperymentalne były przechowywane w katalogu projektu w postaci paczek datasetowych. Paczki obejmowały plik `passages.jsonl`, splity `train`, `dev` i `test` oraz plik `statistics.json`.

Szczegółowe parametry paczki `dataset_ks_100MB__tasks_3pct`, liczby pytań w splitach oraz relację pytań do dokumentów gold opisano w rozdziale 7.2. W tym miejscu istotne jest jedynie to, że dane wejściowe i wyniki były zapisywane w ustandaryzowanej strukturze katalogów, co ułatwiało ponowne uruchamianie analiz na tych samych artefaktach.

Dla komponentu wyszukiwania przygotowywano także artefakty pomocnicze, obejmujące dane w formacie wymaganym przez bibliotekę Hugging Face, reprezentacje dokumentów oraz indeksy wyszukiwania.

## 6.5. Konteneryzacja i reprodukowalność

Eksperymenty były uruchamiane w kontenerach Docker. Dla poszczególnych etapów przygotowywano osobne obrazy, między innymi obraz do budowy retrievera oraz obraz do eksperymentów RAG-Sequence. Obrazy były tagowane i publikowane w zewnętrznym rejestrze, co umożliwiało uruchamianie tego samego kodu na zdalnych instancjach GPU.

Reprodukowanie eksperymentów wspierały następujące mechanizmy:

1. zapis konfiguracji do plików JSON;
2. przechowywanie planu eksperymentów, wyników i raportów w artefaktach;
3. niezmienny Knowledge Store dla porównywanych konfiguracji;
4. zamrożony indeks FAISS i embeddingi dokumentów;
5. wersjonowanie obrazów Docker przez unikalne tagi i skróty kodu;
6. użycie osobnych prefiksów dla wejść i wyjść każdego etapu.

W przypadku RAG-Sequence ważnym założeniem reprodukowalności było oddzielenie pamięci nieparametrycznej od trenowanych parametrów modelu. Indeks FAISS, embeddingi dokumentów oraz reprezentacje przygotowane przez DPR context encoder były tworzone raz i następnie używane bez zmian we wszystkich konfiguracjach eksperymentalnych.

# 7. Badania eksperymentalne

## 7.1. Konfiguracja eksperymentów

Część eksperymentalna została podzielona na trzy badania. Pierwsze dotyczyło porównania klasycznego wyszukiwania leksykalnego BM25 z wyszukiwaniem gęstym DPR. Drugie obejmowało analizę stabilizacji treningu modelu RAG-Sequence. Trzecie służyło porównaniu prostszego potoku DPR + BART z modelem RAG-Sequence. Wszystkie badania dotyczyły zadania open-domain question answering, w którym system otrzymuje pytanie i musi wskazać albo wygenerować odpowiedź na podstawie zewnętrznego zasobu tekstowego.

Wspólnym założeniem eksperymentów była kontrola źródła wiedzy. Modele nie były porównywane na dowolnie zmienianych korpusach, lecz na przygotowanych wcześniej wariantach Knowledge Store. W badaniu pierwszym użyto mniejszych, zagnieżdżonych wariantów KS opisanych notacją `1/n KS`, natomiast w badaniach drugiego i trzeciego podstawowym zestawem był `dataset_ks_100MB__tasks_3pct`. We wszystkich przypadkach stosowano stały seed równy `42`, a wyniki były zapisywane w postaci artefaktów umożliwiających późniejszą analizę.

| Obszar | Badanie 1 | Badanie 2 | Badanie 3 |
| ------ | --------- | --------- | --------- |
| Główny cel | porównanie BM25 i DPR | stabilizacja treningu RAG-Sequence | porównanie DPR + BART i RAG-Sequence |
| Typ zadania | retrieval | retrieval + generacja | retrieval + generacja |
| Główny zbiór | warianty `1/64`, `1/512`, `1/4096` | `dataset_ks_100MB__tasks_3pct` | `dataset_ks_100MB__tasks_3pct` |
| Split podstawowy | `train` | `train` do treningu, `dev` do ewaluacji | `train` do treningu, `dev`/`test` do ewaluacji |
| Środowisko | CPU / środowisko lokalne | GPU / kontener Docker | GPU / kontener Docker |
| Główne modele | BM25, DPR | RAG-Sequence | DPR + BART, RAG-Sequence |

W badaniu pierwszym porównano dwie metody wyszukiwania dokumentów: BM25 oraz DPR. Szczegółowy cel, hipotezę, warianty Knowledge Store i parametry retrievalu opisano w rozdziale 7.4.

W badaniach drugiego i trzeciego używano konfiguracji GPU opisanej w rozdziale 6. Dla RAG-Sequence stałymi elementami były: `facebook/dpr-ctx_encoder-single-nq-base`, `facebook/dpr-question_encoder-single-nq-base`, `facebook/bart-base`, `facebook/rag-sequence-nq`, klasa `transformers.RagSequenceForGeneration` oraz `transformers.RagRetriever`. Indeks FAISS, embeddingi dokumentów oraz reprezentacje przygotowane przez DPR context encoder traktowano metodologicznie jako stałą pamięć nieparametryczną, dzięki czemu porównania dotyczyły przede wszystkim parametrów treningu i generacji.

W badaniu stabilizacji treningu RAG-Sequence przyjęto konfigurację bazową `epochs = 1`, `n_docs = 10` oraz `learning_rate = 3e-5`. Plan badania zakładał sekwencyjne testowanie trzech grup parametrów:

| Hipoteza | Badany parametr | Wartości planowane |
| -------- | --------------- | ------------------ |
| H1 | liczba epok | `1`, `2`, `3`, `5`, `8` |
| H2 | liczba dokumentów `n_docs` | `5`, `10`, `20`, `50`, `100` |
| H3 | learning rate | `5e-6`, `1e-5`, `2e-5`, `3e-5`, `5e-5` |

Plan miał charakter sekwencyjny, a nie pełnej siatki wszystkich kombinacji. Oznacza to, że po analizie danej grupy parametrów wybierano wartość stabilną lub kosztowo uzasadnioną i dopiero na niej opierano dalsze kroki. Takie podejście ograniczało koszt obliczeniowy, ponieważ pełna siatka `epochs × n_docs × learning_rate` wymagałaby znacznie większej liczby uruchomień treningu.

Dla treningu RAG-Sequence przyjęto następujące ustawienia wspólne: batch size na urządzenie równy `1`, akumulację gradientu równą `8`, `warmup_ratio = 0.06`, `weight_decay = 0.01`, `max_grad_norm = 1.0`, obliczenia w trybie `bf16`, maksymalną długość pytania `128`, maksymalną długość pasażu `256` oraz maksymalną długość połączonego wejścia `512`. Podczas generacji stosowano `max_new_tokens = 32`, `num_beams = 4` i `no_repeat_ngram_size = 3`.

W przypadku porównania DPR + BART z RAG-Sequence rozróżniono dwa warianty wykorzystania retrieved context. W potoku DPR + BART najpierw pobierano konteksty, następnie łączono je z pytaniem i przekazywano do modelu generatywnego BART. W RAG-Sequence dokumenty pobrane przez retriever były natomiast traktowane jako zmienna ukryta modelu, a generator marginalizował predykcje względem dokumentów zwróconych przez retriever. Porównanie miało więc sprawdzić, czy architektura RAG daje przewagę nad prostszym schematem sklejania pytania z kontekstem.

## 7.2. Przygotowanie danych i Knowledge Store

Punktem wyjścia dla przygotowania danych był zasób KILT oraz zadanie Natural Questions w wariancie zgodnym z formatem KILT. Dane zostały sprowadzone do wspólnej reprezentacji JSONL, w której każda linia odpowiada jednemu rekordowi. Dla Knowledge Store rekord reprezentował pasaż tekstowy, natomiast dla splitów zadania rekord reprezentował pytanie wraz z listą dopuszczalnych odpowiedzi i informacją o dokumentach gold, czyli dokumentach wskazanych w polu provenance.

Przygotowanie danych przebiegało etapowo. Najpierw oczyszczono źródłowy plik `kilt_knowledgesource.jsonl`: identyfikatory `wikipedia_id`, tytuły oraz teksty sprowadzono do spójnej postaci tekstowej, usunięto nadmiarowe białe znaki i pominięto rekordy bez treści. Następnie z oczyszczonego zasobu utworzono plik `psgs_w100.jsonl`, w którym artykuły zostały podzielone na fragmenty po 100 słów. Fragmenty krótsze niż 20 słów były pomijane. W wyniku tej operacji uzyskano `28156179` pasaży pochodzących z `5727483` artykułów, przy średniej długości około `92,34` słowa na pasaż.

Kolejnym krokiem było przygotowanie splitów zadania. Z danych treningowych usunięto pytania bez provenance, ponieważ nie dało się dla nich jednoznacznie określić dokumentów gold. Ze źródłowego treningu wydzielono również split testowy o tej samej liczbie pytań co split dev. Po tej operacji dostępne były trzy splity wejściowe:

| Split wejściowy | Liczba pytań | Liczba rekordów provenance | Liczba unikalnych gold `wikipedia_id` |
| --------------- | ------------ | -------------------------- | ------------------------------------- |
| `train` | 74108 | 142501 | 36298 |
| `dev` | 2837 | 13554 | 4274 |
| `test` | 2837 | 5401 | 2614 |

Na tej podstawie budowano paczki datasetowe. Generator paczki przyjmował dwa główne parametry: docelowy rozmiar Knowledge Store oraz procentowy udział artykułów docelowych wśród wszystkich artykułów KS. Artykuł docelowy oznaczał artykuł występujący jako gold provenance dla co najmniej jednego pytania. Dobór odbywał się na poziomie całych artykułów, a nie pojedynczych pasaży, aby nie rozdzielać fragmentów tego samego hasła Wikipedii pomiędzy różne warianty korpusu.

Najważniejsza paczka użyta w badaniach RAG miała nazwę:

`dataset_ks_100MB__tasks_3pct`

Oznaczenie to należy czytać jako paczkę z Knowledge Store o docelowym rozmiarze około 100 MiB, w której około 3% artykułów w KS stanowią artykuły docelowe powiązane z pytaniami. Rzeczywisty udział artykułów docelowych wyniósł `3,22%`, ponieważ dobór odbywał się na całych artykułach i musiał jednocześnie spełnić ograniczenie rozmiaru pliku.

| Właściwość paczki `dataset_ks_100MB__tasks_3pct` | Wartość |
| ----------------------------------------------- | ------- |
| Rozmiar `passages.jsonl` | `104857541` B, około 100 MiB |
| Liczba pasaży | `148102` |
| Liczba artykułów w KS | `31441` |
| Liczba artykułów docelowych | `1013` |
| Liczba artykułów tła | `30428` |
| Rzeczywisty udział artykułów docelowych | `3,22%` |

Relacja pomiędzy splitami a Knowledge Store była kontrolowana przez warunek odpowiedzialności pytania. Do końcowego splitu paczki zapisywano wyłącznie pytania, dla których co najmniej jeden gold `wikipedia_id` znajdował się w wybranym KS. Oznacza to, że każde pytanie w końcowych splitach miało przynajmniej jeden dokument referencyjny obecny w pamięci nieparametrycznej systemu. Nie oznaczało to natomiast, że retriever musiał ten dokument znaleźć — to było już przedmiotem ewaluacji.

Po zastosowaniu tego filtra końcowe splity paczki wyglądały następująco:

| Split w paczce | Liczba pytań | Pokrycie gold w KS |
| -------------- | ------------ | ------------------ |
| `train` | 2432 | 100% |
| `dev` | 669 | 100% |
| `test` | 439 | 100% |

W badaniach używano dwóch sposobów zapisu rozmiaru Knowledge Store. Pierwszy, `1/n KS`, był stosowany głównie w badaniu BM25 i DPR. Oznaczał zagnieżdżony wariant korpusu odpowiadający ułamkowi większej puli danych. Taka notacja jest wygodna przy analizie skalowania indeksów, ponieważ bezpośrednio pokazuje, ile razy zmniejszono zasób względem punktu odniesienia.

| Notacja `1/n KS` | Udział względem pełnej puli | Rozmiar pliku pasaży w badaniu 1 |
| ---------------- | --------------------------- | -------------------------------- |
| `1/64 KS` | około `1,56%` | `469 MB` |
| `1/512 KS` | około `0,20%` | `58 MB` |
| `1/4096 KS` | około `0,024%` | `6,9 MB` |

Drugi zapis, `NMB__tasks_Mpct`, był stosowany w paczkach datasetowych przygotowanych dla RAG. Przykład `dataset_ks_100MB__tasks_3pct` nie opisuje ułamka całego korpusu, lecz dwa praktyczne parametry konstrukcji paczki: docelowy rozmiar pliku `passages.jsonl` oraz planowany udział artykułów docelowych w KS. Ta notacja jest czytelniejsza w eksperymentach generatywnych, ponieważ informuje jednocześnie o wielkości pamięci nieparametrycznej i o gęstości pytań, które mogą być obsłużone przez dany KS.

Obie notacje opisują więc rozmiar zasobu, ale służą innym celom. `1/n KS` jest wygodne przy porównywaniu kosztu indeksowania i retrievalu, natomiast `NMB__tasks_Mpct` lepiej opisuje kontrolowany dataset do treningu i ewaluacji RAG, gdzie istotne są zarówno rozmiar pamięci, jak i relacja pytań do dokumentów gold.

## 7.3. Metryki ewaluacyjne i zasady pomiaru kosztu

Ewaluację podzielono na dwie części: ocenę jakości wyszukiwania oraz ocenę jakości odpowiedzi generowanej przez model. Taki podział był konieczny, ponieważ w systemach RAG końcowy wynik zależy zarówno od retrievera, jak i od generatora. Dobry generator nie jest w stanie poprawnie odpowiedzieć na pytanie, jeżeli retriever nie dostarczy dokumentu zawierającego potrzebną informację. Z drugiej strony samo odnalezienie dokumentu gold nie gwarantuje jeszcze poprawnej odpowiedzi tekstowej.

W ocenie retrievalu wykorzystywano przede wszystkim trafienie dokumentu gold wśród zwróconych wyników. Dla każdego pytania znany był zbiór dokumentów referencyjnych wynikający z provenance. Retriever zwracał uporządkowaną listę dokumentów lub pasaży, a metryka sprawdzała, czy wśród pierwszych `k` wyników znajduje się co najmniej jeden dokument zgodny z gold provenance.

Podstawowe metryki retrievalu były zdefiniowane następująco:

| Metryka | Sposób obliczania | Interpretacja |
| ------- | ----------------- | ------------- |
| `Precision@1` / `P@1` | liczba pytań, dla których pierwszy wynik jest trafny, podzielona przez liczbę pytań | skuteczność najlepszego wyniku retrievera |
| `Recall@k` / `Hit@k` | liczba pytań, dla których co najmniej jeden dokument gold jest w top `k`, podzielona przez liczbę pytań | szansa, że generator otrzyma użyteczny kontekst |
| `R-Precision` | liczba trafnych dokumentów w pierwszych `R` wynikach podzielona przez `R`, gdzie `R` to liczba dokumentów gold dla pytania | jakość rankingu przy zmiennej liczbie dokumentów referencyjnych |

Dla `Precision@1` stosowano wzór:

`P@1 = liczba_trafień_top1 / liczba_pytań`

W tym przypadku pojedyncze pytanie dawało wynik `1`, jeżeli pierwszy zwrócony dokument lub pasaż był zgodny z jednym z dokumentów gold, oraz `0` w przeciwnym przypadku. Wartość końcowa była średnią po wszystkich pytaniach.

Dla `Recall@k` stosowano wzór:

`Recall@k = liczba_pytań_z_co_najmniej_jednym_gold_w_top_k / liczba_pytań`

Metryka ta była szczególnie ważna w badaniach RAG, ponieważ określała, czy wśród dokumentów przekazywanych do generatora znajduje się potencjalnie wystarczający materiał dowodowy. W analizach wykorzystywano między innymi progi `@1`, `@20` i `@100`.

W ocenie generacji odpowiedzi stosowano metryki porównujące tekst wygenerowany przez model z listą dopuszczalnych odpowiedzi referencyjnych. Przed porównaniem odpowiedzi były normalizowane, między innymi przez ujednolicenie wielkości liter i uproszczenie białych znaków. Jeżeli pytanie miało więcej niż jedną dopuszczalną odpowiedź, wynik liczono względem najlepiej dopasowanej referencji.

| Metryka | Sposób obliczania | Interpretacja |
| ------- | ----------------- | ------------- |
| `Exact Match` / `EM` | udział pytań, dla których znormalizowana predykcja jest identyczna z jedną z odpowiedzi gold | rygorystyczna poprawność odpowiedzi |
| `Accuracy` | udział predykcji uznanych za poprawne w formacie ewaluacji KILT | ogólna poprawność odpowiedzi tekstowej |
| `F1` | harmoniczna średnia precyzji i recall liczonych na tokenach odpowiedzi | częściowe dopasowanie odpowiedzi |
| `ROUGE-L` | miara oparta na najdłuższym wspólnym podciągu predykcji i odpowiedzi referencyjnej | podobieństwo sekwencyjne odpowiedzi |
| `eval_loss` | średnia strata modelu na zbiorze ewaluacyjnym | jakość modelu w trakcie treningu, niezależna od samej metryki tekstowej |

Dla tokenowego `F1` najpierw liczono precyzję i recall na tokenach:

`Precision = liczba_wspólnych_tokenów / liczba_tokenów_predykcji`

`Recall = liczba_wspólnych_tokenów / liczba_tokenów_odpowiedzi_gold`

Następnie obliczano:

`F1 = 2 * Precision * Recall / (Precision + Recall)`

Jeżeli nie było wspólnych tokenów albo jedna ze stron była pusta, wynik dla danego dopasowania wynosił `0`. Przy wielu odpowiedziach referencyjnych przyjmowano najlepszy wynik względem dostępnych wariantów gold.

Koszt eksperymentów mierzono oddzielnie od jakości. W badaniu retrievalu koszt obejmował przede wszystkim czas budowy indeksu, rozmiar indeksu i rozmiar przeszukiwanego korpusu. W badaniach RAG koszt obejmował czas treningu, czas inferencji, liczbę kroków treningowych, liczbę epok, wartość `n_docs`, szczytowe użycie pamięci GPU oraz rozmiar artefaktów wejściowych i wyjściowych. Koszt finansowy instancji nie był traktowany jako główna metryka porównawcza, ponieważ zależy od chwilowej oferty platformy, a nie tylko od właściwości metody.

| Typ kosztu | Przykładowe pola pomiarowe | Znaczenie |
| ---------- | -------------------------- | --------- |
| Koszt indeksowania | czas budowy indeksu, rozmiar indeksu, liczba pasaży | ocena przygotowania retrievera |
| Koszt treningu | `training_time_s`, `train_steps`, `epochs`, użycie GPU | ocena nakładu potrzebnego do dostrojenia modelu |
| Koszt inferencji | `inference_time_s`, `n_docs`, liczba predykcji | ocena kosztu generowania odpowiedzi |
| Koszt przechowywania | rozmiar korpusu, indeksu i artefaktów | ocena wymagań dyskowych |

Pomiary kosztu wykonywano według kilku zasad. Po pierwsze, porównywano tylko konfiguracje uruchamiane na tym samym zbiorze danych i przy tej samej pamięci nieparametrycznej. Po drugie, czas treningu i czas inferencji traktowano oddzielnie, ponieważ zwiększenie liczby epok wpływa głównie na trening, a zwiększenie `n_docs` może silnie wpływać na inferencję i zużycie pamięci. Po trzecie, w analizie wyników nie oceniano wyłącznie najwyższej jakości, lecz także relację jakości do kosztu. Konfiguracja była uznawana za korzystniejszą, jeżeli dalsze zwiększanie kosztu nie dawało już istotnej poprawy metryk jakościowych.

## 7.4. Badanie 1: Porównanie efektywności BM25 i DPR

Celem pierwszego badania było empiryczne porównanie dwóch metod wyszukiwania pasaży wykorzystywanych w systemach open-domain question answering: klasycznego retrievera leksykalnego **BM25** oraz retrievera gęstego **DPR**. Badanie pełniło rolę eksperymentu rozstrzygającego, który retriever należy traktować jako silniejszy komponent wejściowy dla kolejnych etapów pracy, w szczególności dla modeli generujących odpowiedzi na podstawie pobranego kontekstu.

BM25 potraktowano jako metodę bazową, ponieważ reprezentuje klasyczne, rzadkie dopasowanie terminów między pytaniem i dokumentem. DPR potraktowano jako metodę neuronową, w której pytania i pasaże są kodowane do przestrzeni wektorowej, a ranking wynika z podobieństwa reprezentacji. Porównanie było więc jednocześnie porównaniem dwóch rodzin metod: dopasowania leksykalnego i dopasowania semantycznego.

**Hipoteza badawcza H1** brzmiała następująco: DPR osiąga wyższą trafność pierwszego zwróconego pasażu niż BM25, ale wymaga większego kosztu przygotowania indeksu i większej przestrzeni dyskowej.

W badaniu przyjęto następujące pytania badawcze:

1. Która metoda osiąga wyższe `precision@1` dla tych samych pytań i tego samego Knowledge Store?
2. Czy przewaga DPR nad BM25 utrzymuje się dla różnych rozmiarów Knowledge Store?
3. Jak duża jest różnica kosztu między BM25 i DPR mierzona rozmiarem indeksu oraz czasem jego budowy?
4. Czy wzrost jakości DPR jest wystarczająco duży, aby uzasadnić używanie go w dalszych eksperymentach mimo większego kosztu?

Eksperyment przeprowadzono na wariantach Knowledge Store `1/64`, `1/512` i `1/4096`, opisanych w rozdziale 7.2. Wariant `1/64` odpowiadał największemu badanemu podzbiorowi, natomiast `1/4096` najmniejszemu.

| Wariant KS | Strony w KS | Pasaże | Train/dev/test | Rozmiar pasaży |
|---:|---:|---:|---:|---:|
| 1/64 | 92 243 | 387 527 | 998 / 125 / 125 | 492.2 MB |
| 1/512 | 11 531 | 47 728 | 125 / 16 / 16 | 60.5 MB |
| 1/4096 | 1 442 | 5 722 | 16 / 2 / 2 | 7.2 MB |

Dla każdego wariantu przygotowano spójny zestaw plików: pasaże Knowledge Store, podział pytań na `train`, `dev` i `test`, indeks BM25 oraz indeks DPR. Splity tworzono zgodnie z warunkiem odpowiedzialności opisanym w rozdziale 7.2, dzięki czemu wynik retrievalu nie był obniżany przez pytania nieodpowiadalne w przygotowanym zasobie.

Plan realizacji badania obejmował następujące kroki:

1. przygotowanie zagnieżdżonych wariantów Knowledge Store;
2. podział dokumentów na pasaże o długości zgodnej z wcześniejszym etapem przygotowania danych;
3. zbudowanie indeksu BM25 dla każdego wariantu;
4. zbudowanie reprezentacji DPR i indeksu FAISS dla każdego wariantu;
5. uruchomienie retrievalu BM25 i DPR na tych samych pytaniach;
6. obliczenie metryk jakościowych w formacie zgodnym z ewaluacją KILT;
7. zestawienie jakości z kosztem budowy i przechowywania indeksów.

W konfiguracji BM25 wykorzystano parametry `k1=0.9` oraz `b=0.4`. Dla obu metod zachowano te same limity pobierania: `K_PAGES=100` oraz `K_PASSAGES=1000`. W przypadku DPR pasaże kodowano modelem `facebook/dpr-ctx_encoder-single-nq-base`, a pytania modelem `facebook/dpr-question_encoder-single-nq-base`. Indeks DPR był zapisany jako indeks FAISS oparty na iloczynie skalarnym reprezentacji.

Właściwe porównanie jakości wykonano na splicie `train`, ponieważ dla niego dostępne były kompletne artefakty metryczne w paczce wynikowej badania. Splity `dev` i `test` zostały przygotowane w taki sam sposób, ale w tym raporcie pełnią głównie rolę potwierdzenia poprawności konstrukcji wariantów danych.

## 7.5. Badanie 2: Stabilizacja treningu RAG-Sequence

- plan badania: cel, hipoteza, plan realizacji badania. pytania badawcze
- krótki raport tego jak badanie zostało przeprowadzone

## 7.6. Badanie 3: Porównanie DPR + BART z RAG-Sequence

- plan badania: cel, hipoteza, plan realizacji badania. pytania badawcze
- krótki raport tego jak badanie zostało przeprowadzone

## 7.7. Przebieg eksperymentów

- krótkie podsumowanie i wnioski z przebiegu doświadczeń

---

# 8. Analiza wyników badań

## 8.1. Badanie 1: Wyniki

Zgodnie z metryką opisaną w rozdziale 7.3, podstawowym wynikiem jakościowym badania było `precision@1`.

| Wariant KS | Liczba pytań train | BM25 precision@1 | BM25 top-1 trafienia | DPR precision@1 | DPR top-1 trafienia | Różnica DPR−BM25 |
|---:|---:|---:|---:|---:|---:|---:|
| 1/64 | 998 | 0,7044 | 703/998 | 0,9449 | 943/998 | +24,05 p.p. |
| 1/512 | 125 | 0,8640 | 108/125 | 0,9920 | 124/125 | +12,80 p.p. |
| 1/4096 | 16 | 0,8125 | 13/16 | 1,0000 | 16/16 | +18,75 p.p. |

DPR uzyskał wyższy wynik `precision@1` we wszystkich trzech wariantach Knowledge Store. Największa bezwzględna różnica wystąpiła dla wariantu `1/64`, gdzie DPR osiągnął `0,9449`, a BM25 `0,7044`. Oznacza to przewagę DPR o **24,05 punktu procentowego** i 240 dodatkowych trafień top-1 na 998 pytaniach. Dla wariantu `1/512` przewaga DPR wyniosła **12,80 punktu procentowego**, a dla wariantu `1/4096` **18,75 punktu procentowego**.

![Rysunek 8.1. Porównanie BM25 i DPR pod względem precision@1 dla trzech wariantów Knowledge Store.](lab1_bm25_vs_dpr_trafnosc_top1.png)

Drugim wymiarem porównania był koszt przygotowania indeksu. W tym przypadku zestawiono rozmiar indeksu oraz czas jego budowy. Dla BM25 rozmiar indeksu został odtworzony z informacji `File system outputs` z pomiaru GNU time, natomiast dla DPR wykorzystano rozmiary artefaktów FAISS i metadane budowy indeksu.

| Wariant KS | BM25: rozmiar indeksu | DPR: rozmiar indeksu | DPR/BM25 — rozmiar | BM25: czas budowy | DPR: czas budowy | DPR/BM25 — czas |
|---:|---:|---:|---:|---:|---:|---:|
| 1/64 | 375.5 MB | 1195.6 MB | 3.18× | 00:00:42 | 14:01:07 | 1193× |
| 1/512 | 47.0 MB | 147.3 MB | 3.14× | 00:00:08 | 01:44:20 | 825× |
| 1/4096 | 5.9 MB | 17.7 MB | 3.01× | 00:00:03 | 00:12:31 | 263× |

W każdym wariancie indeks DPR był około trzykrotnie większy od indeksu BM25. Różnica czasu budowy była znacznie większa niż różnica rozmiaru. Dla wariantu `1/64` przygotowanie indeksu BM25 trwało około 42 sekund, natomiast przygotowanie indeksu DPR około 14 godzin. Dla mniejszych wariantów bezwzględny czas DPR spadał, ale nadal pozostawał o rzędy wielkości wyższy niż czas BM25.

![Rysunek 8.2. Porównanie rozmiaru indeksów BM25 i DPR dla trzech wariantów Knowledge Store.](lab1_bm25_vs_dpr_rozmiar_indeksu.png)

Zestawienie liczbowe pokazuje, że DPR osiągnął wyższe `precision@1`, ale wymagał większego indeksu i znacznie dłuższego czasu budowy.

---

## 8.2. Badanie 1: Analiza

Wyniki potwierdzają hipotezę H1 w badanym ustawieniu eksperymentalnym. Przewaga DPR nie polegała na niższym koszcie, lecz na jakości rankingu.

Najbardziej miarodajny jest wariant `1/64`, ponieważ obejmował największą liczbę pytań ewaluacyjnych: 998 przykładów ze splitu `train`. W tym ustawieniu BM25 poprawnie wskazał pierwszy pasaż dla 703 pytań, a DPR dla 943 pytań. Różnica 240 pytań jest istotna praktycznie, ponieważ w systemie generatywnym błędny pierwszy kontekst może prowadzić do odpowiedzi niepopartej właściwym dowodem. Z tego punktu widzenia przewaga DPR bezpośrednio zwiększa szansę, że generator otrzyma informację potrzebną do udzielenia odpowiedzi.

Warianty `1/512` i `1/4096` należy interpretować ostrożniej, ponieważ zawierały znacznie mniej pytań. W wariancie `1/4096` wynik DPR równy `1,0000` nie oznacza, że metoda jest bezbłędna w sensie ogólnym, lecz że poprawnie obsłużyła wszystkie 16 pytań dostępnych w tym konkretnym splicie. Mimo tego także mniejsze warianty są przydatne analitycznie, ponieważ pokazują, że przewaga DPR nie była jednorazowym efektem występującym tylko dla jednego rozmiaru Knowledge Store.

Zachowanie BM25 było mniej stabilne. Dla `1/64` metoda osiągnęła `0,7044`, dla `1/512` wzrosła do `0,8640`, a dla `1/4096` spadła do `0,8125`. Taki przebieg można interpretować jako efekt dwóch nakładających się czynników. Z jednej strony mniejszy Knowledge Store zawiera mniej dystraktorów, co może ułatwiać ranking. Z drugiej strony bardzo małe warianty mają niewiele pytań, więc pojedyncze błędy silniej wpływają na końcowy wynik. DPR był na te zmiany mniej wrażliwy i dla wszystkich wariantów pozostawał blisko maksimum.

Różnica jakości wynika z charakteru obu metod. BM25 premiuje dopasowanie terminów, dlatego dobrze działa wtedy, gdy pytanie i pasaż używają podobnych słów. W zadaniu Natural Questions pytania są jednak naturalnymi zapytaniami użytkowników, a fragmenty Wikipedii mogą wyrażać tę samą informację innym słownictwem. DPR ma w takim przypadku przewagę, ponieważ dopasowuje pytania i pasaże w przestrzeni reprezentacji gęstych. Pozwala to odnajdywać fragmenty semantycznie powiązane z pytaniem nawet wtedy, gdy zgodność leksykalna nie jest pełna.

Koszt DPR należy interpretować jako koszt przygotowania zasobu, który może być później amortyzowany w wielu uruchomieniach. Z tego powodu metoda jest uzasadniona przede wszystkim wtedy, gdy priorytetem jest jakość kontekstu przekazywanego do generatora. BM25 pozostaje natomiast użyteczny jako szybki baseline, narzędzie diagnostyczne oraz metoda do taniego sprawdzania poprawności pipeline’u.

Wyniki kosztowe wskazują również, dlaczego badanie wykonano na ułamkowych wariantach Knowledge Store. Liniowa ekstrapolacja z wariantu `1/64` sugeruje, że pełny wariant `1/1` wymagałby około 29 GB pliku pasaży, około 71 GB indeksu DPR oraz około 22 GB indeksu BM25. Nawet jeśli taka ekstrapolacja jest tylko przybliżeniem, dobrze pokazuje skalę problemu i uzasadnia prowadzenie pierwszego porównania na mniejszych, kontrolowanych wariantach.

Z perspektywy dalszych badań najważniejszy wniosek jest następujący: **DPR powinien być traktowany jako jakościowo silniejszy retriever dla kolejnych eksperymentów generatywnych**, natomiast **BM25 powinien pozostać punktem odniesienia kosztowego i jakościowym baseline’em**. Jeżeli celem jest maksymalizacja szansy, że model generujący otrzyma poprawny dowód w pierwszych pobranych pasażach, wyniki przemawiają za DPR. Jeżeli celem jest szybkie uruchomienie eksperymentu, kontrola poprawności danych lub tania analiza porównawcza, BM25 jest rozwiązaniem znacznie bardziej ekonomicznym.

Ograniczeniem badania jest to, że pełne porównanie metryczne przedstawiono dla splitu `train`, a nie dla niezależnego splitu testowego. Ponadto mniejsze warianty Knowledge Store zawierały niewielką liczbę pytań, dlatego ich wyniki należy traktować jako pomocnicze względem wariantu `1/64`. Badanie mierzyło też jakość retrievalu, a nie końcową jakość odpowiedzi generowanych przez model QA. Mimo tych ograniczeń eksperyment spełnia rolę diagnostyczną dla dalszych etapów pracy.


## 8.3. Badanie 2: Wyniki

## 8.4. Badanie 2: Analiza

## 8.5. Badanie 3: Wyniki

## 8.6. Badanie 3: Analiza

## 8.7. Interpretacja rezultatów, ograniczenia i źródła błędów
