# 6. Środowisko i infrastruktura badawcza

Badania wykonano w środowisku hybrydowym, łączącym lokalne środowisko deweloperskie, zdalne instancje GPU oraz magazyn artefaktów. Taki układ pozwalał oddzielić przygotowanie danych i analizę wyników od kosztownych etapów obliczeniowych.

Lokalna maszyna służyła do przygotowania konfiguracji, budowy paczek eksperymentalnych, uruchamiania notebooków, walidacji plików wejściowych oraz opracowania wyników. Zdalne instancje GPU wykorzystywano tylko dla etapów wymagających akceleracji obliczeniowej, przede wszystkim budowy reprezentacji wektorowych, przygotowania retrievera oraz treningu modeli RAG-Sequence. Dane, logi, konfiguracje i wyniki były przechowywane jako artefakty eksperymentów oraz synchronizowane z użyciem MinIO.

## 6.1. Platforma obliczeniowa

Platforma badawcza składała się z trzech warstw: środowiska lokalnego, zdalnych instancji GPU oraz warstwy przechowywania artefaktów. Środowisko lokalne obsługiwało przygotowanie notebooków, planów eksperymentów i plików wejściowych, a także narzędzia takie jak Docker, Vast.ai CLI, SSH, `rsync` i klient MinIO.

Zdalne instancje GPU były uruchamiane tylko na czas realizacji konkretnych etapów obliczeniowych, a po zakończeniu pracy usuwane. Eksperymenty związane z RAG-Sequence realizowano na instancjach Vast.ai. Dobór ofert uwzględniał dostępność pojedynczej karty RTX 5090, zgodność z CUDA, przepustowość sieci oraz relację wydajności do kosztu.

MinIO pełniło funkcję magazynu obiektowego dla danych wejściowych, konfiguracji etapów, logów, raportów, statusów zakończenia zadań oraz spakowanych artefaktów. Dzięki temu wyniki uruchomień zdalnych mogły być pobierane i analizowane lokalnie bez ponownego wykonywania kosztownych etapów.

## 6.2. Wykorzystany sprzęt

Lokalne środowisko deweloperskie działało na systemie Linux i było wykorzystywane głównie do orkiestracji eksperymentów, przetwarzania pomocniczego, kontroli poprawności danych oraz analizy artefaktów. Nie pełniło ono roli głównej platformy treningowej dla modeli generatywnych.

Zadania wymagające akceleracji obliczeniowej wykonywano na instancji z kartą **NVIDIA GeForce RTX 5090** i pamięcią **32 GB** VRAM. Zasoby GPU wykorzystywano przede wszystkim podczas kodowania pasaży, budowy komponentów retrievera, treningu generatora oraz uruchomień RAG-Sequence. W kontenerach używano PyTorch `2.7.0+cu128` oraz CUDA `12.8`.

## 6.3. Środowisko programistyczne i biblioteki

Notebooki uruchamiano w środowisku Python. W kontenerach obliczeniowych stosowano obraz bazowy `nvidia/cuda:12.8.1-cudnn-runtime-ubuntu22.04`, rozszerzony o biblioteki potrzebne do pracy z modelami neuronowymi, danymi i indeksem wektorowym.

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

## 6.4. Zarządzanie danymi

Dane eksperymentalne przechowywano w katalogu projektu w postaci paczek datasetowych. Każda paczka zawierała plik pasaży pełniący funkcję Knowledge Store, splity zadania oraz plik statystyk kontrolnych. Taki format umożliwiał uruchamianie kolejnych eksperymentów na spójnie przygotowanych zestawach danych.

Dla komponentów wyszukiwania przygotowywano osobne artefakty obejmujące dane w formacie wymaganym przez bibliotekę Hugging Face, reprezentacje dokumentów oraz indeksy FAISS. Artefakty te zapisywano razem z wynikami eksperymentów, aby mogły być ponownie wykorzystane bez odtwarzania wcześniejszych etapów przetwarzania.

## 6.5. Konteneryzacja i reprodukowalność

Eksperymenty uruchamiano w kontenerach Docker. Dla głównych etapów przygotowywano osobne obrazy, między innymi obraz do budowy retrievera oraz obraz do eksperymentów RAG-Sequence. Obrazy były tagowane i publikowane w zewnętrznym rejestrze, co umożliwiało uruchamianie tego samego kodu na zdalnych instancjach GPU.

Reprodukowanie eksperymentów wspierały następujące mechanizmy:

1. zapis konfiguracji do plików JSON;
2. przechowywanie planu eksperymentów, wyników i raportów w artefaktach;
3. użycie niezmiennego Knowledge Store dla porównywanych konfiguracji;
4. przechowywanie gotowych artefaktów indeksowania razem z wynikami eksperymentów;
5. zapisywanie logów, statusów i raportów w MinIO;
6. wersjonowanie obrazów Docker przez unikalne tagi i skróty kodu;
7. użycie osobnych prefiksów MinIO dla wejść i wyjść każdego etapu.

# 7. Badania eksperymentalne

## 7.1. Konfiguracja eksperymentów

Część eksperymentalna została podzielona na trzy badania. Pierwsze dotyczyło porównania klasycznego wyszukiwania leksykalnego BM25 z wyszukiwaniem gęstym DPR. Drugie obejmowało analizę stabilizacji treningu modelu RAG-Sequence. Trzecie służyło porównaniu prostszego potoku DPR + BART z modelem RAG-Sequence. Wszystkie badania dotyczyły zadania open-domain question answering, w którym system otrzymuje pytanie i musi wskazać albo wygenerować odpowiedź na podstawie zewnętrznego zasobu tekstowego.

| Obszar | Badanie 1 | Badanie 2 | Badanie 3 |
| ------ | --------- | --------- | --------- |
| Główny cel | porównanie BM25 i DPR | stabilizacja treningu RAG-Sequence | porównanie DPR + BART i RAG-Sequence |
| Typ zadania | retrieval | retrieval + generacja | retrieval + generacja |
| Główny zbiór | warianty `1/64`, `1/512`, `1/4096` | `dataset_ks_100MB__tasks_3pct` | `dataset_ks_100MB__tasks_3pct` |
| Split podstawowy | `train` | `train` do treningu, `dev` do ewaluacji | `train` do treningu, `dev`/`test` do ewaluacji |
| Środowisko | CPU / lokalne | GPU / kontener Docker | GPU / kontener Docker |
| Główne modele | BM25, DPR | RAG-Sequence | DPR + BART, RAG-Sequence |

Wspólnym założeniem eksperymentów była kontrola źródła wiedzy. Modele nie były porównywane na dowolnie zmienianych korpusach, lecz na przygotowanych wariantach Knowledge Store. W badaniu pierwszym użyto mniejszych, zagnieżdżonych wariantów KS opisanych notacją `1/n KS`, natomiast w badaniach drugiego i trzeciego podstawowym zestawem był `dataset_ks_100MB__tasks_3pct`. Stały seed eksperymentalny wynosił `42`.

| Element konfiguracji | Wartość |
| -------------------- | ------- |
| DPR context encoder | `facebook/dpr-ctx_encoder-single-nq-base` |
| DPR question encoder | `facebook/dpr-question_encoder-single-nq-base` |
| Generator BART | `facebook/bart-base` |
| Klasa modelu RAG | `transformers.RagSequenceForGeneration` |
| Klasa retrievera RAG | `transformers.RagRetriever` |

Konfiguracje specyficzne dla poszczególnych badań wynikały z ich celu. W badaniu pierwszym BM25 pełnił funkcję silnej metody bazowej opartej na dopasowaniu słów i indeksie odwróconym, a DPR reprezentował podejście wykorzystujące gęste reprezentacje pytań i pasaży. W badaniach drugiego i trzeciego stałym elementem była pamięć nieparametryczna zbudowana z pasaży, embeddingów dokumentów i indeksu FAISS.

W przypadku RAG-Sequence ważnym założeniem było oddzielenie pamięci nieparametrycznej od trenowanych parametrów modelu. Indeks FAISS, embeddingi dokumentów oraz reprezentacje przygotowane przez DPR context encoder były tworzone raz i następnie używane bez zmian we wszystkich konfiguracjach eksperymentalnych. Dzięki temu porównania dotyczyły przede wszystkim parametrów treningu i sposobu generacji, a nie różnic wynikających z ponownej budowy korpusu albo indeksu retrievera.

W badaniu stabilizacji treningu RAG-Sequence przyjęto konfigurację bazową `epochs = 1`, `n_docs = 10` oraz `learning_rate = 3e-5`. Plan zakładał sekwencyjne testowanie trzech grup parametrów:

| Hipoteza | Badany parametr | Wartości planowane |
| -------- | --------------- | ------------------ |
| B2-H1 | liczba epok | `1`, `2`, `3`, `5`, `8` |
| B2-H2 | liczba dokumentów `n_docs` | `5`, `10`, `20`, `50`, `100` |
| B2-H3 | learning rate | `5e-6`, `1e-5`, `2e-5`, `3e-5`, `5e-5` |

Plan miał charakter sekwencyjny, a nie pełnej siatki wszystkich kombinacji. Po analizie danej grupy parametrów wybierano wartość stabilną lub kosztowo uzasadnioną i dopiero na niej opierano dalsze kroki. Takie podejście ograniczało koszt obliczeniowy, ponieważ pełna siatka `epochs × n_docs × learning_rate` wymagałaby znacznie większej liczby uruchomień treningu.

Dla treningu RAG-Sequence w badaniu stabilizacji przyjęto następujące ustawienia wspólne: batch size na urządzenie równy `1`, akumulację gradientu równą `8`, `warmup_ratio = 0.06`, `weight_decay = 0.01`, `max_grad_norm = 1.0`, obliczenia w trybie `bf16`, maksymalną długość pytania `128`, maksymalną długość pasażu `256` oraz maksymalną długość połączonego wejścia `512`. Podczas generacji w tym badaniu stosowano `max_new_tokens = 32`, `num_beams = 4` i `no_repeat_ngram_size = 3`.

W porównaniu DPR + BART z RAG-Sequence rozróżniono dwa warianty wykorzystania retrieved context. W potoku DPR + BART najpierw pobierano konteksty, następnie łączono je z pytaniem i przekazywano do modelu generatywnego BART. W RAG-Sequence dokumenty pobrane przez retriever były traktowane jako zmienna ukryta modelu, a generator marginalizował predykcje względem dokumentów zwróconych przez retriever. Porównanie miało sprawdzić, czy architektura RAG daje przewagę nad prostszym schematem sklejania pytania z kontekstem.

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

Obie notacje opisują rozmiar zasobu, ale służą innym celom. `1/n KS` jest wygodne przy porównywaniu kosztu indeksowania i retrievalu, natomiast `NMB__tasks_Mpct` lepiej opisuje kontrolowany dataset do treningu i ewaluacji RAG, gdzie istotne są zarówno rozmiar pamięci, jak i relacja pytań do dokumentów gold.

## 7.3. Metryki ewaluacyjne i zasady pomiaru kosztu

Ewaluację podzielono na dwie części: ocenę jakości wyszukiwania oraz ocenę jakości odpowiedzi generowanej przez model. Taki podział był konieczny, ponieważ w systemach RAG końcowy wynik zależy zarówno od retrievera, jak i od generatora. Dobry generator nie jest w stanie poprawnie odpowiedzieć na pytanie, jeżeli retriever nie dostarczy dokumentu zawierającego potrzebną informację. Z drugiej strony samo odnalezienie dokumentu gold nie gwarantuje jeszcze poprawnej odpowiedzi tekstowej.

W ocenie retrievalu wykorzystywano przede wszystkim trafienie dokumentu gold wśród zwróconych wyników. Dla każdego pytania znany był zbiór dokumentów referencyjnych wynikający z provenance. Jednostką zwracaną przez retriever był pasaż, ale ocena trafienia była wykonywana na poziomie artykułu Wikipedii, czyli przez porównanie `wikipedia_id` pasażu z zestawem gold `wikipedia_id` dla pytania. Oznacza to, że wynik uznawano za trafny, jeżeli zwrócony pasaż pochodził z jednego z dokumentów referencyjnych, nawet jeśli nie był dokładnie tym samym fragmentem tekstu, który wystąpił w provenance.

Podstawowe metryki retrievalu były zdefiniowane następująco:

| Metryka | Sposób obliczania | Interpretacja |
| ------- | ----------------- | ------------- |
| `Precision@1` / `P@1` | liczba pytań, dla których pierwszy wynik pochodzi z dokumentu gold, podzielona przez liczbę pytań | skuteczność najlepszego wyniku retrievera |
| `Recall@k` / `Hit@k` | liczba pytań, dla których co najmniej jeden dokument gold występuje w top `k`, podzielona przez liczbę pytań | szansa, że generator otrzyma użyteczny kontekst |
| `R-Precision` | liczba trafnych dokumentów w pierwszych `R` wynikach podzielona przez `R`, gdzie `R` to liczba dokumentów gold dla pytania | jakość rankingu przy zmiennej liczbie dokumentów referencyjnych |

Dla `Precision@1` stosowano wzór:

`P@1 = liczba_trafień_top1 / liczba_pytań`

Pojedyncze pytanie dawało wynik `1`, jeżeli pierwszy zwrócony pasaż pochodził z jednego z dokumentów gold, oraz `0` w przeciwnym przypadku. Wartość końcowa była średnią po wszystkich pytaniach.

Dla `Recall@k` stosowano wzór:

`Recall@k = liczba_pytań_z_co_najmniej_jednym_gold_w_top_k / liczba_pytań`

Metryka ta była szczególnie ważna w badaniach RAG, ponieważ określała, czy wśród dokumentów przekazywanych do generatora znajduje się potencjalnie wystarczający materiał dowodowy. W analizach wykorzystywano między innymi progi `@1`, `@20` i `@100`.

W ocenie generacji odpowiedzi stosowano metryki porównujące tekst wygenerowany przez model z odpowiedziami referencyjnymi. W formacie KILT predykcja zawierała zarówno odpowiedź, jak i provenance, dzięki czemu można było rozdzielić ocenę treści odpowiedzi od oceny trafności źródeł.

Koszt eksperymentów analizowano przez czas budowy indeksu, rozmiar indeksu, czas treningu, liczbę uruchomień oraz zasoby wymagane do wykonania danego wariantu. W badaniu BM25 i DPR szczególnie istotne były rozmiar indeksu oraz czas jego przygotowania. W badaniach RAG większe znaczenie miały czas treningu, liczba epok, liczba dokumentów przekazywanych do modelu oraz koszt uruchomień GPU.

## 7.4. Badanie 1: Porównanie BM25 i DPR

Celem pierwszego badania było porównanie dwóch metod retrievalu w zadaniu open-domain question answering: klasycznego BM25 oraz Dense Passage Retrieval. Badanie miało odpowiedzieć, czy w przygotowanym środowisku wyszukiwanie gęste poprawia trafność pierwszego zwracanego pasażu oraz jaki koszt wiąże się z uzyskaniem tej poprawy.

Przyjęto hipotezę B1-H1, że DPR osiągnie wyższe `precision@1` niż BM25, ponieważ wykorzystuje reprezentacje semantyczne pytania i dokumentu, a nie wyłącznie leksykalne dopasowanie słów. Jednocześnie zakładano, że DPR będzie droższy obliczeniowo, zwłaszcza na etapie przygotowania embeddingów i budowy indeksu wektorowego.

Badanie przeprowadzono na trzech wariantach Knowledge Store: `1/64`, `1/512` oraz `1/4096`. Dla każdego wariantu zbudowano indeks BM25 oraz indeks DPR, następnie wykonano retrieval na pytaniach ze splitu `train`. W tym badaniu split `train` nie służył do uczenia modeli BM25 ani DPR, lecz wyłącznie jako zbiór zapytań do oceny jakości wyszukiwania, dlatego pełnił funkcję testową dla retrieverów. Dla każdego pytania sprawdzano, czy pierwszy zwrócony pasaż pochodził z dokumentu gold, rozumianego jako zgodność `wikipedia_id` z provenance. Równolegle rejestrowano koszt przygotowania indeksów, obejmujący czas budowy oraz rozmiar artefaktów wynikowych.

BM25 pełnił funkcję silnej metody bazowej opartej na dopasowaniu słów i indeksie odwróconym. Parametry BM25 ustawiono na `k1 = 0.9` oraz `b = 0.4`. Dla DPR wykorzystano reprezentacje gęste i indeks FAISS `IndexFlatIP`. Budowa indeksu DPR w tym badaniu była wykonywana na CPU, co miało znaczenie przy interpretacji kosztu czasowego.

Zestaw wariantów miał dwa cele. Po pierwsze pozwalał sprawdzić, czy przewaga jednej metody utrzymuje się przy różnych rozmiarach KS. Po drugie ograniczał koszt obliczeniowy, ponieważ pełny korpus wymagałby znacznie większego czasu indeksowania, szczególnie dla DPR.

Wyniki badania zapisano jako artefakty obejmujące metryki jakości retrievalu, logi budowy indeksów, pomiary kosztu oraz wykresy porównawcze. Splity `dev` i `test` zostały przygotowane w taki sam sposób, ale w tym raporcie pełnią głównie rolę potwierdzenia poprawności konstrukcji wariantów danych.

## 7.5. Badanie 2: Stabilizacja treningu RAG-Sequence

Celem drugiego badania było określenie praktycznego punktu stabilizacji treningu modelu RAG-Sequence. Badanie nie miało wskazać wyłącznie checkpointu z najwyższą wartością pojedynczej metryki, lecz sprawdzić, po jakim koszcie dalszy trening przestaje dawać spójną i uzasadnioną poprawę jakości odpowiedzi. Takie ujęcie było istotne, ponieważ w systemie RAG koszt rośnie zarówno wraz z długością treningu, jak i z obsługą dokumentów pobieranych z pamięci nieparametrycznej.

Przyjęto hipotezę B2-H1, że po pewnej liczbie epok dalsze trenowanie modelu nie będzie już poprawiać jakości w sposób proporcjonalny do kosztu. Wariantem bazowym było `n_docs = 10` oraz `learning_rate = 3e-5`. Plan eksperymentu obejmował checkpointy po `1`, `2`, `3`, `5` i `8` epokach. W każdym punkcie porównywano metryki generowania odpowiedzi, metryki KILT, metryki retrievalu oraz koszt treningu i inferencji.

Badanie odpowiadało na cztery pytania badawcze: czy można wskazać liczbę epok, po której model osiąga stabilny poziom jakości, czy checkpoint po 8 epokach uzasadnia dodatkowy koszt względem 5 epok, czy różne grupy metryk wskazują ten sam punkt stabilizacji oraz czy część retrievalu i część generacyjna stabilizują się w tym samym momencie.

Eksperyment wykonano na paczce `dataset_ks_100MB__tasks_3pct`. Między checkpointami stałe pozostawały Knowledge Store, embeddingi dokumentów przygotowane przez DPR context encoder oraz indeks FAISS. Trenowane były natomiast parametry DPR question encoder oraz generatora BART, dlatego zmiany jakości mogły wynikać zarówno z lepszego kodowania pytania, jak i z lepszego wykorzystania pobranego kontekstu przez generator.

Zrealizowany eksperyment miał postać jednego ciągłego treningu z zapisem checkpointów po wybranych epokach. Nie były to niezależne uruchomienia od zera, lecz kolejne punkty tej samej trajektorii uczenia. Taki układ był wystarczający do oceny early stoppingu i stabilizacji, ale nie pozwalał oszacować wariancji między uruchomieniami. Ewaluację wykonywano na splicie `dev`, obejmującym `669` pytań w paczce eksperymentalnej. Dla każdego checkpointu generowano odpowiedzi, zapisywano predykcje i obliczano metryki jakościowe oraz diagnostyczne.

Pierwotny plan obejmował także analizę wpływu liczby dokumentów `n_docs` oraz learning rate. Po zakończeniu H1 odstąpiono od empirycznej realizacji H2 i H3 ze względu na koszt obliczeniowy; zamiast tego przygotowano kosztorys oparty na rzeczywistych czasach uzyskanych w H1.

| Etap | Badany parametr | Zakres planowany | Status |
| ---- | --------------- | ---------------- | ------ |
| B2-H1 | liczba epok | `1`, `2`, `3`, `5`, `8` | wykonany empirycznie |
| B2-H2 | liczba dokumentów `n_docs` | `5`, `10`, `20`, `50`, `100` | niewykonany empirycznie; oszacowany kosztowo |
| B2-H3 | learning rate | `5e-6`, `1e-5`, `2e-5`, `3e-5`, `5e-5` | niewykonany empirycznie; oszacowany kosztowo |

Wyniki badania zapisano w artefaktach obejmujących metryki checkpointów, czasy treningu, czasy generowania, predykcje oraz wykresy trendów. W dalszej analizie H1 jest traktowane jako właściwe badanie empiryczne, natomiast H2 i H3 jako kierunki oszacowane kosztowo, od których realizacji odstąpiono w ramach dostępnego budżetu obliczeniowego.

## 7.6. Badanie 3: Porównanie DPR + BART z RAG-Sequence

Celem trzeciego badania było porównanie dwóch sposobów budowy systemu generatywnego QA z zewnętrzną pamięcią tekstową. Pierwszym był klasyczny potok `DPR + BART`, w którym retrieval i generacja są oddzielnymi etapami. Drugim był model `RAG-Sequence`, w którym retriever jest częścią architektury generatywnej, a dokumenty pobrane z Knowledge Store są traktowane jako zmienna ukryta wykorzystywana podczas generowania odpowiedzi.

Przyjęto hipotezę B3-H1, że `RAG-Sequence` uzyska wyższy wynik końcowy niż prostszy potok `DPR + BART`, ponieważ może uczyć się bardziej zintegrowanego wykorzystania dokumentów zwracanych przez retriever. Hipoteza zerowa zakładała, że RAG nie przyniesie poprawy jakości albo że ewentualna poprawa nie będzie uzasadniać większego kosztu obliczeniowego i większej złożoności implementacyjnej.

Badanie odpowiadało na sześć pytań badawczych. Po pierwsze sprawdzano, czy RAG uzyskuje wyższy `downstream_f1`, czyli lepszą jakość samej odpowiedzi tekstowej. Po drugie porównywano `KILT-F1`, aby uwzględnić także poprawność źródeł. Po trzecie analizowano, czy różnica wynika głównie z retrievalu, czy z generatora. Po czwarte sprawdzano wpływ wcześniejszego dostrojenia generatora BART. Po piąte porównywano czas generowania odpowiedzi. Po szóste oceniano, który wariant daje lepszy kompromis jakość–koszt w przygotowanym środowisku.

Porównano trzy konfiguracje:

| System | Retriever | Inicjalizacja generatora | Dalszy trening / charakter konfiguracji |
| ------ | --------- | ------------------------ | --------------------------------------- |
| `DPR+BART_trained` | DPR / FAISS | BART dostrojony w potoku DPR + BART | klasyczny schemat retrieve-then-generate |
| `RAGSeq_no_preBART` | retriever RAG oparty na DPR | `facebook/bart-base` | dostrajanie w architekturze RAG-Sequence bez wcześniejszego etapu pre-BART |
| `RAGSeq_preBART` | retriever RAG oparty na DPR | BART wcześniej dostrojony w potoku DPR + BART | dostrajanie w architekturze RAG-Sequence z mocniejszą inicjalizacją generatora |

Rozróżnienie między `RAGSeq_no_preBART` i `RAGSeq_preBART` dotyczyło więc sposobu inicjalizacji generatora przed właściwym dostrajaniem RAG-Sequence. Wariant `RAGSeq_no_preBART` nie oznaczał braku treningu generatora w RAG, lecz brak wcześniejszego dostrojenia BART-a w osobnym potoku DPR + BART.

Wszystkie warianty oceniano na paczce `dataset_ks_100MB__tasks_3pct`. Użyto tego samego Knowledge Store, tego samego zbioru testowego oraz tego samego ogólnego formatu predykcji i ewaluacji. Zbiór treningowy zawierał `2432` pytania, zbiór dev `669` pytań, a zbiór testowy `439` pytań. W porównaniu końcowym podczas generowania odpowiedzi stosowano `n_docs = 10`, `max_new_tokens = 16` oraz `num_beams = 4`. Parametr `k_pages = 100` wykorzystywano natomiast do zapisu i diagnostyki provenance oraz do obliczania metryk retrievalu dla szerszego progu `Recall@100`.

Realizacja badania obejmowała przygotowanie predykcji dla wszystkich trzech systemów, zapis odpowiedzi i provenance w formacie KILT, obliczenie metryk downstream, metryk KILT, metryk retrievalu oraz diagnostyk per-pytanie. W wariantach RAG pamięć nieparametryczna pozostawała stała: indeks FAISS i embeddingi dokumentów przygotowane przez DPR context encoder nie były przebudowywane w trakcie porównania.

Porównanie nie było w pełni symetryczne architektonicznie, ponieważ `DPR+BART_trained` korzystał z jawnego etapu pobrania i przekazania kontekstu do generatora, a `RAG-Sequence` używał własnego mechanizmu marginalizacji po dokumentach. Z tego powodu badanie należy traktować jako porównanie konkretnych, zrealizowanych implementacji w kontrolowanym środowisku, a nie jako ogólny dowód przewagi jednej rodziny modeli nad wszystkimi możliwymi wariantami drugiej.
## 7.7. Przebieg eksperymentów

Eksperymenty wykonano w kolejności wynikającej z zależności między komponentami. Najpierw przygotowano dane KILT/NQ i warianty Knowledge Store, następnie zweryfikowano metody retrievalu, a dopiero później uruchomiono trening i ewaluację systemów generatywnych. Dzięki temu wyniki wcześniejszych etapów mogły być używane jako artefakty wejściowe dla kolejnych badań.

W badaniu pierwszym zbudowano i oceniono indeksy BM25 oraz DPR dla trzech wielkości KS. Ten etap służył przede wszystkim do sprawdzenia, czy retrieval gęsty daje praktyczną przewagę jakościową nad metodą leksykalną oraz jaki koszt pamięciowy i czasowy wprowadza przygotowanie indeksu wektorowego.

W badaniu drugim przygotowano stałą pamięć nieparametryczną dla paczki `dataset_ks_100MB__tasks_3pct`, a następnie wykonano trening RAG-Sequence z checkpointami po kolejnych liczbach epok. Po zakończeniu H1 oszacowano koszt dalszych wariantów. H2 i H3 nie zostały uruchomione empirycznie, ponieważ przewidywany koszt pracy GPU był nieproporcjonalny do spodziewanej wartości dodatkowych wyników.

W badaniu trzecim porównano trzy zrealizowane systemy: `DPR+BART_trained`, `RAGSeq_no_preBART` oraz `RAGSeq_preBART`. Dla każdego wariantu wygenerowano predykcje w formacie KILT, zapisano provenance, obliczono metryki odpowiedzi, metryki retrievalu, diagnostyki per-pytanie oraz czas generowania odpowiedzi.

W całym przebiegu zachowywano stały seed, spójne splity i ten sam Knowledge Store w badaniach RAG. Analizy wykonywano na zapisanych artefaktach: predykcjach, logach, plikach metryk i wykresach. Najważniejsze odstępstwo od pierwotnego planu dotyczyło ograniczenia pełnego przeszukiwania hiperparametrów w badaniu drugim; była to decyzja kosztowa, a nie zmiana definicji głównych porównań.

# 8. Analiza wyników badań

## 8.1. Badanie 1: Wyniki

Podstawowym wynikiem jakościowym badania było `precision@1`.

| Wariant KS | Liczba pytań ewaluacyjnych | BM25 precision@1 | BM25 top-1 trafienia | DPR precision@1 | DPR top-1 trafienia | Różnica DPR−BM25 |
|---:|---:|---:|---:|---:|---:|---:|
| 1/64 | 998 | 0,7044 | 703/998 | 0,9449 | 943/998 | +24,05 p.p. |
| 1/512 | 125 | 0,8640 | 108/125 | 0,9920 | 124/125 | +12,80 p.p. |
| 1/4096 | 16 | 0,8125 | 13/16 | 1,0000 | 16/16 | +18,75 p.p. |

DPR uzyskał wyższy wynik we wszystkich trzech wariantach Knowledge Store. Największa bezwzględna różnica wystąpiła dla wariantu `1/64`, gdzie DPR osiągnął `0,9449`, a BM25 `0,7044`. Oznacza to przewagę DPR o **24,05 punktu procentowego** i 240 dodatkowych trafień top-1 na 998 pytaniach. Dla wariantu `1/512` przewaga DPR wyniosła **12,80 punktu procentowego**, a dla wariantu `1/4096` **18,75 punktu procentowego**.

![Rysunek 8.1. Porównanie BM25 i DPR pod względem precision@1 dla trzech wariantów Knowledge Store.](lab1_bm25_vs_dpr_trafnosc_top1.png)

Drugim wymiarem porównania był koszt przygotowania indeksu. Zestawiono rozmiar indeksu oraz czas jego budowy. Dla BM25 rozmiar indeksu odtworzono z pomiarów systemowych wykonanych podczas budowy indeksu, natomiast dla DPR wykorzystano rozmiary artefaktów FAISS i metadane budowy indeksu.

| Wariant KS | BM25: rozmiar indeksu | DPR: rozmiar indeksu | DPR/BM25 — rozmiar | BM25: czas budowy | DPR: czas budowy | DPR/BM25 — czas |
|---:|---:|---:|---:|---:|---:|---:|
| 1/64 | 375.5 MB | 1195.6 MB | 3.18× | 00:00:42 | 14:01:07 | 1193× |
| 1/512 | 47.0 MB | 147.3 MB | 3.14× | 00:00:08 | 01:44:20 | 825× |
| 1/4096 | 5.9 MB | 17.7 MB | 3.01× | 00:00:03 | 00:12:31 | 263× |

W każdym wariancie indeks DPR był około trzykrotnie większy od indeksu BM25. Różnica czasu budowy była znacznie większa niż różnica rozmiaru. Dla wariantu `1/64` przygotowanie indeksu BM25 trwało około 42 sekund, natomiast przygotowanie indeksu DPR około 14 godzin. Dla mniejszych wariantów bezwzględny czas DPR spadał, ale nadal pozostawał o rzędy wielkości wyższy niż czas BM25.

![Rysunek 8.2. Porównanie rozmiaru indeksów BM25 i DPR dla trzech wariantów Knowledge Store.](lab1_bm25_vs_dpr_rozmiar_indeksu.png)

Najkrócej wyniki można ująć następująco: DPR osiągnął wyższe `P@1`, ale miał większy indeks i znacznie dłuższy czas budowy.

---

## 8.2. Badanie 1: Analiza

Wyniki potwierdzają hipotezę B1-H1 w badanym ustawieniu eksperymentalnym. Przewaga DPR nie polegała na niższym koszcie, lecz na jakości rankingu. Najbardziej miarodajny jest wariant `1/64`, ponieważ obejmował największą liczbę pytań ewaluacyjnych: 998 przykładów. W tym ustawieniu BM25 poprawnie wskazał pierwszy pasaż dla 703 pytań, a DPR dla 943 pytań. Różnica 240 pytań jest istotna praktycznie, ponieważ zwiększa liczbę przypadków, w których dalszy komponent systemu otrzymuje właściwy materiał dowodowy.

Warianty `1/512` i `1/4096` należy interpretować ostrożniej, ponieważ zawierały znacznie mniej pytań. W wariancie `1/4096` wynik DPR równy `1,0000` nie oznacza, że metoda jest bezbłędna w sensie ogólnym, lecz że poprawnie obsłużyła wszystkie 16 pytań dostępnych w tym konkretnym splicie. Mimo tego także mniejsze warianty są przydatne analitycznie, ponieważ pokazują, że przewaga DPR nie była jednorazowym efektem występującym tylko dla jednego rozmiaru Knowledge Store.

Zachowanie BM25 było mniej stabilne. Najlepszy wynik BM25 pojawił się w wariancie `1/512`, a nie w największym wariancie `1/64`. Może to wynikać z mniejszej liczby kandydatów i mniejszego udziału dokumentów konkurencyjnych, które zawierają podobne słowa, ale nie są dokumentami gold. DPR był mniej podatny na ten efekt, ponieważ ranking opierał się na reprezentacjach gęstych pytania i pasaży.

Koszt DPR był jednak bardzo wysoki. Rozmiar indeksu był około `3,0–3,2×` większy od indeksu BM25, natomiast czas budowy był od około `263×` do około `1193×` dłuższy. Największa różnica wystąpiła dla wariantu `1/64`, gdzie przygotowanie DPR trwało ponad 14 godzin. W praktyce oznacza to, że DPR jest metodą uzasadnioną wtedy, gdy koszt budowy indeksu można ponieść jednorazowo i amortyzować w wielu eksperymentach. BM25 pozostaje natomiast użyteczny jako szybki baseline, narzędzie diagnostyczne oraz metoda do taniego sprawdzania poprawności pipeline’u.

Wyniki kosztowe wyjaśniają, dlaczego badanie wykonano na ułamkowych wariantach Knowledge Store. Liniowa ekstrapolacja z wariantu `1/64` sugeruje, że pełny wariant `1/1` wymagałby około 29 GB pliku pasaży, około 71 GB indeksu DPR oraz około 22 GB indeksu BM25. Nawet jeśli taka ekstrapolacja jest tylko przybliżeniem, dobrze pokazuje skalę problemu i uzasadnia prowadzenie pierwszego porównania na mniejszych, kontrolowanych wariantach.

Z perspektywy dalszych badań DPR powinien być traktowany jako jakościowo silniejszy retriever dla kolejnych eksperymentów generatywnych, natomiast BM25 powinien pozostać punktem odniesienia kosztowego i jakościowym baseline’em. Mniejsze warianty Knowledge Store zawierały niewielką liczbę pytań, dlatego ich wyniki należy traktować jako pomocnicze względem wariantu `1/64`. Badanie mierzyło jakość retrievalu, a nie końcową jakość odpowiedzi generowanych przez model QA.

## 8.3. Badanie 2: Wyniki

Badanie drugie wykonano empirycznie dla hipotezy B2-H1, czyli wpływu liczby epok na stabilizację treningu RAG-Sequence. Wszystkie checkpointy oceniano na tym samym splicie `dev`, obejmującym `669` przykładów. Stałe pozostawały `n_docs = 10`, `learning_rate = 3e-5`, Knowledge Store, embeddingi dokumentów oraz indeks FAISS.

| Liczba epok | `eval_loss` | downstream F1 | downstream ROUGE-L | KILT F1 | KILT ROUGE-L | R-Precision | Recall@20 | Czas treningu |
| ----------: | ----------: | -------------: | -----------------: | ------: | -----------: | ----------: | --------: | -------------: |
| 1 | 14,8468 | 0,1614 | 0,1641 | 0,1504 | 0,1510 | 0,6084 | 0,5284 | 0,34 h |
| 2 | 12,5496 | 0,2124 | 0,2106 | 0,1994 | 0,1975 | 0,6457 | 0,5566 | 0,69 h |
| 3 | 9,8256 | 0,2150 | 0,2148 | 0,2011 | 0,1994 | 0,6697 | 0,5549 | 1,04 h |
| 5 | 8,9652 | 0,2414 | 0,2412 | 0,2202 | 0,2190 | 0,6652 | 0,5617 | 1,45 h |
| 8 | 9,2533 | 0,2364 | 0,2373 | 0,2222 | 0,2219 | 0,6517 | 0,5552 | 1,93 h |

Najniższy `eval_loss` uzyskano po 5 epokach. W tym samym punkcie najwyższe wartości osiągnęły również downstream F1, downstream ROUGE-L oraz Recall@20. Po 8 epokach KILT F1 i KILT ROUGE-L były minimalnie wyższe niż po 5 epokach, ale jednocześnie pogorszyły się `eval_loss`, downstream F1 oraz R-Precision.

![Rysunek 8.3. Zmiana `eval_loss` w kolejnych checkpointach treningu RAG-Sequence.](obrazy_lab2/lab2_eval_loss_vs_epoki.png)

![Rysunek 8.4. Zmiana głównych metryk generowania odpowiedzi w kolejnych checkpointach.](obrazy_lab2/lab2_metryki_generacji_vs_epoki.png)

Poszczególne grupy metryk wskazywały różne najlepsze checkpointy. Local exact match oraz R-Precision były najwyższe po 3 epokach, natomiast downstream F1, downstream ROUGE-L i `eval_loss` wskazywały 5 epok. KILT F1 i KILT ROUGE-L osiągały maksimum po 8 epokach, przy czym różnica względem 5 epok była niewielka.

| Grupa metryk | Najlepszy checkpoint | Wartość / interpretacja |
| ------------ | -------------------: | ----------------------- |
| `eval_loss` | 5 epok | `8,9652`, najniższa wartość straty |
| Local exact match | 3 i 5 epok | `0,0508`, najwyższy lokalny exact match po normalizacji |
| downstream F1 / downstream ROUGE-L | 5 epok | najwyższe wartości metryk miękkich odpowiedzi |
| KILT F1 / KILT ROUGE-L | 8 epok | maksimum punktowe przy pogorszeniu części pozostałych metryk |
| R-Precision | 3 epoki | najwyższa wartość R-Precision |
| Recall@20 | 5 epok | najwyższa obecność dokumentu gold w top 20 |

![Rysunek 8.5. Metryki retrievalu w kolejnych checkpointach treningu.](obrazy_lab2/lab2_metryki_retrieval_vs_epoki.png)

Diagnostyka odpowiedzi generowanych wskazywała poprawę do 5 epok. Odsetek pustych odpowiedzi spadł z `27,65%` po 1 epoce do `10,46%` po 5 epokach, a po 8 epokach wzrósł do `17,49%`. Local exact match po normalizacji osiągnął maksimum po 3 i 5 epokach (`5,08%`), natomiast Local contains rósł do 8 epok.

| Liczba epok | Odsetek pustych odpowiedzi | Local exact match | Local contains | Local hit@1 | Local hit@20 |
| ----------: | -------------------------: | ----------------: | -------------: | ----------: | -----------: |
| 1 | 0,2765 | 0,0239 | 0,2317 | 0,6084 | 0,7997 |
| 2 | 0,2152 | 0,0404 | 0,3199 | 0,6457 | 0,8445 |
| 3 | 0,2138 | 0,0508 | 0,3303 | 0,6697 | 0,8311 |
| 5 | 0,1046 | 0,0508 | 0,3558 | 0,6652 | 0,8490 |
| 8 | 0,1749 | 0,0493 | 0,3692 | 0,6517 | 0,8416 |

![Rysunek 8.6. Diagnostyka odpowiedzi generowanych przez checkpointy RAG-Sequence.](obrazy_lab2/lab2_diagnostyka_odpowiedzi.png)

Dla punktu 5 epok zestawiono także koszt pełnego uruchomienia obejmującego trening, pomiar `eval_loss` i generowanie predykcji dla splitu `dev`. Łączny czas wyniósł około `1,72 h` w konfiguracji `epochs = 5`, `n_docs = 10`, `learning_rate = 3e-5`.

| Składnik kosztu dla punktu 5 epok | Czas [s] | Czas [h] |
| --------------------------------- | -------: | -------: |
| Trening do 5 epok, `n_docs = 10` | 5233,39 | 1,4537 |
| Pomiar `eval_loss` | 31,89 | 0,0089 |
| Generowanie predykcji `dev` | 921,84 | 0,2561 |
| Razem dla jednego pełnego uruchomienia | 6187,12 | 1,7186 |

Na podstawie tego punktu oszacowano koszt niezrealizowanych etapów H2 i H3. Pełne H2, obejmujące pięć wartości `n_docs`, wymagałoby około `31,79 h` pracy GPU bez bufora oraz `36,56 h` z buforem 15%. H3 przy założeniu, że stabilne `n_docs` pozostałoby równe 10, wymagałoby około `8,59 h` bez ponownego użycia punktu `learning_rate = 3e-5`.

![Rysunek 8.7. Szacowany koszt pojedynczego wariantu H2 w zależności od liczby dokumentów `n_docs`.](obrazy_lab2/lab2_koszt_h2_ndocs.png)

![Rysunek 8.8. Szacowany koszt pełnego H3 dla różnych założeń dotyczących stabilnej wartości `n_docs`.](obrazy_lab2/lab2_koszt_h3_lr_ndocs.png)

| Scenariusz dalszych etapów | H2 [h] | H3 [h] | Razem [h] | Razem z buforem 15% [h] |
| -------------------------- | -----: | -----: | --------: | ----------------------: |
| Pełne H2 + pełne H3 przy `stable_n_docs = 10` | 31,79 | 8,59 | 40,39 | 46,45 |
| H2 z reuse `n_docs = 10` + H3 z reuse `lr = 3e-5` | 30,08 | 6,87 | 36,95 | 42,49 |
| Pełne H2 + pełne H3 przy `stable_n_docs = 50` | 31,79 | 42,97 | 74,76 | 85,98 |
| Pełne H2 + pełne H3 przy `stable_n_docs = 100` | 31,79 | 85,93 | 117,73 | 135,39 |

Wyniki empiryczne dotyczą więc H1. Dla H2 i H3 nie raportowano jakości modelu, ponieważ od dalszych uruchomień odstąpiono po analizie kosztu.

## 8.4. Badanie 2: Analiza

Wyniki są zgodne z hipotezą B2-H1 w badanym ustawieniu eksperymentalnym. Model poprawiał się wyraźnie między 1 a 5 epoką, natomiast przejście z 5 do 8 epok nie dawało już spójnej poprawy. Najważniejszy sygnał stabilizacji stanowił `eval_loss`: po 5 epokach osiągnął najniższą wartość, a po 8 epokach ponownie wzrósł.

Ten sam wzorzec widoczny był w metrykach generowania odpowiedzi. Downstream F1 i downstream ROUGE-L osiągnęły maksimum po 5 epokach, natomiast po 8 epokach poprawiły się jedynie KILT F1 i KILT ROUGE-L. Poprawa ta była niewielka i wystąpiła równolegle z pogorszeniem `eval_loss`, downstream F1 oraz R-Precision.

Z tego powodu 5 epok należy traktować jako jakościowy punkt stabilizacji. Nie był to punkt maksymalny dla każdej pojedynczej metryki, lecz najlepszy kompromis między stratą, metrykami miękkimi generacji, Recall@20 i diagnostyką odpowiedzi. Checkpoint po 3 epokach można natomiast interpretować jako wariant ekonomiczny: uzyskał najwyższe R-Precision i taką samą wartość Local exact match jak checkpoint po 5 epokach, ale downstream F1 i ROUGE-L nadal poprawiały się między 3 a 5 epoką.

Relacja między retrieverem i generatorem wskazuje, że oba komponenty stabilizowały się częściowo w różnym tempie. Najwyższe R-Precision pojawiło się po 3 epokach, natomiast najwyższy Recall@20 oraz najlepsze metryki generowania po 5 epokach. Sugeruje to, że dalszy trening między 3 a 5 epoką poprawiał przede wszystkim użyteczność pobranego kontekstu dla generatora, a nie sam ranking pierwszych dokumentów.

Diagnostyka odpowiedzi wzmacnia ten wniosek. Najniższy odsetek pustych odpowiedzi wystąpił po 5 epokach, natomiast po 8 epokach ponownie wzrósł, mimo dalszej poprawy wskaźnika Local contains. Dłuższy trening nie przełożył się więc na stabilniejszą pracę generatora.

Wyniki kosztowe uzasadniają rezygnację z dalszej empirycznej realizacji H2 i H3. Pełne H2 i H3 oznaczałyby co najmniej ponad 40 godzin dodatkowej pracy GPU w scenariuszu bazowym, a przy dużym `n_docs` koszt mógłby przekroczyć 100 godzin. Przy takim koszcie pełny grid search nie był racjonalny w ramach dostępnych zasobów.

Ograniczeniem badania jest to, że wykonano je dla jednego seedu oraz jako jeden ciągły trening z checkpointami, a nie jako zestaw niezależnych replikacji. Wyniki pochodzą ze splitu `dev`, dlatego służą przede wszystkim do wyboru konfiguracji i interpretacji stabilizacji. Wnioski należy więc formułować precyzyjnie: w badanej konfiguracji najlepszym punktem jakościowym było 5 epok, a H2 i H3 pozostały etapami oszacowanymi kosztowo, bez empirycznego pomiaru jakości.

## 8.5. Badanie 3: Wyniki

Badanie trzecie wykonano na splicie `test` paczki `dataset_ks_100MB__tasks_3pct`, obejmującym `439` pytań. Porównano trzy warianty: klasyczny potok `DPR+BART_trained`, `RAGSeq_no_preBART` oraz `RAGSeq_preBART`. Wszystkie systemy pracowały na tym samym Knowledge Store i były oceniane tym samym zestawem metryk.

| System | downstream accuracy | downstream EM | downstream F1 | downstream ROUGE-L | KILT accuracy | KILT EM | KILT F1 | KILT ROUGE-L |
| ------ | ------------------: | ------------: | ------------: | -----------------: | ------------: | ------: | -------: | -----------: |
| `DPR+BART_trained` | 0,4943 | 0,5080 | 0,5616 | 0,5637 | 0,4487 | 0,4624 | 0,5133 | 0,5126 |
| `RAGSeq_preBART` | 0,4328 | 0,4533 | 0,5449 | 0,5456 | 0,4009 | 0,4214 | 0,5093 | 0,5090 |
| `RAGSeq_no_preBART` | 0,4328 | 0,4465 | 0,5069 | 0,5115 | 0,4100 | 0,4237 | 0,4790 | 0,4826 |

Najwyższy wynik downstream F1 uzyskał `DPR+BART_trained` (`0,5616`). Ten sam system uzyskał również najwyższy wynik KILT F1 (`0,5133`). Najsilniejszy wariant RAG, czyli `RAGSeq_preBART`, był bliski wyniku KILT F1 potoku DPR + BART, ale nie przekroczył go. Różnica względem `DPR+BART_trained` wyniosła `-0,0166` dla downstream F1 oraz `-0,0040` dla KILT F1.

![Rysunek 8.9. Porównanie głównych metryk odpowiedzi i KILT w badaniu 3.](obrazy_lab3/lab3_metryki_odpowiedzi_kilt.png)

![Rysunek 8.10. Zmiana wyników wariantów RAG względem `DPR+BART_trained`.](obrazy_lab3/lab3_zmiana_wzgledem_dpr_bart.png)

W metrykach retrievalu obraz był mniej jednoznaczny. `RAGSeq_preBART` osiągnął najwyższe `R-Precision`, ale miał niższe `Recall@20` i `Recall@100` niż `DPR+BART_trained`. Oznacza to, że lepszy wynik pierwszej części rankingu nie przełożył się automatycznie na najlepszą jakość odpowiedzi.

| System | R-Precision | Recall@5 | Recall@20 | Recall@100 |
| ------ | ----------: | -------: | --------: | ---------: |
| `DPR+BART_trained` | 0,8679 | 0,9704 | 0,9909 | 0,9932 |
| `RAGSeq_preBART` | 0,8975 | 0,9522 | 0,9544 | 0,9590 |
| `RAGSeq_no_preBART` | 0,8679 | 0,9362 | 0,9431 | 0,9476 |

![Rysunek 8.11. Metryki retrievalu i provenance dla porównywanych systemów.](obrazy_lab3/lab3_metryki_retrieval.png)

Aby dokładniej rozdzielić wpływ retrievalu i generacji, zestawiono trafienie dokumentu gold w top `k` z poprawnością odpowiedzi. Diagnostyka dla progu `top20` pokazuje, że znaczna część błędów występowała mimo obecności dokumentu gold wśród pobranych wyników.

| System | hit + exact | hit + wrong | miss + exact | miss + wrong |
| ------ | ----------: | ----------: | -----------: | -----------: |
| `DPR+BART_trained` | 224 | 211 | 0 | 4 |
| `RAGSeq_no_preBART` | 198 | 216 | 0 | 25 |
| `RAGSeq_preBART` | 196 | 223 | 4 | 16 |

W przypadku `RAGSeq_preBART` wystąpiły `223` pytania typu `hit + wrong`, czyli takie, dla których system miał dokument gold w top20, ale nie wygenerował dokładnie poprawnej odpowiedzi. To wzmacnia interpretację, że ograniczenie jakości RAG w tym badaniu nie wynikało wyłącznie z retrievalu, lecz również z wykorzystania pobranego kontekstu przez generator.

Różnica między wynikiem downstream F1 a KILT F1 wystąpiła we wszystkich systemach. Kara względem downstream F1 była największa dla `DPR+BART_trained`, lecz mimo to system ten pozostał najlepszy także według KILT F1.

| System | downstream F1 | KILT F1 | Różnica downstream F1 − KILT F1 |
| ------ | ------------: | ------: | ------------------------------: |
| `DPR+BART_trained` | 0,5616 | 0,5133 | 0,0483 |
| `RAGSeq_preBART` | 0,5449 | 0,5093 | 0,0357 |
| `RAGSeq_no_preBART` | 0,5069 | 0,4790 | 0,0279 |

Porównanie kosztowe w badaniu 3 dotyczyło czasu generowania odpowiedzi na splicie testowym, a nie pełnego kosztu przygotowania, treningu i utrzymania wszystkich wariantów. W tym zakresie najniższy koszt miał klasyczny potok. Dla `439` pytań `DPR+BART_trained` potrzebował `23,52 s`, co odpowiadało średnio `0,0536 s` na pytanie. `RAGSeq_preBART` potrzebował `452,01 s`, a `RAGSeq_no_preBART` `622,37 s`.

| System | Czas generacji [s] | Średnio [s/pytanie] | Przepustowość [pytania/s] |
| ------ | -----------------: | ------------------: | ------------------------: |
| `DPR+BART_trained` | 23,52 | 0,0536 | 18,6650 |
| `RAGSeq_preBART` | 452,01 | 1,0296 | 0,9712 |
| `RAGSeq_no_preBART` | 622,37 | 1,4177 | 0,7054 |

![Rysunek 8.12. Średni czas generowania jednej odpowiedzi.](obrazy_lab3/lab3_czas_generacji_na_pytanie.png)

Diagnostyka per-pytanie potwierdziła, że przewaga nie była absolutna dla każdego przykładu. W porównaniu `DPR+BART_trained` z `RAGSeq_preBART` oba systemy były poprawne dla `166` pytań, tylko DPR + BART dla `58`, tylko RAG z pre-BART dla `34`, a oba błędne dla `181` pytań.

| Kategoria porównania `DPR+BART_trained` vs `RAGSeq_preBART` | Liczba pytań | Odsetek |
| ----------------------------------------------------------- | -----------: | ------: |
| oba poprawne | 166 | 0,3781 |
| tylko `DPR+BART_trained` | 58 | 0,1321 |
| tylko `RAGSeq_preBART` | 34 | 0,0774 |
| oba błędne | 181 | 0,4123 |

![Rysunek 8.13. Porównanie poprawności odpowiedzi per-pytanie dla `DPR+BART_trained` i `RAGSeq_preBART`.](obrazy_lab3/lab3_exact_match_per_pytanie.png)

Ablacja wskazała, że wcześniejsze dostrojenie BART-a było korzystne dla RAG w większości głównych metryk jakościowych. Przejście od `RAGSeq_no_preBART` do `RAGSeq_preBART` poprawiło downstream F1 o `0,0380`, KILT F1 o `0,0303` oraz R-Precision o `0,0296`. W tym samym pomiarze średni czas generowania jednej odpowiedzi był niższy o `0,3881 s`, co należy traktować jako obserwację dla tej konfiguracji dekodowania, a nie jako ogólną własność wcześniejszego dostrojenia generatora.

| Metryka | `RAGSeq_no_preBART` | `RAGSeq_preBART` | Zmiana |
| ------- | ------------------: | ---------------: | -----: |
| downstream EM | 0,4465 | 0,4533 | +0,0068 |
| downstream F1 | 0,5069 | 0,5449 | +0,0380 |
| KILT EM | 0,4237 | 0,4214 | -0,0023 |
| KILT F1 | 0,4790 | 0,5093 | +0,0303 |
| R-Precision | 0,8679 | 0,8975 | +0,0296 |
| Recall@20 | 0,9431 | 0,9544 | +0,0114 |
| średni czas generacji [s/pytanie] | 1,4177 | 1,0296 | -0,3881 |

![Rysunek 8.14. Wpływ wcześniejszego dostrojenia BART-a na wariant RAG-Sequence.](obrazy_lab3/lab3_ablacja_prebart.png)
## 8.6. Badanie 3: Analiza

Wyniki badania trzeciego nie potwierdziły hipotezy B3-H1 w zrealizowanej konfiguracji. Najlepszy kompromis między jakością odpowiedzi a czasem generowania uzyskał klasyczny potok `DPR+BART_trained`. RAG z wcześniej dostrojonym generatorem zbliżył się do niego w metryce KILT F1, ale nadal miał niższy downstream F1 i wyraźnie dłuższy czas generowania odpowiedzi.

Najważniejszy wniosek dotyczy rozdzielenia problemu retrievalu i generowania. `RAGSeq_preBART` osiągnął najwyższe `R-Precision`, a mimo to nie uzyskał najlepszego wyniku odpowiedzi. Dodatkowo diagnostyka `hit + wrong` pokazała, że przy progu top20 wystąpiły `223` przypadki, w których `RAGSeq_preBART` miał dostęp do dokumentu gold, ale nie wygenerował dokładnie poprawnej odpowiedzi. Ograniczeniem RAG nie był więc wyłącznie dostęp do właściwego źródła, lecz również sposób wykorzystania pobranego kontekstu przez generator i mechanizm marginalizacji po dokumentach.

Porównanie downstream F1 i KILT F1 pokazuje dodatkowo, że poprawność odpowiedzi i poprawność źródła nie są tym samym. `DPR+BART_trained` miał największą różnicę między downstream F1 a KILT F1, co sugeruje, że częściej generował odpowiedź tekstowo poprawną bez idealnego dopasowania provenance według ewaluacji KILT. Mimo tej kary pozostał jednak najlepszy także w KILT F1, dlatego nie można uznać, że jego przewaga wynikała tylko z pominięcia wymagań źródłowych.

Silnym argumentem praktycznym był czas inferencji mierzony jako czas generowania odpowiedzi na splicie testowym. `DPR+BART_trained` generował odpowiedzi średnio w około `0,0536 s` na pytanie, natomiast `RAGSeq_preBART` potrzebował około `1,0296 s`, a `RAGSeq_no_preBART` około `1,4177 s`. Przy braku przewagi jakościowej RAG oznacza to niekorzystny kompromis jakość–czas dla zintegrowanego wariantu w tej konkretnej konfiguracji. Jednocześnie wynik ten nie jest pełnym porównaniem całkowitego kosztu systemów, ponieważ nie obejmuje ujednoliconego kosztu przygotowania indeksu, treningu i utrzymania wszystkich wariantów.

Ablacja pre-BART pokazuje, że wynik RAG można było istotnie poprawić przez mocniejszą inicjalizację generatora. `RAGSeq_preBART` był wyraźnie lepszy od `RAGSeq_no_preBART` w downstream F1, KILT F1 i R-Precision. W tym pomiarze był również szybszy podczas generowania, ale tej różnicy nie należy interpretować jako ogólnego dowodu, że wcześniejsze dostrojenie BART-a zawsze obniża koszt inferencji. Krótszy czas mógł wynikać z właściwości konkretnych wygenerowanych sekwencji, wcześniejszego zakończenia dekodowania albo innych efektów danej konfiguracji.

Analiza per-pytanie potwierdza, że żaden z systemów nie dominuje bezwzględnie. Istniały pytania rozwiązywane tylko przez `DPR+BART_trained`, ale także pytania rozwiązywane tylko przez `RAGSeq_preBART`. Duża liczba przypadków, w których oba systemy były błędne, wskazuje, że problem nie ograniczał się do wyboru architektury. Część błędów mogła wynikać z niejednoznaczności odpowiedzi, ograniczeń dekodowania, niepełnego wykorzystania pobranego kontekstu albo niedoskonałego dopasowania provenance.

W badanym ustawieniu prostszy potok DPR + BART okazał się rozwiązaniem bardziej efektywnym. Wynik ten nie przekreśla architektury RAG, ale zawęża wniosek: dla paczki `dataset_ks_100MB__tasks_3pct`, testu obejmującego `439` pytań i zastosowanych parametrów generacji RAG-Sequence nie uzyskał przewagi nad dobrze przygotowanym potokiem retrieve-then-generate. Dalsze prace powinny w pierwszej kolejności sprawdzić stabilność tego wyniku dla kilku seedów oraz dla szerszej siatki `n_docs`, learning rate, liczby epok i parametrów dekodowania.
## 8.7. Interpretacja rezultatów, ograniczenia i źródła błędów

Łącznie wyniki pokazują, że skuteczność systemu open-domain QA nie zależy od pojedynczego komponentu. Badanie pierwsze potwierdziło użyteczność DPR względem BM25 w analizowanych wariantach KS, ale badanie trzecie pokazało, że wysoka jakość retrievalu nie gwarantuje jeszcze najlepszego wyniku generowania odpowiedzi.

Najważniejszy wniosek dotyczy relacji między retrieverem i generatorem. Trafienie dokumentu gold w top-k jest warunkiem ważnym, lecz niewystarczającym. W badaniu trzecim wiele błędów występowało mimo obecności dokumentu gold wśród pobranych wyników, co wskazuje na ograniczenia generatora, sposobu wykorzystania kontekstu, dekodowania albo dopasowania odpowiedzi do formatu ewaluacji.

Wyniki RAG-Sequence należy interpretować ostrożnie. Model stabilizował się około 5 epok i korzystał z wcześniejszego dostrojenia BART-a, ale w końcowym porównaniu nie przewyższył prostszego potoku `DPR+BART_trained`. Oznacza to, że większa integracja architektury nie była sama w sobie wystarczającym źródłem przewagi w tej paczce danych i przy zastosowanych parametrach.

Główne ograniczenia badań wynikają z liczby uruchomień i zakresu przeszukiwania konfiguracji. Eksperymenty wykonano dla jednego seedu, bez niezależnych replikacji, a stabilizację RAG-Sequence oceniano na jednej trajektorii treningu. Dodatkowo H2 i H3 w badaniu drugim zostały oszacowane kosztowo, ale nie wykonane empirycznie. W badaniu trzecim test obejmował `439` pytań, dlatego niewielkie różnice między systemami, zwłaszcza w metrykach KILT, należy traktować z ostrożnością.

Potencjalne źródła błędów można podzielić na trzy grupy. Pierwsza dotyczy retrievalu: system mógł nie pobrać dokumentu gold albo pobrać dokument właściwy na poziomie artykułu, ale mniej użyteczny fragment tekstu. Druga dotyczy generowania: model mógł wskazać niepełną odpowiedź, błędny wariant nazwy, zbyt ogólną frazę, niepoprawną datę lub encję. Trzecia grupa wynika z ewaluacji: odpowiedź tekstowo zbliżona do poprawnej mogła nie zostać uznana za dokładne dopasowanie, a brak zgodnego provenance obniżał wynik KILT mimo częściowo poprawnej odpowiedzi.

Wnioski nie powinny być uogólniane na wszystkie możliwe warianty RAG. Dotyczą konkretnego środowiska, paczki `dataset_ks_100MB__tasks_3pct`, zastosowanych modeli, parametrów dekodowania i kosztowo ograniczonego zakresu eksperymentów. W ramach tych warunków najkorzystniejszy kompromis jakości i kosztu uzyskał potok DPR + BART, natomiast RAG-Sequence wymagałby dalszego strojenia, aby uzasadnić większą złożoność.

Najbardziej naturalnym kierunkiem dalszych prac jest powtórzenie kluczowych eksperymentów dla kilku seedów, rozszerzenie siatki `n_docs`, learning rate i parametrów dekodowania oraz ręczna analiza kategorii błędów. Warto byłoby również porównać RAG-Sequence z innymi sposobami agregacji wielu pasaży, na przykład RAG-Token, Fusion-in-Decoder albo hybrydowym BM25+DPR.

