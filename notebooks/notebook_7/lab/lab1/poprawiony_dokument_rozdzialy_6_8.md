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
4. zamrożenie indeksu FAISS i embeddingów dokumentów w eksperymentach RAG;
5. zapisywanie logów, statusów i raportów w MinIO;
6. wersjonowanie obrazów Docker przez unikalne tagi i skróty kodu;
7. użycie osobnych prefiksów MinIO dla wejść i wyjść każdego etapu.

W przypadku RAG-Sequence ważnym założeniem było oddzielenie pamięci nieparametrycznej od trenowanych parametrów modelu. Indeks FAISS, embeddingi dokumentów oraz reprezentacje przygotowane przez DPR context encoder były tworzone raz i następnie używane bez zmian we wszystkich konfiguracjach eksperymentalnych. Dzięki temu zmiany wyników można było wiązać przede wszystkim z parametrami treningu, takimi jak liczba epok, `n_docs` lub learning rate, a nie z przebudową korpusu albo zmianą indeksu retrievera.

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

Konfiguracje specyficzne dla poszczególnych badań wynikały z ich celu. W badaniu pierwszym BM25 pełnił funkcję silnej metody bazowej opartej na dopasowaniu słów i indeksie odwróconym, a DPR reprezentował podejście wykorzystujące gęste reprezentacje pytań i pasaży. W badaniach drugiego i trzeciego stałym elementem była pamięć nieparametryczna zbudowana z pasaży, embeddingów dokumentów i indeksu FAISS. Dzięki temu porównania dotyczyły przede wszystkim parametrów treningu i sposobu generacji, a nie różnic wynikających z ponownej budowy indeksu.

W badaniu stabilizacji treningu RAG-Sequence przyjęto konfigurację bazową `epochs = 1`, `n_docs = 10` oraz `learning_rate = 3e-5`. Plan zakładał sekwencyjne testowanie trzech grup parametrów:

| Hipoteza | Badany parametr | Wartości planowane |
| -------- | --------------- | ------------------ |
| B2-H1 | liczba epok | `1`, `2`, `3`, `5`, `8` |
| B2-H2 | liczba dokumentów `n_docs` | `5`, `10`, `20`, `50`, `100` |
| B2-H3 | learning rate | `5e-6`, `1e-5`, `2e-5`, `3e-5`, `5e-5` |

Plan miał charakter sekwencyjny, a nie pełnej siatki wszystkich kombinacji. Po analizie danej grupy parametrów wybierano wartość stabilną lub kosztowo uzasadnioną i dopiero na niej opierano dalsze kroki. Takie podejście ograniczało koszt obliczeniowy, ponieważ pełna siatka `epochs × n_docs × learning_rate` wymagałaby znacznie większej liczby uruchomień treningu.

Dla treningu RAG-Sequence przyjęto następujące ustawienia wspólne: batch size na urządzenie równy `1`, akumulację gradientu równą `8`, `warmup_ratio = 0.06`, `weight_decay = 0.01`, `max_grad_norm = 1.0`, obliczenia w trybie `bf16`, maksymalną długość pytania `128`, maksymalną długość pasażu `256` oraz maksymalną długość połączonego wejścia `512`. Podczas generacji stosowano `max_new_tokens = 32`, `num_beams = 4` i `no_repeat_ngram_size = 3`.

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

Badanie przeprowadzono na trzech wariantach Knowledge Store: `1/64`, `1/512` oraz `1/4096`. Dla każdego wariantu zbudowano indeks BM25 oraz indeks DPR, następnie wykonano retrieval na pytaniach ze splitu `train`. Dla każdego pytania sprawdzano, czy pierwszy zwrócony pasaż pochodził z dokumentu gold, rozumianego jako zgodność `wikipedia_id` z provenance. Równolegle rejestrowano koszt przygotowania indeksów, obejmujący czas budowy oraz rozmiar artefaktów wynikowych.

BM25 pełnił funkcję silnej metody bazowej opartej na dopasowaniu słów i indeksie odwróconym. Parametry BM25 ustawiono na `k1 = 0.9` oraz `b = 0.4`. Dla DPR wykorzystano reprezentacje gęste i indeks FAISS `IndexFlatIP`. Budowa indeksu DPR w tym badaniu była wykonywana na CPU, co miało znaczenie przy interpretacji kosztu czasowego.

Zestaw wariantów miał dwa cele. Po pierwsze pozwalał sprawdzić, czy przewaga jednej metody utrzymuje się przy różnych rozmiarach KS. Po drugie ograniczał koszt obliczeniowy, ponieważ pełny korpus wymagałby znacznie większego czasu indeksowania, szczególnie dla DPR.

Wyniki badania zapisano jako artefakty obejmujące metryki jakości retrievalu, logi budowy indeksów, pomiary kosztu oraz wykresy porównawcze. Splity `dev` i `test` zostały przygotowane w taki sam sposób, ale w tym raporcie pełnią głównie rolę potwierdzenia poprawności konstrukcji wariantów danych.

# 8. Analiza wyników badań

## 8.1. Badanie 1: Wyniki

Podstawowym wynikiem jakościowym badania było `precision@1`.

| Wariant KS | Liczba pytań train | BM25 precision@1 | BM25 top-1 trafienia | DPR precision@1 | DPR top-1 trafienia | Różnica DPR−BM25 |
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

Wyniki potwierdzają hipotezę B1-H1 w badanym ustawieniu eksperymentalnym. Przewaga DPR nie polegała na niższym koszcie, lecz na jakości rankingu. Najbardziej miarodajny jest wariant `1/64`, ponieważ obejmował największą liczbę pytań ewaluacyjnych: 998 przykładów ze splitu `train`. W tym ustawieniu BM25 poprawnie wskazał pierwszy pasaż dla 703 pytań, a DPR dla 943 pytań. Różnica 240 pytań jest istotna praktycznie, ponieważ zwiększa liczbę przypadków, w których dalszy komponent systemu otrzymuje właściwy materiał dowodowy.

Warianty `1/512` i `1/4096` należy interpretować ostrożniej, ponieważ zawierały znacznie mniej pytań. W wariancie `1/4096` wynik DPR równy `1,0000` nie oznacza, że metoda jest bezbłędna w sensie ogólnym, lecz że poprawnie obsłużyła wszystkie 16 pytań dostępnych w tym konkretnym splicie. Mimo tego także mniejsze warianty są przydatne analitycznie, ponieważ pokazują, że przewaga DPR nie była jednorazowym efektem występującym tylko dla jednego rozmiaru Knowledge Store.

Zachowanie BM25 było mniej stabilne. Najlepszy wynik BM25 pojawił się w wariancie `1/512`, a nie w największym wariancie `1/64`. Może to wynikać z mniejszej liczby kandydatów i mniejszego udziału dokumentów konkurencyjnych, które zawierają podobne słowa, ale nie są dokumentami gold. DPR był mniej podatny na ten efekt, ponieważ ranking opierał się na reprezentacjach gęstych pytania i pasaży.

Koszt DPR był jednak bardzo wysoki. Rozmiar indeksu był około `3,0–3,2×` większy od indeksu BM25, natomiast czas budowy był od około `263×` do około `1193×` dłuższy. Największa różnica wystąpiła dla wariantu `1/64`, gdzie przygotowanie DPR trwało ponad 14 godzin. W praktyce oznacza to, że DPR jest metodą uzasadnioną wtedy, gdy koszt budowy indeksu można ponieść jednorazowo i amortyzować w wielu eksperymentach. BM25 pozostaje natomiast użyteczny jako szybki baseline, narzędzie diagnostyczne oraz metoda do taniego sprawdzania poprawności pipeline’u.

Wyniki kosztowe wyjaśniają, dlaczego badanie wykonano na ułamkowych wariantach Knowledge Store. Liniowa ekstrapolacja z wariantu `1/64` sugeruje, że pełny wariant `1/1` wymagałby około 29 GB pliku pasaży, około 71 GB indeksu DPR oraz około 22 GB indeksu BM25. Nawet jeśli taka ekstrapolacja jest tylko przybliżeniem, dobrze pokazuje skalę problemu i uzasadnia prowadzenie pierwszego porównania na mniejszych, kontrolowanych wariantach.

Z perspektywy dalszych badań DPR powinien być traktowany jako jakościowo silniejszy retriever dla kolejnych eksperymentów generatywnych, natomiast BM25 powinien pozostać punktem odniesienia kosztowego i jakościowym baseline’em. Ograniczeniem badania jest to, że pełne porównanie metryczne przedstawiono dla splitu `train`, a nie dla niezależnego splitu testowego. Ponadto mniejsze warianty Knowledge Store zawierały niewielką liczbę pytań, dlatego ich wyniki należy traktować jako pomocnicze względem wariantu `1/64`. Badanie mierzyło jakość retrievalu, a nie końcową jakość odpowiedzi generowanych przez model QA.

