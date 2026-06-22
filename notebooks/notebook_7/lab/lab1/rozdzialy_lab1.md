## 7.4. Badanie 1: Porównanie efektywności BM25 i DPR

Celem pierwszego badania było empiryczne porównanie dwóch metod wyszukiwania pasaży wykorzystywanych w systemach open-domain question answering: klasycznego retrievera leksykalnego **BM25** oraz retrievera gęstego **DPR**. Badanie pełniło rolę eksperymentu rozstrzygającego, który retriever należy traktować jako silniejszy komponent wejściowy dla kolejnych etapów pracy, w szczególności dla modeli generujących odpowiedzi na podstawie pobranego kontekstu.

BM25 potraktowano jako metodę bazową, ponieważ reprezentuje klasyczne, rzadkie dopasowanie terminów między pytaniem i dokumentem. DPR potraktowano jako metodę neuronową, w której pytania i pasaże są kodowane do przestrzeni wektorowej, a ranking wynika z podobieństwa reprezentacji. Porównanie było więc jednocześnie porównaniem dwóch rodzin metod: dopasowania leksykalnego i dopasowania semantycznego.

**Hipoteza badawcza H1** brzmiała następująco: DPR osiąga wyższą trafność pierwszego zwróconego pasażu niż BM25, ale wymaga większego kosztu przygotowania indeksu i większej przestrzeni dyskowej.

W badaniu przyjęto następujące pytania badawcze:

1. Która metoda osiąga wyższe `precision@1` dla tych samych pytań i tego samego Knowledge Store?
2. Czy przewaga DPR nad BM25 utrzymuje się dla różnych rozmiarów Knowledge Store?
3. Jak duża jest różnica kosztu między BM25 i DPR mierzona rozmiarem indeksu oraz czasem jego budowy?
4. Czy wzrost jakości DPR jest wystarczająco duży, aby uzasadnić używanie go w dalszych eksperymentach mimo większego kosztu?

Eksperyment przeprowadzono na wariantach Knowledge Store oznaczonych jako `1/64`, `1/512` i `1/4096`. Notacja ta oznacza ułamkową część pełnego zasobu, a nie rozmiar w megabajtach. Jest ona wygodniejsza od samego rozmiaru pliku, ponieważ kolejne warianty są zagnieżdżone i opisują proporcję względem pełnego źródła wiedzy. Wariant `1/64` odpowiadał największemu badanemu podzbiorowi, natomiast `1/4096` najmniejszemu.

| Wariant KS | Strony w KS | Pasaże | Train/dev/test | Rozmiar pasaży |
|---:|---:|---:|---:|---:|
| 1/64 | 92 243 | 387 527 | 998 / 125 / 125 | 492.2 MB |
| 1/512 | 11 531 | 47 728 | 125 / 16 / 16 | 60.5 MB |
| 1/4096 | 1 442 | 5 722 | 16 / 2 / 2 | 7.2 MB |

Dla każdego wariantu przygotowano spójny zestaw plików: pasaże Knowledge Store, podział pytań na `train`, `dev` i `test`, indeks BM25 oraz indeks DPR. Splity zawierały wyłącznie pytania, dla których co najmniej jeden dokument gold znajdował się w danym wariancie Knowledge Store. Dzięki temu wynik retrievalu nie był obniżany przez pytania nieodpowiadalne w przygotowanym zasobie.

Plan realizacji badania obejmował następujące kroki:

1. przygotowanie zagnieżdżonych wariantów Knowledge Store przy stałym seedzie `42`;
2. podział dokumentów na pasaże o długości zgodnej z wcześniejszym etapem przygotowania danych;
3. zbudowanie indeksu BM25 dla każdego wariantu;
4. zbudowanie reprezentacji DPR i indeksu FAISS dla każdego wariantu;
5. uruchomienie retrievalu BM25 i DPR na tych samych pytaniach;
6. obliczenie metryk jakościowych w formacie zgodnym z ewaluacją KILT;
7. zestawienie jakości z kosztem budowy i przechowywania indeksów.

W konfiguracji BM25 wykorzystano parametry `k1=0.9` oraz `b=0.4`. Dla obu metod zachowano te same limity pobierania: `K_PAGES=100` oraz `K_PASSAGES=1000`. W przypadku DPR pasaże kodowano modelem `facebook/dpr-ctx_encoder-single-nq-base`, a pytania modelem `facebook/dpr-question_encoder-single-nq-base`. Indeks DPR był zapisany jako indeks FAISS oparty na iloczynie skalarnym reprezentacji.

Właściwe porównanie jakości wykonano na splicie `train`, ponieważ dla niego dostępne były kompletne artefakty metryczne w paczce wynikowej badania. Splity `dev` i `test` zostały przygotowane w taki sam sposób, ale w tym raporcie pełnią głównie rolę potwierdzenia poprawności konstrukcji wariantów danych.

---

## 8.1. Badanie 1: Wyniki

Podstawową metryką jakości w badaniu było `precision@1`. Metryka ta informuje, czy pierwszy zwrócony pasaż jest zgodny z dokumentem gold powiązanym z pytaniem. W kontekście późniejszych modeli generatywnych jest to szczególnie istotne, ponieważ pierwszy lub kilka pierwszych pobranych fragmentów najczęściej stanowi bezpośredni kontekst wejściowy dla generatora.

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

Wyniki można streścić następująco: DPR był jednoznacznie lepszy jakościowo, ale kosztowniejszy obliczeniowo i pamięciowo. BM25 pozostał metodą bardzo szybką i relatywnie lekką, lecz w najważniejszym wariancie `1/64` tracił do DPR prawie jedną czwartą punktów `precision@1`.

---

## 8.2. Badanie 1: Analiza

Wyniki potwierdzają hipotezę H1 w badanym ustawieniu eksperymentalnym. DPR osiągnął wyższe `precision@1` niż BM25 dla każdego wariantu Knowledge Store, a jednocześnie wymagał większego indeksu i znacznie dłuższego procesu przygotowania. Oznacza to, że przewaga DPR nie polegała na niższym koszcie, lecz na jakości rankingu.

Najbardziej miarodajny jest wariant `1/64`, ponieważ obejmował największą liczbę pytań ewaluacyjnych: 998 przykładów ze splitu `train`. W tym ustawieniu BM25 poprawnie wskazał pierwszy pasaż dla 703 pytań, a DPR dla 943 pytań. Różnica 240 pytań jest istotna praktycznie, ponieważ w systemie generatywnym błędny pierwszy kontekst może prowadzić do odpowiedzi niepopartej właściwym dowodem. Z tego punktu widzenia przewaga DPR bezpośrednio zwiększa szansę, że generator otrzyma informację potrzebną do udzielenia odpowiedzi.

Warianty `1/512` i `1/4096` należy interpretować ostrożniej, ponieważ zawierały znacznie mniej pytań. W wariancie `1/4096` wynik DPR równy `1,0000` nie oznacza, że metoda jest bezbłędna w sensie ogólnym, lecz że poprawnie obsłużyła wszystkie 16 pytań dostępnych w tym konkretnym splicie. Mimo tego także mniejsze warianty są przydatne analitycznie, ponieważ pokazują, że przewaga DPR nie była jednorazowym efektem występującym tylko dla jednego rozmiaru Knowledge Store.

Zachowanie BM25 było mniej stabilne. Dla `1/64` metoda osiągnęła `0,7044`, dla `1/512` wzrosła do `0,8640`, a dla `1/4096` spadła do `0,8125`. Taki przebieg można interpretować jako efekt dwóch nakładających się czynników. Z jednej strony mniejszy Knowledge Store zawiera mniej dystraktorów, co może ułatwiać ranking. Z drugiej strony bardzo małe warianty mają niewiele pytań, więc pojedyncze błędy silniej wpływają na końcowy wynik. DPR był na te zmiany mniej wrażliwy i dla wszystkich wariantów pozostawał blisko maksimum.

Różnica jakości wynika z charakteru obu metod. BM25 premiuje dopasowanie terminów, dlatego dobrze działa wtedy, gdy pytanie i pasaż używają podobnych słów. W zadaniu Natural Questions pytania są jednak naturalnymi zapytaniami użytkowników, a fragmenty Wikipedii mogą wyrażać tę samą informację innym słownictwem. DPR ma w takim przypadku przewagę, ponieważ dopasowuje pytania i pasaże w przestrzeni reprezentacji gęstych. Pozwala to odnajdywać fragmenty semantycznie powiązane z pytaniem nawet wtedy, gdy zgodność leksykalna nie jest pełna.

Koszt DPR był jednak bardzo wysoki. Rozmiar indeksu był około `3,0–3,2×` większy od indeksu BM25, natomiast czas budowy był od około `263×` do około `1193×` dłuższy. Największa różnica wystąpiła dla wariantu `1/64`, gdzie przygotowanie DPR trwało ponad 14 godzin. W praktyce oznacza to, że DPR jest metodą uzasadnioną wtedy, gdy koszt budowy indeksu można ponieść jednorazowo i amortyzować w wielu eksperymentach. BM25 pozostaje natomiast bardzo użyteczny jako szybki baseline, narzędzie diagnostyczne oraz metoda do taniego sprawdzania poprawności pipeline’u.

Wyniki kosztowe wskazują również, dlaczego badanie wykonano na ułamkowych wariantach Knowledge Store. Liniowa ekstrapolacja z wariantu `1/64` sugeruje, że pełny wariant `1/1` wymagałby około 29 GB pliku pasaży, około 71 GB indeksu DPR oraz około 22 GB indeksu BM25. Nawet jeśli taka ekstrapolacja jest tylko przybliżeniem, dobrze pokazuje skalę problemu i uzasadnia prowadzenie pierwszego porównania na mniejszych, kontrolowanych wariantach.

Z perspektywy dalszych badań najważniejszy wniosek jest następujący: **DPR powinien być traktowany jako jakościowo silniejszy retriever dla kolejnych eksperymentów generatywnych**, natomiast **BM25 powinien pozostać punktem odniesienia kosztowego i jakościowym baseline’em**. Jeżeli celem jest maksymalizacja szansy, że model generujący otrzyma poprawny dowód w pierwszych pobranych pasażach, wyniki przemawiają za DPR. Jeżeli celem jest szybkie uruchomienie eksperymentu, kontrola poprawności danych lub tania analiza porównawcza, BM25 jest rozwiązaniem znacznie bardziej ekonomicznym.

Ograniczeniem badania jest to, że pełne porównanie metryczne przedstawiono dla splitu `train`, a nie dla niezależnego splitu testowego. Ponadto mniejsze warianty Knowledge Store zawierały niewielką liczbę pytań, dlatego ich wyniki należy traktować jako pomocnicze względem wariantu `1/64`. Badanie mierzyło też jakość retrievalu, a nie końcową jakość odpowiedzi generowanych przez model QA. Mimo tych ograniczeń eksperyment spełnia swoją rolę: pokazuje, że w przygotowanym środowisku DPR daje wyraźnie lepszy ranking pierwszego pasażu niż BM25, ale wymaga znacznie większych nakładów obliczeniowych.
