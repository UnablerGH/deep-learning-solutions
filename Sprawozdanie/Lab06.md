## Lab 06 – Autoenkodery, redukcja wymiarowości i klasteryzacja

*Warunki eksperymentów: obliczenia na CPU (Apple Silicon, bez GPU), notebook wykonany w pełnym trybie (`DL_FAST=0`: pełny MNIST – 60 000 obrazów treningowych i 10 000 testowych, 20 epok dla głównych autoenkoderów, 10 epok w pętlach po wymiarze, 30 epok dla liniowego AE, 5000 punktów do klasteryzacji); TensorFlow 2.22.0, Keras 3.16.0 (backend TensorFlow), scikit-learn 1.9.1 (PyTorch 2.15.0 zainstalowany, w tym laboratorium nieużywany); ziarno `SEED = 42`.*

Dane: MNIST, piksele skalowane do $[0,1]$, obraz traktowany jako wektor $\mathbb{R}^{784}$ (AE gęsty, PCA, LDA) lub tensor $28\times28\times1$ (AE konwolucyjny). Wszystkie transformacje (PCA, SVD, LDA, autoenkodery) dopasowano wyłącznie na zbiorze treningowym; błędy rekonstrukcji (MSE na piksel) liczono na zbiorze testowym. Autoenkoder gęsty: `784-512-256-d-256-512-784` (ReLU, liniowy latent, wyjście sigmoid, strata BCE, Adam $10^{-3}$, batch 256).

### 1. PCA – wyjaśniona wariancja oraz rzuty 2D PCA / LDA

Dwie pierwsze składowe PCA wyjaśniają tylko 16,8% wariancji. Skumulowana wyjaśniona wariancja przekracza 80% przy $k_{80\%} = 44$, 90% przy $k_{90\%} = 87$ i 95% przy $k_{95\%} = 154$ składowych (zgodnie z oczekiwanymi wartościami ok. 87 i 154). MSE rekonstrukcji PCA na zbiorze testowym spada z 0,0557 ($k=2$) przez 0,0115 ($k=50$, cyfry już dobrze czytelne) do 0,0034 ($k=150$).

![](figures/lab06_pca_wariancja_k.png)

*Rys. 1. Skumulowana wyjaśniona wariancja PCA (MNIST, zbiór treningowy) z zaznaczonymi $k_{80\%}$, $k_{90\%}$, $k_{95\%}$ (oś $k$ w skali logarytmicznej; wykres odtworzony skryptem [`eksperymenty/lab06_wykres_wariancji_k.py`](eksperymenty/lab06_wykres_wariancji_k.py), wartości $k$ identyczne jak w notebooku).* Krzywa rośnie szybko do ok. 50 składowych, potem bardzo wolno: obrazy cyfr zajmują podprzestrzeń o efektywnym wymiarze rzędu kilkudziesięciu, a nie 784. Jednocześnie 2 składowe to za mało do wiernego opisu danych.

![](figures/lab06_pca_svd_lda_2d.png)

*Rys. 2. Rzuty 2D 5000 obrazów testowych: PCA, TruncatedSVD (obie metody nienadzorowane) i LDA (nadzorowana).* W PCA i SVD rozdzielają się praktycznie tylko cyfry 0 i 1, a pozostałe tworzą wspólną chmurę. LDA daje wyraźnie lepsze rozdzielenie klas (zwarte skupiska 0 i 1, mniejsze nakładanie się pozostałych grup, choć 4/7/9 i 3/5/8 dalej częściowo się pokrywają).

Porównanie nie jest symetryczne. LDA jest metodą **nadzorowaną**: korzysta z etykiet i maksymalizuje stosunek rozproszenia międzyklasowego do wewnątrzklasowego. Ponieważ $\operatorname{rank} S_B \le C-1$, daje co najwyżej 9 składowych (`n_components=10` kończy się `ValueError`), a 2 pierwsze niosą 23,9% i 20,2% separacji klas. PCA i SVD nie znają etykiet i optymalizują wariancję i rekonstrukcję, więc lepsze rozdzielenie klas w LDA nie świadczy o „lepszej” redukcji wymiarowości, tylko o innym kryterium. LDA nie nadaje się do rekonstrukcji ani do problemów bez etykiet.

### 2. Błąd rekonstrukcji w funkcji wymiaru: AE vs PCA (UGŁ_U01)

**Hipoteza:** *nieliniowy autoenkoder ma mniejszy błąd rekonstrukcji niż PCA przy każdym wymiarze przestrzeni ukrytej $d$, a jego przewaga jest największa dla małych $d$.*

Dla każdego $d \in \{2, 4, 8, 16, 32, 64\}$ wytrenowano AE gęsty (10 epok, pełny zbiór treningowy) oraz dopasowano PCA z $d$ składowymi.

*Tabela 1. MSE rekonstrukcji na zbiorze testowym.*

| $d$ | 2 | 4 | 8 | 16 | 32 | 64 |
|---|---|---|---|---|---|---|
| PCA | 0,0557 | 0,0479 | 0,0374 | 0,0269 | 0,0168 | 0,0090 |
| AE | 0,0389 | 0,0282 | 0,0165 | 0,0098 | 0,0062 | 0,0047 |
| różnica PCA − AE | 0,0168 | 0,0197 | 0,0209 | 0,0170 | 0,0107 | 0,0044 |
| stosunek PCA / AE | 1,43 | 1,70 | 2,27 | 2,73 | 2,72 | 1,94 |

![](figures/lab06_mse_d_ae_vs_pca.png)

*Rys. 3. MSE rekonstrukcji (zbiór testowy) w funkcji wymiaru $d$ dla PCA i autoenkodera (obie osie logarytmiczne).* Krzywa AE leży w całości poniżej krzywej PCA. Odstęp na skali logarytmicznej (czyli stosunek błędów) jest największy przy $d = 16$–$32$.

**Weryfikacja: hipoteza potwierdzona częściowo.**
- Część pierwsza jest **potwierdzona**: AE ma mniejszy błąd przy każdym $d$, od 1,4 raza ($d=2$) do 2,7 raza ($d=16, 32$).
- Część druga („największa przewaga dla małych $d$”) jest **odrzucona w sensie względnym**. Stosunek PCA/AE rośnie od 1,43 ($d=2$) do 2,73 ($d=16$) i spada do 1,94 ($d=64$). W sensie bezwzględnym różnica jest największa przy $d=8$ (0,021), a najmniejsza przy $d=64$ (0,004).
- Interpretacja: przy skrajnie wąskim gardle ($d=2$) także AE traci większość informacji. Przy dużym $d$ obie metody mają dość wymiarów, by dobrze opisać dane. Nieliniowość daje największy zysk przy średnich $d$.

Te wyniki potwierdzają kontrole z notebooka:
- AE z latentem 32 trenowany 20 epok osiąga MSE 0,0053 wobec 0,0168 dla PCA(32), czyli jest 3,2 raza lepszy.
- **Liniowy** AE (`784-16-784`, MSE, 30 epok) osiąga MSE 0,02691 wobec 0,02686 dla PCA(16). Wszystkie 16 kątów głównych między jego podprzestrzenią a podprzestrzenią PCA jest < 2,8° (po 1. epoce największy kąt wynosił 83,7°).

Zgodnie z wynikiem Baldiego i Hornika przewaga AE wynika więc z nieliniowości, a nie z samego uczenia gradientowego.

### 3. Klasteryzacja k-means w różnych przestrzeniach cech

K-means ($k=10$, `n_init=10`) uruchomiono na 5000 obrazach testowych w pięciu przestrzeniach cech. PCA i enkodery dopasowano na zbiorze treningowym. Silhouette liczono na podpróbce 2000 punktów.

*Tabela 2. Jakość klasteryzacji (posortowane malejąco po ARI).*

| Przestrzeń | Wymiar | ARI | NMI | Silhouette |
|---|---|---|---|---|
| latent AE 32 | 32 | **0,428** | **0,516** | 0,121 |
| surowe piksele | 784 | 0,414 | 0,512 | 0,069 |
| PCA(32) | 32 | 0,408 | 0,508 | 0,111 |
| PCA(2) | 2 | 0,249 | 0,360 | 0,362 |
| latent AE 2 | 2 | 0,195 | 0,439 | **0,461** |

**Interpretacja.**
- Najlepsza jest przestrzeń latentna AE 32, ale jej przewaga nad surowymi pikselami jest niewielka (+0,014 ARI, +0,004 NMI). ARI 0,43 jest poniżej oczekiwanego zakresu 0,5–0,7, więc kryterium zadania jest spełnione tylko częściowo. Czystość (purity) skupień w latencie AE 32 wynosi 0,624.
- Autoenkoder uczony wyłącznie rekonstrukcją zachowuje w latencie także informacje nieistotne dla tożsamości cyfry (grubość, nachylenie, styl pisma). Nic w jego funkcji celu nie wymusza zwartych, kulistych skupień, jakich oczekuje k-means. Uzyskanie takich skupień wymaga metod deep clustering (np. DEC).
- Przestrzenie 2D tracą zbyt dużo informacji: ARI wynosi 0,19–0,25. Mają jednocześnie najwyższy silhouette (0,36–0,46). Silhouette jest miarą wewnętrzną, zależną od skali i wymiaru przestrzeni, więc nie nadaje się do porównywania przestrzeni o różnym wymiarze. Do porównań między przestrzeniami służą zewnętrzne ARI i NMI, które wymagają jednak etykiet.

### 4. Detekcja anomalii błędem rekonstrukcji

AE gęsty z latentem 16 wytrenowano wyłącznie na cyfrach 0–8 z podziałem 90/10 na trening i walidację (20 epok, early stopping). Na zbiorze testowym cyfra 9 jest anomalią (1009 z 10 000 obrazów). Próg ustalono jako 95. percentyl błędu rekonstrukcji na walidacyjnych danych **normalnych**, bez użycia anomalii, co pozwala uniknąć wycieku.

*Tabela 3. Detekcja anomalii (zbiór testowy).*

| Anomalia | ROC-AUC | Próg | FPR (normalne) | Recall | Precision | F1 |
|---|---|---|---|---|---|---|
| 9 (AE, 20 epok) | 0,634 | 0,0225 | 0,042 | 0,059 | 0,136 | 0,083 |

![](figures/lab06_anomalie_hist_roc.png)

*Rys. 4. Lewy panel: rozkład błędu rekonstrukcji dla cyfr normalnych (0–8) i anomalii (9) z progiem. Prawy panel: krzywa ROC.* Rozkład błędów dziewiątek jest przesunięty w prawo, ale prawie całkowicie nakłada się na rozkład normalnych. Przy progu dającym zgodnie z założeniem ok. 4% fałszywych alarmów wykrywanych jest tylko 6% dziewiątek.

Dla porównania w zadaniu dodatkowym (10 epok, ten sam schemat) wykrywano też inne cyfry:

| Anomalia | ROC-AUC | Śr. błąd normalnych | Śr. błąd anomalii |
|---|---|---|---|
| 0 | 0,934 | 0,010 | 0,024 |
| 9 | 0,636 | 0,010 | 0,013 |
| 1 | 0,304 | 0,011 | 0,008 |

**Ograniczenia.** Błąd rekonstrukcji wykrywa obiekty *trudne do odtworzenia*, a nie po prostu obiekty *inne*:
- **0** wykrywa się dobrze (AUC 0,93): ma dużo tuszu i nietypowy kształt.
- **9** wykrywa się słabo (AUC 0,63, poniżej oczekiwanych 0,8–0,9, więc kryterium spełnione częściowo): jest bardzo podobna do 4 i 7, a AE z latentem 16 generalizuje na tyle dobrze, że rekonstruuje ją prawie tak dobrze jak cyfry normalne.
- **1** daje AUC < 0,5: prosta kreska z małą ilością tuszu jest rekonstruowana *lepiej* niż cyfry normalne.

Do tego niska precyzja przy rzadkich anomaliach sprawia, że sam ROC-AUC przecenia praktyczną użyteczność detektora.

### 5. Propozycja usprawnienia (UGŁ_U02): autoenkoder konwolucyjny w detekcji anomalii

**Uzasadnienie.** W Zadaniu 9.1 autoenkoder konwolucyjny (CAE, latent 32, 278 tys. parametrów) rekonstruował dokładniej niż AE gęsty (1,08 mln parametrów): MSE 0,0036 wobec 0,0053. Sploty modelują lokalną strukturę kresek, więc CAE mógłby lepiej odróżniać „nietypowy kształt” od „zwykłej” cyfry. Mógłby jednak równie dobrze lepiej rekonstruować również anomalie, a o skuteczności detekcji decyduje *różnica* błędów, nie ich poziom. Dlatego sprawdzono to eksperymentalnie.

**Eksperyment** (skrypt [`eksperymenty/lab06_cae_anomalie.py`](eksperymenty/lab06_cae_anomalie.py), wyniki w `eksperyment_cae_anomalie_wyniki.csv`). Ze względu na współdzieloną maszynę eksperyment ma wersję zmniejszoną:
- trening na cyfrach 0–8 z pierwszych 30 000 obrazów treningowych (podział 90/10 na trening i walidację dla progu),
- 8 epok, latent 16, BCE, Adam $10^{-3}$,
- ziarna 42 i 7, CPU z 2 wątkami,
- ocena na pełnym zbiorze testowym (anomalia = 9).

Oba modele trenowano w identycznych warunkach, więc porównanie między nimi jest uczciwe. Liczby nie są jednak bezpośrednio porównywalne z tabelą 3.

*Tabela 4. AE gęsty vs CAE w detekcji anomalii „9” (latent 16; wartości dla ziaren 42 / 7 i średnia).*

| Model | Parametry | Czas treningu [s] | Śr. błąd normalnych | Śr. błąd dziewiątek | ROC-AUC | FPR | Recall | F1 |
|---|---|---|---|---|---|---|---|---|
| AE gęsty | 1 075 488 | 25 / 26 | 0,0134 | 0,0168 | 0,639 / 0,660 (**0,649**) | 0,043 | 0,054 | **0,075** |
| CAE | 178 001 | 250 / 242 | **0,0112** | 0,0134 | 0,611 / 0,634 (0,622) | 0,048 | 0,043 | 0,058 |

**Wynik: usprawnienie nie potwierdziło się.**
- CAE rekonstruuje dokładniej (o ok. 17% niższy błąd dla cyfr normalnych) przy 6 razy mniejszej liczbie parametrów.
- Lepiej rekonstruuje jednak także dziewiątki. Stosunek średniego błędu anomalii do błędu normalnych wynosi 1,20 dla CAE wobec 1,25 dla AE gęstego.
- W efekcie ROC-AUC CAE jest niższe dla obu ziaren (średnio 0,622 wobec 0,649), a F1 przy progu z 95. percentyla spada z 0,075 do 0,058.
- Trening CAE na CPU trwa przy tym ok. 10 razy dłużej.

Wniosek: lepsza zdolność rekonstrukcji nie przekłada się na lepszą detekcję. Gdy anomalia jest kształtem bliskim klasom normalnym, silniejszy model bardziej „generalizuje” na anomalię.

**Ograniczenia:** wersja zmniejszona (połowa danych, 8 epok) i tylko 2 ziarna; różnica AUC (ok. 0,03) jest porównywalna z rozrzutem między ziarnami (ok. 0,02), więc wynik należy traktować jako brak poprawy, a nie dowód pogorszenia.

**Dalsze kierunki (niesprawdzone eksperymentalnie):** zamiast poprawiać jakość rekonstrukcji, należałoby utrudnić rekonstrukcję obiektów spoza rozkładu normalnego. Możliwe sposoby:
- mniejszy latent albo regularyzacja latentu (kara L1 jak w sparse AE, VAE z członem KL),
- trening odszumiający,
- skoring łączący błąd rekonstrukcji z odległością w przestrzeni latentnej od danych normalnych (np. odległość do $k$ najbliższych sąsiadów).
