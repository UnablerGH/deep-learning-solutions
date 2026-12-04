## Lab 05 – Głębokie sieci w PyTorch dla danych tabelarycznych i rzetelna analiza wyników

*Warunki eksperymentów: obliczenia na CPU (Apple Silicon, bez GPU), notebook wykonany w pełnym trybie (`DL_FAST=0`: do 300 epok z early stopping, 5 foldów × 3 powtórzenia, 15 iteracji random search, 2000 prób bootstrap, 20 permutacji); PyTorch 2.15.0, scikit-learn 1.9.1 (TensorFlow 2.22.0 / Keras 3.16.0 zainstalowane, w tym laboratorium nieużywane); ziarno `SEED = 42`.*

Dane: Breast Cancer Wisconsin (569 obserwacji, 30 cech, klasa pozytywna = złośliwy, prewalencja 0,373), podział stratyfikowany 60/20/20 (train 341 / val 114 / test 114); California Housing (20 640 dzielnic, 8 cech), podział 60/20/20 (test n = 4128). Sieć: MLP `30-64-32-1` (ReLU, Dropout 0,2, AdamW, `BCEWithLogitsLoss`), early stopping na zbiorze walidacyjnym z przywróceniem najlepszych wag.

### 1. Porównanie MLP z modelami klasycznymi

Wszystkie modele dopasowano wyłącznie na zbiorze treningowym. Tabela 1 pochodzi bezpośrednio z outputu notebooka (zbiór walidacyjny); tabela 2 (zbiór testowy) została policzona skryptem [`eksperymenty/lab05_odtworzenie_metryk.py`](eksperymenty/lab05_odtworzenie_metryk.py), odtwarzającym komórki notebooka – odtworzenie jest dokładne (identyczne wszystkie wartości wypisane w notebooku, np. ROC-AUC MLP = 0,9974, Brier MLP = 0,0176).

*Tabela 1. Breast Cancer – metryki na zbiorze **walidacyjnym** (n = 114, próg 0,5).*

| Model | ROC-AUC | PR-AUC (AP) | Brier | Accuracy | Recall | F1 |
|---|---|---|---|---|---|---|
| LogReg | **0,9957** | **0,9946** | 0,0201 | 0,9737 | 0,9767 | 0,9655 |
| RandomForest (300 drzew) | 0,9916 | 0,9903 | 0,0283 | 0,9737 | 0,9535 | 0,9647 |
| HistGB | 0,9925 | 0,9900 | 0,0289 | 0,9649 | 0,9535 | 0,9535 |
| MLP | 0,9954 | 0,9943 | **0,0189** | 0,9737 | 0,9767 | 0,9655 |

*Tabela 2. Breast Cancer – metryki na zbiorze **testowym** (n = 114, próg 0,5).*

| Model | ROC-AUC | PR-AUC (AP) | Brier |
|---|---|---|---|
| LogReg | 0,9954 | 0,9936 | 0,0214 |
| RandomForest | 0,9967 | 0,9947 | 0,0308 |
| HistGB | 0,9897 | 0,9870 | 0,0268 |
| MLP | **0,9974** (95% CI bootstrap [0,9907; 1,0000]) | **0,9960** | **0,0176** |

*Tabela 3. California Housing – metryki na zbiorze **testowym** (n = 4128).*

| Model | MAE | RMSE | $R^2$ |
|---|---|---|---|
| Dummy (średnia z train) | 0,9053 | 1,1448 | −0,0001 |
| Ridge | 0,5333 | 0,7495 | 0,5713 |
| HistGB | **0,3126** | **0,4668** | **0,8337** |
| MLP `8-128-64-1` (MSE, early stopping: najlepsza epoka 109 ze 129) | 0,3443 | 0,5102 | 0,8014 |

Na Breast Cancer wszystkie modele mają ROC-AUC ≈ 0,99–1,00; różnice rzędu 0,005 przy 114 obserwacjach mieszczą się w szumie (por. pkt 2). MLP wyróżnia się jedynie najniższym Brier score, czyli najlepiej skalibrowanymi prawdopodobieństwami. W regresji MLP wyraźnie przewyższa model liniowy (MAE 0,344 vs 0,533), ale ustępuje gradient boostingowi (MAE 0,313) – zgodnie z obserwacją, że na danych tabelarycznych średniej wielkości GBDT jest zwykle co najmniej tak dobry jak MLP.

### 2. Weryfikacja hipotezy: MLP vs regresja logistyczna (UGŁ_U01)

**Hipoteza:** „MLP osiąga wyższą ROC-AUC niż regresja logistyczna na zbiorze Breast Cancer”. Weryfikacja: ręczna 5-krotna stratyfikowana CV na części deweloperskiej (455 obserwacji; skaler i podział na early stopping dopasowywane wewnątrz foldu), oba modele na tych samych foldach, porównanie różnic parami z poprawką Nadeau–Bengio ($1/J + n_{test}/n_{train}$ = 1/5 + 91/364 = 0,45 zamiast 0,2).

*Tabela 4. ROC-AUC w poszczególnych foldach (n_train = 364, n_test = 91).*

| Fold | 1 | 2 | 3 | 4 | 5 | Średnia |
|---|---|---|---|---|---|---|
| MLP | 0,9938 | 1,0000 | 0,9990 | 0,9819 | 0,9959 | 0,9941 |
| LogReg | 0,9948 | 0,9990 | 1,0000 | 0,9871 | 0,9979 | – |
| d = MLP − LogReg | −0,0010 | +0,0010 | −0,0010 | −0,0052 | −0,0021 | −0,0017 |

*Tabela 5. Przedziały ufności 95%.*

| Wielkość | Średnia | CI naiwny | CI Nadeau–Bengio |
|---|---|---|---|
| ROC-AUC MLP | 0,9941 | [0,9851; 1,0031] → obcięty [0,9851; 1] | [0,9806; 1,0076] → obcięty [0,9806; 1] |
| d = AUC(MLP) − AUC(LogReg) | −0,0017 | [−0,0045; +0,0012] | [−0,0059; +0,0026] |

**Wynik: hipoteza odrzucona (niepotwierdzona).** Skorygowany przedział dla różnicy zawiera 0, a MLP był lepszy tylko w 1 z 5 foldów; na poziomie 0,05 brak podstaw do odrzucenia $H_0$ o równości oczekiwanych AUC. Przedział skorygowany jest ok. 1,5 raza szerszy od naiwnego; przekroczenie wartości 1 przez górne granice wskazuje, że aproksymacja rozkładem t przy AUC bliskim 1 jest zgrubna, dlatego podano przedziały obcięte do [0, 1]. Powtórzona CV pipeline'u (5 × 3 = 15 dopasowań) daje zgodnie ROC-AUC MLP = 0,9943 ± 0,0066 (SD). Strojenie hiperparametrów (random search, 15 konfiguracji) również nie zmieniło wniosku: CV 0,9919–0,9948 dla wszystkich konfiguracji, najlepsza na teście 0,9980 [0,9923; 1,0000] wobec 0,9974 [0,9907; 1,0000] dla konfiguracji domyślnej.

### 3. Wyciek danych: selekcja cech przed walidacją krzyżową

Eksperyment na czystym szumie: n = 100, p = 5000 cech $\mathcal{N}(0,1)$, etykiety losowe (prawdziwa accuracy = 0,5), 5-fold CV regresji logistycznej.

*Tabela 6. Średnia accuracy w CV w zależności od liczby wybranych cech k.*

| k | 5 | 20 | 100 | 500 |
|---|---|---|---|---|
| selekcja na całym zbiorze, potem CV (wyciek) | 0,74 | 0,90 | 0,97 | 1,00 |
| selekcja w `Pipeline` (w każdym foldzie) | 0,49 | 0,47 | 0,52 | 0,51 |

![Wyciek przy selekcji cech](figures/lab05_wyciek_selekcja_cech.png)

*Rys. 1. Accuracy 5-fold CV na czystym szumie w funkcji liczby wybranych cech k: selekcja przed CV (wyciek) vs selekcja wewnątrz `Pipeline`.*

Selekcja dopasowana na całym zbiorze wybiera cechy przypadkowo skorelowane z etykietami wszystkich obserwacji – także tych, które później trafiają do foldów testowych – więc CV mierzy dopasowanie do szumu, a nie uogólnienie. Efekt rośnie z k (przy k ≥ 100 dane stają się praktycznie liniowo separowalne), podczas gdy poprawna procedura pozostaje na poziomie szansy. Analogiczny eksperyment z grupami (5 próbek na pacjentkę, 80 pacjentek, etykieta losowa) dał accuracy 0,963 (RF) i 1,000 (1-NN) przy KFold po wierszach, a 0,495 i 0,463 przy `GroupKFold` – walidacja po wierszach mierzyła rozpoznawanie pacjentki, nie diagnozy (wykres: `figures/lab05_wyciek_grupy.png`).

### 4. Dobór progu i kalibracja jako usprawnienie rozwiązania (UGŁ_U02)

**Dobór progu.** Wymaganie kliniczne: czułość ≥ 0,98 przy maksymalnej precyzji. Próg wybrano na walidacji (43 złośliwe), oceniono raz na teście (42 złośliwe).

![Precision i recall w funkcji progu](figures/lab05_prog_precision_recall.png)

*Rys. 2. Precision i recall MLP w funkcji progu na zbiorze walidacyjnym; zaznaczono `prog_opt` = 0,045 i próg 0,5.*

Ponieważ 42/43 = 0,977 < 0,98, warunek wymusza wykrycie wszystkich złośliwych przypadków walidacyjnych; recall spada z 1,0 do 0,977 tuż powyżej `prog_opt`, więc próg wyznacza jedna obserwacja („na krawędzi” warunku).

*Tabela 7. MLP na zbiorze testowym dla dwóch progów.*

| Próg | Recall | Precision | Specificity | TP | FN | FP | TN |
|---|---|---|---|---|---|---|---|
| 0,5 | 0,9524 | 0,9756 | 0,9861 | 40 | 2 | 1 | 71 |
| `prog_opt` = 0,0453 | **1,0000** | 0,8571 | 0,9028 | 42 | 0 | 7 | 65 |

![Macierze pomyłek](figures/lab05_macierze_pomylek_prog.png)

*Rys. 3. Macierze pomyłek MLP na teście dla progu 0,5 i `prog_opt`.*

Obniżenie progu usunęło oba fałszywie negatywne wyniki kosztem 6 dodatkowych fałszywych alarmów (precyzja 0,976 → 0,857). Cel 98% osiągnięto na teście, lecz z minimalnym marginesem: jeden przeoczony przypadek dałby 41/42 = 0,976.

**Kalibracja.** Skalowanie Platta dopasowano na logitach walidacyjnych ($a$ = 0,926, $b$ = −0,914).

*Tabela 8. Kalibracja na zbiorze testowym.*

| Model | Brier | ROC-AUC |
|---|---|---|
| MLP (bez kalibracji) | **0,0176** | 0,9974 |
| MLP + Platt | 0,0213 | 0,9974 |
| LogReg | 0,0214 | – |
| RandomForest | 0,0308 | – |

![Krzywe kalibracji](figures/lab05_krzywe_kalibracji.png)

*Rys. 4. Krzywe kalibracji na teście (5 przedziałów kwantylowych).*

MLP i LogReg leżą blisko przekątnej; las losowy ma typowy kształt „ściśnięty do środka” (zaniżone prawdopodobieństwa w przedziale ok. 0,6–0,65). Platt nie zmienił AUC (przekształcenie monotoniczne), ale **pogorszył** Brier – dobrze skalibrowanej sieci nie należy rekalibrować na 114 obserwacjach. Usprawnieniem wartym zastosowania jest więc dobór progu, a nie rekalibracja.

**Eksperyment: próg z walidacji krzyżowej zamiast z pojedynczej walidacji.** Hipoteza: próg wyznaczony na predykcjach out-of-fold (5-fold CV na całej części deweloperskiej: 455 obserwacji, 170 złośliwych) będzie stabilniejszy niż próg z 43 przypadków walidacyjnych. Skrypt [`eksperymenty/lab05_prog_cv.py`](eksperymenty/lab05_prog_cv.py) (CPU, ok. 20 s, ziarno 42; model końcowy Scaler + MLP trenowany na całym `X_dev`, warunek recall ≥ 0,98 na OOF, trzy ziarna podziału CV):

*Tabela 9. Wynik eksperymentu na zbiorze testowym (42 złośliwe).*

| Wariant | Próg | Recall test | Precision test | FN | FP |
|---|---|---|---|---|---|
| (a) próg z walidacji, model na train (zad. 3.1) | 0,0453 | 1,0000 | 0,8571 | 0 | 7 |
| (0) próg 0,5, model na `X_dev` | 0,5 | 0,9286 | 0,9750 | 3 | 1 |
| (b) próg z OOF CV, seed 42 | 0,0379 | 0,9762 | 0,8367 | 1 | 8 |
| (b) próg z OOF CV, seed 1 | 0,0125 | 0,9762 | 0,7885 | 1 | 11 |
| (b) próg z OOF CV, seed 2 | 0,0409 | 0,9762 | 0,8723 | 1 | 6 |

Hipoteza **nie została potwierdzona**. Próg z OOF (recall OOF = 0,982, czyli 167/170 – reguła dopuszcza tu 3 pominięcia) dał na teście recall 0,976 < 0,98 (1 FN) we wszystkich trzech wariantach, a sam próg zmieniał się z podziałem CV w zakresie 0,013–0,041, co przy podobnej czułości dawało od 6 do 11 fałszywych alarmów. Przy wymaganiu czułości bliskiej 1 i kilkudziesięciu pozytywach żadna z procedur nie daje gwarancji – realnym usprawnieniem byłoby wymaganie dolnej granicy przedziału ufności recall ≥ 0,98 (np. Wilsona lub bootstrapowego), co wymusza niższy, bardziej konserwatywny próg, oraz raportowanie czułości testowej z przedziałem. Tej wersji nie sprawdzono eksperymentalnie.

### 5. Analiza reszt regresji (California Housing)

![Analiza reszt MLP](figures/lab05_analiza_reszt.png)

*Rys. 5. MLP na teście California Housing: (a) wartość prawdziwa vs predykcja, (b) reszty vs predykcja, (c) histogram reszt; na czerwono dzielnice z celem uciętym na 5,0.*

Reszty są skupione wokół zera (średnia −0,009), ale ich rozrzut rośnie wraz z $\hat y$ (heteroskedastyczność). Cel jest ucięty na wartości 5,0 (4,8% całego zbioru, 184 dzielnice testowe): prawdziwa wartość tych domów jest ≥ 5,0, więc ich reszty są systematycznie dodatnie (średnio +0,753 wobec −0,044 dla pozostałych) i tworzą na wykresie (b) ukośną linię $r = 5 - \hat y$. Największy błąd (|r| = 3,77; $y$ = 5,00, $\hat y$ = 1,23) dotyczy właśnie takiej dzielnicy. Po wyłączeniu dzielnic z $y$ = 5,0 (obliczenie dodatkowe, skrypt [`eksperymenty/lab05_odtworzenie_metryk.py`](eksperymenty/lab05_odtworzenie_metryk.py)) MLP ma MAE = 0,324, RMSE = 0,465, $R^2$ = 0,772, a HistGB MAE = 0,296, $R^2$ = 0,807 – ranking modeli się nie zmienia. Ucięcie to artefakt procesu zbierania danych; poprawne podejście to raportowanie metryk z i bez tych obserwacji lub modelowanie celu jako zmiennej cenzurowanej.

### 6. Pipeline bez wycieku

*Uwaga: poniżej opisano pipeline zastosowany w tym laboratorium (szablon dla mini-projektu); szczegóły danych mini-projektu nie są częścią tego notebooka.*

1. **Podział:** test (20%, stratyfikowany) odcinany przed jakimkolwiek przetwarzaniem i używany jednokrotnie; pozostała część deweloperska służy do walidacji / CV. Jednostką podziału jest pacjentka (w Breast Cancer jedna obserwacja = jedna pacjentka); przy wielu próbkach na osobę konieczny jest `GroupKFold` (pkt 3).
2. **Kroki w `Pipeline`** (dopasowywane od nowa w każdym foldzie, wyłącznie na jego części treningowej): imputacja → `StandardScaler` → (opcjonalnie) selekcja cech → model; sieć PyTorch opakowana w estymator zgodny ze sklearn (`TorchMLPClassifier`), którego early stopping korzysta z wewnętrznego podziału (15%) danych przekazanych do `fit`, nigdy z foldu testowego.
3. **Decyzje** (epoka, próg, kalibrator, hiperparametry) podejmowane na walidacji lub CV części deweloperskiej; wynik CV najlepszej konfiguracji traktowany jako optymistyczny (zagnieżdżona CV na szumie: `best_score_` średnio 0,560 vs 0,507 w zagnieżdżonej CV przy prawdzie 0,5).
4. **Brak wycieku:** żaden krok uczony z danych nie widzi foldu testowego ani testu; cechy dostępne w chwili predykcji (brak cech-pośredników celu); wynik końcowy raportowany z przedziałem niepewności (bootstrap dla testu, Nadeau–Bengio dla CV).
