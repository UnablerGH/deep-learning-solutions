# Uczenie głębokie – sprawozdanie końcowe z laboratoriów (L3–L7)

**Kurs:** Uczenie głębokie, Informatyka II st., sem. III, 2025/2026

## Wstęp

Sprawozdanie obejmuje wyniki laboratoriów L3–L7, zgodnie z wymaganiami w sekcjach „Do sprawozdania końcowego” poszczególnych notebooków. Według notebooków z L1 i L2 nic nie jest obowiązkowe; ich rozwiązania są w katalogu [`Rozwiazania/`](../Rozwiazania/). Mini-projekt nie wchodzi w zakres tego dokumentu.

**Warunki eksperymentów.** Wszystkie notebooki wykonano w pełnym trybie (`SZYBKI_TRYB = False`) na CPU (Apple Silicon, bez GPU). Środowisko: Python 3.12, TensorFlow 2.22.0, Keras 3.16.0, PyTorch 2.15.0, scikit-learn 1.9.1, ziarno losowości 42. Wszystkie liczby pochodzą z outputów notebooków w `Rozwiazania/` albo z dodatkowych skryptów w [`eksperymenty/`](eksperymenty/), co w tekście jest każdorazowo zaznaczone. Wyniki na CPU nie są bitowo powtarzalne, więc między uruchomieniami możliwe są różnice rzędu 0,1–1 p.p.

## Spis treści

1. [Lab 03 – Keras: klasyfikacja, regresja i regularyzacja](#lab-03--trenowanie-sieci-w-keras-klasyfikacja-regresja-i-regularyzacja)
2. [Lab 04 – CNN i transfer learning](#lab-04--sieci-splotowe-cnn-i-transfer-learning)
3. [Lab 05 – PyTorch, dane tabelaryczne, analiza wyników](#lab-05--głębokie-sieci-w-pytorch-dla-danych-tabelarycznych-i-rzetelna-analiza-wyników)
4. [Lab 06 – Autoenkodery i redukcja wymiarowości](#lab-06--autoenkodery-redukcja-wymiarowości-i-klasteryzacja)
5. [Lab 07 – VAE i GAN](#lab-07--modele-generatywne-vae-i-gan)
6. [Podsumowanie](#podsumowanie)

## Lab 03 – Trenowanie sieci w Keras: klasyfikacja, regresja i regularyzacja

*Warunki: obliczenia na CPU (Apple Silicon, M5), notebook w pełnym trybie (`SZYBKI_TRYB = False`), TensorFlow 2.22.0, Keras 3.16.0 (backend TensorFlow); PyTorch 2.15.0 był w środowisku, ale ten lab go nie używa. Ziarno losowości 42. Wszystkie liczby pochodzą z outputów notebooka, a w p. 5 z osobnego skryptu.*

### 1. Krzywe uczenia MLP (zad. 1.1)

Model MLP 784–256–128–10 (235 146 parametrów, zgodnie z rachunkiem ręcznym) trenowano na Fashion-MNIST (50 000 / 10 000 / 10 000) przez 15 epok, Adam (lr = 10⁻³), batch 128.

![Krzywe uczenia MLP 256-128](figures/lab03_krzywe_uczenia_mlp.png)

*Rys. 1. Strata i dokładność (train / walidacja) MLP 256-128 na Fashion-MNIST.*

Strata walidacyjna osiąga minimum w 6. epoce (0.336; prawie tyle samo w 8. – 0.337), a od 9. epoki rośnie do 0.374. Strata treningowa w tym czasie spada z 0.270 do 0.181. **Przeuczenie zaczyna się więc ok. 7.–9. epoki.** Dokładność walidacyjna stoi na poziomie ok. 0.88, a luka train–val rośnie do 0.051 (0.933 vs 0.882). Dokładność testowa po 15 epokach wynosi **0.882** (strata 0.391), więc kryteria (val ≥ 0.87, test ≥ 0.86) są spełnione. Najsłabiej rozpoznawana klasa to koszula (0.60). Najczęściej mylona para to płaszcz → sweter (119 przypadków).

### 2. Regresja – California Housing (zad. 2.1–2.2)

Podział 60/20/20, `StandardScaler` dopasowany tylko na zbiorze treningowym. MLP 8–64–64–1, MSE, Adam 10⁻³, 60 epok.

| Model (zbiór testowy, n = 4128) | MAE [100 tys. $] | RMSE [100 tys. $] |
|---|---|---|
| średnia z treningu (baseline) | 0.905 | 1.145 |
| regresja liniowa | 0.533 | 0.750 |
| MLP 64-64 | **0.360** | **0.533** |

MLP zmniejsza MAE o 32% względem regresji liniowej i spełnia kryterium MAE < 0.42. Model z callbackami (zad. 3.1: EarlyStopping, ModelCheckpoint, ReduceLROnPlateau) zatrzymał się po 67 z 200 epok. Najlepsza była epoka 57, a lr zmalał 4 razy. MAE wczytanego modelu wyniosło 0.369, czyli bardzo blisko, choć nieco gorzej niż 0.360.

![Prawda vs predykcja](figures/lab03_regresja_y_vs_pred.png)

*Rys. 2. Wartości prawdziwe i przewidziane przez MLP na zbiorze testowym, z linią y = x.*

Punkty skupiają się wokół y = x, a rozrzut rośnie z wartością domu. Widać pionowy pas przy y = 5.0: w zbiorze wartości celu są **obcięte** od góry na 500 tys. $, więc wszystkie droższe dzielnice mają tę samą etykietę. Model przewiduje dla nich wartości od ok. 1 do 5.3, w większości poniżej 5. Daje to systematyczne niedoszacowanie i duże błędy, które zawyżają RMSE. Kilka predykcji przekracza 5, czyli fizyczny limit etykiet, bo wyjście liniowe nie jest ograniczone.

### 3. Porównanie optymalizatorów (zad. 4.1)

![Porównanie optymalizatorów](figures/lab03_optymalizatory.png)

*Rys. 3. val_loss i val_accuracy MLP 784–128–10 dla czterech optymalizatorów (identyczna inicjalizacja, 10 epok).*

Najlepsze val_acc po 10 epokach: Adam 0.881, RMSprop 0.878, SGD + momentum 0.871, SGD 0.830 (val_loss: 0.337 / 0.346 / 0.358 / 0.476). Zwykły SGD uczy się wyraźnie najwolniej: po 10 epokach jego val_loss (0.48) jest wyższe niż po 1. epoce Adama czy RMSpropu (ok. 0.46). Jego krok zależy tylko od bieżącego gradientu, bez akumulacji kierunku i bez skalowania osobnego dla każdego parametru. Momentum zwiększa efektywny krok (ok. η/(1−β)) i niweluje większość różnicy. Metody adaptacyjne (RMSprop, Adam) zbiegają najszybciej. Wszystkie krzywe w 10. epoce nadal rosną, więc ranking dotyczy szybkości zbieżności, a nie wyniku końcowego. Dla Adama lr = 0.1 okazał się za duży (val_acc 0.649, strata ok. 0.8 i skacze), a lr = 10⁻⁴ za mały (strata 0.395 po 10 epokach wobec 0.265 dla 10⁻³).

### 4. Regularyzacja – hipoteza i weryfikacja (zad. 5.1–5.2, UGŁ_U01)

Konfiguracja: MLP 3×512 (932 362 parametrów), tylko 1000 obrazów treningowych, 60 epok, Adam 10⁻³.

**Hipoteza (przed uruchomieniem):** Dropout 0.5 najsilniej ograniczy przeuczenie: da najmniejszą lukę `acc − val_acc` i nie będzie wyraźnego wzrostu val_loss. L2 ograniczy wzrost val_loss, ale słabiej zmniejszy lukę. Sam BatchNorm przyspieszy trening, ale słabo ograniczy przeuczenie. BN + Dropout 0.3 da wynik pośredni.

| Wariant | najlepsza val_acc | val_acc (ost.) | acc − val_acc (ost.) | min val_loss | val_loss (ost.) |
|---|---|---|---|---|---|
| bez regularyzacji | 0.817 | 0.815 | 0.183 | 0.602 | 1.102 |
| Dropout 0.5 | 0.817 | 0.800 | **0.131** | **0.562** | **0.858** |
| L2 (λ = 10⁻³) | 0.817 | 0.786 | 0.192 | 1.135* | 1.166* |
| BatchNorm | **0.825** | **0.825** | 0.175 | 0.641 | 0.895 |
| BN + Dropout 0.3 | 0.808 | 0.768 | 0.224 | 0.581 | 1.464 |

\* Przy L2 strata zawiera karę λΣw², więc jej poziomu nie można porównywać wprost z pozostałymi wariantami.

**Weryfikacja:**
- **Dropout 0.5 – potwierdzona.** Ma najmniejszą lukę (0.131 vs 0.183) i najniższe minimum val_loss (0.562), a wzrost val_loss od minimum jest mniejszy (0.30 vs 0.50). Wzrost jednak nie znika: val_loss rośnie od ok. 15. epoki.
- **L2 – częściowo potwierdzona.** Strata walidacyjna nie ma trendu wzrostowego (końcowa tylko o 0.03 powyżej minimum), choć krzywa jest mocno zaszumiona (ok. 1.1–1.4 w drugiej połowie treningu). Luka w dokładności nie zmalała (0.192), a końcowe val_acc jest niższe (0.786).
- **BatchNorm – częściowo odrzucona.** BN dał najwyższe val_acc (0.825) i mniejszy wzrost val_loss niż model bez regularyzacji (0.895 vs 1.102). Luka spadła jednak tylko nieznacznie (0.175), więc BN rzeczywiście słabo regularyzuje. Przyspieszenia treningu nie mierzono wprost.
- **BN + Dropout 0.3 – odrzucona.** Na końcu treningu wariant wypadł najgorzej: luka 0.224, val_loss 1.464, val_acc 0.768. Prawdopodobną przyczyną jest rozjazd statystyk BN między treningiem (z Dropout) a inferencją (bez Dropout), tzw. *variance shift*.

Przy 1000 próbkach żadna metoda nie usuwa przeuczenia (luka ≥ 0.13 we wszystkich wariantach). Poza L2 minima val_loss przypadają na pierwsze ~15 epok z 60, więc przydałby się też early stopping.

### 5. Propozycja usprawnienia (UGŁ_U02)

**Propozycja:** w MLP 256-128 z zad. 1.1 dodać Dropout 0.2 po warstwach ukrytych, zastąpić Adam przez **AdamW** (weight decay 10⁻⁴) i zastosować harmonogram **CosineDecay** (lr od 10⁻³ do 0 w ciągu 15 epok). Uzasadnienie: na Rys. 1 przeuczenie zaczyna się ok. 7.–9. epoki. Dropout i rozprzężony weight decay ograniczają dopasowanie do szumu, a malejący lr stabilizuje końcową fazę treningu. W zadaniu dodatkowym sam CosineDecay doprowadził do val_acc 0.892 już w 13. epoce, wobec 0.882 bez harmonogramu.

**Eksperyment** (skrypt [`eksperymenty/lab03_usprawnienie.py`](eksperymenty/lab03_usprawnienie.py), 15 epok, batch 128, ziarna 42/43/44, CPU z 2 wątkami, ok. 20–30 s na przebieg). Oba warianty oceniono na teście tylko raz, wagami z ostatniej epoki. Średnia ± odchylenie standardowe z 3 ziaren:

| Wariant | val_acc (ost.) | min val_loss | val_loss (ost.) | acc − val_acc | test acc | test loss |
|---|---|---|---|---|---|---|
| bazowy (Adam 10⁻³) | 0.882 ± 0.001 | 0.322 ± 0.004 | 0.364 ± 0.006 | 0.052 | 0.878 ± 0.002 | 0.388 ± 0.007 |
| Dropout 0.2 + AdamW + cosine | **0.894 ± 0.002** | **0.293 ± 0.002** | **0.293 ± 0.002** | **0.022** | **0.890 ± 0.001** | **0.313 ± 0.002** |

Usprawnienie poprawiło dokładność testową o ok. 1.2 p.p. (0.878 → 0.890) przy rozrzucie między ziarnami ≤ 0.002. Luka train–val zmalała ponad dwukrotnie (0.052 → 0.022). U wariantu bazowego val_loss rośnie od 9.–10. epoki, a u usprawnionego osiąga minimum w ostatniej, 15. epoce, więc przeuczenie w tym budżecie epok zniknęło. Eksperyment nie rozdziela wkładu poszczególnych składników (brak ablacji). Bazowy wynik dla ziarna 42 (0.876) różni się nieco od notebooka (0.882), bo w notebooku stan generatora przed budową modelu był inny.


---

## Lab 04 – Sieci splotowe (CNN) i transfer learning

*Warunki eksperymentów: obliczenia na CPU (Apple Silicon, bez GPU), notebook wykonany w pełnym trybie (`DL_FAST=0`: pełny Fashion-MNIST – 50 000/10 000/10 000 obrazów, 12 epok; pełny CIFAR-10 – 45 000/5 000/10 000 obrazów, 15 epok baseline'u i do 40 epok modeli z BN; transfer learning na podzbiorze CIFAR-10 9 000/1 000/2 000 obrazów, 6 + 6 epok); TensorFlow 2.22.0, Keras 3.16.0 (backend TensorFlow; PyTorch 2.15.0 zainstalowany, w tym laboratorium nieużywany); ziarno `SEED = 42`.*

### 1. MLP vs CNN na Fashion-MNIST (UGŁ_U01)

**Hipoteza (przed treningiem):** *CNN `Conv(32)–Pool–Conv(64)–Pool–Dense(128)` osiągnie wyższą dokładność testową niż MLP 256-128 z L3, ale będzie miała więcej parametrów, bo po `Flatten` mapa 7×7×64 daje 3136 cech, a `Dense(128)` ma ok. 401 tys. wag.*

*Tabela 1. MLP vs CNN, Fashion-MNIST (te same dane, 12 epok, batch 128, Adam).*

| Model | Parametry | Test accuracy | Czas treningu (CPU) |
|---|---|---|---|
| MLP 256-128 (L3) | 235 146 | 0,8843 | 6,4 s |
| CNN 32-64 | 421 642 | **0,9164** | 58,1 s |

**Weryfikacja: hipoteza potwierdzona.** CNN jest lepsza o 3,2 p.p. (kryterium ≥ 0,91 spełnione) i ma 1,8 raza więcej parametrów, z czego ok. 95% (401 536) przypada na `Dense(128)` po `Flatten`, a same sploty mają tylko ok. 19 tys. wag. Przewaga wynika więc z budowy sieci (lokalne filtry, współdzielenie wag), a nie z liczby parametrów. Ceną jest ok. 9 razy dłuższy trening na CPU.

### 2. Krzywe uczenia na CIFAR-10: wpływ BN, Dropoutu i augmentacji

![](figures/lab04_krzywe_cifar_baseline.png)

*Rys. 1. CNN baseline (3 bloki splot + pooling, bez regularyzacji), CIFAR-10, 15 epok.* Minimum `val_loss` (ok. 0,80) przypada już w 7. epoce, potem strata walidacyjna rośnie do ok. 1,11, a train accuracy dochodzi do ok. 0,89 przy val ok. 0,71. To typowe szybkie przeuczenie.

![](figures/lab04_krzywe_cifar_bn_aug.png)

*Rys. 2. CNN z BatchNorm, Dropout (0,2–0,5) i augmentacją (flip, przesunięcie, obrót, zoom), CIFAR-10, 40 epok.* Krzywe train i walidacji idą razem, a walidacja jest nawet nieco lepsza od treningu, bo trening odbywa się na przekształconych obrazach z aktywnym Dropoutem. Skoki `val_loss` w pierwszych epokach (1, 8, 18) to efekt niestabilnych statystyk BN przy lr = 10⁻³; po redukcjach lr (`ReduceLROnPlateau`) krzywe się wygładzają.

| Model | Test acc. | Luka train − val (acc., ost. epoka) | Epoka min. `val_loss` |
|---|---|---|---|
| baseline | 0,6926 | +0,179 | 7 / 15 |
| BN + Dropout + augmentacja | **0,7841** | −0,030 | 36 / 40 |

Regularyzacja praktycznie zlikwidowała przeuczenie i podniosła dokładność o 9,2 p.p. Kryterium zad. 3.1 jest jednak spełnione **częściowo**: luka zmalała wyraźnie, ale test accuracy (0,784) jest poniżej progu 0,80. Model nie był przeuczony, tylko niedouczony: `EarlyStopping` nie zadziałał, a val accuracy rosła do końca 40. epoki.

### 3. Zestawienie wszystkich modeli CIFAR-10

*Tabela 2. Modele CIFAR-10 (zad. 6.3).*

| Model | Parametry | Trenowalne | Test accuracy | Obrazy tren. | Zbiór testowy |
|---|---|---|---|---|---|
| CNN baseline | 356 810 | 356 810 | 0,6926 | 45 000 | pełny test (10 000) |
| CNN BN + Dropout + aug | 552 362 | 551 466 | 0,7841 | 45 000 | pełny test (10 000) |
| mini-ResNet + GAP | 309 994 | 308 650 | 0,7983 | 45 000 | pełny test (10 000) |
| MobileNetV2, baza zamrożona | 2 270 794 | 12 810 | 0,8310 | 9 000 | podzbiór (2 000)* |
| MobileNetV2, fine-tuning 30 warstw | 2 270 794 | 1 539 210 | **0,8560** | 9 000 | podzbiór (2 000)* |

\* Modele transferowe oceniono na innym, losowym podzbiorze 2000 obrazów testowych (wejście przeskalowane do 96×96), więc ich wyniki nie są wprost porównywalne z wierszami 1–3.

- Mini-ResNet z GAP ma 1,78 raza mniej parametrów niż CNN z zad. 3.1 i lepszą dokładność (+1,4 p.p.). Progi zad. 4.1 („kilka razy mniej parametrów”, ≥ 0,80) nie zostały formalnie osiągnięte: brakuje 0,2 p.p., a przy zadanej architekturze sam ostatni blok residualny ma ok. 230 tys. wag.
- Transfer learning daje najlepszy wynik mimo 5 razy mniejszego zbioru treningowego. Już sama nowa głowa (12 810 wag) osiąga val accuracy 0,863 (kryterium ≥ 0,75 spełnione). Fine-tuning z lr = 10⁻⁵ dodaje 2,5 p.p. (0,831 → 0,856) bez spadku dokładności na początku etapu 2. Train accuracy rośnie jednak do ok. 0,97, a walidacyjna tylko do ok. 0,87, czyli model zaczyna się przeuczać.

### 4. Macierz pomyłek modelu transferowego

![](figures/lab04_macierz_pomylek_tl.png)

*Rys. 3. Macierz pomyłek MobileNetV2 po fine-tuningu (podzbiór testowy, 2000 obrazów; accuracy 0,856, macro F1 0,86).* Najczęściej mylone pary to **kot ↔ pies** (38 pomyłek, w tym 27 psów uznanych za koty) i **ptak ↔ jeleń** (22), a dalej kot ↔ jeleń (19) i jeleń ↔ koń (17). Wszystkie te pary to zwierzęta o podobnej sylwetce, kolorystyce i tle, a w obrazie 32×32 (nawet przeskalowanym do 96×96) giną rozróżniające szczegóły, np. pysk i uszy u kota i psa. Mały ptak lub jeleń widziany z daleka to brązowa plama na zielonym tle. Najlepiej rozpoznawane są klasy o charakterystycznym kształcie i tle: ciężarówka (F1 0,95), samochód (0,94), żaba (0,92) i statek (0,91). Najsłabsze są kot (0,76) i jeleń (0,79).

### 5. Mapy cech: warstwa płytka vs głęboka

![](figures/lab04_mapy_cech_5_1.png)

*Rys. 4. Po 8 map cech warstwy `conv_b1_1` (32×32×32, górny wiersz) i `ostatni_conv` (8×8×128, dolny wiersz) modelu z zad. 3.1 dla obrazu testowego „samolot”.* Mapy płytkie mają pełną rozdzielczość i odtwarzają kontury samolotu oraz krawędzie o różnej orientacji, bo każdy ich piksel widzi tylko okno 3×3 wejścia. Mapy głębokie mają 4 razy mniejszą rozdzielczość i pole recepcyjne obejmujące cały obraz 32×32. Kodują abstrakcyjne cechy („czy i gdzie w przybliżeniu”), nieczytelne dla człowieka.

### 6. Propozycja usprawnienia (UGŁ_U02)

Najwięcej obiecuje model transferowy, który przy 5 razy mniejszym zbiorze treningowym jest najlepszy, ale po fine-tuningu się przeucza (train ok. 0,97, walidacja ok. 0,87). Sprawdzono dwie gotowe modyfikacje z `keras.applications`, zmieniając za każdym razem jeden czynnik:
- **(a) większa rozdzielczość wejścia** (128×128 zamiast 96×96), co daje mapę 4×4 zamiast 3×3 i obiekty bliższe skali ImageNet;
- **(b) głębszy fine-tuning:** odmrożenie 60 zamiast 30 ostatnich warstw bazy, czyli dopasowanie do CIFAR-10 także cech średniego poziomu.

Eksperyment wykonano skryptem [`eksperymenty/lab04_rozdzielczosc.py`](eksperymenty/lab04_rozdzielczosc.py) na tym samym podzbiorze co w notebooku (9 000/1 000/2 000 obrazów, `SEED = 42`, 6 epok głowy z lr 10⁻³ i 6 epok fine-tuningu z lr 10⁻⁵, CPU, 3 wątki). Łączny czas to ok. 10 min. Wariant bazowy powtórzono w tym samym skrypcie, bo wyniki na CPU nie są bitowo powtarzalne: 0,8365 / 0,852 wobec 0,831 / 0,856 w notebooku.

*Tabela 3. Warianty transfer learningu MobileNetV2 (podzbiór testowy 2000 obrazów).*

| Wariant | Trenowalne (FT) | Val acc. po etapie 1 | Test acc. etap 1 | Test acc. po FT | Maks. val acc. | Czas |
|---|---|---|---|---|---|---|
| 96×96, 30 warstw (bazowy) | 1 539 210 | 0,847 | 0,8365 | 0,8520 | 0,861 | 160 s |
| (a) 128×128, 30 warstw | 1 539 210 | 0,829 | 0,8285 | 0,8435 | 0,849 | 252 s |
| (b) 96×96, 60 warstw | 1 968 522 | 0,847 | 0,8365 | **0,8645** | **0,873** | 176 s |

**Wynik.**
- Wariant (a) nie pomógł: wynik spadł o ok. 0,9 p.p., a czas wzrósł o ok. 60%. Obrazy CIFAR mają tylko 32×32 piksele, więc mocniejsze powiększenie nie wnosi nowej informacji, a rozmywa krawędzie. Do tego baza 128 px ma inne wagi ImageNet niż baza 96 px.
- Wariant (b) poprawił dokładność testową po fine-tuningu o 1,25 p.p. (0,852 → 0,865) przy pomijalnym wzroście czasu. To zgodne z intuicją: cechy średniego poziomu z ImageNet również wymagają dopasowania do małych, rozmytych obrazów CIFAR.
- Zastrzeżenie: to jedno uruchomienie na 2000 obrazach testowych, przy błędzie standardowym accuracy ok. 0,8 p.p., więc zysk (b) jest sugestią, a nie udowodnioną poprawą. Potwierdzenie wymagałoby kilku ziaren losowości.

Kolejne kroki, niesprawdzone eksperymentalnie: połączenie (b) z silniejszą augmentacją i `EarlyStopping` (przeciw przeuczeniu widocznemu w etapie 2) oraz mocniejsza baza, np. `EfficientNetB0`. Dla własnych CNN z rozdz. 2–3 najprostszym usprawnieniem jest dłuższy trening lub harmonogram lr typu cosine, bo oba modele z BN były niedouczone po 40 epokach. Tego również nie sprawdzono.


---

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


---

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


---

## Lab 07 – Modele generatywne: VAE i GAN

*Warunki: CPU (Apple Silicon, bez GPU), notebook w pełnym trybie (`DL_FAST=0`); TensorFlow 2.22.0, Keras 3.16.0 (backend TensorFlow), PyTorch 2.15.0; `SEED = 42`.*

VAE (MNIST, 60 000 obrazów, 30 epok) ma konwolucyjny enkoder i dekoder, **2-wymiarowy** latent oraz stratę BCE sumowaną po pikselach + $\beta\cdot D_{KL}$ (własny `train_step`). DCGAN (Fashion-MNIST, 60 000 obrazów, 30 epok, latent 128) trenowano z Adamem $2\cdot10^{-4}$/$\beta_1 = 0{,}5$, *non-saturating loss* i label smoothing 0,9. Końcowa strata VAE ($\beta = 1$): 149,4 (walidacja 151,0), w tym KL 6,30. KL rośnie w pierwszych epokach i się stabilizuje, więc nie ma *posterior collapse*.

### 1. Przestrzeń latentna VAE i siatka cyfr

![](figures/lab07_vae_latent_siatka.png)

*Rys. 1. `z_mean` obrazów testowych (lewo) i obrazy zdekodowane z siatki 15×15 kwantyli $\mathcal{N}(0,1)$, 5–95% (prawo).*

Przestrzeń jest w przybliżeniu regularna: jedna ciągła chmura wokół zera (średnia (0,29; −0,11), odch. std. (1,17; 0,95)). W obszarze siatki nie ma dziur, a każdy punkt dekoduje się do czytelnej cyfry. Zera leżą w lewym górnym rogu, szóstki po lewej, a jedynki tworzą łuk po prawej (do $z_1 \approx 4$). 2, 3, 5, 8 zajmują środek, a 4, 7, 9 prawą dolną część. Podobne cyfry nakładają się (3/5/8, 4/7/9), więc siatka przechodzi płynnie, np. 0 → 6 → 2 i 7 → 9 → 4. Interpolacja w latencie między 1 a 8 przechodzi przez cyfry (1 → 7 → 9 → 8), a w pikselach daje jedynie nałożenie obrazów. Ceną 2-wymiarowego latentu jest rozmycie próbek i rekonstrukcji.

### 2. Wpływ $\beta$ – hipoteza i weryfikacja (UGŁ_U01)

**Hipoteza:** *większe $\beta$ daje kody bliższe $\mathcal{N}(0, I)$ kosztem rekonstrukcji, a mniejsze odwrotnie.* Trzy VAE miały tę samą inicjalizację i trenowano je 10 epok; straty pochodzą z ostatniej epoki treningu, a rozrzut `z_mean` policzono na zbiorze testowym.

*Tabela 1. Wyniki dla różnych $\beta$ (1 uruchomienie).*

| $\beta$ | `rec_loss` (↓) | `kl_loss` | std `z_mean` |
|---|---|---|---|
| 0,1 | **144,90** | 13,27 | 1,456 |
| 1 | 148,38 | 5,86 | 1,019 |
| 4 | 154,11 | **3,85** | 0,976 |

![](figures/lab07_vae_beta_latent.png)

*Rys. 2. `z_mean` obrazów testowych dla $\beta = 0{,}1$, $1$, $4$.*

**Hipoteza potwierdzona.** KL maleje monotonicznie (13,27 → 3,85), a rekonstrukcja się pogarsza (144,9 → 154,1, +6,4%). Przy $\beta = 0{,}1$ latent jest rozciągnięty i niewycentrowany (jak w AE), a przy $\beta \ge 1$ tworzy zwartą chmurę o rozrzucie ≈ 1. Przy $\beta = 4$ nadal nie ma *posterior collapse* (KL 3,85 > 0, skupiska rozdzielone). Różnica rozrzutu między $\beta = 1$ i 4 (0,04) jest za mała, żeby uznać ją za istotną bez kilku seedów.

### 3. Trening DCGAN – straty i ewolucja próbek

![](figures/lab07_gan_straty_d.png)

*Rys. 3. Straty D i G (lewo) oraz średnie $D(x)$ i $D(G(z))$ (prawo) w epokach.*

Po okresie przejściowym (epoki 1–5) gra stabilizuje się od ok. 10. epoki: $L_D \approx 1{,}24$, $L_G \approx 1{,}0$, $D(G(z)) \approx 0{,}38$, czyli w oczekiwanych zakresach. $D(x) \approx 0{,}51$ jest poniżej oczekiwanych 0,6–0,7 (dyskryminator z Dropoutem i label smoothing jest stosunkowo słaby), ale żadna strona nie wygrywa.

![](figures/lab07_gan_ewolucja_probek.png)

*Rys. 4. Próbki z ustalonego szumu po epokach 1, 6, 12, 18, 24, 30.*

Po 1. epoce próbki to kratkowane plamy, po 6. widać sylwetki ubrań, a później dochodzą szczegóły (tekstury, nadruki). Część próbek pozostaje hybrydami (np. torba/but). **Straty nie mierzą jakości:** w epokach 10–30 są praktycznie stałe, a obrazy nadal się zmieniają. Strata każdego gracza zależy od siły przeciwnika, więc stała wartość oznacza równowagę gry, a nie poziom jakości ani różnorodności. Potwierdza to wersja PyTorch (pkt 5): jej straty były w podobnym zakresie, a próbki bezużyteczne.

### 4. Różnorodność – czy wystąpił mode collapse?

*Tabela 2. Ocena klasyfikatorem Fashion-MNIST (dokładność 0,909), po 5000 obrazów.*

| Zbiór | Entropia klas $H$ (1 = równo) | Średnia maks. pewność |
|---|---|---|
| próbki DCGAN | 0,989 | 0,763 |
| prawdziwe (test) | 0,999 | 0,900 |

![](figures/lab07_gan_rozklad_klas.png)

*Rys. 5. Rozkład klas przypisanych próbkom DCGAN i obrazom testowym.*

**Globalny mode collapse nie wystąpił:** obecnych jest wszystkie 10 klas, a udziały wynoszą od 6,3% (sandał, cienkie paski) do 14,5% (płaszcz). Próbki są też wizualnie zróżnicowane. Niższa pewność (0,76 wobec 0,90) oznacza część obrazów niejednoznacznych. Test najbliższego sąsiada w przestrzeni cech (odległości 1,9–6,4, pary podobne, ale nie identyczne) nie wskazuje na kopiowanie danych treningowych. Miara klasowa nie wykrywa jednak collapse wewnątrz klasy.

### 5. *(Opcjonalnie)* Keras vs PyTorch, FID-lite

*Tabela 3. Odległość Frécheta w 64-wymiarowych cechach klasyfikatora (FD-lite, 5000 vs 5000 obrazów testowych).*

| Model | Epoki | Czas epoki (CPU) | FD-lite (↓) |
|---|---|---|---|
| prawdziwe (druga połowa testu) | – | – | 0,40 |
| DCGAN Keras | 30 | ok. 42 s | **18,3** |
| DCGAN PyTorch | 10 | ok. 209 s | 111,9 |
| niewytrenowany G | – | – | 241,7 |

![](figures/lab07_torch_straty.png)

*Rys. 6. Straty D i G w krokach treningu wersji PyTorch.*

Kryterium FD(prawdziwe) < FD(Keras) ≪ FD(losowy) jest spełnione. Wersja PyTorch **nie** dała rozpoznawalnych ubrań. Mimo podobnych średnich strat widać dwa skoki straty G (do ok. 18 i 8,5, ten drugi tuż przed końcem), a końcowe próbki to „szachownicowe” plamy (`figures/lab07_torch_probki.png`). To typowa niestabilność GAN, a nie błąd pętli. Dłuższa epoka wynika głównie z ładowania danych obraz po obrazie (`num_workers = 0`).

### 6. Propozycja usprawnienia: EMA wag generatora (UGŁ_U02)

Średnia krocząca wag, $\mathbf{w}_{EMA} \leftarrow d\,\mathbf{w}_{EMA} + (1-d)\,\mathbf{w}$ (standard np. w StyleGAN), wygładza oscylacje G bez zmiany treningu. Powinna więc chronić przed sytuacją z PyTorch, w której końcowy stan przypadł na skok niestabilności. **Eksperyment** ([`eksperymenty/lab07_ema_generatora.py`](eksperymenty/lab07_ema_generatora.py), seed 42): ten sam DCGAN co w notebooku, 20 epok, równolegle dwie kopie EMA ($d = 0{,}999$ i $0{,}99$), po każdej epoce FD-lite i entropia klas (5000 próbek).

*Tabela 4. FD-lite (↓) / entropia klas (1 uruchomienie).*

| Epoka | G | EMA $d = 0{,}999$ | EMA $d = 0{,}99$ |
|---|---|---|---|
| 4 | 46,3 / 0,952 | 108,8 / 0,878 | 47,2 / 0,950 |
| 8 | 27,8 / 0,985 | 40,8 / 0,973 | 27,1 / 0,988 |
| 20 | 17,6 / 0,987 | 17,5 / 0,990 | **17,1** / 0,990 |

**Wynik: brak istotnej poprawy.** W fazie szybkiej poprawy EMA z $d = 0{,}999$ jest wyraźnie gorsza, bo uśrednia starsze, słabsze wagi. Po 20 epokach obie kopie są lepsze tylko o ok. 3% FD (w granicach zmienności między epokami przy jednym seedzie), a próbki wyglądają identycznie (`figures/lab07_ema_fd_20ep.png`, `figures/lab07_ema_probki_20ep.png`). Trening Keras był już stabilny (FD maleje niemal monotonicznie), więc EMA nie miała czego wygładzać. Realnego zysku spodziewamy się w treningu niestabilnym (wersja PyTorch); tego nie sprawdzono ze względu na czas epoki PyTorch na CPU.


---

## Podsumowanie

| Lab | Hipoteza / eksperyment (UGŁ_U01) | Wynik | Usprawnienie (UGŁ_U02) |
|---|---|---|---|
| L3 | Dropout / L2 / BN ograniczają przeuczenie MLP | Dropout – potwierdzona; L2 – częściowo; BN – częściowo odrzucona | Dropout + AdamW + cosine: test 0,878 → 0,890 |
| L4 | CNN > MLP na Fashion-MNIST | potwierdzona (0,916 vs 0,884); CIFAR-10: BN+aug 0,784, mini-ResNet 0,798 (próg 0,80 nieosiągnięty) | więcej odmrożonych warstw MobileNetV2: +1,25 p.p. (pojedyncze uruchomienie) |
| L5 | MLP lepszy od regresji logistycznej | niepotwierdzona (95% CI różnicy AUC zawiera 0) | próg z CV zamiast walidacji – bez poprawy |
| L6 | AE ma mniejszy błąd rekonstrukcji niż PCA, szczególnie przy małym d | częściowo (AE lepszy przy każdym d, ale największa przewaga przy d = 16–32) | CAE w detekcji anomalii – bez poprawy |
| L7 | większe β → mniejsza KL, gorsza rekonstrukcja | potwierdzona; brak mode collapse w DCGAN | EMA wag generatora – brak istotnej poprawy |

Część wyników jest negatywna albo spełnia kryteria tylko częściowo; sprawozdanie raportuje je bez upiększania, wraz z prawdopodobnymi przyczynami.
