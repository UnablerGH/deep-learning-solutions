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
