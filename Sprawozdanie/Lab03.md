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
