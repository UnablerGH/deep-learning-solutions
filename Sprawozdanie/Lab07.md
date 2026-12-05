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
