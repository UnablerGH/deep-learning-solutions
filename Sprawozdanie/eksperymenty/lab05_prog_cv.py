# Eksperyment usprawnienia (UGŁ_U02) dla Lab05: wybór progu "recall >= 0.98"
# (a) na zbiorze walidacyjnym (114 obs., 43 złośliwe) - jak w zadaniu 3.1,
# (b) na predykcjach out-of-fold z 5-fold CV na całej części deweloperskiej (455 obs., 170 złośliwych),
#     model końcowy (Scaler + TorchMLPClassifier, konfiguracja domyślna) trenowany na całym X_dev.
# Kod definicji (dane, MLP, trening) skopiowany z komórek notebooka; ziarno SEED = 42.
# Uruchomienie: OMP_NUM_THREADS=2 python eksperyment_prog_cv.py  (CPU, ok. 1 min)
import os
os.environ.setdefault('DL_FAST', '0')
import matplotlib; matplotlib.use('Agg')
def display(x): print(x)
# ---- (z komórki notebooka nr 4)
# Importy - wszystkie biblioteki są domyślnie dostępne w Colab (bez pip install)
import os, time, copy, random, math, warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

from sklearn.datasets import load_breast_cancer, fetch_california_housing, make_classification
from sklearn.model_selection import (train_test_split, StratifiedKFold, KFold, GroupKFold,
                                     RepeatedStratifiedKFold, cross_val_score, cross_validate,
                                     ParameterSampler, GridSearchCV)
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.ensemble import (RandomForestClassifier, HistGradientBoostingClassifier,
                              HistGradientBoostingRegressor)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.dummy import DummyRegressor
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.inspection import permutation_importance
from sklearn.calibration import calibration_curve
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score, precision_score,
                             recall_score, roc_auc_score, average_precision_score, brier_score_loss,
                             confusion_matrix, ConfusionMatrixDisplay, classification_report,
                             roc_curve, precision_recall_curve, mean_absolute_error,
                             mean_squared_error, r2_score)

warnings.filterwarnings('ignore', category=UserWarning)   # mniej szumu w wyjściu (np. ostrzeżenia o nazwach cech)
pd.set_option('display.precision', 4)                       # czytelniejsze tabele
plt.rcParams['figure.dpi'] = 100
print('torch', torch.__version__)
# ---- (z komórki notebooka nr 5)
# Urządzenie: GPU, jeśli jest dostępne
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print('Urządzenie:', DEVICE)
if DEVICE.type == 'cuda':
    print('GPU:', torch.cuda.get_device_name(0))
else:
    print('Brak GPU - rozważ SZYBKI_TRYB = True (patrz niżej).')

# Tryb szybki: True przy pracy bez GPU (mniej epok, foldów i danych)
SZYBKI_TRYB = os.environ.get("DL_FAST", "0") == "1"
# SZYBKI_TRYB = True   # <- odkomentuj, jeśli pracujesz na CPU
if SZYBKI_TRYB:
    torch.set_num_threads(2)    # oszczędnie na słabszych maszynach

# Wszystkie "koszty obliczeniowe" w jednym miejscu
EPOKI_MAX   = 30  if SZYBKI_TRYB else 300   # górny limit epok (early stopping zwykle kończy wcześniej)
CIERPLIWOSC = 5   if SZYBKI_TRYB else 20    # patience dla early stopping
EPOKI_DEMO  = 15  if SZYBKI_TRYB else 150   # trening bez early stopping w demonstracji 2.3
EPOKI_REG   = 15  if SZYBKI_TRYB else 200   # limit epok dla regresji
N_FOLDS     = 3   if SZYBKI_TRYB else 5     # liczba foldów w CV
N_POWT      = 1   if SZYBKI_TRYB else 3     # liczba powtórzeń CV
N_ITER      = 3   if SZYBKI_TRYB else 15    # iteracje random search
N_BOOT      = 200 if SZYBKI_TRYB else 2000  # próby bootstrap
N_PERM      = 3   if SZYBKI_TRYB else 20    # powtórzenia permutacji w permutation importance
N_TREES     = 50  if SZYBKI_TRYB else 300   # liczba drzew w lasach losowych
N_CAL       = 2000 if SZYBKI_TRYB else None # rozmiar podzbioru California Housing (None = cały)
print('SZYBKI_TRYB =', SZYBKI_TRYB)
# ---- (z komórki notebooka nr 7)
SEED = 42

def ustaw_seed(seed=SEED):
    # Ustawia ziarna we wszystkich używanych generatorach liczb losowych
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True   # deterministyczne algorytmy cuDNN
    torch.backends.cudnn.benchmark = False      # bez autotuningu (który bywa niedeterministyczny)

ustaw_seed()
rng = np.random.default_rng(SEED)   # generator numpy do demonstracji w sekcji 5
# ---- (z komórki notebooka nr 9)
bc = load_breast_cancer(as_frame=True)          # dane jako DataFrame
X_bc = bc.data                                   # 30 cech
y_bc = (1 - bc.target).astype(int)               # PRZEKODOWANIE: 1 = złośliwy (malignant)
y_bc.name = 'zlosliwy'

print('Kształt X:', X_bc.shape)
print('Liczność klas (1 = złośliwy):')
print(y_bc.value_counts().rename({0: 'łagodny (0)', 1: 'złośliwy (1)'}))
print(f'Odsetek klasy pozytywnej (prewalencja): {y_bc.mean():.3f}')
display(X_bc.iloc[:5, :8])
# ---- (z komórki notebooka nr 12)
# Krok 1: odcinamy test (20%) - od tej chwili leży "w sejfie"
X_dev, X_test, y_dev, y_test = train_test_split(
    X_bc, y_bc, test_size=0.20, stratify=y_bc, random_state=SEED)
# Krok 2: z części deweloperskiej wydzielamy walidację (0.25 * 0.8 = 20% całości)
X_train, X_val, y_train, y_val = train_test_split(
    X_dev, y_dev, test_size=0.25, stratify=y_dev, random_state=SEED)

for nazwa, yy in [('train', y_train), ('val', y_val), ('test', y_test)]:
    print(f'{nazwa:5s}: n = {len(yy):3d}, odsetek złośliwych = {yy.mean():.3f}')

# Krok 3: skaler dopasowany WYŁĄCZNIE na train
scaler = StandardScaler().fit(X_train)
X_train_s = scaler.transform(X_train)   # fit był na train -> transform
X_val_s   = scaler.transform(X_val)     # tylko transform
X_test_s  = scaler.transform(X_test)    # tylko transform

print('\nŚrednie cech po standaryzacji (train):', X_train_s.mean(0)[:4].round(3), '...')
print('Średnie cech po standaryzacji (val):  ', X_val_s.mean(0)[:4].round(3), '... (nie są dokładnie 0 - i tak ma być!)')
# ---- (z komórki notebooka nr 15)
class TabularDataset(Dataset):
    def __init__(self, X, y):
        # Rozwiązanie: konwersja do tensorów float32; etykiety w kształcie [n, 1] (jak wyjście sieci)
        self.X = torch.as_tensor(np.asarray(X), dtype=torch.float32)
        self.y = torch.as_tensor(np.asarray(y), dtype=torch.float32).reshape(-1, 1)

    def __len__(self):
        # Rozwiązanie: liczba próbek = liczba wierszy X
        return len(self.X)

    def __getitem__(self, i):
        # Rozwiązanie: para (cechy, etykieta) dla próbki nr i
        return self.X[i], self.y[i]

# Rozwiązanie: loadery na danych ustandaryzowanych; tasujemy tylko zbiór treningowy
train_loader = DataLoader(TabularDataset(X_train_s, y_train), batch_size=32, shuffle=True)
val_loader   = DataLoader(TabularDataset(X_val_s, y_val), batch_size=256, shuffle=False)
test_loader  = DataLoader(TabularDataset(X_test_s, y_test), batch_size=256, shuffle=False)
# ---- (z komórki notebooka nr 18)
class MLP(nn.Module):
    # MLP dla danych tabelarycznych: [Linear -> ReLU -> Dropout] x len(hidden) -> Linear(n_out)
    def __init__(self, n_in, hidden=(64, 32), dropout=0.2, n_out=1):
        super().__init__()
        warstwy, d = [], n_in
        for h in hidden:                                  # kolejne warstwy ukryte
            warstwy += [nn.Linear(d, h), nn.ReLU(), nn.Dropout(dropout)]
            d = h
        warstwy.append(nn.Linear(d, n_out))               # wyjście: logit (klasyfikacja) lub wartość (regresja)
        self.net = nn.Sequential(*warstwy)

    def forward(self, x):
        return self.net(x)                                # BEZ sigmoidy - zwracamy logity

ustaw_seed()
model_demo = MLP(n_in=30).to(DEVICE)
print(model_demo)
n_param = sum(p.numel() for p in model_demo.parameters())
print('Liczba parametrów:', n_param, '= (30*64+64) + (64*32+32) + (32*1+1)')
# ---- (z komórki notebooka nr 20)
def trenuj_epoke(model, loader, loss_fn, optimizer):
    # Jedna epoka uczenia; zwraca średnią stratę treningową
    model.train()                                          # Dropout aktywny
    suma, n = 0.0, 0
    for xb, yb in loader:
        xb, yb = xb.to(DEVICE), yb.to(DEVICE)              # batch na GPU/CPU
        optimizer.zero_grad()                              # zerujemy gradienty z poprzedniego kroku
        loss = loss_fn(model(xb), yb)                      # forward + strata
        loss.backward()                                    # backprop (autograd)
        optimizer.step()                                   # aktualizacja wag
        suma += loss.item() * len(xb); n += len(xb)        # ważenie rozmiarem batcha
    return suma / n

@torch.no_grad()                                           # bez grafu obliczeń - szybciej, mniej pamięci
def ewaluuj(model, loader, loss_fn):
    # Średnia strata na zbiorze (walidacyjnym lub testowym)
    model.eval()                                           # Dropout wyłączony
    suma, n = 0.0, 0
    for xb, yb in loader:
        xb, yb = xb.to(DEVICE), yb.to(DEVICE)
        suma += loss_fn(model(xb), yb).item() * len(xb); n += len(xb)
    return suma / n

@torch.no_grad()
def przewiduj_torch(model, X, batch_size=1024):
    # Surowe wyjścia sieci (logity lub wartości regresji) jako wektor numpy
    model.eval()
    X_t = torch.as_tensor(np.asarray(X, dtype=np.float32))
    wyj = [model(X_t[i:i + batch_size].to(DEVICE)).cpu() for i in range(0, len(X_t), batch_size)]
    return torch.cat(wyj).numpy().ravel()

def proba_torch(model, X):
    # Prawdopodobieństwo klasy 1 = sigmoida z logitu
    return torch.sigmoid(torch.as_tensor(przewiduj_torch(model, X))).numpy()
# ---- (z komórki notebooka nr 25)
class EarlyStopping:
    def __init__(self, patience=10, min_delta=0.0):
        self.patience = patience          # ile epok bez poprawy tolerujemy
        self.min_delta = min_delta        # minimalna poprawa uznawana za istotną
        self.best_loss = float('inf')     # najlepsza dotąd strata walidacyjna
        self.best_state = None            # kopia wag z najlepszej epoki
        self.best_epoch = -1
        self.licznik = 0                  # liczba epok bez poprawy

    def krok(self, val_loss, model, epoka):
        # Zwraca True, gdy należy przerwać trening
        # Rozwiązanie: istotna poprawa -> zapamiętujemy stratę, epokę i GŁĘBOKĄ kopię wag, zerujemy licznik;
        # brak poprawy -> zwiększamy licznik; stop, gdy licznik osiągnie patience
        if val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.best_epoch = epoka
            self.best_state = copy.deepcopy(model.state_dict())   # deepcopy - inaczej referencje do bieżących wag
            self.licznik = 0
        else:
            self.licznik += 1
        return self.licznik >= self.patience
# ---- (z komórki notebooka nr 27)
def trenuj(model, train_loader, val_loader, loss_fn, lr=1e-3, weight_decay=1e-4,
           max_epoki=EPOKI_MAX, cierpliwosc=CIERPLIWOSC, verbose=True):
    # Pełny trening z early stopping; zwraca model z NAJLEPSZYMI wagami i historię
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    es = EarlyStopping(patience=cierpliwosc, min_delta=1e-4)
    hist = {'train_loss': [], 'val_loss': []}
    for ep in range(max_epoki):
        hist['train_loss'].append(trenuj_epoke(model, train_loader, loss_fn, optimizer))
        hist['val_loss'].append(ewaluuj(model, val_loader, loss_fn))
        if es.krok(hist['val_loss'][-1], model, ep):     # decyzja o zatrzymaniu
            break
    if es.best_state is not None:
        model.load_state_dict(es.best_state)            # przywracamy najlepsze wagi
    hist['best_epoch'] = es.best_epoch
    if verbose:
        print(f'Zatrzymano po {ep + 1} epokach; najlepsza epoka {es.best_epoch + 1}, '
              f'val_loss = {es.best_loss:.4f}')
    return model, hist
# ---- (z komórki notebooka nr 29)
ustaw_seed()
mlp_bc = MLP(n_in=30, hidden=(64, 32), dropout=0.2).to(DEVICE)
t0 = time.time()
mlp_bc, hist_bc = trenuj(mlp_bc, train_loader, val_loader, nn.BCEWithLogitsLoss(), lr=1e-3, weight_decay=1e-4)
print(f'Czas treningu: {time.time() - t0:.1f} s')

plt.figure(figsize=(7, 4))
plt.plot(hist_bc['train_loss'], label='train')
plt.plot(hist_bc['val_loss'], label='val')
plt.axvline(hist_bc['best_epoch'], ls='--', c='gray', label='przywrócona epoka')
plt.xlabel('Epoka (od 0)'); plt.ylabel('BCE'); plt.yscale('log')
plt.title('MLP z early stopping'); plt.legend(); plt.tight_layout(); plt.close('all')

# Zapis i ponowne wczytanie najlepszych wag
torch.save(mlp_bc.state_dict(), os.path.join(os.path.dirname(os.path.abspath(__file__)), '_mlp_tmp.pt'))
mlp_wczytany = MLP(n_in=30, hidden=(64, 32), dropout=0.2).to(DEVICE)       # ta sama architektura
mlp_wczytany.load_state_dict(torch.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), '_mlp_tmp.pt'), map_location=DEVICE))
roznica = np.abs(przewiduj_torch(mlp_bc, X_val_s) - przewiduj_torch(mlp_wczytany, X_val_s)).max()
print('Maksymalna różnica predykcji oryginał vs wczytany:', roznica)
# ---- (z komórki notebooka nr 31)
# Baseline: każdy model dopasowany WYŁĄCZNIE na train; porównanie na walidacji
modele_klas = {
    'LogReg': make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000)),   # skaler w środku pipeline
    'RandomForest': RandomForestClassifier(n_estimators=N_TREES, random_state=SEED),
    'HistGB': HistGradientBoostingClassifier(random_state=SEED),
}
p_val, p_test = {}, {}
for nazwa, m in modele_klas.items():
    m.fit(X_train, y_train)                         # surowe X - pipeline LogReg sam skaluje
    p_val[nazwa] = m.predict_proba(X_val)[:, 1]     # prawdopodobieństwo klasy 1 (złośliwy)
    p_test[nazwa] = m.predict_proba(X_test)[:, 1]
p_val['MLP'] = proba_torch(mlp_bc, X_val_s)         # sieć używa danych ustandaryzowanych skalerem z train
p_test['MLP'] = proba_torch(mlp_bc, X_test_s)

def metryki_klas(y, p, prog=0.5):
    # Zestaw metryk dla klasyfikacji binarnej (p = prawdopodobieństwo klasy 1)
    yhat = (p >= prog).astype(int)
    return {'ROC-AUC': roc_auc_score(y, p), 'PR-AUC (AP)': average_precision_score(y, p),
            'Brier': brier_score_loss(y, p), 'Accuracy': accuracy_score(y, yhat),
            'Recall': recall_score(y, yhat), 'Precision': precision_score(y, yhat, zero_division=0),
            'F1': f1_score(y, yhat)}

tab_val = pd.DataFrame({n: metryki_klas(y_val, p) for n, p in p_val.items()}).T
print('Metryki na WALIDACJI (próg 0.5):')
display(tab_val.round(4))
# ---- (z komórki notebooka nr 37)
# Rozwiązanie: próg wybrany na WALIDACJI (recall >= 0.98, maksymalna precyzja), ocena na TEŚCIE
prec_v, rec_v, progi_v = precision_recall_curve(y_val, p_val['MLP'])
prec_v, rec_v = prec_v[:-1], rec_v[:-1]                 # odrzucamy ostatni element (brak odpowiadającego progu)
kandydaci = np.where(rec_v >= 0.98)[0]                   # progi spełniające warunek czułości
if len(kandydaci) > 0:
    prog_opt = float(progi_v[kandydaci[np.argmax(prec_v[kandydaci])]])
else:
    prog_opt = 0.5
i_opt = int(np.searchsorted(progi_v, prog_opt))
print(f'prog_opt = {prog_opt:.4f} (walidacja: recall = {rec_v[i_opt]:.3f}, precision = {prec_v[i_opt]:.3f})')

# Precision i recall w funkcji progu (walidacja)
plt.figure(figsize=(7, 4))
plt.plot(progi_v, prec_v, label='precision (val)')
plt.plot(progi_v, rec_v, label='recall (val)')
plt.axhline(0.98, c='k', lw=0.8, alpha=0.5, label='wymagany recall = 0.98')
plt.axvline(prog_opt, c='r', ls='--', label=f'prog_opt = {prog_opt:.3f}')
plt.axvline(0.5, c='gray', ls=':', label='próg 0.5')
plt.xlabel('Próg decyzyjny'); plt.ylabel('Wartość metryki')
plt.title('MLP: precision i recall w funkcji progu (walidacja)')
plt.legend(fontsize=8); plt.grid(alpha=.3); plt.tight_layout(); plt.close('all')

def metryki_progu(y, p, prog):
    # Metryki progowe i elementy macierzy pomyłek dla zadanego progu
    tn, fp, fn, tp = confusion_matrix(y, (p >= prog).astype(int), labels=[0, 1]).ravel()
    return {'próg': prog, 'Recall': tp / (tp + fn), 'Precision': tp / (tp + fp) if tp + fp else 0.0,
            'Specificity': tn / (tn + fp), 'TP': tp, 'FN': fn, 'FP': fp, 'TN': tn}

tab_prog = pd.DataFrame([metryki_progu(y_test, p_test['MLP'], 0.5),
                         metryki_progu(y_test, p_test['MLP'], prog_opt)], index=['próg 0.5', 'prog_opt'])
print('MLP na TEŚCIE:')
display(tab_prog.round(4))

fig, axes = plt.subplots(1, 2, figsize=(9, 4))
for ax, (nazwa, prog) in zip(axes, [('próg 0.5', 0.5), ('prog_opt', prog_opt)]):
    ConfusionMatrixDisplay(confusion_matrix(y_test, (p_test['MLP'] >= prog).astype(int)),
                           display_labels=['łagodny', 'złośliwy']).plot(ax=ax, cmap='Blues', colorbar=False)
    ax.set_title(f'Test, {nazwa} = {prog:.3f}'); ax.set_xlabel('Predykcja'); ax.set_ylabel('Prawda')
plt.tight_layout(); plt.close('all')
# ---- (z komórki notebooka nr 69)
class TorchMLPClassifier(ClassifierMixin, BaseEstimator):
    # Sieć MLP z PyTorch jako estymator sklearn: można jej używać w Pipeline, cross_val_score,
    # permutation_importance. Early stopping na wewnętrznej części danych przekazanych do fit.
    def __init__(self, hidden=(64, 32), dropout=0.2, lr=1e-3, weight_decay=1e-4, batch_size=32,
                 max_epoki=EPOKI_MAX, cierpliwosc=CIERPLIWOSC, val_frac=0.15, random_state=SEED):
        # sklearn wymaga, by __init__ tylko zapisywał parametry (bez logiki) - inaczej clone() nie zadziała
        self.hidden = hidden; self.dropout = dropout; self.lr = lr; self.weight_decay = weight_decay
        self.batch_size = batch_size; self.max_epoki = max_epoki; self.cierpliwosc = cierpliwosc
        self.val_frac = val_frac; self.random_state = random_state

    def fit(self, X, y):
        X = np.asarray(X, dtype=np.float32); y = np.asarray(y).astype(int)
        self.classes_ = np.unique(y)                      # wymagane przez sklearn (np. scoring='roc_auc')
        ustaw_seed(self.random_state)                     # powtarzalność (uwaga: ustawia globalne ziarna)
        # Wewnętrzny podział TYLKO z danych treningowych -> early stopping bez wycieku
        X_tr, X_es, y_tr, y_es = train_test_split(X, y, test_size=self.val_frac, stratify=y,
                                                  random_state=self.random_state)
        tl = DataLoader(TabularDataset(X_tr, y_tr), batch_size=self.batch_size, shuffle=True)
        vl = DataLoader(TabularDataset(X_es, y_es), batch_size=1024)
        self.model_ = MLP(X.shape[1], self.hidden, self.dropout).to(DEVICE)
        self.model_, self.historia_ = trenuj(self.model_, tl, vl, nn.BCEWithLogitsLoss(), lr=self.lr,
                                             weight_decay=self.weight_decay, max_epoki=self.max_epoki,
                                             cierpliwosc=self.cierpliwosc, verbose=False)
        return self

    def predict_proba(self, X):
        p = proba_torch(self.model_, np.asarray(X, dtype=np.float32))
        return np.column_stack([1 - p, p])                # kolumny w kolejności self.classes_

    def predict(self, X):
        return self.classes_[(self.predict_proba(X)[:, 1] >= 0.5).astype(int)]

# Szybki test: sieć w pipeline ze skalerem, dopasowanie na train, ocena na walidacji
pipe_mlp = make_pipeline(StandardScaler(), TorchMLPClassifier())
pipe_mlp.fit(X_train, y_train)
print('Pipeline(Scaler, TorchMLP) - ROC-AUC na walidacji:',
      round(roc_auc_score(y_val, pipe_mlp.predict_proba(X_val)[:, 1]), 4))

# ================= EKSPERYMENT =================
torch.set_num_threads(2)
from sklearn.model_selection import cross_val_predict

def prog_dla_recall(y, p, cel=0.98):
    prec, rec, progi = precision_recall_curve(y, p)
    prec, rec = prec[:-1], rec[:-1]
    k = np.where(rec >= cel)[0]
    return float(progi[k[np.argmax(prec[k])]]) if len(k) else 0.5

wiersze = []
# (a) referencja z zadania 3.1: mlp_bc (trening na train), próg z walidacji
wiersze.append({'wariant': '(a) próg z walidacji, mlp_bc (train)', **metryki_progu(y_test, p_test['MLP'], prog_opt)})
# (b) próg z OOF 5-fold CV na X_dev; model końcowy na całym X_dev; kilka ziaren podziału CV
pipe_final = make_pipeline(StandardScaler(), TorchMLPClassifier()).fit(X_dev, y_dev)
p_test_final = pipe_final.predict_proba(X_test)[:, 1]
wiersze.append({'wariant': '(0) próg 0.5, model na X_dev', **metryki_progu(y_test, p_test_final, 0.5)})
for s_cv in [42, 1, 2]:
    cv = StratifiedKFold(5, shuffle=True, random_state=s_cv)
    p_oof = cross_val_predict(make_pipeline(StandardScaler(), TorchMLPClassifier()), X_dev, y_dev,
                              cv=cv, method='predict_proba')[:, 1]
    t = prog_dla_recall(y_dev, p_oof)
    r_oof = recall_score(y_dev, (p_oof >= t).astype(int))
    wiersze.append({'wariant': f'(b) próg z OOF CV (seed {s_cv}), model na X_dev',
                    **metryki_progu(y_test, p_test_final, t), 'recall OOF': r_oof})
tab = pd.DataFrame(wiersze).set_index('wariant')
pd.set_option('display.width', 200)
print(tab.round(4).to_string())
