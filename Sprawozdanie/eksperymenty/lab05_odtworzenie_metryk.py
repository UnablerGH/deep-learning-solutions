import os
os.environ['DL_FAST']='0'
def display(x): print(x)
import matplotlib
matplotlib.use('Agg')
# ---- cell 4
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
# ---- cell 5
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
# ---- cell 7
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
# ---- cell 9
bc = load_breast_cancer(as_frame=True)          # dane jako DataFrame
X_bc = bc.data                                   # 30 cech
y_bc = (1 - bc.target).astype(int)               # PRZEKODOWANIE: 1 = złośliwy (malignant)
y_bc.name = 'zlosliwy'

print('Kształt X:', X_bc.shape)
print('Liczność klas (1 = złośliwy):')
print(y_bc.value_counts().rename({0: 'łagodny (0)', 1: 'złośliwy (1)'}))
print(f'Odsetek klasy pozytywnej (prewalencja): {y_bc.mean():.3f}')
display(X_bc.iloc[:5, :8])
# ---- cell 10
# Skale cech różnią się o rzędy wielkości - dlatego standaryzacja jest dla sieci konieczna
opis = X_bc.describe().T[['mean', 'std', 'min', 'max']]
display(opis.sort_values('mean', ascending=False).head(6))
display(opis.sort_values('mean').head(4))

fig, ax = plt.subplots(figsize=(9, 3.5))
ax.bar(range(X_bc.shape[1]), X_bc.std().values)          # odchylenie standardowe każdej cechy
ax.set_yscale('log')                                      # skala log - inaczej małe cechy byłyby niewidoczne
ax.set_xlabel('Indeks cechy'); ax.set_ylabel('Odchylenie standardowe (skala log)')
ax.set_title('Breast Cancer: rozrzut skal cech przed standaryzacją')
plt.tight_layout(); plt.close('all')
# ---- cell 12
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
# ---- cell 15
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
# ---- cell 16
# Komórka testowa - nie modyfikuj
xb, yb = next(iter(train_loader))
print('X batch:', xb.shape, xb.dtype)
print('y batch:', yb.shape, yb.dtype)
print('Liczba batchy w train_loader:', len(train_loader))
assert xb.shape[1] == 30 and yb.shape[1] == 1 and xb.dtype == torch.float32
# ---- cell 18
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
# ---- cell 20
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
# ---- cell 22
ustaw_seed()
model_demo = MLP(n_in=30, hidden=(64, 32), dropout=0.2).to(DEVICE)
loss_fn = nn.BCEWithLogitsLoss()
opt = torch.optim.AdamW(model_demo.parameters(), lr=1e-3, weight_decay=1e-4)

hist_tr, hist_val = [], []
t0 = time.time()
for ep in range(EPOKI_DEMO):
    hist_tr.append(trenuj_epoke(model_demo, train_loader, loss_fn, opt))
    hist_val.append(ewaluuj(model_demo, val_loader, loss_fn))
print(f'Czas: {time.time() - t0:.1f} s; najniższa strata val = {min(hist_val):.4f} w epoce {int(np.argmin(hist_val)) + 1}')

plt.figure(figsize=(7, 4))
plt.plot(range(1, EPOKI_DEMO + 1), hist_tr, label='train')
plt.plot(range(1, EPOKI_DEMO + 1), hist_val, label='val')
plt.axvline(int(np.argmin(hist_val)) + 1, ls='--', c='gray', label='minimum straty val')
plt.xlabel('Epoka'); plt.ylabel('BCE'); plt.yscale('log')
plt.title('Krzywe uczenia MLP bez early stopping'); plt.legend(); plt.tight_layout(); plt.close('all')
# ---- cell 25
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
# ---- cell 26
# Komórka testowa - nie modyfikuj
_m = nn.Linear(2, 1)
_es = EarlyStopping(patience=2)
_straty = [1.0, 0.8, 0.9, 0.7, 0.75, 0.72]
_stop = []
for _ep, _l in enumerate(_straty):
    with torch.no_grad():
        _m.weight.fill_(float(_ep))          # wagi = numer epoki, żeby sprawdzić kopię
    _stop.append(_es.krok(_l, _m, _ep))
print('Decyzje stop:', _stop)
assert _stop == [False, False, False, False, False, True], 'zła logika licznika'
assert _es.best_epoch == 3 and abs(_es.best_loss - 0.7) < 1e-9
assert float(_es.best_state['weight'][0, 0]) == 3.0, 'best_state nie jest kopią (deepcopy!)'
print('EarlyStopping działa poprawnie.')
# ---- cell 27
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
# ---- cell 29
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
torch.save(mlp_bc.state_dict(), 'mlp_breast_cancer_best.pt')
mlp_wczytany = MLP(n_in=30, hidden=(64, 32), dropout=0.2).to(DEVICE)       # ta sama architektura
mlp_wczytany.load_state_dict(torch.load('mlp_breast_cancer_best.pt', map_location=DEVICE))
roznica = np.abs(przewiduj_torch(mlp_bc, X_val_s) - przewiduj_torch(mlp_wczytany, X_val_s)).max()
print('Maksymalna różnica predykcji oryginał vs wczytany:', roznica)
# ---- cell 31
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
# ---- cell 33
# Macierz pomyłek i raport klasyfikacji dla MLP na walidacji (próg 0.5)
yhat_val_mlp = (p_val['MLP'] >= 0.5).astype(int)
print(classification_report(y_val, yhat_val_mlp, target_names=['łagodny (0)', 'złośliwy (1)'], digits=3))

fig, ax = plt.subplots(figsize=(4.5, 4))
ConfusionMatrixDisplay(confusion_matrix(y_val, yhat_val_mlp),
                       display_labels=['łagodny', 'złośliwy']).plot(ax=ax, cmap='Blues', colorbar=False)
ax.set_title('MLP - macierz pomyłek (walidacja, próg 0.5)')
ax.set_xlabel('Predykcja'); ax.set_ylabel('Prawda')
plt.tight_layout(); plt.close('all')
# ---- cell 34
# Krzywe ROC i PR dla wszystkich modeli (walidacja)
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
for nazwa, p in p_val.items():
    fpr, tpr, _ = roc_curve(y_val, p)
    axes[0].plot(fpr, tpr, label=f'{nazwa} (AUC={roc_auc_score(y_val, p):.3f})')
    prec, rec, _ = precision_recall_curve(y_val, p)
    axes[1].plot(rec, prec, label=f'{nazwa} (AP={average_precision_score(y_val, p):.3f})')
axes[0].plot([0, 1], [0, 1], 'k--', lw=1, label='losowy')
axes[0].set_xlabel('FPR (1 - specyficzność)'); axes[0].set_ylabel('TPR (czułość)'); axes[0].set_title('Krzywe ROC (walidacja)')
axes[1].axhline(y_val.mean(), color='k', ls='--', lw=1, label=f'losowy (AP = prewalencja = {y_val.mean():.2f})')
axes[1].set_xlabel('Recall'); axes[1].set_ylabel('Precision'); axes[1].set_title('Krzywe precision-recall (walidacja)')
for a in axes: a.legend(loc='lower right' if a is axes[0] else 'lower left', fontsize=8); a.grid(alpha=.3)
plt.tight_layout(); plt.close('all')
# ---- cell 37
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
# ---- cell 41
# Rozwiązanie: krzywe kalibracji na teście + skalowanie Platta dopasowane na WALIDACJI
logit_val = przewiduj_torch(mlp_bc, X_val_s).reshape(-1, 1)     # logity MLP (walidacja)
logit_test = przewiduj_torch(mlp_bc, X_test_s).reshape(-1, 1)   # logity MLP (test)
platt = LogisticRegression().fit(logit_val, y_val)               # kalibrator: sigma(a * z + b)
p_test_platt = platt.predict_proba(logit_test)[:, 1]
print(f'Platt: a = {platt.coef_[0, 0]:.3f}, b = {platt.intercept_[0]:.3f}')

krzywe = {'MLP': p_test['MLP'], 'MLP + Platt': p_test_platt,
          'LogReg': p_test['LogReg'], 'RandomForest': p_test['RandomForest']}
plt.figure(figsize=(6, 5.5))
plt.plot([0, 1], [0, 1], 'k--', lw=1, label='idealna kalibracja')
for nazwa, p in krzywe.items():
    frac_pos, mean_pred = calibration_curve(y_test, p, n_bins=5, strategy='quantile')
    plt.plot(mean_pred, frac_pos, 'o-', label=f'{nazwa} (Brier = {brier_score_loss(y_test, p):.4f})')
plt.xlabel('Średnie przewidywane prawdopodobieństwo'); plt.ylabel('Odsetek złośliwych')
plt.title('Krzywe kalibracji (test, 5 przedziałów kwantylowych)')
plt.legend(fontsize=8); plt.grid(alpha=.3); plt.tight_layout(); plt.close('all')

tab_kal = pd.DataFrame({'Brier': [brier_score_loss(y_test, p_test['MLP']), brier_score_loss(y_test, p_test_platt)],
                        'ROC-AUC': [roc_auc_score(y_test, p_test['MLP']), roc_auc_score(y_test, p_test_platt)]},
                       index=['MLP przed kalibracją', 'MLP po Platt'])
display(tab_kal.round(4))
# ---- cell 44
cal = fetch_california_housing(as_frame=True)
X_cal, y_cal = cal.data, cal.target
if N_CAL is not None and len(X_cal) > N_CAL:              # tryb szybki: losowy podzbiór
    idx = np.random.default_rng(SEED).choice(len(X_cal), N_CAL, replace=False)
    X_cal, y_cal = X_cal.iloc[idx], y_cal.iloc[idx]
print('Kształt:', X_cal.shape, '| cel min/max:', round(float(y_cal.min()), 3), round(float(y_cal.max()), 3))
print('Odsetek obserwacji z celem >= 5.0 (ucięcie):', round(float((y_cal >= 5.0).mean()), 4))

# Podział 60/20/20 - analogicznie jak wyżej
Xc_dev, Xc_test, yc_dev, yc_test = train_test_split(X_cal, y_cal, test_size=0.2, random_state=SEED)
Xc_train, Xc_val, yc_train, yc_val = train_test_split(Xc_dev, yc_dev, test_size=0.25, random_state=SEED)
sc_cal = StandardScaler().fit(Xc_train)                    # skaler tylko na train
Xc_train_s, Xc_val_s, Xc_test_s = (sc_cal.transform(a) for a in (Xc_train, Xc_val, Xc_test))

plt.figure(figsize=(6, 3.5))
plt.hist(yc_train, bins=50, color='steelblue')
plt.xlabel('Mediana wartości domu [100 tys. USD]'); plt.ylabel('Liczba dzielnic')
plt.title('Rozkład celu (train) - zwróć uwagę na pik przy 5.0'); plt.tight_layout(); plt.close('all')
# ---- cell 45
# Baseline'y regresji (dopasowanie na train, ocena na teście w zadaniu 4.1)
modele_reg = {'Dummy (średnia)': DummyRegressor(),
              'Ridge': make_pipeline(StandardScaler(), Ridge(alpha=1.0)),
              'HistGB': HistGradientBoostingRegressor(random_state=SEED)}
pred_reg_test = {}
for nazwa, m in modele_reg.items():
    m.fit(Xc_train, yc_train)
    pred_reg_test[nazwa] = m.predict(Xc_test)

def metryki_reg(y, yhat):
    return {'MAE': mean_absolute_error(y, yhat), 'RMSE': math.sqrt(mean_squared_error(y, yhat)),
            'R2': r2_score(y, yhat)}

display(pd.DataFrame({n: metryki_reg(yc_test, p) for n, p in pred_reg_test.items()}).T.round(4))
# ---- cell 47
# Rozwiązanie: MLP regresyjny (MSE) na danych ustandaryzowanych skalerem z train
ustaw_seed()
tl_cal = DataLoader(TabularDataset(Xc_train_s, yc_train), batch_size=64, shuffle=True)
vl_cal = DataLoader(TabularDataset(Xc_val_s, yc_val), batch_size=1024)
mlp_cal = MLP(n_in=8, hidden=(128, 64), dropout=0.1).to(DEVICE)
t0 = time.time()
mlp_cal, hist_cal = trenuj(mlp_cal, tl_cal, vl_cal, nn.MSELoss(), lr=1e-3, max_epoki=EPOKI_REG)
print(f'Czas treningu: {time.time() - t0:.1f} s')

pred_reg_test['MLP'] = przewiduj_torch(mlp_cal, Xc_test_s)
print('Metryki regresji na TEŚCIE:')
display(pd.DataFrame({n: metryki_reg(yc_test, p) for n, p in pred_reg_test.items()}).T.round(4))

# Analiza reszt MLP
y_t, y_p = np.asarray(yc_test), pred_reg_test['MLP']
reszty = y_t - y_p
uciete = y_t >= 5.0                                       # dzielnice z celem uciętym na 5.0
fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
axes[0].scatter(y_p[~uciete], y_t[~uciete], s=6, alpha=.4, label='pozostałe')
axes[0].scatter(y_p[uciete], y_t[uciete], s=8, alpha=.7, c='crimson', label='y = 5.0 (ucięcie)')
lim = [min(y_t.min(), y_p.min()), max(y_t.max(), y_p.max())]
axes[0].plot(lim, lim, 'k--', lw=1, label='y = ŷ')
axes[0].set_xlabel('Predykcja ŷ'); axes[0].set_ylabel('Prawda y'); axes[0].set_title('(a) y vs ŷ (test)'); axes[0].legend(fontsize=8)
axes[1].scatter(y_p[~uciete], reszty[~uciete], s=6, alpha=.4)
axes[1].scatter(y_p[uciete], reszty[uciete], s=8, alpha=.7, c='crimson')
axes[1].axhline(0, c='k', lw=1)
axes[1].set_xlabel('Predykcja ŷ'); axes[1].set_ylabel('Reszta y - ŷ'); axes[1].set_title('(b) Reszty vs ŷ (test)')
axes[2].hist(reszty, bins=50, color='steelblue')
axes[2].axvline(0, c='k', lw=1)
axes[2].set_xlabel('Reszta y - ŷ'); axes[2].set_ylabel('Liczność'); axes[2].set_title('(c) Histogram reszt (test)')
plt.tight_layout(); plt.close('all')
print(f'Średnia reszta: wszystkie = {reszty.mean():+.3f}, dzielnice z y = 5.0 = {reszty[uciete].mean():+.3f} '
      f'(n = {uciete.sum()}), pozostałe = {reszty[~uciete].mean():+.3f}')
i_max = int(np.argmax(np.abs(reszty)))                     # obserwacja o największym błędzie
print(f'Największa |reszta| = {abs(reszty[i_max]):.2f} (y = {y_t[i_max]:.2f}, ŷ = {y_p[i_max]:.2f}); jej cechy:')
display(Xc_test.iloc[[i_max]])
# ---- cell 52
cv5 = RepeatedStratifiedKFold(n_splits=5, n_repeats=N_POWT, random_state=SEED)   # te same foldy dla obu procedur

# Z WYCIEKIEM: skaler "widzi" wszystkie obserwacje, także przyszłe foldy testowe
X_dev_leak = StandardScaler().fit_transform(X_dev)
auc_leak = cross_val_score(LogisticRegression(max_iter=5000), X_dev_leak, y_dev, cv=cv5, scoring='roc_auc')

# POPRAWNIE: skaler jest krokiem pipeline'u -> dopasowywany w każdym foldzie tylko na jego train
pipe_ok = make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000))
auc_ok = cross_val_score(pipe_ok, X_dev, y_dev, cv=cv5, scoring='roc_auc')

print(f'Skaler na całości: ROC-AUC = {auc_leak.mean():.4f} +/- {auc_leak.std():.4f}')
print(f'Skaler w pipeline: ROC-AUC = {auc_ok.mean():.4f} +/- {auc_ok.std():.4f}')
print(f'Średnia różnica (parami, te same foldy): {np.mean(auc_leak - auc_ok):+.5f}')
# ---- cell 54
n_szum, p_szum, k_szum = 100, (2000 if SZYBKI_TRYB else 5000), 20
X_szum = rng.normal(size=(n_szum, p_szum))              # cechy: czysty szum
y_szum = rng.permutation(np.repeat([0, 1], n_szum // 2))  # etykiety niezależne od cech (50/50)
cv_szum = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

# Z WYCIEKIEM: selekcja cech na CAŁYM zbiorze (używa etykiet foldów testowych!)
selektor = SelectKBest(f_classif, k=k_szum).fit(X_szum, y_szum)
X_szum_sel = selektor.transform(X_szum)
acc_szum_leak = cross_val_score(LogisticRegression(max_iter=2000), X_szum_sel, y_szum, cv=cv_szum)
print(f'Selekcja przed CV:  accuracy = {acc_szum_leak.mean():.3f}  (prawdziwa wartość: 0.5!)')
# ---- cell 56
# Rozwiązanie: selekcja cech jako krok Pipeline -> dopasowywana od nowa w każdym foldzie tylko na jego train
pipe_sel = Pipeline([('select', SelectKBest(f_classif, k=k_szum)),
                     ('clf', LogisticRegression(max_iter=2000))])
acc_szum_ok = cross_val_score(pipe_sel, X_szum, y_szum, cv=cv_szum)
print(f'Selekcja w foldzie: accuracy = {acc_szum_ok.mean():.3f} +/- {acc_szum_ok.std():.3f}')

# Wpływ liczby wybieranych cech k na obie procedury
lista_k = [5, 20, 100, 500]
acc_k_leak, acc_k_ok = [], []
for k in lista_k:
    X_sel_k = SelectKBest(f_classif, k=k).fit_transform(X_szum, y_szum)          # z wyciekiem: selekcja na całości
    acc_k_leak.append(cross_val_score(LogisticRegression(max_iter=2000), X_sel_k, y_szum, cv=cv_szum).mean())
    pipe_k = Pipeline([('select', SelectKBest(f_classif, k=k)), ('clf', LogisticRegression(max_iter=2000))])
    acc_k_ok.append(cross_val_score(pipe_k, X_szum, y_szum, cv=cv_szum).mean())  # poprawnie: selekcja w foldzie
display(pd.DataFrame({'z wyciekiem': acc_k_leak, 'poprawnie (Pipeline)': acc_k_ok},
                     index=pd.Index(lista_k, name='k')).round(3))

plt.figure(figsize=(6.5, 4))
plt.plot(lista_k, acc_k_leak, 'o-', c='crimson', label='selekcja przed CV (wyciek)')
plt.plot(lista_k, acc_k_ok, 's-', c='steelblue', label='selekcja w Pipeline (poprawnie)')
plt.axhline(0.5, c='k', ls='--', lw=1, label='szansa (0.5)')
plt.xscale('log'); plt.ylim(0.2, 1.05)
plt.xlabel('Liczba wybranych cech k (skala log)'); plt.ylabel('Średnia accuracy (5-fold CV)')
plt.title(f'Czysty szum (n = {n_szum}, p = {p_szum}): wyciek przy selekcji cech')
plt.legend(fontsize=8); plt.grid(alpha=.3); plt.tight_layout(); plt.close('all')
# ---- cell 59
# Dane niezbalansowane (ok. 10% klasy 1) o umiarkowanie trudnym sygnale
X_imb, y_imb = make_classification(n_samples=600, n_features=10, n_informative=3, n_redundant=2,
                                   weights=[0.9, 0.1], class_sep=0.6, flip_y=0.05, random_state=SEED)

def oversample(X, y, gen):
    # Losowe powielanie klasy 1 do liczności klasy 0 (z powtórzeniami)
    i_min, i_maj = np.where(y == 1)[0], np.where(y == 0)[0]
    extra = gen.choice(i_min, size=len(i_maj) - len(i_min), replace=True)
    idx = np.concatenate([i_maj, i_min, extra])
    return X[idx], y[idx]

cv_imb = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
rf = RandomForestClassifier(n_estimators=N_TREES, random_state=SEED)

# Z WYCIEKIEM: oversampling całego zbioru, potem CV
X_os, y_os = oversample(X_imb, y_imb, np.random.default_rng(SEED))
f1_os_leak = cross_val_score(rf, X_os, y_os, cv=cv_imb, scoring='f1')

# POPRAWNIE: oversampling tylko w części treningowej foldu; fold testowy w oryginalnym rozkładzie
f1_os_ok = []
gen = np.random.default_rng(SEED)
for tr, te in cv_imb.split(X_imb, y_imb):
    Xtr, ytr = oversample(X_imb[tr], y_imb[tr], gen)
    rf.fit(Xtr, ytr)
    f1_os_ok.append(f1_score(y_imb[te], rf.predict(X_imb[te])))

print(f'Prewalencja klasy 1: {y_imb.mean():.3f}')
print(f'Oversampling przed CV: F1 = {f1_os_leak.mean():.3f}')
print(f'Oversampling w foldzie: F1 = {np.mean(f1_os_ok):.3f}')
# ---- cell 61
# Umiarkowany sygnał: AUC ok. 0.85
X_w, y_w = make_classification(n_samples=1000, n_features=8, n_informative=3, n_redundant=0,
                               class_sep=0.3, flip_y=0.15, random_state=SEED)
cecha_po_diagnozie = y_w + rng.normal(0, 0.4, size=len(y_w))     # skutek etykiety + szum
X_wl = np.column_stack([X_w, cecha_po_diagnozie])
nazwy_wl = [f'x{i}' for i in range(8)] + ['skierowanie_po_diagnozie']

Xa, Xb, ya, yb = train_test_split(X_wl, y_w, test_size=0.3, stratify=y_w, random_state=SEED)
hgb_bez = HistGradientBoostingClassifier(random_state=SEED).fit(Xa[:, :8], ya)
hgb_z = HistGradientBoostingClassifier(random_state=SEED).fit(Xa, ya)
print(f'ROC-AUC bez cechy-pośrednika: {roc_auc_score(yb, hgb_bez.predict_proba(Xb[:, :8])[:, 1]):.3f}')
print(f'ROC-AUC Z cechą-pośrednikiem: {roc_auc_score(yb, hgb_z.predict_proba(Xb)[:, 1]):.3f}  <- "zbyt dobre, by było prawdziwe"')

# Diagnostyka: permutation importance na zbiorze wstrzymanym
pi_wl = permutation_importance(hgb_z, Xb, yb, scoring='roc_auc', n_repeats=N_PERM, random_state=SEED)
kol = ['crimson' if n == 'skierowanie_po_diagnozie' else 'steelblue' for n in nazwy_wl]
plt.figure(figsize=(7, 3.5))
plt.barh(nazwy_wl, pi_wl.importances_mean, xerr=pi_wl.importances_std, color=kol)
plt.xlabel('Spadek ROC-AUC po permutacji cechy'); plt.title('Jedna cecha dominuje - sygnał ostrzegawczy wycieku')
plt.tight_layout(); plt.close('all')
# ---- cell 63
n_pac, m_prob, d_g = (40 if SZYBKI_TRYB else 80), 5, 20
odcisk = rng.normal(size=(n_pac, d_g))                               # "odcisk palca" każdej pacjentki
X_g = np.repeat(odcisk, m_prob, axis=0) + rng.normal(0, 0.3, size=(n_pac * m_prob, d_g))  # 5 podobnych próbek na osobę
y_pac = rng.permutation(np.repeat([0, 1], n_pac // 2))               # etykieta losowa, niezależna od cech
y_g = np.repeat(y_pac, m_prob)
grupy = np.repeat(np.arange(n_pac), m_prob)                          # identyfikator pacjentki

modele_g = {'RandomForest': RandomForestClassifier(n_estimators=N_TREES, random_state=SEED),
            'kNN (k=1)': KNeighborsClassifier(n_neighbors=1)}
kf = KFold(n_splits=5, shuffle=True, random_state=SEED)              # losowy podział WIERSZY
acc_kf = {n: cross_val_score(m, X_g, y_g, cv=kf).mean() for n, m in modele_g.items()}
for n, a in acc_kf.items():
    print(f'{n:13s} KFold po wierszach: accuracy = {a:.3f}   (prawdziwa wartość: 0.5)')
# ---- cell 65
# Rozwiązanie: GroupKFold - wszystkie próbki pacjentki po jednej stronie podziału
gkf = GroupKFold(n_splits=5)
acc_gkf = {n: cross_val_score(m, X_g, y_g, cv=gkf, groups=grupy).mean() for n, m in modele_g.items()}
for n in modele_g:
    print(f'{n:13s} KFold = {acc_kf[n]:.3f} | GroupKFold = {acc_gkf[n]:.3f}')

# Kontrola rozłączności pacjentek między train i test
for tr, te in gkf.split(X_g, y_g, grupy):
    assert not (set(grupy[tr]) & set(grupy[te])), 'pacjentka w train i test!'
print('GroupKFold: w żadnym foldzie pacjentka nie występuje jednocześnie w train i test.')
n_przec = sum(len(set(grupy[tr]) & set(grupy[te])) > 0 for tr, te in kf.split(X_g, y_g))
print(f'KFold: niepuste przecięcie pacjentek train/test w {n_przec} z {kf.get_n_splits()} foldów.')

# Wykres słupkowy KFold vs GroupKFold
x = np.arange(len(modele_g)); szer = 0.35
plt.figure(figsize=(6.5, 4))
plt.bar(x - szer / 2, [acc_kf[n] for n in modele_g], szer, label='KFold (po wierszach)', color='crimson')
plt.bar(x + szer / 2, [acc_gkf[n] for n in modele_g], szer, label='GroupKFold (po pacjentkach)', color='steelblue')
plt.axhline(0.5, c='k', ls='--', lw=1, label='szansa (0.5)')
plt.xticks(x, list(modele_g)); plt.ylim(0, 1.1); plt.ylabel('Średnia accuracy (5-fold CV)')
plt.title('Etykieta losowa per pacjentka: podział po wierszach vs po grupach')
plt.legend(fontsize=8, loc='upper right'); plt.tight_layout(); plt.close('all')
# ---- cell 68
# Przykład kompletnego pipeline'u sklearn: wszystkie kroki "uczone z danych" są wewnątrz
pipe_pelny = Pipeline([
    ('imputer', SimpleImputer(strategy='median')),    # (tu brak braków danych, ale krok jest bezpieczny)
    ('scaler', StandardScaler()),
    ('select', SelectKBest(f_classif, k=15)),
    ('clf', LogisticRegression(max_iter=5000)),
])
wyn = cross_validate(pipe_pelny, X_dev, y_dev, cv=StratifiedKFold(5, shuffle=True, random_state=SEED),
                     scoring=['roc_auc', 'balanced_accuracy'], return_estimator=True)
print('ROC-AUC per fold:', wyn['test_roc_auc'].round(4))
# Każdy fold wybrał (nieco) inne cechy - to normalne i to właśnie musi zostać uwzględnione w ocenie
for i, est in enumerate(wyn['estimator'][:3]):
    wybrane = np.array(X_dev.columns)[est.named_steps['select'].get_support()]
    print(f'fold {i}: {sorted(wybrane)[:5]} ...')
# ---- cell 69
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
# ---- cell 71
# Demonstracja: powtórzona stratyfikowana CV sieci w pipeline (część deweloperska, test nietknięty)
cv_rep = RepeatedStratifiedKFold(n_splits=N_FOLDS, n_repeats=N_POWT, random_state=SEED)
t0 = time.time()
wyn_mlp_cv = cross_validate(make_pipeline(StandardScaler(), TorchMLPClassifier()), X_dev, y_dev, cv=cv_rep,
                            scoring=['roc_auc', 'average_precision', 'balanced_accuracy'])
print(f'Czas: {time.time() - t0:.1f} s, liczba dopasowań: {len(wyn_mlp_cv["test_roc_auc"])}')
for m in ['roc_auc', 'average_precision', 'balanced_accuracy']:
    a = wyn_mlp_cv['test_' + m]
    print(f'{m:18s}: {a.mean():.4f} +/- {a.std(ddof=1):.4f} (SD)')
# ---- cell 72
# Demonstracja: bootstrap 95% CI dla ROC-AUC MLP na zbiorze testowym
def bootstrap_ci(y, p, metryka, B=N_BOOT, seed=SEED):
    g = np.random.default_rng(seed); y = np.asarray(y); wyn = []
    for _ in range(B):
        idx = g.integers(0, len(y), len(y))           # losowanie ze zwracaniem
        if len(np.unique(y[idx])) < 2:                # AUC wymaga obu klas w próbie
            continue
        wyn.append(metryka(y[idx], p[idx]))
    return np.percentile(wyn, [2.5, 97.5]), np.array(wyn)

(lo, hi), boot = bootstrap_ci(y_test, p_test['MLP'], roc_auc_score)
print(f'MLP test ROC-AUC = {roc_auc_score(y_test, p_test["MLP"]):.4f}, 95% CI bootstrap: [{lo:.4f}, {hi:.4f}]')
plt.figure(figsize=(6, 3.5))
plt.hist(boot, bins=40, color='slategray')
plt.axvline(lo, c='r', ls='--', label='2.5%'); plt.axvline(hi, c='r', ls='--', label='97.5%')
plt.xlabel('ROC-AUC w próbie bootstrap'); plt.ylabel('Liczność'); plt.title('Rozkład bootstrap ROC-AUC (test)')
plt.legend(); plt.tight_layout(); plt.close('all')
# ---- cell 74
def przedzialy(a, n_test, n_train, poziom=0.95):
    # Zwraca (średnia, CI naiwny, CI skorygowany Nadeau-Bengio)
    a = np.asarray(a); J = len(a); s2 = a.var(ddof=1); tq = stats.t.ppf(0.5 + poziom / 2, J - 1)
    naiw = tq * math.sqrt(s2 / J)
    kor = tq * math.sqrt((1 / J + n_test / n_train) * s2)
    return a.mean(), (a.mean() - naiw, a.mean() + naiw), (a.mean() - kor, a.mean() + kor)

# Rozwiązanie: ręczna CV - skaler i podział na early stopping dopasowywane wewnątrz każdego foldu
skf = StratifiedKFold(N_FOLDS, shuffle=True, random_state=SEED)
Xd, yd = np.asarray(X_dev, dtype=np.float32), np.asarray(y_dev)
wiersze = []
t0 = time.time()
for j, (tr, te) in enumerate(skf.split(Xd, yd)):
    sc = StandardScaler().fit(Xd[tr])                                # skaler tylko na train foldu
    Xtr_s, Xte_s = sc.transform(Xd[tr]), sc.transform(Xd[te])
    X_a, X_es, y_a, y_es = train_test_split(Xtr_s, yd[tr], test_size=0.15, stratify=yd[tr],
                                            random_state=SEED)       # 15% train foldu na early stopping
    ustaw_seed()
    tl = DataLoader(TabularDataset(X_a, y_a), batch_size=32, shuffle=True)
    vl = DataLoader(TabularDataset(X_es, y_es), batch_size=1024)
    mlp_f, _ = trenuj(MLP(30).to(DEVICE), tl, vl, nn.BCEWithLogitsLoss(), verbose=False)
    auc_mlp = roc_auc_score(yd[te], proba_torch(mlp_f, Xte_s))
    logreg_f = make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000)).fit(Xd[tr], yd[tr])
    auc_lr = roc_auc_score(yd[te], logreg_f.predict_proba(Xd[te])[:, 1])   # te same foldy
    wiersze.append({'n_train': len(tr), 'n_test': len(te), 'AUC MLP': auc_mlp,
                    'AUC LogReg': auc_lr, 'd = MLP - LogReg': auc_mlp - auc_lr})
tab_cv = pd.DataFrame(wiersze, index=pd.Index(range(1, N_FOLDS + 1), name='fold'))
print(f'Czas: {time.time() - t0:.1f} s')
display(tab_cv.round(4))

n_te, n_tr = tab_cv['n_test'].mean(), tab_cv['n_train'].mean()
obetnij = lambda ci: (max(ci[0], 0.0), min(ci[1], 1.0))             # AUC leży w [0, 1]
sr, ci_n, ci_k = przedzialy(tab_cv['AUC MLP'], n_te, n_tr)
print(f'MLP ROC-AUC: średnia = {sr:.4f}')
print(f'  CI 95% naiwny:          [{ci_n[0]:.4f}, {ci_n[1]:.4f}]  -> obcięty do [0,1]: [{obetnij(ci_n)[0]:.4f}, {obetnij(ci_n)[1]:.4f}]')
print(f'  CI 95% Nadeau-Bengio:   [{ci_k[0]:.4f}, {ci_k[1]:.4f}]  -> obcięty do [0,1]: [{obetnij(ci_k)[0]:.4f}, {obetnij(ci_k)[1]:.4f}]')
sr_d, ci_n_d, ci_k_d = przedzialy(tab_cv['d = MLP - LogReg'], n_te, n_tr)
print(f'Różnica AUC(MLP) - AUC(LogReg): średnia = {sr_d:+.4f}')
print(f'  CI 95% naiwny:          [{ci_n_d[0]:+.4f}, {ci_n_d[1]:+.4f}]')
print(f'  CI 95% Nadeau-Bengio:   [{ci_k_d[0]:+.4f}, {ci_k_d[1]:+.4f}]  -> zawiera 0: {ci_k_d[0] <= 0 <= ci_k_d[1]}')
# ---- cell 78
# Rozwiązanie: permutation importance na TEŚCIE dla pipeline'u MLP i dla HistGB
pi_mlp = permutation_importance(pipe_mlp, X_test, y_test, scoring='roc_auc', n_repeats=N_PERM, random_state=SEED)
pi_hgb = permutation_importance(modele_klas['HistGB'], X_test, y_test, scoring='roc_auc',
                                n_repeats=N_PERM, random_state=SEED)

top10 = {}
fig, axes = plt.subplots(1, 2, figsize=(15, 5))
for ax, (nazwa, pi) in zip(axes, [('MLP (Scaler + TorchMLP)', pi_mlp), ('HistGB', pi_hgb)]):
    s = pd.DataFrame({'mean': pi.importances_mean, 'std': pi.importances_std},
                     index=X_test.columns).sort_values('mean', ascending=False).head(10)
    top10[nazwa] = list(s.index)
    ax.barh(s.index[::-1], s['mean'][::-1], xerr=s['std'][::-1], color='steelblue')   # najważniejsza na górze
    ax.axvline(0, c='k', lw=0.8)
    ax.set_xlabel('Spadek ROC-AUC po permutacji (test)'); ax.set_title(f'{nazwa}: top-10 cech')
plt.tight_layout(); plt.close('all')

wspolne = [c for c in top10['MLP (Scaler + TorchMLP)'] if c in top10['HistGB']]
print(f'Cechy w top-10 obu modeli ({len(wspolne)}):', wspolne)

# Korelacje cech z top-10 MLP (liczone na train - bez zaglądania do testu)
plt.figure(figsize=(8, 6.5))
sns.heatmap(X_train[top10['MLP (Scaler + TorchMLP)']].corr(), annot=True, fmt='.2f', cmap='coolwarm',
            vmin=-1, vmax=1, annot_kws={'size': 7})
plt.title('Korelacja Pearsona cech z top-10 MLP (train)'); plt.tight_layout(); plt.close('all')

import torch
print("REPRO pipe_mlp val AUC", roc_auc_score(y_val, pipe_mlp.predict_proba(X_val)[:,1]))
for n in ['MLP','LogReg','RandomForest','HistGB']:
    print("TEST", n, metryki_klas(y_test, p_test[n]))
print("Brier val", {n: brier_score_loss(y_val,p) for n,p in p_val.items()})
for nazwa, pi in [('MLP', pi_mlp), ('HGB', pi_hgb)]:
    s = pd.DataFrame({'mean': pi.importances_mean, 'std': pi.importances_std}, index=X_test.columns).sort_values('mean', ascending=False).head(12)
    print(nazwa); print(s.round(4))
print(X_train[top10['MLP (Scaler + TorchMLP)']].corr().round(2).to_string())
# 4.1 extra: metrics without censored
m = y_t < 5.0
for n,p in pred_reg_test.items(): print('bez5', n, metryki_reg(y_t[m], np.asarray(p)[m]))
