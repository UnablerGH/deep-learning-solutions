# Odtworzenie wykresu skumulowanej wyjaśnionej wariancji PCA (komórka 12 notebooka)
# z dodatkowo zaznaczonymi k_80%, k_90%, k_95%. PCA dopasowane na pełnym zbiorze treningowym MNIST (60 000).
import os
os.environ.setdefault("KERAS_BACKEND", "tensorflow")
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt, keras
from sklearn.decomposition import PCA
(x, _), _ = keras.datasets.mnist.load_data()
X = x.reshape(len(x), -1).astype("float32") / 255.0
cum = np.cumsum(PCA(random_state=42).fit(X).explained_variance_ratio_)
k = {p: int(np.argmax(cum >= p) + 1) for p in (0.8, 0.9, 0.95)}
print("k:", k, "| 2 składowe:", round(float(cum[1]), 4))
fig, ax = plt.subplots(figsize=(6.5, 4))
ax.plot(np.arange(1, len(cum) + 1), cum, label="skumulowana wyjaśniona wariancja")
for (p, kk), c in zip(k.items(), ("tab:green", "tab:orange", "tab:red")):
    ax.axhline(p, ls="--", lw=0.8, color="gray")
    ax.axvline(kk, ls=":", lw=1.2, color=c)
    ax.plot(kk, cum[kk - 1], "o", color=c, label=f"$k_{{{int(p*100)}\\%}}$ = {kk}")
ax.set_xscale("log"); ax.set_xlabel("liczba składowych k (skala log)"); ax.set_ylabel("wyjaśniona wariancja")
ax.set_title("PCA na MNIST (train, 60 000 obrazów)"); ax.legend(loc="lower right"); ax.grid(alpha=0.3)
plt.tight_layout(); plt.savefig(os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures", "lab06_pca_wariancja_k.png"), dpi=120)
