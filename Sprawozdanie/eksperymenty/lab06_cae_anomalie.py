# UGŁ_U02 - eksperyment usprawnienia: autoenkoder konwolucyjny (CAE) zamiast AE gęstego w detekcji anomalii.
# Scenariusz jak w Zadaniu 10.1 (anomalia = cyfra 9, latent 16, BCE, Adam 1e-3, próg = 95. percentyl
# błędu na walidacyjnych NORMALNYCH), ale w wersji zmniejszonej (maszyna współdzielona, CPU, OMP_NUM_THREADS=2):
# trening na normalnych z pierwszych 30 000 obrazów treningowych, 8 epok, 2 ziarna; ocena na pełnym teście (10 000).
# Oba modele w identycznych warunkach -> porównanie uczciwe względem siebie (nie 1:1 z liczbami z notebooka).
import os, time
os.environ.setdefault("KERAS_BACKEND", "tensorflow")
import numpy as np, pandas as pd, keras
from keras import layers
from sklearn.metrics import roc_auc_score, precision_score, recall_score, f1_score

N_SUB, EPOKI, BATCH, LATENT, ANOM = 30000, 8, 256, 16, 9
(xtr, ytr), (xte, yte) = keras.datasets.mnist.load_data()
xtr = xtr[:N_SUB].astype("float32") / 255.0; ytr = ytr[:N_SUB]
xte = xte.astype("float32") / 255.0

def ae_gesty():
    wej = keras.Input((28, 28, 1)); h = layers.Flatten()(wej)
    h = layers.Dense(512, activation="relu")(h); h = layers.Dense(256, activation="relu")(h)
    z = layers.Dense(LATENT)(h)
    h = layers.Dense(256, activation="relu")(z); h = layers.Dense(512, activation="relu")(h)
    wyj = layers.Reshape((28, 28, 1))(layers.Dense(784, activation="sigmoid")(h))
    return keras.Model(wej, wyj)

def cae():
    wej = keras.Input((28, 28, 1))
    h = layers.Conv2D(32, 3, strides=2, padding="same", activation="relu")(wej)
    h = layers.Conv2D(64, 3, strides=2, padding="same", activation="relu")(h)
    z = layers.Dense(LATENT)(layers.Flatten()(h))
    h = layers.Reshape((7, 7, 64))(layers.Dense(7 * 7 * 64, activation="relu")(z))
    h = layers.Conv2DTranspose(64, 3, strides=2, padding="same", activation="relu")(h)
    h = layers.Conv2DTranspose(32, 3, strides=2, padding="same", activation="relu")(h)
    return keras.Model(wej, layers.Conv2D(1, 3, padding="same", activation="sigmoid")(h))

def mse(x, xh): return np.mean((x.reshape(len(x), -1) - xh.reshape(len(xh), -1)) ** 2, axis=1)

wyniki = []
y_anom = (yte == ANOM).astype(int)
for seed in (42, 7):
    xn = xtr[ytr != ANOM][..., None]
    perm = np.random.default_rng(seed).permutation(len(xn)); nv = int(0.1 * len(xn))
    xval, xfit = xn[perm[:nv]], xn[perm[nv:]]
    for nazwa, budowa in (("AE gęsty", ae_gesty), ("CAE", cae)):
        keras.utils.set_random_seed(seed); keras.backend.clear_session()
        m = budowa(); m.compile(optimizer=keras.optimizers.Adam(1e-3), loss="binary_crossentropy")
        t0 = time.time(); m.fit(xfit, xfit, epochs=EPOKI, batch_size=BATCH, verbose=0); t = time.time() - t0
        err = mse(xte, m.predict(xte[..., None], verbose=0))
        prog = np.percentile(mse(xval, m.predict(xval, verbose=0)), 95)
        yp = (err > prog).astype(int)
        wyniki.append({"model": nazwa, "seed": seed, "param.": m.count_params(), "czas [s]": round(t, 1),
                       "MSE normalnych": err[y_anom == 0].mean(), "MSE dziewiątek": err[y_anom == 1].mean(),
                       "ROC-AUC": roc_auc_score(y_anom, err), "FPR": yp[y_anom == 0].mean(),
                       "recall": recall_score(y_anom, yp), "precision": precision_score(y_anom, yp, zero_division=0),
                       "F1": f1_score(y_anom, yp)})
        print(wyniki[-1], flush=True)
df = pd.DataFrame(wyniki)
pd.set_option("display.width", 200)
print(df.round(4).to_string(index=False))
print(df.drop(columns="seed").groupby("model").mean().round(4).to_string())
df.to_csv(os.path.join(os.path.dirname(os.path.abspath(__file__)), "eksperyment_cae_anomalie_wyniki.csv"), index=False)
