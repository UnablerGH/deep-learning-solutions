# Eksperyment usprawnienia (UGŁ_U02) do Lab07: EMA (wykładnicza średnia krocząca) wag generatora DCGAN.
# Jeden trening DCGAN identyczny jak w notebooku (architektura, Adam 2e-4/0.5, label smoothing 0.9, batch 128,
# Fashion-MNIST 60 000 obrazów), a równolegle utrzymywana kopia G_ema z wagami
#   w_ema <- d * w_ema + (1 - d) * w   po każdym kroku (d = 0.999).
# Po każdej epoce oceniamy G i G_ema tą samą procedurą co w notebooku: FD-lite (64-wym. cechy klasyfikatora,
# 5000 próbek vs 5000 obrazów testowych), znormalizowana entropia klas i średnia pewność klasyfikatora.
# Uruchomienie: OMP_NUM_THREADS=6 EPOKI=8 EMA_DECAYS=0.999 python eksperyment_ema_generatora.py
#              OMP_NUM_THREADS=6 EPOKI=20 EMA_DECAYS=0.999,0.99 python eksperyment_ema_generatora.py
import os, json, time
os.environ["KERAS_BACKEND"] = "tensorflow"
import numpy as np
import tensorflow as tf
import keras
from keras import layers, ops
from scipy.linalg import sqrtm

SEED = 42
EPOKI = int(os.environ.get("EPOKI", "8"))
DECAYS = [float(x) for x in os.environ.get("EMA_DECAYS", "0.999").split(",")]
LATENT = 128
BATCH = 128
N_EVAL = 5000
OUT = os.path.dirname(os.path.abspath(__file__))
keras.utils.set_random_seed(SEED)

(xf_tr, yf_tr), (xf_te, yf_te) = keras.datasets.fashion_mnist.load_data()
x_tr = (xf_tr.astype("float32") / 127.5 - 1.0)[..., None]
x_te = (xf_te.astype("float32") / 127.5 - 1.0)[..., None]


def zbuduj_generator(latent_dim=LATENT):
    wej = keras.Input(shape=(latent_dim,))
    h = layers.Dense(7 * 7 * 128, use_bias=False)(wej)
    h = layers.BatchNormalization()(h)
    h = layers.LeakyReLU(negative_slope=0.2)(h)
    h = layers.Reshape((7, 7, 128))(h)
    h = layers.Conv2DTranspose(64, 4, strides=2, padding="same", use_bias=False)(h)
    h = layers.BatchNormalization()(h)
    h = layers.LeakyReLU(negative_slope=0.2)(h)
    wyj = layers.Conv2DTranspose(1, 4, strides=2, padding="same", activation="tanh")(h)
    return keras.Model(wej, wyj)


def zbuduj_dyskryminator():
    wej = keras.Input(shape=(28, 28, 1))
    h = layers.Conv2D(64, 4, strides=2, padding="same")(wej)
    h = layers.LeakyReLU(negative_slope=0.2)(h)
    h = layers.Conv2D(128, 4, strides=2, padding="same")(h)
    h = layers.LeakyReLU(negative_slope=0.2)(h)
    h = layers.Flatten()(h)
    h = layers.Dropout(0.3)(h)
    return keras.Model(wej, layers.Dense(1)(h))


# --- klasyfikator do oceny (jak w notebooku, 5 epok) ---
wej = keras.Input(shape=(28, 28, 1))
h = layers.Conv2D(32, 3, activation="relu", padding="same")(wej)
h = layers.MaxPooling2D()(h)
h = layers.Conv2D(64, 3, activation="relu", padding="same")(h)
h = layers.MaxPooling2D()(h)
h = layers.Flatten()(h)
cechy = layers.Dense(64, activation="relu", name="cechy")(h)
wyj = layers.Dense(10, activation="softmax")(layers.Dropout(0.3)(cechy))
klasyfikator = keras.Model(wej, wyj)
klasyfikator.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
klasyfikator.fit(x_tr, yf_tr, epochs=5, batch_size=128, verbose=0)
acc = float(klasyfikator.evaluate(x_te, yf_te, verbose=0)[1])
print(f"klasyfikator: dokładność test {acc:.3f}", flush=True)
ekstraktor = keras.Model(klasyfikator.input, klasyfikator.get_layer("cechy").output)
f_ref = ekstraktor.predict(x_te[:N_EVAL], verbose=0)


def frechet(f1, f2):
    mu1, mu2 = f1.mean(0), f2.mean(0)
    s1, s2 = np.cov(f1, rowvar=False), np.cov(f2, rowvar=False)
    return float(np.sum((mu1 - mu2) ** 2) + np.trace(s1 + s2 - 2 * np.real(sqrtm(s1 @ s2))))


def entropia_znorm(p):
    p = p[p > 0]
    return float(-(p * np.log(p)).sum() / np.log(10))


z_eval = keras.random.normal((N_EVAL, LATENT), seed=5)


def ocen(gen):
    x = ops.convert_to_numpy(gen(z_eval, training=False))
    p = klasyfikator.predict(x, verbose=0)
    rozklad = np.bincount(p.argmax(1), minlength=10) / len(p)
    return {"fd": frechet(f_ref, ekstraktor.predict(x, verbose=0)),
            "entropia": entropia_znorm(rozklad), "pewnosc": float(p.max(1).mean())}


# --- GAN z EMA generatora ---
keras.utils.set_random_seed(SEED)
G, D = zbuduj_generator(), zbuduj_dyskryminator()
G_emy = {dc: zbuduj_generator() for dc in DECAYS}
for G_ema in G_emy.values():
    for we, w in zip(G_ema.weights, G.weights):
        we.assign(w)
opt_d = keras.optimizers.Adam(2e-4, beta_1=0.5)
opt_g = keras.optimizers.Adam(2e-4, beta_1=0.5)
opt_d.build(D.trainable_variables); opt_g.build(G.trainable_variables)
bce = keras.losses.BinaryCrossentropy(from_logits=True)
sg = keras.random.SeedGenerator(SEED)


@tf.function
def krok(real):
    b = tf.shape(real)[0]
    jed, zer = tf.ones((b, 1)), tf.zeros((b, 1))
    z = keras.random.normal((b, LATENT), seed=sg)
    with tf.GradientTape() as t:
        fake = G(z, training=True)
        lr_, lf = D(real, training=True), D(fake, training=True)
        d_loss = bce(0.9 * jed, lr_) + bce(zer, lf)
    opt_d.apply_gradients(zip(t.gradient(d_loss, D.trainable_weights), D.trainable_weights))
    z = keras.random.normal((b, LATENT), seed=sg)
    with tf.GradientTape() as t:
        g_loss = bce(jed, D(G(z, training=True), training=True))
    opt_g.apply_gradients(zip(t.gradient(g_loss, G.trainable_weights), G.trainable_weights))
    for dc, G_ema in G_emy.items():   # EMA wszystkich wag G (także statystyk BN)
        for we, w in zip(G_ema.weights, G.weights):
            we.assign(dc * we + (1.0 - dc) * w)
    return d_loss, g_loss


ds = (tf.data.Dataset.from_tensor_slices(x_tr).shuffle(len(x_tr), seed=SEED)
      .batch(BATCH, drop_remainder=True).prefetch(tf.data.AUTOTUNE))
wyniki = []
t0 = time.time()
for ep in range(1, EPOKI + 1):
    dl, gl = [], []
    for real in ds:
        d, g = krok(real)
        dl.append(float(d)); gl.append(float(g))
    r = {"epoka": ep, "d_loss": float(np.mean(dl)), "g_loss": float(np.mean(gl)),
         "G": ocen(G), **{f"G_ema_{dc}": ocen(g) for dc, g in G_emy.items()}, "czas_s": round(time.time() - t0, 1)}
    wyniki.append(r)
    print(json.dumps(r), flush=True)

with open(os.path.join(OUT, f"eksperyment_ema_wyniki_{EPOKI}ep.json"), "w") as f:
    json.dump({"seed": SEED, "decays": DECAYS, "epoki": EPOKI, "dokladnosc_klasyfikatora": acc,
               "wyniki": wyniki}, f, indent=1)

# plansza porównawcza (ten sam szum) po ostatniej epoce
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
z16 = keras.random.normal((16, LATENT), seed=7)
gens = [("G", G)] + [(f"G_ema {dc}", g) for dc, g in G_emy.items()]
fig, ax = plt.subplots(len(gens), 16, figsize=(16, 1.2 * len(gens)))
for r, (nazwa, gen) in enumerate(gens):
    obr = ops.convert_to_numpy(gen(z16, training=False))
    for c in range(16):
        ax[r, c].imshow(obr[c, :, :, 0], cmap="gray", vmin=-1, vmax=1); ax[r, c].axis("off")
    ax[r, 0].set_title(nazwa, fontsize=8, loc="left")
fig.suptitle(f"Próbki z tego samego szumu po {EPOKI} epokach: G (wiersz 1) vs G_ema")
plt.tight_layout(); plt.savefig(os.path.join(OUT, "figures", f"lab07_ema_probki_{EPOKI}ep.png"), dpi=110)
ep = [w["epoka"] for w in wyniki]
plt.figure(figsize=(6, 3.5))
plt.plot(ep, [w["G"]["fd"] for w in wyniki], "o-", label="G (zwykłe wagi)")
for dc in DECAYS:
    plt.plot(ep, [w[f"G_ema_{dc}"]["fd"] for w in wyniki], "s-", label=f"G_ema (decay {dc})")
plt.xlabel("epoka"); plt.ylabel("FD-lite (niżej = lepiej)"); plt.title("FD-lite generatora po kolejnych epokach")
plt.legend(); plt.tight_layout(); plt.yscale("log"); plt.savefig(os.path.join(OUT, "figures", f"lab07_ema_fd_{EPOKI}ep.png"), dpi=110)
print("koniec, czas", round(time.time() - t0, 1), "s")
