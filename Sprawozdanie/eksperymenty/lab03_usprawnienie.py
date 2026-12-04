"""UGL_U02 - maly eksperyment: MLP 256-128 na Fashion-MNIST (jak zad. 1.1, pelny zbior, 15 epok).
Bazowy: Adam(1e-3).  Usprawniony: Dropout 0.2 + AdamW(1e-3, weight_decay=1e-4) + CosineDecay lr.
Ziarna 42, 43, 44. Test oceniany raz na koncu (wagi z ostatniej epoki, jak w zad. 1.1)."""
import os, json, time
os.environ.setdefault("OMP_NUM_THREADS", "2")
import numpy as np, tensorflow as tf
tf.config.threading.set_intra_op_parallelism_threads(2)
tf.config.threading.set_inter_op_parallelism_threads(2)
import keras
from keras import layers

(xf, yf), (xt, yt) = keras.datasets.fashion_mnist.load_data()
xf = xf.astype("float32") / 255.0; xt = xt.astype("float32") / 255.0
n_val = len(xf) // 6
xtr, ytr, xva, yva = xf[:-n_val], yf[:-n_val], xf[-n_val:], yf[-n_val:]
EPOKI, BS = 15, 128
kroki = EPOKI * int(np.ceil(len(xtr) / BS))

def model(wariant, seed):
    keras.utils.set_random_seed(seed)
    m = keras.Sequential([keras.Input((28, 28)), layers.Flatten(), layers.Dense(256, activation="relu")])
    if wariant == "usprawniony": m.add(layers.Dropout(0.2))
    m.add(layers.Dense(128, activation="relu"))
    if wariant == "usprawniony": m.add(layers.Dropout(0.2))
    m.add(layers.Dense(10, activation="softmax"))
    if wariant == "bazowy":
        opt = keras.optimizers.Adam(1e-3)
    else:
        opt = keras.optimizers.AdamW(keras.optimizers.schedules.CosineDecay(1e-3, kroki), weight_decay=1e-4)
    m.compile(optimizer=opt, loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return m

wyniki = []
for seed in [42, 43, 44]:
    for w in ["bazowy", "usprawniony"]:
        t0 = time.time(); m = model(w, seed)
        h = m.fit(xtr, ytr, epochs=EPOKI, batch_size=BS, validation_data=(xva, yva), verbose=0).history
        tl, ta = m.evaluate(xt, yt, verbose=0)
        r = dict(wariant=w, seed=seed, val_acc_ost=h["val_accuracy"][-1], val_loss_min=min(h["val_loss"]),
                 val_loss_ost=h["val_loss"][-1], ep_min_val_loss=int(np.argmin(h["val_loss"])) + 1,
                 luka=h["accuracy"][-1] - h["val_accuracy"][-1], test_acc=ta, test_loss=tl, czas=time.time() - t0)
        print(json.dumps(r), flush=True); wyniki.append(r)
json.dump(wyniki, open("eksperyment_wyniki.json", "w"), indent=1)
for w in ["bazowy", "usprawniony"]:
    R = [r for r in wyniki if r["wariant"] == w]
    print(w, {k: f"{np.mean([r[k] for r in R]):.4f} +- {np.std([r[k] for r in R]):.4f}"
              for k in ["val_acc_ost", "val_loss_min", "val_loss_ost", "luka", "test_acc", "test_loss"]})
