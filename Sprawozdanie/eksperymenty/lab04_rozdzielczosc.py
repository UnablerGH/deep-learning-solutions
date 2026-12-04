"""UGŁ_U02 - mały eksperyment: wpływ rozdzielczości wejścia (96 vs 128) i liczby odmrożonych
warstw (30 vs 60) w transfer learningu MobileNetV2 na CIFAR-10.
Dane i procedura identyczne jak w zad. 6.1-6.2 notebooka (ten sam podzbiór 9000/1000/2000,
SEED = 42, 6 epok głowy lr 1e-3 + 6 epok fine-tuningu lr 1e-5), zmienia się tylko jeden czynnik.
Uruchomienie: OMP_NUM_THREADS=3 python eksperyment_rozdzielczosc.py 96 30 [128 30 ...]
"""
import os, sys, time, json
import numpy as np
import tensorflow as tf
import keras
from keras import layers

tf.config.threading.set_intra_op_parallelism_threads(3)
tf.config.threading.set_inter_op_parallelism_threads(2)
SEED = 42
BATCH_TL = 64
AUTOTUNE = tf.data.AUTOTUNE
EPOKI_TL1, EPOKI_TL2 = 6, 6

(xc_tr_raw, yc_tr), (xc_te_raw, yc_te) = keras.datasets.cifar10.load_data()
yc_tr, yc_te = yc_tr.ravel(), yc_te.ravel()
keras.utils.set_random_seed(SEED)
rng = np.random.default_rng(SEED)
idx_tr = rng.permutation(len(xc_tr_raw))[:10000]
idx_te = rng.permutation(len(xc_te_raw))[:2000]
x_tl, y_tl = xc_tr_raw[idx_tr], yc_tr[idx_tr]
x_te, y_te = xc_te_raw[idx_te], yc_te[idx_te]
x_tr, y_tr, x_va, y_va = x_tl[:-1000], y_tl[:-1000], x_tl[-1000:], y_tl[-1000:]
pre = keras.applications.mobilenet_v2.preprocess_input


def uruchom(rozmiar, n_odmroz):
    def przygotuj(x, y):
        return pre(tf.image.resize(tf.cast(x, tf.float32), (rozmiar, rozmiar))), y

    def ds(x, y, tasuj=False):
        d = tf.data.Dataset.from_tensor_slices((x, y))
        if tasuj:
            d = d.shuffle(len(x), seed=SEED)
        return d.batch(BATCH_TL).map(przygotuj, num_parallel_calls=AUTOTUNE).prefetch(AUTOTUNE)

    d_tr, d_va, d_te = ds(x_tr, y_tr, True), ds(x_va, y_va), ds(x_te, y_te)
    keras.utils.set_random_seed(SEED)
    baza = keras.applications.MobileNetV2(input_shape=(rozmiar, rozmiar, 3), include_top=False, weights="imagenet")
    baza.trainable = False
    we = keras.Input(shape=(rozmiar, rozmiar, 3))
    x = layers.RandomFlip("horizontal")(we)
    x = baza(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.2)(x)
    model = keras.Model(we, layers.Dense(10, activation="softmax")(x))
    model.compile(optimizer=keras.optimizers.Adam(1e-3), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    t0 = time.time()
    h1 = model.fit(d_tr, epochs=EPOKI_TL1, validation_data=d_va, verbose=0)
    acc1 = model.evaluate(d_te, verbose=0)[1]
    baza.trainable = True
    for w in baza.layers[:-n_odmroz]:
        w.trainable = False
    model.compile(optimizer=keras.optimizers.Adam(1e-5), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    n_tren = int(sum(np.prod(w.shape) for w in model.trainable_weights))
    h2 = model.fit(d_tr, epochs=EPOKI_TL1 + EPOKI_TL2, initial_epoch=EPOKI_TL1, validation_data=d_va, verbose=0)
    acc2 = model.evaluate(d_te, verbose=0)[1]
    wynik = {"rozmiar": rozmiar, "n_odmroz": n_odmroz, "trenowalne_ft": n_tren,
             "val_acc_etap1": round(h1.history["val_accuracy"][-1], 4),
             "test_acc_etap1": round(acc1, 4), "test_acc_ft": round(acc2, 4),
             "max_val_acc": round(max(h1.history["val_accuracy"] + h2.history["val_accuracy"]), 4),
             "czas_s": round(time.time() - t0)}
    print(json.dumps(wynik), flush=True)
    return wynik


if __name__ == "__main__":
    args = [int(a) for a in sys.argv[1:]] or [96, 30, 128, 30]
    wyniki = [uruchom(args[i], args[i + 1]) for i in range(0, len(args), 2)]
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "eksperyment_wyniki.jsonl"), "a") as f:
        for w in wyniki:
            f.write(json.dumps(w) + "\n")
