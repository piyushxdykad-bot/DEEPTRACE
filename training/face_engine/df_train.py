"""Train the real-vs-fake face detector (MobileNet transfer learning).
usage: df_train.py <name> <include_sdxl 0|1> <frozen_epochs> <finetune_epochs>"""
import os, sys, json, glob, random, time
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import numpy as np
import tensorflow as tf
import keras
from keras import layers

NAME, SDXL, E1, E2 = sys.argv[1], sys.argv[2] == "1", int(sys.argv[3]), int(sys.argv[4])
R = "/home/claude/df_img"
OUT = f"/home/claude/df_out/{NAME}"
IMG = 160
SEED = 42
os.makedirs(OUT, exist_ok=True)
random.seed(SEED); np.random.seed(SEED); tf.random.set_seed(SEED)

def items(folder, label): return [(p, label) for p in sorted(glob.glob(f"{R}/{folder}/*.jpg"))]
train = items("train/real", 0) + items("train/fake", 1)
val = items("val/real", 0) + items("val/fake", 1)
if SDXL:
    train += items("sdxl_train", 1)
    val += items("sdxl_val", 1)
random.shuffle(train)
counts = {"train_real": sum(1 for _, l in train if l == 0), "train_fake": sum(1 for _, l in train if l == 1),
          "val_real": sum(1 for _, l in val if l == 0), "val_fake": sum(1 for _, l in val if l == 1)}
print(counts, flush=True)
n0, n1 = counts["train_real"], counts["train_fake"]
CW = tf.constant([len(train) / (2 * n0), len(train) / (2 * n1)], tf.float32)

def load(path, label):
    img = tf.io.decode_jpeg(tf.io.read_file(path), channels=3)
    return img, label

def train_map(img, label):
    img = tf.image.random_flip_left_right(img)
    img = tf.image.random_jpeg_quality(img, 60, 100)            # like WhatsApp re-compression
    img = tf.image.random_crop(tf.image.resize(img, (IMG + 16, IMG + 16)), (IMG, IMG, 3))
    img = tf.image.random_brightness(img, 20.0)
    img = tf.image.random_contrast(img, 0.85, 1.15)
    return tf.clip_by_value(img, 0, 255), label, tf.gather(CW, label)

def eval_map(img, label):
    return tf.image.resize(img, (IMG, IMG)), label

def ds(it, training):
    d = tf.data.Dataset.from_tensor_slices(([p for p, _ in it], [l for _, l in it]))
    if training: d = d.shuffle(len(it), seed=SEED)
    d = d.map(load, num_parallel_calls=tf.data.AUTOTUNE)
    d = d.map(train_map if training else eval_map, num_parallel_calls=tf.data.AUTOTUNE)
    d = d.batch(32)
    if not training: d = d.cache()
    return d.prefetch(tf.data.AUTOTUNE)

train_ds, val_ds = ds(train, True), ds(val, False)

base = keras.applications.MobileNet(input_shape=(IMG, IMG, 3), include_top=False,
                                    weights="/home/claude/weights/mnv1_100.h5", alpha=1.0)
inp = keras.Input((IMG, IMG, 3), name="image")            # raw 0-255 pixels
x = layers.Rescaling(1 / 127.5, offset=-1)(inp)
x = base(x)
x = layers.GlobalAveragePooling2D()(x)
x = layers.Dropout(0.3)(x)
out = layers.Dense(2, activation="softmax", name="probs")(x)
model = keras.Model(inp, out)

ck = lambda n: keras.callbacks.ModelCheckpoint(f"{OUT}/{n}.weights.h5", monitor="val_loss",
                                               save_best_only=True, save_weights_only=True)
t0 = time.time()
base.trainable = False
model.compile(optimizer=keras.optimizers.Adam(1e-3), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
h1 = model.fit(train_ds, validation_data=val_ds, epochs=E1, verbose=2, callbacks=[ck("best1")])
model.load_weights(f"{OUT}/best1.weights.h5")
# Fake-face clues live in fine textures, so far more of the network is retrained than for leaves.
base.trainable = True
for l in base.layers[:-45]: l.trainable = False
for l in base.layers:
    if isinstance(l, layers.BatchNormalization): l.trainable = False
model.compile(optimizer=keras.optimizers.Adam(1e-4), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
h2 = model.fit(train_ds, validation_data=val_ds, epochs=E2, verbose=2, callbacks=[ck("best2")])
model.load_weights(f"{OUT}/best2.weights.h5")
print("train time s", round(time.time() - t0), flush=True)
model.save(f"{OUT}/model.keras")
hist = {k: [float(v) for v in h1.history[k] + h2.history[k]] for k in h1.history}
json.dump({"counts": counts, "history": hist, "img": IMG, "sdxl": SDXL,
           "class_weights": [float(v) for v in CW.numpy()]}, open(f"{OUT}/train_info.json", "w"), indent=1)
print("saved", flush=True)
