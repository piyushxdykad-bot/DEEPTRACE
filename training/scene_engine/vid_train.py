"""Train the scene engine: real video frames vs AI-generated video frames (MobileNet transfer learning).
Videos (not frames) are split, so frames of one video never appear in two sets.
usage: vid_train.py <frozen_epochs> <finetune_epochs>"""
import os, sys, json, glob, random, time
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import numpy as np
import tensorflow as tf, keras
from keras import layers

E1, E2 = int(sys.argv[1]), int(sys.argv[2])
F = "/home/claude/vid_frames"; OUT = "/home/claude/vid_out"; IMG = 160; SEED = 42
os.makedirs(OUT, exist_ok=True); random.seed(SEED); tf.random.set_seed(SEED)

def videos(shard):
    lab = json.load(open(f"{F}/{shard}/labels_{shard}.json"))
    out = []
    for stem, m in lab.items():
        fr = sorted(glob.glob(f"{F}/{shard}/{stem}_f*.jpg"))
        if fr and m["label"] in ("real", "fake"): out.append({"stem": stem, "y": int(m["label"] == "fake"), "gen": m["generator"], "frames": fr})
    return out
train_v = videos("s0") + videos("s1")
s2 = videos("s2"); random.shuffle(s2)
val_v, test_v = s2[: len(s2) // 2], s2[len(s2) // 2:]
json.dump({"val": [v["stem"] for v in val_v], "test": [v["stem"] for v in test_v]}, open(f"{OUT}/split.json", "w"))
frames = lambda vs: [(f, v["y"]) for v in vs for f in v["frames"]]
train, val = frames(train_v), frames(val_v); random.shuffle(train)
n1 = sum(y for _, y in train); n0 = len(train) - n1
CW = tf.constant([len(train) / (2 * n0), len(train) / (2 * n1)], tf.float32)
counts = {"train_videos": len(train_v), "train_real_videos": sum(1 - v["y"] for v in train_v), "train_fake_videos": sum(v["y"] for v in train_v),
          "train_frames": len(train), "val_videos": len(val_v), "test_videos": len(test_v),
          "generators": sorted({v["gen"] for v in train_v if v["y"]})}
print(counts, flush=True)

def load(p, y): return tf.cast(tf.io.decode_jpeg(tf.io.read_file(p), channels=3), tf.float32), y
def gauss(s):
    x = tf.range(-3, 4, dtype=tf.float32); k = tf.exp(-x ** 2 / (2 * s ** 2)); k /= tf.reduce_sum(k)
    return tf.tile((k[:, None] * k[None, :])[:, :, None, None], [1, 1, 3, 1])
def train_map(img, y):
    img = tf.image.random_flip_left_right(img)
    r = tf.random.uniform(())
    img = tf.cond(r < .15, lambda: tf.nn.depthwise_conv2d(img[None], gauss(tf.random.uniform((), .6, 1.6)), [1, 1, 1, 1], "SAME")[0], lambda: img)
    s = tf.random.uniform((), 72, 160, dtype=tf.int32)
    img = tf.cond(tf.logical_and(r >= .15, r < .3), lambda: tf.image.resize(tf.image.resize(img, (s, s)), (224, 224)), lambda: img)
    img = tf.cast(tf.image.random_jpeg_quality(tf.cast(tf.clip_by_value(img, 0, 255), tf.uint8), 50, 100), tf.float32)
    c = tf.random.uniform((), 128, 225, dtype=tf.int32)                      # random crop size → resized to 160
    img = tf.image.resize(tf.image.random_crop(img, (c, c, 3)), (IMG, IMG))
    img = tf.image.random_brightness(img, 25.0); img = tf.image.random_contrast(img, .8, 1.2)
    return tf.clip_by_value(img, 0, 255), y, tf.gather(CW, y)
def val_map(img, y): return tf.image.crop_to_bounding_box(img, 32, 32, IMG, IMG), y   # centre crop
def ds(it, tr):
    d = tf.data.Dataset.from_tensor_slices(([p for p, _ in it], [y for _, y in it]))
    if tr: d = d.shuffle(len(it), seed=SEED)
    d = d.map(load, num_parallel_calls=tf.data.AUTOTUNE).map(train_map if tr else val_map, num_parallel_calls=tf.data.AUTOTUNE).batch(32)
    if not tr: d = d.cache()
    return d.prefetch(tf.data.AUTOTUNE)

base = keras.applications.MobileNet(input_shape=(IMG, IMG, 3), include_top=False, weights="/home/claude/weights/mnv1_100.h5", alpha=1.0)
inp = keras.Input((IMG, IMG, 3), name="image")
x = layers.Rescaling(1 / 127.5, offset=-1)(inp); x = base(x); x = layers.GlobalAveragePooling2D()(x); x = layers.Dropout(.3)(x)
model = keras.Model(inp, layers.Dense(2, activation="softmax", name="probs")(x))
ck = lambda n: keras.callbacks.ModelCheckpoint(f"{OUT}/{n}.weights.h5", monitor="val_loss", save_best_only=True, save_weights_only=True)
t0 = time.time()
base.trainable = False
model.compile(optimizer=keras.optimizers.Adam(1e-3), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
h1 = model.fit(ds(train, True), validation_data=ds(val, False), epochs=E1, verbose=2, callbacks=[ck("best1")])
model.load_weights(f"{OUT}/best1.weights.h5")
base.trainable = True
for l in base.layers[:-45]: l.trainable = False
for l in base.layers:
    if isinstance(l, layers.BatchNormalization): l.trainable = False
model.compile(optimizer=keras.optimizers.Adam(1e-4), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
h2 = model.fit(ds(train, True), validation_data=ds(val, False), epochs=E2, verbose=2, callbacks=[ck("best2")])
model.load_weights(f"{OUT}/best2.weights.h5")
print("train time s", round(time.time() - t0), flush=True)
model.save(f"{OUT}/model.keras")
json.dump({"counts": counts, "class_weights": [float(v) for v in CW.numpy()],
           "history": {k: [float(v) for v in h1.history[k] + h2.history[k]] for k in h1.history}}, open(f"{OUT}/train_info.json", "w"), indent=1)
print("saved", flush=True)
