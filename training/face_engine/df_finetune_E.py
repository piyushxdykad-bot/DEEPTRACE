"""Model C: continue training Model B with blur and low-resolution augmentation, so a blurry real photo
is not mistaken for a fake. usage: df_finetune.py <epochs>"""
import os, sys, json, glob, random, time
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import numpy as np
import tensorflow as tf, keras
from keras import layers

E = int(sys.argv[1]); R = "/home/claude/df_img"; OUT = "/home/claude/df_out/modelE"; IMG = 160; SEED = 7
os.makedirs(OUT, exist_ok=True); random.seed(SEED); tf.random.set_seed(SEED)
items = lambda f, l: [(p, l) for p in sorted(glob.glob(f"{R}/{f}/*.jpg"))]
VF = "video_faces"
vreal, vfake = items(f"{VF}/train/real", 0) + items(f"{VF}2/train/real", 0), items(f"{VF}/train/fake", 1) + items(f"{VF}2/train/fake", 1)
train = items("train/real", 0) + items("train/fake", 1) + items("sdxl_train", 1) + items("train2/real", 0) + items("train2/fake", 1) + items("sdxl_train2", 1) + vreal * 4 + vfake * 3   # video faces repeated so they carry weight
val = items("val/real", 0) + items("val/fake", 1) + items("sdxl_val", 1) + items(f"{VF}/val/real", 0) + items(f"{VF}/val/fake", 1)
print("video faces: real", len(vreal), "fake", len(vfake), flush=True)
random.shuffle(train)
n0 = sum(1 for _, l in train if l == 0); n1 = len(train) - n0
CW = tf.constant([len(train) / (2 * n0), len(train) / (2 * n1)], tf.float32)

def gauss_kernel(sigma):
    x = tf.range(-3, 4, dtype=tf.float32); k = tf.exp(-x ** 2 / (2 * sigma ** 2)); k = k / tf.reduce_sum(k)
    k2 = k[:, None] * k[None, :]
    return tf.tile(k2[:, :, None, None], [1, 1, 3, 1])

def degrade(img):
    """Randomly blur and/or lower the resolution of about half the images (both real and fake)."""
    r = tf.random.uniform(())
    def blur(im):
        s = tf.random.uniform((), 0.6, 2.0)
        return tf.nn.depthwise_conv2d(im[None], gauss_kernel(s), [1, 1, 1, 1], "SAME")[0]
    def lowres(im):
        s = tf.random.uniform((), 40, 140, dtype=tf.int32)
        return tf.image.resize(tf.image.resize(im, (s, s)), (256, 256))
    img = tf.cond(r < 0.25, lambda: blur(img), lambda: img)
    img = tf.cond(tf.logical_and(r >= 0.25, r < 0.5), lambda: lowres(img), lambda: img)
    return img

def load(p, l): return tf.image.resize(tf.cast(tf.io.decode_jpeg(tf.io.read_file(p), channels=3), tf.float32), (256, 256)), l
def train_map(img, l):
    img = tf.image.random_flip_left_right(img)
    img = degrade(img)
    img = tf.image.random_jpeg_quality(tf.cast(tf.clip_by_value(img, 0, 255), tf.uint8), 50, 100)
    img = tf.image.random_crop(tf.image.resize(tf.cast(img, tf.float32), (IMG + 16, IMG + 16)), (IMG, IMG, 3))
    img = tf.image.random_brightness(img, 25.0); img = tf.image.random_contrast(img, 0.8, 1.2)
    return tf.clip_by_value(img, 0, 255), l, tf.gather(CW, l)
def eval_map(img, l): return tf.image.resize(img, (IMG, IMG)), l
def ds(it, tr):
    d = tf.data.Dataset.from_tensor_slices(([p for p, _ in it], [l for _, l in it]))
    if tr: d = d.shuffle(len(it), seed=SEED)
    d = d.map(load, num_parallel_calls=tf.data.AUTOTUNE).map(train_map if tr else eval_map, num_parallel_calls=tf.data.AUTOTUNE).batch(32)
    if not tr: d = d.cache()
    return d.prefetch(tf.data.AUTOTUNE)

model = keras.models.load_model("/home/claude/df_out/modelD/model.keras")
base = [l for l in model.layers if isinstance(l, keras.Model)][0]
base.trainable = True
for l in base.layers[:-45]: l.trainable = False
for l in base.layers:
    if isinstance(l, layers.BatchNormalization): l.trainable = False
model.compile(optimizer=keras.optimizers.Adam(5e-5), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
t0 = time.time()
h = model.fit(ds(train, True), validation_data=ds(val, False), epochs=E, verbose=2,
              callbacks=[keras.callbacks.ModelCheckpoint(f"{OUT}/best.weights.h5", monitor="val_loss", save_best_only=True, save_weights_only=True)])
model.load_weights(f"{OUT}/best.weights.h5")
print("train time s", round(time.time() - t0), flush=True)
model.save(f"{OUT}/model.keras")
info = json.load(open("/home/claude/df_out/modelD/train_info.json")); info["video_faces"] = {"real": len(vreal), "fake": len(vfake)}
info["history_extra"] = {k: [float(v) for v in vals] for k, vals in h.history.items()}
info["extra_epochs_blur_lowres"] = E
json.dump(info, open(f"{OUT}/train_info.json", "w"), indent=1)
print("saved", flush=True)
