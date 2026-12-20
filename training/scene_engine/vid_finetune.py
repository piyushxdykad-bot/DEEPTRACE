"""Scene engine v2: continue v1 with half of the Veo 3, Sora 2 and real-HD (OpenVid) videos added.
The other half of each is held out, and v1 and v2 are compared on exactly the same held-out videos."""
import os, sys, json, glob, random, time
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import numpy as np, tensorflow as tf, keras
from keras import layers
from PIL import Image

E = int(sys.argv[1]); START, NAME = sys.argv[2], sys.argv[3]; F = "/home/claude/vid_frames"; OUT = "/home/claude/vid_out"; IMG = 160
random.seed(1); tf.random.set_seed(1)

def videos(shard, stems=None):
    lab = json.load(open(f"{F}/{shard}/labels_{shard}.json")); out = []
    for stem, m in lab.items():
        if stems is not None and stem not in stems: continue
        fr = sorted(glob.glob(f"{F}/{shard}/{stem}_f*.jpg"))
        if fr and m["label"] in ("real", "fake"): out.append({"stem": stem, "y": int(m["label"] == "fake"), "gen": m["generator"], "frames": fr})
    return out
def halves(vs): vs = sorted(vs, key=lambda v: v["stem"]); random.shuffle(vs); h = len(vs) // 2; return vs[:h], vs[h:]
hd_tr, hd_te = halves(videos("openvid")); veo_tr, veo_te = halves(videos("veo3")); sora_tr, sora_te = halves(videos("sora2"))
split = json.load(open(f"{OUT}/split.json"))
gen_te = videos("s2", set(split["test"])); gen_val = videos("s2", set(split["val"]))
EXTRA = {"v3": ["openvid2"], "v4": ["openvid2", "s3", "s4", "s5", "openvid3"], "v5": ["openvid2", "s3", "s4", "s5", "openvid3"]}.get(NAME, [])
REP = 5 if NAME == "v5" else 1          # v5: each Veo 3 / Sora 2 training video counts 5 times, to balance the 1,946 real HD videos
train_v = videos("s0") + videos("s1") + hd_tr + veo_tr * REP + sora_tr * REP + sum((videos(x) for x in EXTRA), [])
json.dump({k: [v["stem"] for v in vs] for k, vs in {"hd_test": hd_te, "veo_test": veo_te, "sora_test": sora_te}.items()}, open(f"{OUT}/split_v2.json", "w"))
fr = lambda vs: [(f, v["y"]) for v in vs for f in v["frames"]]
train, val = fr(train_v), fr(gen_val + hd_te[:40])
random.shuffle(train)
n1 = sum(y for _, y in train); n0 = len(train) - n1
CW = tf.constant([len(train) / (2 * n0), len(train) / (2 * n1)], tf.float32)
counts = {"train_videos": len(train_v), "added_real_hd": len(hd_tr) + sum(len(videos(x)) for x in EXTRA if x.startswith("openvid")), "extra_sets": EXTRA, "added_veo3": len(veo_tr), "added_sora2": len(sora_tr),
          "train_frames": len(train), "held_out_real_hd": len(hd_te), "held_out_veo3": len(veo_te), "held_out_sora2": len(sora_te)}
print(counts, flush=True)

def load(p, y): return tf.cast(tf.io.decode_jpeg(tf.io.read_file(p), channels=3), tf.float32), y
def gauss(s):
    x = tf.range(-3, 4, dtype=tf.float32); k = tf.exp(-x ** 2 / (2 * s ** 2)); k /= tf.reduce_sum(k)
    return tf.tile((k[:, None] * k[None, :])[:, :, None, None], [1, 1, 3, 1])
def train_map(img, y):
    img = tf.image.random_flip_left_right(img); r = tf.random.uniform(())
    img = tf.cond(r < .2, lambda: tf.nn.depthwise_conv2d(img[None], gauss(tf.random.uniform((), .6, 1.8)), [1, 1, 1, 1], "SAME")[0], lambda: img)
    s = tf.random.uniform((), 64, 160, dtype=tf.int32)
    img = tf.cond(tf.logical_and(r >= .2, r < .4), lambda: tf.image.resize(tf.image.resize(img, (s, s)), (224, 224)), lambda: img)
    img = tf.cast(tf.image.random_jpeg_quality(tf.cast(tf.clip_by_value(img, 0, 255), tf.uint8), 40, 100), tf.float32)
    c = tf.random.uniform((), 128, 225, dtype=tf.int32)
    img = tf.image.resize(tf.image.random_crop(img, (c, c, 3)), (IMG, IMG))
    img = tf.image.random_brightness(img, 25.0); img = tf.image.random_contrast(img, .8, 1.2)
    return tf.clip_by_value(img, 0, 255), y, tf.gather(CW, y)
def val_map(img, y): return tf.image.crop_to_bounding_box(img, 32, 32, IMG, IMG), y
def ds(it, tr):
    d = tf.data.Dataset.from_tensor_slices(([p for p, _ in it], [y for _, y in it]))
    if tr: d = d.shuffle(len(it), seed=1)
    d = d.map(load, num_parallel_calls=tf.data.AUTOTUNE).map(train_map if tr else val_map, num_parallel_calls=tf.data.AUTOTUNE).batch(32)
    return (d if tr else d.cache()).prefetch(tf.data.AUTOTUNE)

model = keras.models.load_model(f"{OUT}/{START}")
base = [l for l in model.layers if isinstance(l, keras.Model)][0]; base.trainable = True
for l in base.layers[:-45]: l.trainable = False
for l in base.layers:
    if isinstance(l, layers.BatchNormalization): l.trainable = False
model.compile(optimizer=keras.optimizers.Adam(5e-5), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
t0 = time.time()
h = model.fit(ds(train, True), validation_data=ds(val, False), epochs=E, verbose=2,
              callbacks=[keras.callbacks.ModelCheckpoint(f"{OUT}/{NAME}best.weights.h5", monitor="val_loss", save_best_only=True, save_weights_only=True)])
model.load_weights(f"{OUT}/{NAME}best.weights.h5"); print("train time s", round(time.time() - t0), flush=True)
model.save(f"{OUT}/model_{NAME}.keras")

# ---- compare v1 and v2 on the same held-out videos ----
CROPS = [(0, 0), (64, 0), (0, 64), (64, 64), (32, 32)]
def vscore(m, vs):
    out = []
    for v in vs:
        X = []
        for p in v["frames"]:
            a = np.asarray(Image.open(p).convert("RGB"), dtype=np.float32); X += [a[y:y + 160, x:x + 160] for x, y in CROPS]
        out.append(float(m.predict(np.stack(X), batch_size=80, verbose=0)[:, 1].mean()))
    return np.array(out)
sets = {"genvideo_real": [v for v in gen_te if v["y"] == 0], "genvideo_fake": [v for v in gen_te if v["y"] == 1],
        "real_hd": hd_te, "veo3": veo_te, "sora2": sora_te}
res = {}
for name, m in [(NAME, model)]:
    r = {}
    for k, vs in sets.items():
        s = vscore(m, vs); want_fake = k not in ("genvideo_real", "real_hd")
        r[k] = {"n": len(vs), "correct": round(100 * float(np.mean((s >= .5) == want_fake)), 1),
                "zones": [round(100 * float(np.mean(s <= .3)), 1), round(100 * float(np.mean((s > .3) & (s < .7))), 1), round(100 * float(np.mean(s >= .7)), 1)]}
    allv = sum(([(s, k not in ("genvideo_real", "real_hd")) for s in vscore(m, vs)] for k, vs in sets.items()), [])
    r["overall"] = round(100 * float(np.mean([(s >= .5) == f for s, f in allv])), 1)
    res[name] = r; print(name, json.dumps(r), flush=True)
json.dump({"counts": counts, "compare": res, "history": {k: [float(x) for x in v] for k, v in h.history.items()}}, open(f"{OUT}/{NAME}_results.json", "w"), indent=1)
model.export(f"{OUT}/saved_{NAME}"); print("saved", flush=True)
