"""Evaluate Model A and Model B, run the cross-AI and stress tests, export Model B for the website."""
import os, sys, json, glob, io, types
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import numpy as np
import tensorflow as tf, keras
from PIL import Image, ImageFilter, ImageEnhance

R = "/home/claude/df_img"; OUT = "/home/claude/df_out"; SITE = "/home/claude/dfsite"; IMG = 160

def files(folder): return sorted(glob.glob(f"{R}/{folder}/*.jpg"))
def prep(im): return np.asarray(im.convert("RGB").resize((IMG, IMG), Image.BILINEAR), dtype=np.float32)
def load(paths, fn=lambda im: im): return np.stack([prep(fn(Image.open(p))) for p in paths])

sets = {"test_real": files("test/real"), "test_fake": files("test/fake"),
        "x_real": files("xtest/real"), "x_sdxl": files("xtest/fake_sdxl")}

def jpeg(q):
    def f(im):
        b = io.BytesIO(); im.convert("RGB").save(b, "JPEG", quality=q); b.seek(0); return Image.open(b)
    return f
stress = {"Normal": lambda im: im,
          "WhatsApp-style compression (JPEG 40)": jpeg(40),
          "Blurry": lambda im: im.filter(ImageFilter.GaussianBlur(1.5)),
          "Dark": lambda im: ImageEnhance.Brightness(im).enhance(0.55),
          "Low resolution (64 px)": lambda im: im.resize((64, 64)).resize(im.size),
          "Face off-centre": lambda im: im.crop((24, 24, 256, 256)).resize((256, 256)),
          "Screenshot of screen (resized + compressed)": lambda im: jpeg(70)(im.resize((180, 180)).resize((256, 256)))}

results = {}
for name in ["modelA", "modelB", "modelC"]:
    m = keras.models.load_model(f"{OUT}/{name}/model.keras")
    P = lambda X: m.predict(X, batch_size=64, verbose=0)[:, 1]
    r = {}
    tr, tf_ = P(load(sets["test_real"])), P(load(sets["test_fake"]))
    r["test_real_correct"] = float((tr < .5).mean()); r["test_fake_caught"] = float((tf_ >= .5).mean())
    r["test_accuracy"] = float(((tr < .5).sum() + (tf_ >= .5).sum()) / (len(tr) + len(tf_)))
    r["test_unsure_rate"] = float((((tr > .3) & (tr < .7)).sum() + ((tf_ > .3) & (tf_ < .7)).sum()) / (len(tr) + len(tf_)))
    xr, xs = P(load(sets["x_real"])), P(load(sets["x_sdxl"]))
    r["x_real_correct"] = float((xr < .5).mean()); r["x_sdxl_caught"] = float((xs >= .5).mean())
    r["x_accuracy"] = float(((xr < .5).sum() + (xs >= .5).sum()) / (len(xr) + len(xs)))
    r["confusion_test"] = [[int((tr < .5).sum()), int((tr >= .5).sum())], [int((tf_ < .5).sum()), int((tf_ >= .5).sum())]]
    if name in ("modelB", "modelC"):
        st = {}
        for sname, fn in stress.items():
            a, b = P(load(sets["test_real"], fn)), P(load(sets["test_fake"], fn))
            st[sname] = round(float(((a < .5).sum() + (b >= .5).sum()) / (len(a) + len(b))) * 100, 1)
            print(f"  {sname:45s} {st[sname]}%", flush=True)
        r["stress"] = st
    if name == "modelC":
        z = lambda a: [float((a <= .3).mean()), float(((a > .3) & (a < .7)).mean()), float((a >= .7).mean())]
        r["zones"] = {"test_real": z(tr), "test_stylegan": z(tf_), "x_real": z(xr), "x_sdxl": z(xs)}
        # sample faces for the website: 3 real + 2 StyleGAN + 1 SDXL, each correctly and confidently classified
        sd = f"{SITE}/samples"; os.makedirs(sd, exist_ok=True)
        pick = [(sets["x_real"], xr, lambda s: s < .15, 3, "real"), (sets["test_fake"], tf_, lambda s: s > .9, 2, "stylegan"),
                (sets["x_sdxl"], xs, lambda s: s > .9, 1, "sdxl")]
        samples = []
        for paths, scores, ok, n, lab in pick:
            idx = [i for i in range(len(paths)) if ok(scores[i])][:n]
            for k, i in enumerate(idx):
                fn = f"face_{lab}_{k + 1}.jpg"; Image.open(paths[i]).convert("RGB").save(f"{sd}/{fn}", quality=92)
                samples.append({"file": fn, "label": lab, "score": round(float(scores[i]), 3)})
        order = [3, 0, 4, 1, 5, 2]                     # mix real and fake so the row is a guessing game
        samples = [samples[i] for i in order if i < len(samples)]
        json.dump([{"file": s["file"]} for s in samples], open(f"{sd}/samples.json", "w"), indent=1)
        json.dump(samples, open(f"{OUT}/samples_key.json", "w"), indent=1)
        m.export(f"{OUT}/final_saved")
    results[name] = {k: (round(v * 100, 1) if isinstance(v, float) else ({kk: [round(x * 100, 1) for x in vv] for kk, vv in v.items()} if k == "zones" else v)) for k, v in r.items()}
    print(name, json.dumps(results[name]), flush=True)

info = json.load(open(f"{OUT}/modelC/train_info.json"))
B = results["modelC"]
json.dump(results, open(f"{OUT}/metrics.json", "w"), indent=1)
os.makedirs(f"{SITE}/model", exist_ok=True)
json.dump({"test_accuracy": B["test_accuracy"], "test_images": 2000, "sdxl_detect": B["x_sdxl_caught"],
           "train_images": info["counts"]["train_real"] + info["counts"]["train_fake"]},
          open(f"{SITE}/model/metrics.json", "w"))
print("done")
