"""Compare face engine C and D on the original held-out face tests, then export D for the website."""
import os, glob, json
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import numpy as np, keras
from PIL import Image, ImageFilter
R = "/home/claude/df_img"; OUT = "/home/claude/df_out"
L = lambda fs, fn=lambda im: im: np.stack([np.asarray(fn(Image.open(f).convert("RGB")).resize((160, 160), Image.BILINEAR), dtype=np.float32) for f in fs])
F = lambda d: sorted(glob.glob(f"{R}/{d}/*.jpg"))
sets = {"test_real": (F("test/real"), 0), "test_stylegan": (F("test/fake"), 1), "x_real": (F("xtest/real"), 0), "x_sdxl": (F("xtest/fake_sdxl"), 1),
        "video_val_real": (F("video_faces/val/real"), 0), "video_val_fake": (F("video_faces/val/fake"), 1)}
res = {}
for name in ["modelD", "modelE"]:
    m = keras.models.load_model(f"{OUT}/{name}/model.keras"); r = {}
    for k, (fs, y) in sets.items():
        p = m.predict(L(fs), batch_size=64, verbose=0)[:, 1]
        r[k] = {"n": len(fs), "correct": round(100 * float(((p >= .5) == bool(y)).mean()), 1), "flag70": round(100 * float((p >= .7).mean()), 1)}
    blur = lambda im: im.filter(ImageFilter.GaussianBlur(1.5))
    a, b = m.predict(L(sets["test_real"][0], blur), verbose=0)[:, 1], m.predict(L(sets["test_stylegan"][0], blur), verbose=0)[:, 1]
    r["blurry_test_acc"] = round(100 * float(((a < .5).sum() + (b >= .5).sum()) / (len(a) + len(b))), 1)
    r["test_accuracy"] = round((r["test_real"]["correct"] * len(sets["test_real"][0]) + r["test_stylegan"]["correct"] * len(sets["test_stylegan"][0])) / (len(sets["test_real"][0]) + len(sets["test_stylegan"][0])), 1)
    res[name] = r; print(name, json.dumps(r), flush=True)
    if name == "modelE": m.export(f"{OUT}/final_E_saved")
json.dump(res, open(f"{OUT}/metrics_E.json", "w"), indent=1); print("done")
