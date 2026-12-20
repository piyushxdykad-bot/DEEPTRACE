"""Evaluate the scene engine per video (as the website does), per generator, and on unseen Veo 3 / Sora 2 videos.
Also picks sample videos and exports the model for the website."""
import os, json, glob, random, subprocess, collections
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import numpy as np, keras
from PIL import Image

F = "/home/claude/vid_frames"; OUT = "/home/claude/vid_out"; SITE = "/home/claude/dfsite2"
model = keras.models.load_model(f"{OUT}/model.keras")
CROPS = [(0, 0), (64, 0), (0, 64), (64, 64), (32, 32)]

def frame_score(paths):
    """5 crops of 160 from each 224 frame, averaged per frame (same as the website)."""
    X = []
    for p in paths:
        a = np.asarray(Image.open(p).convert("RGB"), dtype=np.float32)
        X += [a[y:y + 160, x:x + 160] for x, y in CROPS]
    pr = model.predict(np.stack(X), batch_size=80, verbose=0)[:, 1].reshape(len(paths), len(CROPS)).mean(1)
    return pr

def score_videos(shard, stems=None):
    lab = json.load(open(f"{F}/{shard}/labels_{shard}.json")); res = []
    for stem, m in lab.items():
        if stems is not None and stem not in stems: continue
        fr = sorted(glob.glob(f"{F}/{shard}/{stem}_f*.jpg"))
        if not fr: continue
        fs = frame_score(fr)
        res.append({"stem": stem, "y": int(m["label"] == "fake"), "gen": m["generator"], "score": float(fs.mean()), "frames": fs.tolist()})
    return res

split = json.load(open(f"{OUT}/split.json"))
test = score_videos("s2", set(split["test"]))
veo = score_videos("veo3"); sora = score_videos("sora2")
real_t = [r for r in test if r["y"] == 0]; fake_t = [r for r in test if r["y"] == 1]
acc = lambda rs, y: float(np.mean([(r["score"] >= .5) == bool(y) for r in rs]))
frame_acc = float(np.mean([(f >= .5) == bool(r["y"]) for r in test for f in r["frames"]]))
zones = lambda rs: [round(100 * float(np.mean([r["score"] <= .3 for r in rs])), 1), round(100 * float(np.mean([.3 < r["score"] < .7 for r in rs])), 1),
                    round(100 * float(np.mean([r["score"] >= .7 for r in rs])), 1)]
gen = collections.defaultdict(list)
for r in fake_t: gen[r["gen"]].append(r["score"] >= .5)
M = {
  "test_videos": len(test), "test_real_videos": len(real_t), "test_fake_videos": len(fake_t),
  "video_accuracy": round(100 * float(np.mean([(r["score"] >= .5) == bool(r["y"]) for r in test])), 1),
  "real_correct": round(100 * acc(real_t, 0), 1), "fake_caught": round(100 * acc(fake_t, 1), 1),
  "frame_accuracy": round(100 * frame_acc, 1),
  "per_generator_caught": {g: round(100 * float(np.mean(v)), 1) for g, v in sorted(gen.items())},
  "veo3_videos": len(veo), "veo3_caught": round(100 * acc(veo, 1), 1), "sora2_videos": len(sora), "sora2_caught": round(100 * acc(sora, 1), 1),
  "veo3_flagged70": round(100 * float(np.mean([r["score"] >= .7 for r in veo])), 1), "sora2_flagged70": round(100 * float(np.mean([r["score"] >= .7 for r in sora])), 1),
  "zones": {"real": zones(real_t), "fake_genvideo": zones(fake_t), "veo3": zones(veo), "sora2": zones(sora)},
}
json.dump(M, open(f"{OUT}/metrics.json", "w"), indent=1); print(json.dumps(M, indent=1), flush=True)

# sample videos for the website: 2 real (prefer few faces), 1 Veo 3, 1 Sora 2, each confidently right
random.seed(3)
def pick(rs, ok, n): c = [r for r in rs if ok(r["score"])]; random.shuffle(c); return c[:n]
chosen = [(r, "real") for r in pick(real_t, lambda s: s < .2, 2)] + [(r, "veo3") for r in pick(veo, lambda s: s > .8, 1)] + [(r, "sora2") for r in pick(sora, lambda s: s > .8, 1)]
json.dump([{"stem": r["stem"], "kind": k, "score": r["score"]} for r, k in chosen], open(f"{OUT}/sample_candidates.json", "w"), indent=1)
model.export(f"{OUT}/saved")
print("done", flush=True)
