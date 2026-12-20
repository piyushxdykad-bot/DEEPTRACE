"""Cut out faces from TRAINING video frames with the website's own pipeline (tiny face detector + crop), so the
face engine can learn what real faces in real videos look like. Held-out test videos are never used."""
import json, os, shutil, subprocess, sys, time, base64, glob
from playwright.sync_api import sync_playwright

SITE = "/home/claude/dfsite2"; FR = "/home/claude/vid_frames"; OUT = "/home/claude/df_img/video_faces"; VO = "/home/claude/vid_out"
split = json.load(open(f"{VO}/split.json")); split2 = json.load(open(f"{VO}/split_v2.json"))
held = set(split["test"]) | set(split2["hd_test"]) | set(split2["veo_test"]) | set(split2["sora_test"])
jobs = []                                  # (frame path, label, set)
for shard in ["s0", "s1"]:
    for stem, m in json.load(open(f"{FR}/{shard}/labels_{shard}.json")).items():
        for f in sorted(glob.glob(f"{FR}/{shard}/{stem}_f*.jpg")): jobs.append((f, 0 if m["label"] == "real" else 1, "train"))
for stem in json.load(open(f"{FR}/s2/labels_s2.json")):
    if stem in split["val"]:
        lab = json.load(open(f"{FR}/s2/labels_s2.json"))[stem]["label"]
        for f in sorted(glob.glob(f"{FR}/s2/{stem}_f*.jpg")): jobs.append((f, 0 if lab == "real" else 1, "val"))
for shard, y in [("openvid", 0), ("openvid2", 0), ("veo3", 1), ("sora2", 1)]:
    for stem in json.load(open(f"{FR}/{shard}/labels_{shard}.json")):
        if stem in held: continue
        for f in sorted(glob.glob(f"{FR}/{shard}/{stem}_f*.jpg")): jobs.append((f, y, "train"))
import cv2
haar = cv2.CascadeClassifier("/home/claude/weights/haarcascade_frontalface_default.xml")
def has_face(f):
    g = cv2.imread(f, cv2.IMREAD_GRAYSCALE); return len(haar.detectMultiScale(g, 1.15, 5, minSize=(40, 40))) > 0
import random
PART, PARTS, CAP = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
total = len(jobs); jobs = [j for j in jobs if has_face(j[0])]
random.Random(5).shuffle(jobs); jobs = jobs[:CAP]
mine = list(range(PART, len(jobs), PARTS))
print("frames", total, "with a face (pre-filter)", len(jobs), flush=True)
tmp = f"{SITE}/_vf{PART}"; shutil.rmtree(tmp, ignore_errors=True); os.makedirs(tmp)
for i in mine: shutil.copy(jobs[i][0], f"{tmp}/{i}.jpg")
for d in ["train/real", "train/fake", "val/real", "val/fake"]: os.makedirs(f"{OUT}/{d}", exist_ok=True)
srv = subprocess.Popen([sys.executable, "-m", "http.server", str(8771 + PART), "--directory", SITE], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL); time.sleep(1)
n = {"train/real": 0, "train/fake": 0, "val/real": 0, "val/fake": 0}
with sync_playwright() as p:
    b = p.chromium.launch(executable_path="/usr/bin/google-chrome", args=["--no-sandbox"]); pg = b.new_page()
    pg.goto(f"http://localhost:{8771 + PART}/index.html"); pg.wait_for_function("document.getElementById('status').textContent.includes('ready')", timeout=180000)
    for s in range(0, len(mine), 100):
        idx = mine[s:s + 100]
        crops = pg.evaluate("""async ([idx, PART]) => { const out = [];
          for (const i of idx) { const im = new Image(); im.src = `_vf${PART}/${i}.jpg`; await im.decode();
            const c = document.createElement('canvas'); c.width = im.naturalWidth; c.height = im.naturalHeight; c.getContext('2d').drawImage(im, 0, 0);
            const d = (await findFaces(c, true)).filter(b => Math.max(b.width, b.height) >= MIN_FACE).slice(0, 2);
            out.push(d.map(bx => faceCrop(c, bx).toDataURL('image/jpeg', 0.95))); }
          return out; }""", [idx, PART])
        for i, cs in zip(idx, crops):
            _, y, part = jobs[i]; d = f"{part}/{'fake' if y else 'real'}"
            for k, u in enumerate(cs):
                open(f"{OUT}/{d}/v{i}_{k}.jpg", "wb").write(base64.b64decode(u.split(",")[1])); n[d] += 1
        print(PART, s + len(idx), "of", len(mine), n, flush=True)
    b.close()
srv.terminate(); shutil.rmtree(tmp, ignore_errors=True)
print("done", PART, n)
