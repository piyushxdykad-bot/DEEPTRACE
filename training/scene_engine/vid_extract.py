"""Extract 3 frames (20%, 50%, 80% through) from each video, as 224x224 centre crops.
usage: vid_extract.py <tar or folder> <out dir> <tag>"""
import sys, os, json, tarfile, subprocess, tempfile, shutil
from multiprocessing import Pool

SRC, OUT, TAG = sys.argv[1], sys.argv[2], sys.argv[3]
os.makedirs(OUT, exist_ok=True)
VF = "scale='if(gt(iw,ih),-2,224)':'if(gt(iw,ih),224,-2)',crop=224:224"

def frames(args):
    path, stem = args
    try:
        d = float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", path],
                                 capture_output=True, text=True, timeout=30).stdout.strip() or 0)
    except Exception:
        d = 0
    if d <= 0: return 0
    n = 0
    for k, f in enumerate((0.2, 0.5, 0.8)):
        out = f"{OUT}/{stem}_f{k}.jpg"
        r = subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", f"{d * f:.3f}", "-i", path, "-frames:v", "1",
                            "-vf", VF, "-q:v", "2", out], capture_output=True, timeout=60)
        if r.returncode == 0 and os.path.exists(out) and os.path.getsize(out) > 1000: n += 1
    return n

work = tempfile.mkdtemp(dir="/home/claude/vid_data")
jobs, meta = [], {}
if SRC.endswith(".tar"):
    with tarfile.open(SRC) as t:
        for m in t:
            if m.name.endswith(".json"):
                meta[m.name[:-5]] = json.load(t.extractfile(m))
            elif m.name.endswith(".mp4"):
                t.extract(m, work); jobs.append((f"{work}/{m.name}", f"{TAG}_{m.name[:-4]}"))
else:  # folder of mp4 files (all AI-generated, e.g. Veo 3 or Sora 2)
    for root, _, fs in os.walk(SRC):
        for f in sorted(fs):
            if f.lower().endswith(".mp4"):
                stem = f"{TAG}_{os.path.splitext(f)[0]}"; jobs.append((os.path.join(root, f), stem))
                meta[stem] = {"label": (sys.argv[4] if len(sys.argv) > 4 else "fake"), "generator": TAG}
with Pool(2) as p:
    got = p.map(frames, jobs, chunksize=4)
labels = {}
for (path, stem), n in zip(jobs, got):
    key = stem[len(TAG) + 1:] if SRC.endswith(".tar") else stem
    m = meta.get(key, meta.get(stem, {}))
    labels[stem] = {"label": m.get("label"), "generator": m.get("generator"), "frames": n}
json.dump(labels, open(f"{OUT}/labels_{TAG}.json", "w"), indent=0)
shutil.rmtree(work)
ok = sum(1 for v in labels.values() if v["frames"] > 0)
print(TAG, "videos", len(jobs), "with frames", ok, "frames", sum(got))
