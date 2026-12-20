"""Run the website's own face pipeline (find faces -> crop -> face engine) in headless Chrome on the middle frame of
held-out real and AI videos, to measure how the face engine behaves on faces inside videos."""
import json, os, shutil, subprocess, sys, time
from playwright.sync_api import sync_playwright

SITE = "/home/claude/dfsite2"; FR = "/home/claude/vid_frames"; OUT = "/home/claude/vid_out"
split = json.load(open(f"{OUT}/split.json")); split2 = json.load(open(f"{OUT}/split_v2.json"))
lab = json.load(open(f"{FR}/s2/labels_s2.json"))
sets = {"real_genvideo": [f"s2/{s}_f1.jpg" for s in split["test"] if lab[s]["label"] == "real"],
        "real_hd": [f"openvid/{s}_f1.jpg" for s in split2["hd_test"]],
        "veo3": [f"veo3/{s}_f1.jpg" for s in split2["veo_test"]], "sora2": [f"sora2/{s}_f1.jpg" for s in split2["sora_test"]]}
tmp = f"{SITE}/_fc"; shutil.rmtree(tmp, ignore_errors=True)
for k, fs in sets.items():
    os.makedirs(f"{tmp}/{k}", exist_ok=True)
    sets[k] = [f for f in fs if os.path.exists(f"{FR}/{f}")]
    for f in sets[k]: shutil.copy(f"{FR}/{f}", f"{tmp}/{k}/{os.path.basename(f)}")
srv = subprocess.Popen([sys.executable, "-m", "http.server", "8770", "--directory", SITE], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL); time.sleep(1)
res = {}
with sync_playwright() as p:
    b = p.chromium.launch(executable_path="/usr/bin/google-chrome", args=["--no-sandbox"]); pg = b.new_page()
    pg.goto("http://localhost:8770/index.html"); pg.wait_for_function("document.getElementById('status').textContent.includes('ready')", timeout=180000)
    for k, fs in sets.items():
        urls = [f"_fc/{k}/{os.path.basename(f)}" for f in fs]
        scores = pg.evaluate("""async (urls) => { const out = [];
          for (const u of urls) { const im = new Image(); im.src = u; await im.decode();
            const c = document.createElement('canvas'); c.width = im.naturalWidth; c.height = im.naturalHeight; c.getContext('2d').drawImage(im, 0, 0);
            const d = await findFaces(c, true);
            if (!d.length) { out.push(null); continue; }
            out.push(Math.max(...predict(faceModel, d.slice(0, 4).map(bx => faceCrop(c, bx))))); }
          return out; }""", urls)
        with_face = [s for s in scores if s is not None]
        res[k] = {"frames": len(scores), "with_face": len(with_face),
                  "flagged_70": round(100 * sum(s >= .7 for s in with_face) / max(1, len(with_face)), 1),
                  "unsure": round(100 * sum(.3 < s < .7 for s in with_face) / max(1, len(with_face)), 1)}
        print(k, res[k], flush=True)
    b.close()
srv.terminate(); shutil.rmtree(tmp, ignore_errors=True)
json.dump(res, open(f"{OUT}/face_in_video.json", "w"), indent=1)
