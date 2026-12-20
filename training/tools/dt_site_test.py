"""End-to-end test of DeepTrace in headless Chrome: photo samples, a video, live mode (fake camera), report download,
and a check that no Hindi (Devanagari) text appears anywhere on the page."""
import json, sys, subprocess, time, re
from playwright.sync_api import sync_playwright

SITE, OUT = "/home/claude/dfsite2", "/home/claude/shots_dt"
VIDEOS = [a for a in sys.argv[1:] if not a.startswith("--")]                       # video files (relative to SITE) to scan
subprocess.run(["mkdir", "-p", OUT])
srv = subprocess.Popen([sys.executable, "-m", "http.server", "8768", "--directory", SITE], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
time.sleep(1); errors, res = [], {}
with sync_playwright() as p:
    b = p.chromium.launch(executable_path="/usr/bin/google-chrome",
                          args=["--no-sandbox", "--use-fake-device-for-media-stream", "--use-fake-ui-for-media-stream", "--autoplay-policy=no-user-gesture-required"])
    ctx = b.new_context(viewport={"width": 1366, "height": 900}, accept_downloads=True, permissions=["camera"])
    pg = ctx.new_page()
    pg.on("pageerror", lambda e: errors.append("pageerror: " + str(e)))
    pg.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)
    pg.goto("http://localhost:8768/index.html")
    pg.wait_for_function("document.getElementById('status').textContent.includes('ready')", timeout=180000)
    pg.wait_for_timeout(1000); pg.screenshot(path=f"{OUT}/01_home.png")
    res["devanagari_on_page"] = len(re.findall(r"[\u0900-\u097F]", pg.content()))
    # --- photos ---
    n = 0 if "--videos-only" in sys.argv else pg.evaluate("SAMPLES.photo.length")
    for i in range(n):
        pg.click(f"#samples img >> nth={i}")
        pg.wait_for_function("!document.getElementById('goBtn').disabled", timeout=30000); pg.wait_for_timeout(600)
        found = pg.inner_text("#status")
        pg.click("#goBtn"); pg.wait_for_function("document.getElementById('result').style.display==='block' && !document.getElementById('stage').classList.contains('scanning')", timeout=60000)
        pg.wait_for_timeout(900)
        res[f"photo{i}"] = [pg.evaluate("SAMPLES.photo[%d].file" % i), found, pg.inner_text("#verdict"), pg.inner_text("#pct"), pg.inner_text("#eFace")]
        if i == 0: pg.screenshot(path=f"{OUT}/02_photo_result.png", full_page=False)
    if n:
        with pg.expect_download() as d: pg.click("#reportBtn")
        d.value.save_as(f"{OUT}/report.png"); res["report_saved"] = True
    # --- videos ---
    pg.click(".tab[data-mode=video]"); pg.wait_for_timeout(400)
    for j, v in enumerate(VIDEOS):
        pg.evaluate(f"loadVideoURL('{v}')")
        pg.wait_for_function("!document.getElementById('goBtn').disabled", timeout=60000); pg.wait_for_timeout(800)
        pg.click("#goBtn"); pg.wait_for_function("document.getElementById('status').textContent.includes('complete')", timeout=300000)
        pg.wait_for_timeout(1000)
        res[f"video{j}"] = [v, pg.inner_text("#verdict"), pg.inner_text("#pct"), pg.inner_text("#eFace") + " | " + pg.inner_text("#eFaceN"), pg.inner_text("#eScene") + " | " + pg.inner_text("#eSceneN")]
        pg.screenshot(path=f"{OUT}/03_video_{j}.png")
    # --- live (fake camera) ---
    pg.click(".tab[data-mode=live]"); pg.wait_for_timeout(300); pg.click("#liveBtn"); pg.wait_for_timeout(4000)
    res["live_status"] = pg.inner_text("#status"); pg.screenshot(path=f"{OUT}/04_live.png"); pg.click("#liveBtn")
    # --- phone layout ---
    ph = b.new_page(viewport={"width": 412, "height": 900}, device_scale_factor=2)
    ph.goto("http://localhost:8768/index.html"); ph.wait_for_function("document.getElementById('status').textContent.includes('ready')", timeout=180000)
    ph.click("#samples img >> nth=0"); ph.wait_for_function("!document.getElementById('goBtn').disabled"); ph.wait_for_timeout(500); ph.click("#goBtn")
    ph.wait_for_function("document.getElementById('result').style.display==='block' && !document.getElementById('stage').classList.contains('scanning')"); ph.wait_for_timeout(1200)
    ph.screenshot(path=f"{OUT}/05_phone.png", full_page=True)
    b.close()
srv.terminate()
print(json.dumps(res, ensure_ascii=False, indent=1))
print("ERRORS:", [e for e in errors if "favicon" not in e])
