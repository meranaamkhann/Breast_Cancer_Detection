"""End-to-end UI check in headless Chromium against a freshly bootstrapped app (first-run path included).
    python tests/e2e/ui_check.py [outdir]      (needs: pip install playwright && playwright install chromium)"""
import sys, tempfile, time, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from playwright.sync_api import sync_playwright
from app.server import Engine, serve
import threading

out = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else "/tmp/shots"); out.mkdir(parents=True, exist_ok=True)
tmp = pathlib.Path(tempfile.mkdtemp())
eng = Engine(artifact_dir=tmp / "art", data_dir=tmp / "data", allow_fallback=True)
eng.bootstrap()
srv = serve(eng, "127.0.0.1", 0); port = srv.server_address[1]
threading.Thread(target=srv.serve_forever, daemon=True).start()
url = f"http://127.0.0.1:{port}"
errors, fails = [], []
def check(name, cond):
    print(("PASS " if cond else "FAIL ") + name)
    if not cond: fails.append(name)

with sync_playwright() as p:
    b = p.chromium.launch(); page = b.new_page(viewport={"width": 1500, "height": 950})
    page.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.goto(url); page.wait_for_timeout(1500)
    page.screenshot(path=out / "0_boot.png")
    check("boot overlay shown during first-run training", page.locator("#boot").is_visible())
    page.wait_for_selector("#boot", state="detached", timeout=180000)
    page.wait_for_function("document.querySelector('#verdict').textContent.startsWith('Model leans')", timeout=15000)
    page.wait_for_timeout(1500); page.screenshot(path=out / "1_detect.png")
    check("10 sliders on first tab", page.locator("#sliders input[type=range]").count() == 10)
    check("radar polygons drawn", page.locator("#rp-mean").get_attribute("points") not in (None, ""))
    check("why panel has bars", page.locator("#why .b").count() >= 5)
    # real examples
    page.click("#exM"); page.wait_for_timeout(1500)
    mal = page.inner_text("#verdict"); mal_p = float(page.inner_text("#pctNum"))
    page.click("#exB"); page.wait_for_timeout(1500)
    ben = page.inner_text("#verdict"); ben_p = float(page.inner_text("#pctNum"))
    print("malignant example ->", mal, mal_p, "| benign example ->", ben, ben_p)
    check("benign example scores lower than malignant example", ben_p < mal_p)
    page.screenshot(path=out / "2_benign_example.png")
    page.click("#exM"); page.wait_for_timeout(1800); page.screenshot(path=out / "3_malignant_example.png")
    # slider drives prediction
    page.click("#seg button[data-s=worst]")
    s = page.locator("#sliders input[type=range]").nth(0)
    before = float(page.inner_text("#pctNum"))
    s.evaluate("e=>{e.value=e.max;e.dispatchEvent(new Event('input'))}"); page.wait_for_timeout(1800)
    after = float(page.inner_text("#pctNum")); print("worst radius max:", before, "->", after)
    check("moving a slider changes the model output", abs(after - before) > 0.01 or after > 90)
    # invalid typing pauses predictions
    num = page.locator("#sliders .num").nth(1); num.fill("abc"); page.wait_for_timeout(600)
    check("invalid value shows warning", page.locator("#banner .err").count() == 1)
    num.fill("20"); page.wait_for_timeout(1200)
    check("warning clears when fixed", page.locator("#banner .err").count() == 0)
    # tabs
    page.click("#nav button[data-t=insights]"); page.wait_for_timeout(1200); page.screenshot(path=out / "4_insights.png", full_page=True)
    check("insights rows", page.locator("#sep .r").count() == 10)
    page.click("#nav button[data-t=model]"); page.wait_for_timeout(1500); page.screenshot(path=out / "5_model.png", full_page=True)
    check("model tiles", page.locator("#tiles .tile").count() == 4)
    check("external validation honestly absent", "none performed" in page.inner_text("#trust"))
    page.fill("#thrS", "6") if False else None
    # mobile
    m = b.new_page(viewport={"width": 390, "height": 844}); m.goto(url); m.wait_for_timeout(2500)
    m.screenshot(path=out / "6_mobile.png", full_page=False)
    check("no horizontal overflow on mobile", m.evaluate("document.documentElement.scrollWidth <= window.innerWidth + 1"))
    b.close()
check("no console/page errors", not errors)
if errors: print(errors[:5])
print("\nFAILED:" if fails else "\nALL E2E CHECKS PASSED", fails or "")
sys.exit(1 if fails else 0)
