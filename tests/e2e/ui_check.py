"""End-to-end UI check in headless Chromium against a freshly bootstrapped app (first-run path included).
    python tests/e2e/ui_check.py [outdir]      (needs: pip install playwright && playwright install chromium)"""
import csv, io, pathlib, sys, tempfile, threading
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from playwright.sync_api import sync_playwright
from sklearn.datasets import load_breast_cancer
from app.server import Engine, serve

out = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else "/tmp/shots"); out.mkdir(parents=True, exist_ok=True)
tmp = pathlib.Path(tempfile.mkdtemp())
eng = Engine(artifact_dir=tmp / "art", data_dir=tmp / "data", allow_fallback=True, research_dir=tmp / "research_out"); eng.bootstrap()
srv = serve(eng, "127.0.0.1", 0); port = srv.server_address[1]
threading.Thread(target=srv.serve_forever, daemon=True).start()
url = f"http://127.0.0.1:{port}"
errors, fails = [], []
def check(name, cond):
    print(("PASS " if cond else "FAIL ") + name)
    if not cond: fails.append(name)

# CSV in scikit-learn style headers ("mean radius", "radius error", "worst radius") + a diagnosis column
b = load_breast_cancer(); buf = io.StringIO(); w = csv.writer(buf)
w.writerow(list(b.feature_names) + ["diagnosis"])
for i in range(0, 40, 4): w.writerow(list(b.data[i]) + ["M" if b.target[i] == 0 else "B"])
good_csv = tmp / "mine.csv"; good_csv.write_text(buf.getvalue())
bad = buf.getvalue().splitlines(); r = bad[1].split(","); r[0] = "-4"; bad[1] = ",".join(r)
bad_csv = tmp / "bad.csv"; bad_csv.write_text("\n".join(bad))
miss_csv = tmp / "miss.csv"; miss_csv.write_text("mean radius,mean texture\n1,2\n")

with sync_playwright() as p:
    br = p.chromium.launch(); ctx = br.new_context(viewport={"width": 1440, "height": 900}, accept_downloads=True); page = ctx.new_page()
    page.on("console", lambda m: errors.append(f"{m.text} @ {m.location.get('url', '')}") if m.type == "error" else None)
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.goto(url); page.wait_for_timeout(1200); page.screenshot(path=out / "0_boot.png")
    check("boot screen during first-run training", page.locator("#boot").is_visible())
    page.wait_for_selector("#boot", state="detached", timeout=180000) if False else page.wait_for_function("document.querySelector('#boot').classList.contains('gone')", timeout=180000)
    page.wait_for_function("document.querySelector('#verdict').textContent.startsWith('The model')", timeout=15000)
    page.wait_for_timeout(1500); page.screenshot(path=out / "1_workbench.png")
    check("10 rulers", page.locator("#rulers input[type=range]").count() == 10)
    check("class distributions drawn behind rulers", page.locator("#rulers .track svg path").count() == 20)
    check("explanation bars", page.locator("#why .b").count() >= 5)
    page.wait_for_function("document.querySelector('#wiText').textContent.length>10", timeout=8000)
    check("what-if curve drawn", page.locator("#wi path").count() >= 1)
    # examples
    page.click("#exM"); page.wait_for_timeout(1500); mal = float(page.text_content("#pint").rstrip("%")); mv = page.inner_text("#verdict")
    page.click("#exB"); page.wait_for_timeout(1500); ben = float(page.text_content("#pint").rstrip("%")); bv = page.inner_text("#verdict")
    print("malignant example:", mv, mal, "| benign example:", bv, ben)
    check("examples separate", ben < mal and "malignant" in mv and "benign" in bv)
    page.click("#exM"); page.wait_for_timeout(1800); page.screenshot(path=out / "2_malignant.png")
    sel = page.locator("#wiSel").input_value(); page.select_option("#wiSel", "area_worst"); page.wait_for_timeout(900)
    check("what-if feature switch redraws", "area" in page.inner_text("#wiText") or "worst area" in page.inner_text("#wiText"))
    # slider effect + invalid
    page.click("#seg button[data-s=worst]"); before = page.text_content("#pint")
    page.locator("#rulers input[type=range]").nth(0).evaluate("e=>{e.value=0;e.dispatchEvent(new Event('input'))}"); page.wait_for_timeout(1500)
    check("moving a ruler changes the estimate", page.text_content("#pint") != before)
    num = page.locator("#rulers .num").nth(1); num.fill("abc"); page.wait_for_timeout(500)
    check("invalid value pauses with message", page.locator("#banner .err").count() == 1)
    num.fill("20"); page.wait_for_timeout(1000); check("message clears", page.locator("#banner .err").count() == 0)
    # copy/paste values
    page.click("#io summary"); page.wait_for_timeout(300); txt = page.input_value("#ioText"); check("export shows 30 values", txt.count(":") == 30)
    page.fill("#ioText", '{"radius_mean": 1}'); page.click("#ioApply"); check("incomplete paste rejected", "Fix" in page.inner_text("#ioMsg"))
    page.fill("#ioText", txt); page.click("#ioApply"); check("valid paste applied", page.inner_text("#ioMsg") == "Applied.")
    # cases
    page.click("#exB"); page.wait_for_timeout(1200); page.click("#save")
    page.click("#exM"); page.wait_for_timeout(1200); page.click("#save")
    page.click("#nav button[data-p=cases]"); page.wait_for_timeout(600)
    check("two saved cases", page.locator("#casesList tr").count() == 3)
    check("compare overlay drawn", page.locator("#cmpR polygon[data-i]").count() == 2)
    page.screenshot(path=out / "3_cases.png", full_page=True)
    page.locator("[data-del]").first.click(); page.wait_for_timeout(300)
    check("delete works and compare asks for a second case", "second case" in page.inner_text("#compare"))
    # batch
    page.click("#nav button[data-p=batch]"); page.set_input_files("#file", str(good_csv)); page.wait_for_timeout(1500)
    check("batch scored all rows", "10 of 10 rows scored" in page.inner_text("#batchOut"))
    check("agreement check with own labels", "Agreement with your labels" in page.inner_text("#batchOut"))
    page.screenshot(path=out / "4_batch.png", full_page=True)
    with page.expect_download() as d: page.click("#dl")
    check("results CSV downloads", d.value.suggested_filename == "cellsight_results.csv")
    page.set_input_files("#file", str(bad_csv)); page.wait_for_timeout(1200)
    check("bad row reported, others scored", "9 of 10 rows scored" in page.inner_text("#batchOut") and "must be >= 0" in page.inner_text("#batchOut"))
    page.set_input_files("#file", str(miss_csv)); page.wait_for_timeout(500)
    check("missing columns explained", "missing" in page.inner_text("#batchOut"))
    with page.expect_download() as d2: page.click("#tpl")
    check("template downloads", d2.value.suggested_filename == "cellsight_template.csv")
    page.click("#exBatch"); page.wait_for_timeout(1200); check("example batch runs", "6 of 6 rows scored" in page.inner_text("#batchOut"))
    # research page: empty state first, then a real (quick) run
    page.click("#nav button[data-p=research]"); page.wait_for_timeout(600)
    check("research page explains how to run it when nothing exists", "python -m research.run_all" in page.inner_text("#researchBody"))
    page.screenshot(path=out / "5a_research_empty.png")
    from research.run_all import main as research_main
    research_main(["--data", str(tmp / "data" / "processed" / "wdbc.csv"), "--out", str(tmp / "research_out"), "--quick"])
    page.click("#nav button[data-p=work]"); page.click("#nav button[data-p=research]"); page.wait_for_timeout(1200)
    page.screenshot(path=out / "5b_research.png", full_page=True)
    check("research model table has 3 models", page.locator("#researchBody table").first.locator("tr").count() == 4)
    check("research charts drawn", page.locator("#researchBody svg").count() >= 4)
    t = page.inner_text("#researchBody")
    check("research page states limits, fixed protocol and quick-run warning", "What this does not show" in t and "hashed before" in t and "reduced run" in t)
    check("research page flags non-official data", "not the official UCI file" in t)
    # insights + model
    page.click("#nav button[data-p=insights]"); page.wait_for_timeout(1500); page.select_option("#exSel", "area_mean"); page.wait_for_timeout(300)
    page.screenshot(path=out / "5_insights.png", full_page=True)
    check("insights separation rows", page.locator("#sep > div").count() == 10)
    check("distribution explorer text", "median" in page.inner_text("#exText"))
    page.click("#nav button[data-p=model]"); page.wait_for_timeout(1500); page.screenshot(path=out / "6_model.png", full_page=True)
    check("model key figures", page.locator("#key > div").count() == 4)
    check("build steps listed", page.locator("#build li").count() == 7)
    check("external validation stated honestly", "None has been done" in page.inner_text("#trust"))
    page.fill("#thrS", "3"); check("threshold explorer updates", "cutoff of" in page.inner_text("#thrO"))
    # theme + print
    page.click("#nav button[data-p=work]"); page.click("#theme"); page.wait_for_timeout(500)
    check("dark theme applies", page.evaluate("document.documentElement.dataset.theme") == "dark"); page.screenshot(path=out / "7_dark.png")
    page.click("#theme")
    page.evaluate("window.print=()=>{window._printed=true}"); page.click("#print")
    check("print report built with disclaimer", page.evaluate("window._printed===true") and "must not be used to diagnose" in page.inner_text("#printReport"))
    page.emulate_media(media="print"); page.screenshot(path=out / "8_print.png", full_page=True); page.emulate_media(media="screen")
    # mobile
    m = ctx.new_page(); m.set_viewport_size({"width": 390, "height": 844}); m.goto(url); m.wait_for_timeout(2500); m.screenshot(path=out / "9_mobile.png")
    check("no horizontal overflow on mobile", m.evaluate("document.documentElement.scrollWidth <= window.innerWidth + 1"))
    br.close()
check("no console or page errors", not errors)
if errors: print(errors[:5])
print("\nFAILED:" if fails else "\nALL E2E CHECKS PASSED", fails or "")
sys.exit(1 if fails else 0)
