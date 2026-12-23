import argparse
import json
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from irat import config as C
from irat import visual as V

JS = """() => {
  const out = {};
  const app = document.querySelector('.stApp');
  const skip = el => el.closest('.js-plotly-plot') || el.closest('canvas') || el.tagName === 'CANVAS';
  const colours = new Set();
  const pairs = [];
  const effBg = el => {
    let e = el;
    while (e) {
      const c = getComputedStyle(e).backgroundColor;
      if (c && c !== 'rgba(0, 0, 0, 0)' && c !== 'transparent') return c;
      e = e.parentElement;
    }
    return 'rgb(255, 255, 255)';
  };
  app.querySelectorAll('*').forEach(el => {
    if (skip(el) || el.offsetParent === null) return;
    const cs = getComputedStyle(el);
    const own = Array.from(el.childNodes).some(n => n.nodeType === 3 && n.textContent.trim().length > 0);
    if (own) { colours.add(cs.color); pairs.push([cs.color, effBg(el)]); }
    if (cs.backgroundColor !== 'rgba(0, 0, 0, 0)') colours.add(cs.backgroundColor);
    if (parseFloat(cs.borderTopWidth) > 0 && cs.borderTopStyle !== 'none') colours.add(cs.borderTopColor);
  });
  out.colours = Array.from(colours);
  out.pairs = pairs;
  const h1 = document.querySelector('h1');
  out.h1Font = h1 ? getComputedStyle(h1).fontFamily : '';
  out.fontsLoaded = Array.from(document.fonts).filter(f => f.status === 'loaded').map(f => f.family.replace(/"/g, ''));
  out.stats = document.querySelectorAll('.stat').length;
  out.statsWithChip = document.querySelectorAll('.stat .chip').length;
  out.verdicts = document.querySelectorAll('.verdict').length;
  out.verdictsWithChip = document.querySelectorAll('.verdict .chip').length;
  out.dataframes = document.querySelectorAll('[data-testid="stDataFrame"]').length;
  out.captionsWithChip = Array.from(document.querySelectorAll('.table-caption')).filter(c => c.querySelector('.chip, .no-numbers')).length;
  out.maps = document.querySelectorAll('.maplibregl-map, .mapboxgl-map').length;
  out.mapLegends = document.querySelectorAll('.map-legend').length;
  const img = document.querySelector('[data-testid="stImage"] img');
  out.frames = img ? 1 : 0;
  let over = 0;
  if (img) {
    const r = img.getBoundingClientRect();
    app.querySelectorAll('*').forEach(el => {
      if (el === img || img.contains(el) || el.offsetParent === null) return;
      if (!Array.from(el.childNodes).some(n => n.nodeType === 3 && n.textContent.trim().length > 0)) return;
      const b = el.getBoundingClientRect();
      if (b.right > r.left && b.left < r.right && b.bottom > r.top && b.top < r.bottom) over += 1;
    });
  }
  out.textOverFrame = over;
  return out;
}"""


def wait_ready(port, seconds=60):
    end = time.time() + seconds
    while time.time() < end:
        try:
            with urllib.request.urlopen(f"http://localhost:{port}/_stcore/health", timeout=2) as r:
                if r.status == 200:
                    return True
        except Exception:
            time.sleep(1)
    return False


def check_page(page, name, width, local_only):
    page.goto(f"http://localhost:{C.DASH_APP_PORT}/{name}", wait_until="networkidle")
    page.wait_for_timeout(6000)
    d = page.evaluate(JS)
    rows = []
    parsed = [V.parse_rgb(c) for c in d["colours"]]
    parsed = [c for c in parsed if c]
    bad = sorted({n for c in parsed for n in V.is_default_colour(c)})
    rows.append(V.result_row(name, width, "no default Streamlit red or Bootstrap blue", not bad, ", ".join(bad) or "none found"))
    blackwhite = [p for p in d["pairs"] if V.is_pure_black_on_white(V.parse_rgb(p[0]), V.parse_rgb(p[1]))]
    rows.append(V.result_row(name, width, "no pure black on pure white", not blackwhite, f"{len(blackwhite)} text elements"))
    font_ok = d["h1Font"].startswith(f'"{V.D.FONT_DISPLAY}"') or d["h1Font"].startswith(V.D.FONT_DISPLAY)
    rows.append(V.result_row(name, width, "title font is the display font", font_ok and V.D.FONT_DISPLAY in d["fontsLoaded"], d["h1Font"]))
    chips_ok = d["stats"] == d["statsWithChip"] and d["verdicts"] == d["verdictsWithChip"] and d["dataframes"] <= d["captionsWithChip"]
    rows.append(V.result_row(name, width, "every number has a label chip",
                             chips_ok, f"{d['statsWithChip']}/{d['stats']} stats, {d['verdictsWithChip']}/{d['verdicts']} verdicts, {d['captionsWithChip']} captions for {d['dataframes']} tables"))
    ok, hues = V.hue_check(parsed)
    rows.append(V.result_row(name, width, f"no more than {C.DASH_MAX_HUES} hues outside the data ramps", ok, "hues at " + ", ".join(f"{h:.0f} deg" for h in hues)))
    rows.append(V.result_row(name, width, "map legend present on every map", d["mapLegends"] >= d["maps"], f"{d['mapLegends']} legends for {d['maps']} maps"))
    rows.append(V.result_row(name, width, "colour ramps readable in greyscale", V.ramp_greyscale_ok(), "sequential ramp gets darker at every step"))
    rows.append(V.result_row(name, width, "page loads offline", not local_only(), "all requests went to localhost" if not local_only() else "outside requests: " + ", ".join(local_only())))
    rows.append(V.result_row(name, width, "no text over the video", None if d["frames"] == 0 else d["textOverFrame"] == 0,
                             "no video on this page" if d["frames"] == 0 else f"{d['textOverFrame']} text elements overlap the picture"))
    return rows


def stat_seconds(page):
    text = page.locator(".stat-value").first.inner_text()
    return float(text.split(" s of ")[0])


def check_replay(page, width, name):
    page.goto(f"http://localhost:{C.DASH_APP_PORT}/{name}", wait_until="networkidle")
    page.wait_for_timeout(4000)
    if page.locator('[data-testid="stImage"] img').count() == 0:
        return [V.result_row(name, width, "replay plays and stops", None, "no video on this computer")]
    start = stat_seconds(page)
    page.get_by_role("button", name="Play from the start").click()
    page.wait_for_timeout(6000)
    playing = stat_seconds(page)
    page.get_by_role("button", name="Stop").click()
    page.wait_for_timeout(2500)
    stopped = stat_seconds(page)
    page.wait_for_timeout(2500)
    later = stat_seconds(page)
    ok = start == 0.0 and 2.0 <= playing <= 12.0 and stopped == later and stopped >= playing
    return [V.result_row(name, width, "replay plays and stops", ok, f"video time {start:.0f} s, after 6 s {playing:.0f} s, after Stop {stopped:.0f} s then {later:.0f} s")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chrome-path", default=None)
    ap.add_argument("--no-sandbox", action="store_true")
    args = ap.parse_args()
    from playwright.sync_api import sync_playwright

    proc = subprocess.Popen([sys.executable, "-m", "streamlit", "run", str(C.ROOT / "app" / "dashboard.py"), "--server.port", str(C.DASH_APP_PORT),
                             "--server.headless", "true"], cwd=str(C.ROOT), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    rows = []
    try:
        if not wait_ready(C.DASH_APP_PORT):
            print("PROBLEMS: the app did not start")
            return 1
        with sync_playwright() as p:
            launch = dict(headless=True, args=(["--no-sandbox"] if args.no_sandbox else []) + ["--use-gl=swiftshader", "--enable-webgl", "--ignore-gpu-blocklist"])
            if args.chrome_path:
                launch["executable_path"] = args.chrome_path
            else:
                launch["channel"] = "chrome"
            browser = p.chromium.launch(**launch)
            for width in C.DASH_VISUAL_WIDTHS:
                ctx = browser.new_context(viewport={"width": width, "height": 3600})
                pg = ctx.new_page()
                outside = set()
                pg.on("request", lambda r: outside.add(r.url.split("/")[2]) if not r.url.startswith(f"http://localhost:{C.DASH_APP_PORT}") and not r.url.startswith("data:") and not r.url.startswith("blob:") else None)
                for name in V.PAGES:
                    outside.clear()
                    rows += check_page(pg, name, width, lambda: sorted(outside))
                rows += check_replay(pg, width, "potholes")
                ctx.close()
            browser.close()
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()
    table = pd.DataFrame(rows)
    C.DASH_VISUAL_DIR.mkdir(parents=True, exist_ok=True)
    table.to_csv(C.DASH_VISUAL_DIR / "visual_check_47a.csv", index=False)
    summary = table.groupby(["check", "result"]).size().unstack(fill_value=0)
    print("SUMMARY (47a)  visual check of the dashboard pages at " + " and ".join(f"{w} px" for w in C.DASH_VISUAL_WIDTHS))
    print(summary.to_string())
    failed = table[table["result"] == "FAIL"]
    problems = [f"{r.page} {r.width}px: {r.check} ({r.detail})" for r in failed.itertuples()]
    summary_json = dict(script="47a", pages=list(V.PAGES), widths=list(C.DASH_VISUAL_WIDTHS), passed=int((table["result"] == "PASS").sum()),
                        failed=len(failed), not_applicable=int((table["result"] == "N/A").sum()), problems=problems)
    (C.DASH_VISUAL_DIR / "summary_47a.json").write_text(json.dumps(summary_json, indent=2))
    print("PROBLEMS:", "none" if not problems else "")
    for q in problems:
        print("  " + q)
    if not problems:
        print("ALL CHECKS PASSED")
    return 0 if not problems else 1


if __name__ == "__main__":
    sys.exit(main())
