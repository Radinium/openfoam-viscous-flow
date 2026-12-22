"""Headless check of the JupyterLite build: run every cell, then drive every control.

    tools/build_lite.sh && python tools/check_lite.py [_site] [--only p5]

Serves the site on localhost, opens afd_problems.ipynb in Chrome (playwright, system
Chrome: set CHROME=/path if not /usr/bin/google-chrome), runs all cells and waits for
the kernel. Then, for every interactive panel (ui.panel), it moves each slider to its
far end, steps each dropdown and flips each checkbox, and checks that the panel's
output (figure and printed text) changes. Fails on dead controls, Python errors or
JS page errors. Writes screenshots to _check/.
"""
import functools
import http.server
import os
import sys
import threading
import time
from pathlib import Path

from playwright.sync_api import sync_playwright

SITE = Path(next((a for a in sys.argv[1:] if not a.startswith("--")), "_site")).resolve()
ONLY = sys.argv[sys.argv.index("--only") + 1] if "--only" in sys.argv else None
SHOTS = Path("_check"); SHOTS.mkdir(exist_ok=True)

OUT_SIG = """(panel) => {
  const o = panel.querySelector('.widget-output');
  if (!o) return '';
  const imgs = Array.from(o.querySelectorAll('img')).map(i => i.src.length + ':' + i.src.slice(-80));
  return imgs.join('|') + '#' + o.innerText;
}"""


def serve(root):
    h = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(root))
    h.log_message = lambda *a: None
    s = http.server.ThreadingHTTPServer(("127.0.0.1", 0), h)
    threading.Thread(target=s.serve_forever, daemon=True).start()
    return s.server_address[1]


def wait_change(page, panel, before, timeout=60):
    t0 = time.time()
    while time.time() - t0 < timeout:
        page.wait_for_timeout(300)
        busy = page.evaluate("() => !!document.querySelector('.jp-Notebook-ExecutionIndicator[data-status=busy]')")
        now = page.evaluate(OUT_SIG, panel)
        if now != before and not busy and now.count("img") == before.count("img") or (now != before and time.time() - t0 > 3):
            page.wait_for_timeout(300)
            return True
    return False


def main():
    port = serve(SITE)
    url = f"http://127.0.0.1:{port}/lab/index.html?path=afd_problems.ipynb"
    errors, fails = [], []
    with sync_playwright() as p:
        b = p.chromium.launch(executable_path=os.environ.get("CHROME", "/usr/bin/google-chrome"),
                              args=["--no-sandbox", "--no-proxy-server"])
        page = b.new_page(viewport={"width": 1500, "height": 1000})
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.goto(url)
        page.wait_for_selector(".jp-Notebook .jp-Cell", timeout=120_000)
        page.wait_for_timeout(3000)
        page.click(".jp-Notebook .jp-Cell")
        ok = page.evaluate("() => !!window.jupyterapp")
        if ok:
            page.evaluate("() => window.jupyterapp.commands.execute('notebook:run-all-cells')")
        else:                                   # fall back to the menu
            page.click(".lm-MenuBar-itemLabel:text-is('Run')")
            page.click(".lm-Menu-itemLabel:text-is('Run All Cells')")
        t0, idle_since, seen_busy = time.time(), None, False
        while True:
            page.wait_for_timeout(1000)
            status = page.inner_text(".jp-StatusBar-Widget >> nth=0") + page.evaluate(
                "() => Array.from(document.querySelectorAll('.jp-StatusBar-TextItem')).map(e => e.innerText).join(' ')")
            st = page.evaluate("""() => { const p = Array.from(document.querySelectorAll('.jp-CodeCell .jp-InputPrompt')).map(e => e.innerText);
                                          return [p.length, p.filter(t => t.includes('*')).length, p.filter(t => /\\d/.test(t)).length]; }""")
            busy = "Busy" in status or st[1] > 0
            seen_busy |= busy
            if seen_busy and not busy:
                idle_since = idle_since or time.time()
                if time.time() - idle_since > 5:
                    break
            else:
                idle_since = None
            if time.time() - t0 > 900:
                fails.append(f"run-all timed out: {st}"); break
        if st[2] != st[0]:
            fails.append(f"only {st[2]} of {st[0]} code cells ran")
        print(f"ran {st[0]} code cells in {time.time() - t0:.0f} s")
        tbs = page.evaluate("""() => Array.from(document.querySelectorAll('.jp-OutputArea-output[data-mime-type="application/vnd.jupyter.stderr"], .jp-RenderedText[data-mime-type="application/vnd.jupyter.error"]'))
                                   .map(e => e.innerText.slice(0, 600))""")
        for t in tbs:
            fails.append("stderr (error or warning): " + t)
        panels = page.query_selector_all(".afd-panel")
        print(f"{len(panels)} interactive panels")
        for i, panel in enumerate(panels):
            panel.scroll_into_view_if_needed()
            src = panel.evaluate("(p) => p.closest('.jp-CodeCell').querySelector('.jp-InputArea-editor').innerText")
            import re
            m = re.search(r"ui\.panel\(\s*(\w+)", src) or re.search(r"def (\w+)", src)
            fn = m.group(1) if m else f"panel{i}"
            if ONLY and not fn.startswith(ONLY.lower().rstrip("_") + "_"):     # --only p5 -> panels drawn by p5_*
                continue
            page.wait_for_timeout(500)
            sliders = panel.query_selector_all(".widget-slider")
            drops = panel.query_selector_all(".widget-dropdown select")
            checks = panel.query_selector_all(".widget-checkbox input")
            plays = panel.query_selector_all(".widget-play")
            print(f"[{fn}] {len(sliders)} sliders, {len(drops)} dropdowns, {len(checks)} checkboxes, {len(plays)} play")
            controls = [("slider", s) for s in sliders] + [("dropdown", d) for d in drops] + [("checkbox", c) for c in checks]
            for kind, el in controls:
                label = el.evaluate("(e) => (e.closest('.widget-inline-hbox') || e.closest('.widget-checkbox') || e.parentElement).innerText.split('\\n')[0].trim()")
                before = page.evaluate(OUT_SIG, panel)
                if kind == "slider":
                    h = el.query_selector(".noUi-handle")
                    h.focus(); page.keyboard.press("End")
                    page.wait_for_timeout(200)
                    if page.evaluate(OUT_SIG, panel) == before and not wait_change(page, panel, before, 2):
                        h.focus(); page.keyboard.press("Home")
                elif kind == "dropdown":
                    n = el.evaluate("(e) => e.options.length")
                    i0 = el.evaluate("(e) => e.selectedIndex")
                    el.select_option(index=(i0 + 1) % n)
                else:
                    el.click()
                changed = wait_change(page, panel, before)
                print(f"    {kind:8} {label[:40]:40} {'changes output' if changed else 'DEAD'}")
                if not changed:
                    fails.append(f"{fn}: {kind} '{label}' did not change the output")
            panel.screenshot(path=str(SHOTS / f"{i:02d}_{fn}.png"))
        # play buttons: pressing play must advance the animation
        for i, panel in enumerate(panels):
            for pl in panel.query_selector_all(".widget-play"):
                panel.scroll_into_view_if_needed()
                before = page.evaluate(OUT_SIG, panel)
                pl.query_selector("button").click()
                changed = wait_change(page, panel, before)
                pl.query_selector_all("button")[1].click()          # pause
                print(f"    play button: {'advances the plot' if changed else 'DEAD'}")
                if not changed:
                    fails.append(f"panel {i}: play button did not change the output")
        tbs = page.evaluate("""() => Array.from(document.querySelectorAll('.widget-output .jp-OutputArea-output[data-mime-type="application/vnd.jupyter.stderr"]'))
                                   .map(e => e.innerText.slice(0, 600))""")
        fails += ["stderr in a panel (error or warning): " + t for t in tbs]
        b.close()
    fails += ["JS error: " + e for e in errors]
    print("\n".join(fails) if fails else "all controls live, no errors")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
