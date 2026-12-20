"""Headless check that every control on a docs page really changes a plot.

Usage: python tools/check_html.py docs/pNN_name.html [...]
Needs Chrome/Chromium and `pip install playwright` (no browser download:
set CHROME=/path/to/chrome if it is not /usr/bin/google-chrome).
For every <input type=range>, <select> and checkbox it moves the control and
checks that at least one <canvas> changed; it also fails on JS errors.
"""
import os
import sys
from pathlib import Path

from playwright.sync_api import sync_playwright

SNAP = "() => Array.from(document.querySelectorAll('canvas')).map(c => c.toDataURL())"
MOVE = """(el) => {
  if (el.type === 'range') {
    const lo = +el.min, hi = +el.max, v = +el.value;
    el.value = (Math.abs(v - hi) > Math.abs(v - lo)) ? hi : lo;
  } else if (el.tagName === 'SELECT') {
    el.selectedIndex = (el.selectedIndex + 1) % el.options.length;
  } else if (el.type === 'checkbox') { el.checked = !el.checked; }
  el.dispatchEvent(new Event('input', {bubbles: true}));
  el.dispatchEvent(new Event('change', {bubbles: true}));
  return el.id || el.name || el.type;
}"""


def check(page, path):
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.goto(Path(path).resolve().as_uri())
    page.wait_for_timeout(500)
    controls = page.query_selector_all("input[type=range], select, input[type=checkbox]")
    bad = []
    for el in controls:
        before = page.evaluate(SNAP)
        name = page.evaluate(MOVE, el)
        page.wait_for_timeout(50)
        after = page.evaluate(SNAP)
        changed = sum(a != b for a, b in zip(before, after))
        print(f"  {name:>16}: {changed} canvas(es) changed")
        if not changed:
            bad.append(name)
    print(f"{path}: {len(controls)} controls, {len(page.query_selector_all('canvas'))} canvases, "
          f"{len(bad)} dead, {len(errors)} JS errors {errors[:3]}")
    return not bad and not errors and controls


if __name__ == "__main__":
    ok = True
    with sync_playwright() as p:
        b = p.chromium.launch(executable_path=os.environ.get("CHROME", "/usr/bin/google-chrome"),
                              args=["--no-sandbox"])
        for f in sys.argv[1:]:
            ok &= bool(check(b.new_page(), f))
        b.close()
    sys.exit(0 if ok else 1)
