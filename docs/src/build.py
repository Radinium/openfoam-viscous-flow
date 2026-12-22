"""Build the standalone docs pages: inline miniplot.js and the results JSON.

Usage: python docs/src/build.py p05_inclined_film [...]
Template docs/src/<page>.html may contain the markers
  <!--HEAD-->                  -> docs/src/head.html (MathJax + shared CSS)
  /*MINIPLOT*/                 -> docs/src/miniplot.js
  /*DATA:results/pNN/x.json*/  -> contents of that JSON file
and is written to docs/<page>.html.
"""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "docs" / "src"


def build(name):
    html = (SRC / f"{name}.html").read_text()
    html = html.replace("<!--HEAD-->", (SRC / "head.html").read_text().strip())
    html = html.replace("/*MINIPLOT*/", (SRC / "miniplot.js").read_text())
    html = re.sub(r"/\*DATA:([^*]+)\*/", lambda m: (ROOT / m.group(1)).read_text().strip(), html)
    out = ROOT / "docs" / f"{name}.html"
    out.write_text(html)
    print(f"wrote {out.relative_to(ROOT)} ({len(html)/1024:.0f} KB)")


if __name__ == "__main__":
    for n in sys.argv[1:]:
        build(n)
