"""Build hand-written standalone problem pages: tools/pages/<page>.html -> docs/<page>.html.

Each template may contain:
  <!--@HEAD@-->         -> replaced by tools/pages/head.inc (meta, MathJax, shared CSS)
  /*@MINIPLOT@*/        -> replaced by tools/pages/miniplot.js (inline)
  /*@DATA:name@*/       -> replaced by `const name = <json>;` from results/<pNN>/page_data.json
Usage: python tools/pages/build.py p38_porous_cylinder [more pages ...]
(Notebook-based pages use tools/export_html.py instead.) The pages stay single files (no external JS except MathJax), so all controls
work when the HTML is opened on its own.
"""
import json
import re
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parent
ROOT = SRC.parents[1]
DOCS = ROOT / "docs"


def build(page):
    html = (SRC / f"{page}.html").read_text()
    html = html.replace("/*@MINIPLOT@*/", (SRC / "miniplot.js").read_text())
    html = html.replace("<!--@HEAD@-->", (SRC / "head.inc").read_text().rstrip())
    pnn = page.split("_")[0]
    data_file = ROOT / "results" / pnn / "page_data.json"

    def data(m):
        d = json.loads(data_file.read_text())
        return f"const {m.group(1)} = {json.dumps(d[m.group(1)], separators=(',', ':'))};"
    html = re.sub(r"/\*@DATA:(\w+)@\*/", data, html)
    (DOCS / f"{page}.html").write_text(html)
    print("wrote", DOCS / f"{page}.html", f"({len(html) / 1024:.0f} KB)")


if __name__ == "__main__":
    for p in sys.argv[1:]:
        build(p)
