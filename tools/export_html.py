"""Export a notebook to a standalone, interactive HTML page in docs/.

Usage: python tools/export_html.py notebooks/pNN_name.ipynb [docs/pNN_name.html]

ipywidgets sliders need a running kernel, so they are dead in a static page.
A code cell whose metadata has  "docs_widget": "tools/widgets/<file>.html"
gets its outputs replaced, in the exported page only, by that HTML snippet:
plain JavaScript (tools/miniplot.js) that recomputes the plot in the browser.
Inside a snippet, /*@include path@*/ is replaced by the file at that path
(relative to the repo root), e.g. miniplot.js or a results/*.json data file.
"""
import copy
import re
import sys
from pathlib import Path

import nbformat
from nbconvert import HTMLExporter

ROOT = Path(__file__).resolve().parents[1]
INC = re.compile(r"/\*@include\s+(\S+)\s*@\*/")


def expand(path):
    txt = (ROOT / path).read_text()
    return INC.sub(lambda m: expand(m.group(1)), txt)


def export(nb_path, out=None):
    nb_path = Path(nb_path)
    out = Path(out) if out else ROOT / "docs" / (nb_path.stem + ".html")
    nb = copy.deepcopy(nbformat.read(nb_path, as_version=4))
    nb.metadata.pop("widgets", None)               # no dead ipywidgets state
    for cell in nb.cells:
        w = cell.get("metadata", {}).get("docs_widget")
        if w:
            cell.outputs = [nbformat.v4.new_output("display_data", data={"text/html": expand(w)})]
    body, _ = HTMLExporter(template_name="lab").from_notebook_node(nb)
    out.write_text(body)
    return out


if __name__ == "__main__":
    print("wrote", export(*sys.argv[1:3]))
