#!/usr/bin/env bash
# Build the JupyterLite site (afd_problems.ipynb running in the browser) into _site/.
#   tools/build_lite.sh                    # Pyodide from the jsDelivr CDN (what GitHub Pages uses)
#   PYODIDE=/path/pyodide.tar.bz2 tools/build_lite.sh   # bundle a local Pyodide (offline testing)
# Needs: pip install -r requirements-lite.txt
set -euo pipefail
cd "$(dirname "$0")/.."
python tools/build_notebook.py
rm -rf _lite_content _site .jupyterlite.doit.db
mkdir -p _lite_content
cp -r afd_problems.ipynb afd ref post results _lite_content/
find _lite_content -name __pycache__ -prune -exec rm -rf {} +
args=(--contents "$PWD/_lite_content" --output-dir "$PWD/_site" --lite-dir "$PWD/tools/lite")
# Ship the widget wheels with the site so the browser kernel never needs PyPI.
mkdir -p _lite_wheels
pip download -q --no-deps -d _lite_wheels ipywidgets==8.1.9 jupyterlab_widgets==3.0.17 comm==0.2.3
for w in "$PWD"/_lite_wheels/*.whl; do args+=(--piplite-wheels "$w"); done
[ -n "${PYODIDE:-}" ] && args+=(--pyodide "$PYODIDE")
jupyter lite build "${args[@]}"
rm -rf _lite_content _lite_wheels
# Keep the older stand-alone pages (docs/) online next to the notebook; the landing page is
# docs/index.html with a link to the notebook added at the top.
cp afd_problems.ipynb _site/afd_problems.ipynb
for f in docs/*; do [ "$(basename "$f")" = index.html ] || cp -r "$f" _site/; done
python - <<'PY'
import re
from pathlib import Path
idx = Path("docs/index.html").read_text(encoding="utf-8")
# JupyterLite reads its settings from the root page, so carry its config block over.
lite = Path("_site/index.html").read_text(encoding="utf-8")
cfg = re.search(r'<script id="jupyter-config-data".*?</script>', lite, re.S).group(0)
idx = idx.replace("</head>", cfg + "\n</head>", 1)
banner = ('<p style="font-size:1.1em;padding:.8em 1em;background:#ddf4ff;border-radius:8px">'
          '<b><a href="lab/index.html?path=afd_problems.ipynb">Open the interactive notebook</a></b> '
          '(all problems, runs in your browser, no install) &middot; '
          '<a href="afd_problems.ipynb" download>download afd_problems.ipynb</a></p>')
i = idx.find("</h1>")
idx = idx[:i + 5] + "\n" + banner + idx[i + 5:] if i >= 0 else banner + idx
Path("_site/index.html").write_text(idx, encoding="utf-8")
# A landing page with dead links must not be published.
hrefs = [h for h in re.findall(r'href="([^"#?]+)', idx) if not h.startswith(("http", "mailto:"))]
dead = sorted({h for h in hrefs if not (Path("_site") / h).exists()})
if dead:
    raise SystemExit("dead links in docs/index.html: " + ", ".join(dead))
PY
echo "built _site/ (open _site/lab/index.html?path=afd_problems.ipynb through a web server)"
