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
echo "built _site/ (open _site/lab/index.html?path=afd_problems.ipynb through a web server)"
