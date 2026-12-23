"""Assemble afd_problems.ipynb from the section sources in notebook_src/.

    python tools/build_notebook.py            # write afd_problems.ipynb
    python tools/build_notebook.py --check    # only validate the sources

Each file notebook_src/<NN>_*.py is one section, in "percent" format:

    # %% [markdown]
    # ## P1: Inviscid flow past a cylinder
    # Some text, $\\LaTeX$ ...
    #
    # %%
    import numpy as np            <- code cell

Files are concatenated in name order (00_intro.py first, then p01_..., p02_..., p10_...).
The first markdown cell of each problem file must start with "## P<n>: <title>"; that
heading feeds the table of contents. Nothing else is shared, so two threads adding two
different files never conflict.
"""
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "notebook_src"
OUT = ROOT / "afd_problems.ipynb"
CELL = re.compile(r"^# %%(.*)$")
HEAD = re.compile(r"^## (P\d+[a-z]?): (.+)$")
TOC_MARK = "<!-- TOC -->"


def parse(path):
    """Return a list of (cell_type, source) from one percent-format file."""
    cells, kind, buf = [], None, []

    def flush():
        if kind is None:
            if any(l.strip() for l in buf):
                raise ValueError(f"{path.name}: text before the first '# %%' marker")
            return
        lines = buf
        if kind == "markdown":
            bad = [l for l in lines if l.strip() and not l.startswith("#")]
            if bad:
                raise ValueError(f"{path.name}: markdown line not starting with '#': {bad[0]!r}")
            lines = [l[2:] if l.startswith("# ") else l[1:] for l in lines]
        text = "\n".join(lines).strip("\n")
        if text.strip():
            cells.append((kind, text))

    for line in path.read_text(encoding="utf-8").splitlines():
        m = CELL.match(line)
        if m:
            flush()
            kind, buf = ("markdown" if "[markdown]" in m.group(1) else "code"), []
        else:
            buf.append(line)
    flush()
    return cells


def sort_key(p):
    m = re.match(r"p(\d+)([a-z]?)_", p.name)
    return (1, int(m.group(1)), m.group(2)) if m else (0, 0, p.name)


def build(check_only=False):
    files = sorted(SRC.glob("*.py"), key=sort_key)
    if not files or not files[0].name.startswith("00_"):
        raise SystemExit("notebook_src/00_intro.py must exist")
    sections, toc, seen = [], [], {}
    for f in files:
        cells = parse(f)
        if f.name.startswith("p"):
            m = re.match(r"p(\d+)", f.name)
            first = next((s for k, s in cells if k == "markdown"), "")
            h = HEAD.match(first.splitlines()[0]) if first else None
            if not h:
                raise SystemExit(f"{f.name}: first markdown cell must start with '## P<n>: <title>'")
            if h.group(1).rstrip("abcdefghijklmnopqrstuvwxyz") != f"P{int(m.group(1))}":
                raise SystemExit(f"{f.name}: heading {h.group(1)} does not match the file number")
            if h.group(1) in seen:
                raise SystemExit(f"{f.name}: {h.group(1)} already used by {seen[h.group(1)]}")
            seen[h.group(1)] = f.name
            anchor = re.sub(r"[^\w\- ]", "", h.group(0)[3:]).strip().replace(" ", "-")
            toc.append(f"- [{h.group(1)}: {h.group(2)}](#{anchor})")
        for k, s in cells:
            if k == "code":
                compile(s.replace("await ", ""), f.name, "exec")    # syntax check (top-level await allowed)
        sections.append((f, cells))
    if check_only:
        print(f"ok: {len(files)} source files, {len(toc)} problems")
        return
    nb_cells = []
    for f, cells in sections:
        for i, (k, s) in enumerate(cells):
            if TOC_MARK in s:
                s = s.replace(TOC_MARK, "\n".join(toc))
            cell = {"cell_type": k, "id": f"{f.stem[:40]}-{i}", "metadata": {}, "source": s.splitlines(True)}
            if k == "code":
                cell.update(execution_count=None, outputs=[])
            nb_cells.append(cell)
    nb = {"cells": nb_cells, "nbformat": 4, "nbformat_minor": 5,
          "metadata": {"kernelspec": {"display_name": "Python 3 (ipykernel)", "language": "python", "name": "python3"},
                       "language_info": {"name": "python"}}}
    OUT.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {OUT.name}: {len(nb_cells)} cells, {len(toc)} problems")


if __name__ == "__main__":
    build("--check" in sys.argv)
