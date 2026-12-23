# Adding a problem to the notebook

All problems live in **one notebook**, `afd_problems.ipynb`. Nobody edits that file: it is generated
from one source file per problem in `notebook_src/` (and is git-ignored). Two people adding two
problems touch different files, so their pull requests don't conflict.

```
notebook_src/00_intro.py              title, contents, setup cell (imports, RUN_OPENFOAM switch)
notebook_src/p01_inviscid_cylinder.py one file per problem, in number order
notebook_src/p05_film_flow.py         <- yours
afd/                                  shared helpers: env (paths, OpenFOAM), ui (widgets), num (numerics)
ref/p05_film_flow.py                  reference (analytical) solution
post/p05_post.py                      post-processing of the OpenFOAM runs -> results/p05/
results/p05/                          precomputed CSV/JSON/PNG the section reads
cases/p05_film_flow/                  OpenFOAM case (Allrun, Allclean, 0.orig, constant, system)
```

## 1. The section file

`notebook_src/pNN_<slug>.py`, two-digit number (`p05_`, `p12_`). It is plain Python in "percent"
format: `# %%` starts a code cell, `# %% [markdown]` a markdown cell whose lines all start with `# `
(an empty line inside it is a bare `#`).

```python
# %% [markdown]
# ## P5: Film flow down an inclined plane
#
# **Goal.** ...
#
# ### 1. Notes
#
# $$\nu\,\frac{d^2u}{dy^2} = -g\sin\alpha$$

# %%
import p05_film_flow as ref5          # ref/p05_film_flow.py
RES5 = env.results("p05")

# %% [markdown]
# ### 3. Try it

# %%
def p5_profile(alpha_deg=10.0, h_mm=1.0):
    y = np.linspace(0, 1, 200)
    plt.figure(figsize=(6, 3.5))
    plt.plot(ref5.u(y, np.radians(alpha_deg), h_mm*1e-3), y)
    print(f"surface speed = {ref5.u_s(...):.3f} m/s")

ui.panel(p5_profile, alpha_deg=ui.slider(1, 90, 1, 10, "angle α [deg]"),
         h_mm=ui.slider(0.1, 3, 0.1, 1.0, "film h [mm]"));
```

Rules (`python tools/build_notebook.py --check` enforces the first two):

- The first markdown cell starts with `## P<n>: <title>`, with the same number as the file. That
  line feeds the table of contents. Use `###` for the numbered parts (`### 1. Notes`, `### 2. Reference
  solution`, ..., `### Exercises`, `### Takeaways`) and `####` below that.
- Math in `$...$` and `$$...$$`. Hints and answers in `<details><summary>Answer</summary> ... </details>`.
- The section may use only the names from the setup cell (`np`, `pd`, `plt`, `json`, `display`,
  `Markdown`, `env`, `ui`, `num`) and names it defines itself. Prefix your module-level names with
  your problem (`p5_...`, `ref5`, `RES5`) so sections never clash. Never use another section's variables.
- Keep the logic in `ref/` and `post/`; the notebook cells only call it, plot and explain.

## 2. Data and OpenFOAM

- Read precomputed data from `env.results("p05")` (that is `results/p05/`). Keep a problem's results
  small, a few MB at most: they are shipped to every browser that opens the notebook.
- For an OpenFOAM problem, call `env.maybe_run("p05")` before loading the results. It runs
  `cases/p05_*/Allrun` and `post/p05_post.py` only if the reader switched `RUN_OPENFOAM = True` and
  OpenFOAM is installed; otherwise it says it uses the precomputed results. Pass `case=` / `post=` if
  your names differ.

## 3. Interactive plots

Use `ui.panel(draw, **controls)`. `draw(**values)` makes one matplotlib figure (and may `print`);
the panel redraws it whenever a control changes.

| control | call |
|---|---|
| slider | `ui.slider(lo, hi, step, value, "label")`, `integer=True` for whole numbers |
| dropdown | `ui.choice(["a", "b"], "label")` or `ui.choice([("shown", value), ...], "label")` |
| checkbox | `ui.toggle(True, "label")` |
| animation | `t = ui.slider(...)`, then `ui.panel(draw, extra=[ui.play(t)], t=t, ...)` |
| table | `ui.table(df, "{:.2e}")` instead of `df.style.format(...)` |

- **Every control must change the output, in every setting of the other controls.** The checker
  moves each one and fails on a control that does nothing. If a control only matters in one mode,
  redesign it (P3 and P4: "your element" at `x0, y0` is always drawn, the presets are added on top).
- Name the draw function `p<n>_...`; the checker reports panels by that name.
- Sliders redraw on release. Keep one redraw under about 0.3 s on a laptop in plain Python; the
  browser (Pyodide) is 3 to 5 times slower. Vectorise with numpy; cache anything expensive.
- Verification cells (tables against independent estimates) should finish in a few seconds.

## 4. What runs in the browser

The published notebook runs in JupyterLite: CPython compiled to WebAssembly (Pyodide), in the
reader's browser. Available: `numpy`, `scipy`, `pandas`, `matplotlib`, `ipywidgets`, and the repo
folders `afd/`, `ref/`, `post/`, `results/`. Not available: OpenFOAM, `subprocess`, `jinja2`
(so no `DataFrame.style`), network access, other files. Don't add other packages.

## 5. Check it, then open a PR

```bash
pip install -r requirements.txt -r requirements-lite.txt nbclient ipykernel playwright
python tools/build_notebook.py --check          # structure
python tools/build_notebook.py                  # writes afd_problems.ipynb
jupyter nbconvert --to notebook --execute --output /tmp/run.ipynb afd_problems.ipynb   # every cell runs
tools/build_lite.sh                             # browser version in _site/
python tools/check_lite.py _site --only p5      # runs it in headless Chrome and drives your controls
```

`check_lite.py` needs Chrome (`CHROME=/path/to/chrome` if it is not `/usr/bin/google-chrome`).
Screenshots of every panel land in `_check/`. Look at them.
For an offline build, pass a local Pyodide: `PYODIDE=/path/pyodide-314.0.8.tar.bz2 tools/build_lite.sh`.

In the PR: the section file, `ref/`, `post/`, `results/`, `cases/` files of your problem, and its
README table row (link: the notebook). The GitHub Action (`.github/workflows/notebook.yml`) runs the
same checks on the PR, and on `main` it publishes the browser version to GitHub Pages.

## Moving an existing page or notebook into the notebook

Problems that already have `docs/pNN_*.html` or `notebooks/pNN_*.ipynb`: port the text and the
interactive parts into `notebook_src/pNN_*.py` (JavaScript widgets become `ui.panel` plots), then
delete the old page/notebook and point its `docs/index.html` line and README row to the notebook in
the same PR. Until then the old pages stay online next to the notebook.
