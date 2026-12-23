"""Shared helpers for afd_problems.ipynb (one notebook, one section per problem).

Sections use:
    from afd import env, ui, num
    env.ROOT, env.results("p01"), env.maybe_run("p01")   paths, precomputed data, optional OpenFOAM
    ui.panel(fn, ...)                                     sliders/dropdowns wired to a plot
    num.rk4, num.grad_fd, num.simpson                     small numerics shared by the browser-only problems
Keep this package dependency-light (numpy, matplotlib, pandas, ipywidgets): it also
runs in the browser under JupyterLite (Pyodide).
"""
from . import env, num, ui  # noqa: F401

import warnings as _w
# Pyodide's matplotlib build warns on every figure that float pixel sizes are deprecated. Harmless; hide it.
_w.filterwarnings("ignore", message=r"The \w+ parameter as float was deprecated")
