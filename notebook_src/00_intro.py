# %% [markdown]
# # Advanced fluid dynamics with OpenFOAM: worked problems
#
# One notebook, one section per problem. Each section has the notes, the reference (analytical)
# solution, interactive plots, the OpenFOAM comparison where there is one, and exercises.
#
# **Run it.** Run the setup cell below first, then any section (*Run > Run All Cells* works too).
# Every section runs from the precomputed data in `results/`, so OpenFOAM is optional. In the
# browser version (JupyterLite) everything, sliders included, runs on your machine with no install.
#
# **Re-run OpenFOAM.** Locally, with OpenFOAM ESI v2412 sourced, set `RUN_OPENFOAM = True` in the
# setup cell and the sections with a case re-run it before loading the results.
#
# ## Contents
#
# <!-- TOC -->
#
# Code: [github.com/Radinium/openfoam-viscous-flow](https://github.com/Radinium/openfoam-viscous-flow).
# Code under MIT, text and figures under CC BY 4.0.
# *This offering is not approved or endorsed by OpenCFD Limited, producer and distributor of the
# OpenFOAM software via www.openfoam.com, and owner of the OPENFOAM® and OpenCFD® trade marks.*

# %%
# Setup: run this cell first.
RUN_OPENFOAM = False        # True: re-run the OpenFOAM cases (needs OpenFOAM v2412 in PATH)

import sys
if "pyodide" in sys.modules:            # JupyterLite in the browser: fetch the widget package once
    import piplite
    await piplite.install(["ipywidgets"])

import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display, Markdown

from pathlib import Path
_here = Path.cwd().resolve()
sys.path.insert(0, str(next((q for q in (_here, *_here.parents) if (q / "afd").is_dir()), _here)))
import afd
from afd import env, ui, num
env.RUN_OPENFOAM = RUN_OPENFOAM
plt.rcParams.update({"figure.dpi": 90, "axes.grid": True, "grid.alpha": .3, "contour.negative_linestyle": "solid"})
print("repo:", env.ROOT, "| OpenFOAM", "found" if env.openfoam_found() else "not found",
      "| browser" if env.IN_BROWSER else "")
