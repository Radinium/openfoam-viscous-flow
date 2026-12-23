"""Paths, precomputed results and optional OpenFOAM re-runs."""
import shutil
import subprocess
import sys
from pathlib import Path

IN_BROWSER = "pyodide" in sys.modules          # JupyterLite: no OpenFOAM, no subprocess


def _find_root():
    p = Path.cwd().resolve()
    for q in (p, *p.parents):
        if (q / "afd").is_dir() and (q / "results").is_dir():
            return q
    return Path(__file__).resolve().parent.parent


ROOT = _find_root()
for sub in ("ref", "post"):                    # reference solutions and post-processing modules
    if str(ROOT / sub) not in sys.path:
        sys.path.insert(0, str(ROOT / sub))

# Global switch, set once in the notebook's setup cell: re-run OpenFOAM cases where possible.
RUN_OPENFOAM = False


def results(problem):
    """Folder of precomputed results, e.g. results('p01') -> ROOT/results/p01."""
    return ROOT / "results" / problem


def openfoam_found():
    return not IN_BROWSER and shutil.which("blockMesh") is not None


def maybe_run(problem, case=None, post=None):
    """Re-run case + post-processing if RUN_OPENFOAM is on and OpenFOAM is found.

    problem: 'p01'; case: folder under cases/ (default: the one starting with problem);
    post: script under post/ (default post/<problem>_post.py). Returns True if it ran.
    """
    if not (RUN_OPENFOAM and openfoam_found()):
        why = "RUN_OPENFOAM is off" if not RUN_OPENFOAM else "OpenFOAM not found"
        print(f"{problem}: using precomputed results in results/{problem}/ ({why}).")
        return False
    case = ROOT / "cases" / (case or next(c.name for c in (ROOT / "cases").glob(problem + "_*")))
    post = ROOT / "post" / (post or f"{problem}_post.py")
    subprocess.run([str(case / "Allrun")], check=True, cwd=case)
    subprocess.run([sys.executable, str(post)], check=True, cwd=ROOT)
    print(f"{problem}: re-ran OpenFOAM ({case.name}) and {post.name}.")
    return True
