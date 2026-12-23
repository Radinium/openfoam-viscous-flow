"""P33 post-processing: power-law plane Poiseuille/Couette profiles, flow rate, wall stress, grid study.

Usage: python post/p33_post.py [runs_dir] [out_dir]
  defaults: cases/p33_power_law/runs  results/p33
Writes profile_<run>.csv, runs.csv, convergence.csv, summary.json, PNGs.
"""
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "ref"), str(ROOT / "post")]
import ofio  # noqa: E402
import p33_power_law as ref  # noqa: E402

H, KC = 1.0, 0.01     # must match cases/p33_power_law/system/caseParams


def latest_time(case):
    times = [d for d in Path(case).iterdir() if d.is_dir() and re.fullmatch(r"[0-9.eE+-]+", d.name) and d.name != "0"]
    return max(times, key=lambda d: float(d.name))


def param(case, name):
    return float(re.search(rf"^{name}\s+(\S+);", (Path(case) / "system/caseParams").read_text(), re.M).group(1))


def analyse(case):
    t = latest_time(case)
    C, U = ofio.read_internal(t / "C"), ofio.read_internal(t / "U")
    n, K, Uw, N = param(case, "n"), param(case, "K"), param(case, "Uw"), int(param(case, "N"))
    mode = "p" if Path(case).name.startswith("p_") else "c"
    o = np.argsort(C[:, 1])
    y, u = C[o, 1], U[o, 0]
    dy = 2 * H / N
    if mode == "p":
        ue = ref.poiseuille(y, H, KC, n, K)
        Qe = float(ref.poiseuille_flow_rate(H, KC, n, K))
        scale = float(ref.poiseuille_umax(H, KC, n, K))
        tau_e = ref.poiseuille_wall_stress(H, K)
    else:
        ue = ref.couette(y, H, Uw)
        Qe = Uw * H
        scale = Uw
        tau_e = ref.couette_wall_stress(H, KC, n, Uw)
    # wall stress from the solver's wall flux: nu_wall * u_P/(dy/2); nu from the wall shear rate itself
    # (the cell-centre velocity gives gamma_P = u_P/(dy/2); stress = kc gamma^n as the model evaluates it)
    g_lo = abs(u[0] - (0.0)) / (dy / 2)
    g_hi = abs((Uw if mode == "c" else 0.0) - u[-1]) / (dy / 2)
    tau_lo, tau_hi = KC * g_lo**n, KC * g_hi**n
    Q = float(u.sum() * dy)
    row = dict(run=Path(case).name, mode=mode, n=n, N=N, dy=dy, K=K, Uw=Uw,
               L2_u=float(np.sqrt(np.mean((u - ue) ** 2))) / scale, Linf_u=float(np.abs(u - ue).max()) / scale,
               Q=Q, Q_exact=Qe, Q_relerr=Q / Qe - 1, tau_wall=0.5 * (tau_lo + tau_hi), tau_exact=float(tau_e),
               tau_relerr=0.5 * (tau_lo + tau_hi) / tau_e - 1, u_max=float(u.max()), u_max_exact=float(ue.max()))
    return pd.DataFrame(dict(y=y, u=u, u_exact=ue)), row


def main(runs=ROOT / "cases/p33_power_law/runs", outdir=ROOT / "results/p33"):
    runs, outdir = Path(runs), Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    rows, profs = [], {}
    for case in sorted(runs.glob("[pc]_n*_N*")):
        p, row = analyse(case)
        p.to_csv(outdir / f"profile_{case.name}.csv", index=False, float_format="%.12e")
        profs[case.name] = p
        rows.append(row)
    allruns = pd.DataFrame(rows)
    allruns.to_csv(outdir / "runs.csv", index=False, float_format="%.6e")
    out = []
    for n, d in allruns[allruns["mode"] == "p"].groupby("n"):
        d = d.sort_values("N").reset_index(drop=True)
        for col in ("L2_u", "Linf_u", "Q_relerr"):
            e = np.abs(d[col].values)
            d[f"p_{col}"] = np.r_[np.nan, np.log2(e[:-1] / e[1:])]
        out.append(d)
    conv = pd.concat(out, ignore_index=True)
    conv.to_csv(outdir / "convergence.csv", index=False, float_format="%.6e")
    summary = {"solver": "pimpleFoam, powerLaw transport model, marched to steady state (OpenFOAM ESI v2412)",
               "h_m": H, "kc": KC}
    for n, d in conv.groupby("n"):
        f = d.sort_values("N").iloc[-1]
        summary[f"poiseuille_n{n}"] = dict(finest_N=int(f.N), L2_u=f.L2_u, Linf_u=f.Linf_u, Q_relerr=f.Q_relerr,
                                           tau_relerr=f.tau_relerr, order_L2_last=f.p_L2_u, order_Q_last=f.p_Q_relerr)
    c = allruns[allruns["mode"] == "c"]
    summary["couette"] = {f"n{r.n}": dict(max_u_error=r.Linf_u, tau_relerr=r.tau_relerr) for r in c.itertuples()}
    (outdir / "summary.json").write_text(json.dumps(summary, indent=2))
    plots(profs, allruns, conv, outdir)
    return allruns, conv, summary


def plots(profs, allruns, conv, outdir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 3, figsize=(14, 4.2))
    yy = np.linspace(-H, H, 400)
    for n, c in ((0.5, "C0"), (1.0, "C1"), (1.5, "C2")):
        ue = ref.poiseuille(yy, H, KC, n, 0.02)
        ax[0].plot(ue / ref.poiseuille_umax(H, KC, n, 0.02), yy, color=c, label=f"exact, n = {n}")
        name = [k for k in profs if k.startswith(f"p_n{n:g}_N") and k.endswith("0064")][0]
        d = profs[name].iloc[::3]
        ax[0].plot(d.u / ref.poiseuille_umax(H, KC, n, 0.02), d.y, "o", color=c, ms=3, mfc="none")
    ax[0].plot([], [], "ko", mfc="none", ms=3, label="pimpleFoam, N = 64")
    ax[0].set(xlabel=r"$u/u_{max,exact}$ [-]", ylabel="y [m]", title="Poiseuille, same K and k, different n"); ax[0].legend(fontsize=8); ax[0].grid(alpha=.3)
    for n, c in ((0.5, "C0"), (1.0, "C1"), (1.5, "C2")):
        name = [k for k in profs if k.startswith(f"c_n{n:g}_N")][0]
        d = profs[name]
        ax[1].plot(d.u, d.y, "o", color=c, ms=3, mfc="none", label=f"n = {n}")
    ax[1].plot(ref.couette(yy, H, 1.0), yy, "k-", lw=1, label="exact (linear for every n)")
    ax[1].set(xlabel="u [m/s]", ylabel="y [m]", title="Couette: profile independent of n"); ax[1].legend(fontsize=8); ax[1].grid(alpha=.3)
    for n, mk in ((0.5, "o-"), (1.0, "s-"), (1.5, "^-")):
        d = conv[conv.n == n].sort_values("N")
        ax[2].loglog(d.dy / H, d.L2_u, mk, label=f"n = {n}")
    h = np.array([conv.dy.min(), conv.dy.max()]) / H; y0 = conv.L2_u.max()
    ax[2].loglog(h, y0 * (h / h[1]) ** 2, "k:", lw=.8); ax[2].loglog(h, y0 * (h / h[1]), "k--", lw=.6)
    ax[2].set(xlabel=r"$\Delta y/h$ [-]", ylabel=r"$L_2(u)/u_{max}$ [-]", title="Poiseuille convergence (dotted: 2nd, dashed: 1st order)")
    ax[2].legend(fontsize=8); ax[2].grid(True, which="both", alpha=.3)
    fig.tight_layout(); fig.savefig(outdir / "profiles.png", dpi=150); plt.close(fig)


if __name__ == "__main__":
    allruns, conv, summary = main(*sys.argv[1:3])
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(allruns.drop(columns=["run", "dy"]).to_string(index=False, float_format=lambda v: f"{v:.3e}"))
        print(conv[["n", "N"] + [c for c in conv if c.startswith("p_")]].to_string(index=False, float_format=lambda v: f"{v:.3f}"))
