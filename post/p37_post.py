"""P37 post-processing: belt drag-out film, thickness sweep and grid study.

Usage: python post/p37_post.py [runs_dir] [out_dir]
  defaults: cases/p37_belt_dragout/runs  results/p37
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
from p37_belt_dragout import flow_rate, h_star, surface_speed, u, wall_shear  # noqa: E402

V, NU = 0.1, 1e-4                  # must match the case
HS = h_star(V, NU)


def latest(case):
    t = [d for d in case.iterdir() if d.is_dir() and re.fullmatch(r"[0-9.eE+-]+", d.name)]
    return max(t, key=lambda d: float(d.name))


def analyse(case):
    case = Path(case)
    h = float(re.search(r"^h\s+([-0-9.eE+]+);", (case / "system/caseParams").read_text(), re.M).group(1))
    t = latest(case)
    U = ofio.read_internal(t / "U"); C = ofio.read_internal(t / "C")
    k = np.argsort(C[:, 0]); x, uy = C[k, 0], U[k, 1]
    n = len(x); dx = h / n
    ue = u(x, h, V, NU)
    Q = uy.sum() * dx
    # wall shear (per unit density), two ways:
    #  (a) the solver's own wall flux nu (u_1 - V)/(dx/2), what wallShearStress reports
    #  (b) a quadratic through the belt value and the first two cells
    tau = NU * (uy[0] - V) / (dx / 2)
    c = np.polyfit(np.r_[0.0, x[:2]], np.r_[V, uy[:2]], 2)
    tau_fit = NU * np.polyval(np.polyder(c), 0.0)
    # surface speed: slip face value = last cell value (zero normal gradient)
    us = uy[-1]
    # second-order surface value: quadratic with zero slope at x = h through the last two cells
    a = (uy[-1] - uy[-2]) / ((x[-1] - h) ** 2 - (x[-2] - h) ** 2)
    us2 = uy[-1] - a * (x[-1] - h) ** 2
    out = dict(h=h, h_over_hstar=h / HS, nx=n,
               L2_u=float(np.sqrt(np.mean((uy - ue) ** 2))), Linf_u=float(np.abs(uy - ue).max()),
               Q=float(Q), Q_exact=float(flow_rate(h, V, NU)),
               tau=float(tau), tau_fit=float(tau_fit), tau_exact=float(wall_shear(h)),
               us_cell=float(us), us_fit=float(us2), us_exact=float(surface_speed(h, V, NU)))
    prof = pd.DataFrame(dict(x=x, u=uy, u_exact=ue))
    return prof, out


def main(runs=ROOT / "cases/p37_belt_dragout/runs", outdir=ROOT / "results/p37"):
    runs, outdir = Path(runs), Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    sweep, grid, profs = [], [], {}
    for case in sorted((runs / "sweep").glob("h*")):
        prof, out = analyse(case); sweep.append(out); profs[case.name] = prof
        prof.to_csv(outdir / f"profile_{case.name}.csv", index=False, float_format="%.10e")
    for case in sorted((runs / "grid").glob("nx*")):
        prof, out = analyse(case); grid.append(out)
        prof.to_csv(outdir / f"profile_grid_{case.name}.csv", index=False, float_format="%.10e")
    sweep, grid = pd.DataFrame(sweep), pd.DataFrame(grid).sort_values("nx").reset_index(drop=True)
    grid["err_Q"] = grid.Q / grid.Q_exact - 1
    grid["err_tau"] = grid.tau / grid.tau_exact - 1
    grid["err_tau_fit"] = grid.tau_fit / grid.tau_exact - 1
    grid["err_us_cell"] = grid.us_cell - grid.us_exact
    grid["err_us_fit"] = grid.us_fit - grid.us_exact
    for c in ("L2_u", "Linf_u", "err_Q", "err_tau", "err_tau_fit", "err_us_cell", "err_us_fit"):
        v = grid[c].abs().values
        grid[f"p_{c}"] = np.r_[np.nan, np.log2(v[:-1] / v[1:])]
    sweep.to_csv(outdir / "sweep.csv", index=False, float_format="%.8e")
    grid.to_csv(outdir / "convergence.csv", index=False, float_format="%.6e")
    f = grid.iloc[-1]
    summary = dict(solver="simpleFoam, laminar, 1D slab with gravity source (OpenFOAM ESI v2412)",
                   V_m_s=V, nu_m2_s=NU, g_m_s2=9.81, h_star_m=HS,
                   Q_max_exact_m2_s=2 / 3 * V * HS,
                   sweep_max_rel_err_Q=float((sweep.Q / sweep.Q_exact - 1)[np.abs(sweep.Q_exact) > 1e-9].abs().max()),
                   sweep_Q_at_sqrt3_hstar_m2_s=float(sweep.Q[np.isclose(sweep.h_over_hstar, np.sqrt(3))].iloc[0]),
                   finest_nx=int(f.nx), finest_Linf_u_m_s=f.Linf_u, finest_err_Q=f.err_Q,
                   finest_err_tau_solver_flux=f.err_tau, finest_err_tau_fit=f.err_tau_fit, order_tau_fit=f.p_err_tau_fit, order_Linf_u=f.p_Linf_u, order_Q=f.p_err_Q,
                   offset_u_exact_m_s=-9.81 * (f.h / f.nx) ** 2 / (8 * NU))
    (outdir / "summary.json").write_text(json.dumps(summary, indent=2))
    page = dict(
        sweep=dict(f=sweep.h_over_hstar.round(6).tolist(), Q=sweep.Q.tolist(),
                   profiles={k: dict(x=d.x.tolist(), u=d.u.tolist()) for k, d in profs.items()}),
        grid={c: grid[c].tolist() for c in ("nx", "Linf_u", "err_Q", "err_tau", "err_tau_fit", "err_us_fit",
                                           "p_Linf_u", "p_err_Q", "p_err_tau_fit")},
        consts=dict(V=V, nu=NU, g=9.81, hs=HS))
    page["grid"] = {k: [None if (isinstance(v, float) and np.isnan(v)) else v for v in vals]
                    for k, vals in page["grid"].items()}
    (outdir / "page_data.json").write_text(json.dumps(page))
    plots(sweep, grid, profs, outdir)
    return sweep, grid, summary


def plots(sweep, grid, profs, outdir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    for name, d in profs.items():
        h = d.x.iloc[-1] + 0.5 * (d.x.iloc[1] - d.x.iloc[0])
        xs = np.linspace(0, h, 100)
        l, = ax[0].plot(u(xs, h, V, NU) * 1e3, xs * 1e3, lw=1)
        ax[0].plot(d.u[::4] * 1e3, d.x[::4] * 1e3, "o", ms=3, c=l.get_color(),
                   label=f"h/h* = {float(name[1:]):.3g}")
    ax[0].axvline(0, c="k", lw=.6)
    ax[0].set(xlabel="u [mm/s] (up = positive)", ylabel="x, distance from belt [mm]",
              title="Film velocity: exact (lines), OpenFOAM (dots)")
    ax[0].legend(fontsize=8); ax[0].grid(alpha=.3)
    hh = np.linspace(0, 2.7, 300) * HS
    ax[1].plot(hh / HS, flow_rate(hh, V, NU) * 1e6, "k-", label="exact $Vh - gh^3/3\\nu$")
    ax[1].plot(sweep.h_over_hstar, sweep.Q * 1e6, "o", c="C1", label="OpenFOAM (nx = 64)")
    ax[1].axhline(0, c="k", lw=.6)
    ax[1].set(xlabel="h / h* [-]", ylabel="Q [mm$^2$/s] (per unit width)", title="Net flow rate vs film thickness")
    ax[1].legend(fontsize=8); ax[1].grid(alpha=.3)
    fig.tight_layout(); fig.savefig(outdir / "profiles.png", dpi=150); plt.close(fig)
    fig, ax = plt.subplots(figsize=(5.8, 4.4))
    hx = 1 / grid.nx
    for c, s, lab in (("Linf_u", "o-", "max |u error| [m/s]"), ("err_Q", "s-", "|Q rel. error|"),
                      ("err_tau_fit", "^-", "|wall shear rel. error|, 3-point fit"), ("err_us_fit", "d--", "|surface speed error, fit| [m/s]")):
        ax.loglog(hx, grid[c].abs(), s, label=lab)
    y0 = grid.Linf_u.iloc[0]
    ax.loglog(hx, y0 * (hx / hx.iloc[0]) ** 2, "k:", lw=.8); ax.text(hx.iloc[-1], y0 * (hx.iloc[-1] / hx.iloc[0]) ** 2, " slope 2", fontsize=8)
    ax.set(xlabel="1/nx [-]", ylabel="error", title="Grid convergence at h = h*")
    ax.grid(True, which="both", alpha=.3); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(outdir / "convergence.png", dpi=150); plt.close(fig)


if __name__ == "__main__":
    sweep, grid, summary = main(*sys.argv[1:3])
    with pd.option_context("display.width", 250, "display.max_columns", 40):
        print(sweep[["h_over_hstar", "Q", "Q_exact", "L2_u", "tau", "tau_fit", "tau_exact"]].to_string(index=False, float_format=lambda v: f"{v:.5e}"))
        print(grid[["nx", "L2_u", "p_L2_u", "Linf_u", "p_Linf_u", "err_Q", "p_err_Q", "err_tau", "err_tau_fit", "p_err_tau_fit", "err_us_cell", "p_err_us_cell", "err_us_fit", "p_err_us_fit"]].to_string(index=False, float_format=lambda v: f"{v:.3e}"))
    print(json.dumps(summary, indent=1))
