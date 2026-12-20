"""P15 post-processing: velocity profiles, wall shear and grid convergence.

Usage: python post/p15_post.py [runs_dir] [out_dir]
  defaults: cases/p15_stokes_first/runs  results/p15
Writes profiles_N####.csv, wall_shear.csv, convergence.csv, summary.json and PNG plots.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ref"))
sys.path.insert(0, str(ROOT / "post"))
import ofio  # noqa: E402
from p15_stokes_first import delta99, velocity, wall_shear  # noqa: E402

UW, NU, H = 1.0, 0.01, 1.0        # must match cases/p15_stokes_first/system/caseParams
T_CHECK = (0.25, 1.0)             # times for the error norms [s]


def times(case):
    return sorted((float(d.name), d) for d in Path(case).iterdir()
                  if d.is_dir() and d.name.replace(".", "").isdigit() and float(d.name) > 0)


def analyse(case):
    case = Path(case)
    y = ofio.read_internal(case / "0/C")[:, 1]
    order = np.argsort(y)
    y = y[order]
    # cell heights from the face positions (cells are stacked in y)
    dy = np.empty_like(y); f = 0.0
    for i, yc in enumerate(y):              # exact: centre is mid-way between faces
        dy[i] = 2 * (yc - f); f += dy[i]
    prof, tw = {}, []
    for t, d in times(case):
        u = ofio.read_internal(d / "U")[order, 0]
        prof[t] = u
        # wall shear (kinematic, = nu du/dy at y = 0) from the wall-cell value,
        # as OpenFOAM's snGrad / wallShearStress would give it
        tw.append(dict(t=t, tau_w=NU * (UW - u[0]) / y[0], tau_exact=float(wall_shear(t, UW, NU))))
    return y, dy, prof, pd.DataFrame(tw)


def main(runs=ROOT / "cases/p15_stokes_first/runs", outdir=ROOT / "results/p15"):
    runs, outdir = Path(runs), Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    rows, data, shear = [], {}, []
    for case in sorted(runs.glob("N*")):
        y, dy, prof, tw = analyse(case)
        N = len(y)
        cols = {"y": y, "dy": dy}
        for t, u in prof.items():
            cols[f"u_t{t:g}"] = u
            cols[f"uex_t{t:g}"] = velocity(y, t, UW, NU)
        pd.DataFrame(cols).to_csv(outdir / f"profiles_{case.name}.csv", index=False, float_format="%.10e")
        shear.append(tw.assign(nY=N))
        row = dict(nY=N, dy_wall=dy[0], dt=0.25 / N)
        for t in T_CHECK:
            e = prof[t] - velocity(y, t, UW, NU)
            row[f"L2_t{t:g}"] = float(np.sqrt((dy * e**2).sum() / H))   # [m/s]
            row[f"Linf_t{t:g}"] = float(np.abs(e).max())
            r = tw.loc[np.isclose(tw.t, t)].iloc[0]
            row[f"tauerr_t{t:g}"] = float(r.tau_w / r.tau_exact - 1)
        rows.append(row)
        data[N] = (y, prof)
    conv = pd.DataFrame(rows).sort_values("nY").reset_index(drop=True)
    for col in [c for c in conv if c.startswith(("L2_", "Linf_", "tauerr_"))]:
        v = np.abs(conv[col].values)
        conv[f"p_{col}"] = np.r_[np.nan, np.log2(v[:-1] / v[1:])]
    conv.to_csv(outdir / "convergence.csv", index=False, float_format="%.6e")
    shear = pd.concat(shear, ignore_index=True)
    shear.to_csv(outdir / "wall_shear.csv", index=False, float_format="%.10e")

    fine = conv.iloc[-1]
    summary = dict(
        solver="icoFoam (OpenFOAM ESI v2412), backward (BDF2) in time",
        Uw_m_s=UW, nu_m2_s=NU, H_m=H, t_end_s=1.0,
        H_over_sqrt_nu_t_end=H / np.sqrt(NU * 1.0),
        levels_nY=[int(n) for n in conv.nY],
        finest_nY=int(fine.nY), finest_dt_s=fine["dt"],
        finest_L2_u_t1_m_s=fine["L2_t1"], finest_Linf_u_t1_m_s=fine["Linf_t1"],
        finest_tau_w_rel_err_t1=fine["tauerr_t1"],
        observed_order_L2_u_t1_last=fine["p_L2_t1"],
        observed_order_tau_w_t1_last=fine["p_tauerr_t1"],
        delta99_t1_m=float(delta99(1.0, NU)),
    )
    (outdir / "summary.json").write_text(json.dumps(summary, indent=2))
    plots(data, conv, shear, outdir)
    web(data, outdir)
    return conv, summary


def web(data, outdir, levels=(25, 100, 400)):
    """Compact profiles for the interactive docs page (tools/widgets/p15_compare.html)."""
    out = {"times": None, "meshes": {}}
    for N in levels:
        if N not in data:
            continue
        y, prof = data[N]
        out["times"] = [float(t) for t in prof]
        out["meshes"][str(N)] = {"y": [float(f"{v:.8e}") for v in y],
                                 "u": [[float(f"{v:.10f}") for v in prof[t]] for t in prof]}
    (outdir / "web.json").write_text(json.dumps(out, separators=(",", ":")))


def plots(data, conv, shear, outdir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    Ns = sorted(data)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    yy = np.linspace(0, 0.6, 400)
    y0, p0 = data[Ns[0]]
    yN, pN = data[Ns[-1]]
    for t, c in zip((0.05, 0.25, 1.0), ("C0", "C1", "C2")):
        ax[0].plot(velocity(yy, t, UW, NU), yy, "-", color=c, lw=1.5, label=f"erfc, t = {t:g} s")
        ax[0].plot(p0[t], y0, "o", color=c, ms=3, mfc="none", label=f"icoFoam nY={Ns[0]}" if t == 1.0 else None)
    for N in Ns:
        y, p = data[N]
        t = 1.0
        ax[1].plot(p[t] - velocity(y, t, UW, NU), y, "-", lw=1, label=f"nY={N}")
    ax[0].set(xlabel=r"$u/U_w$ [-]", ylabel=r"$y$ [m]", ylim=(0, 0.6), title="Velocity profiles")
    ax[0].legend(fontsize=7, ncol=2); ax[0].grid(alpha=.3)
    ax[1].set(xlabel=r"$u - u_{exact}$ [m/s]", ylabel=r"$y$ [m]", ylim=(0, 0.6), title="Error at t = 1 s")
    ax[1].legend(fontsize=8); ax[1].grid(alpha=.3)
    fig.tight_layout(); fig.savefig(outdir / "profile_overlay.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.5, 4.2))
    h = conv.dy_wall.values
    for col, sty, lab in [("L2_t1", "o-", r"$u$, $L_2$, t = 1 s"), ("Linf_t1", "s-", r"$u$, $L_\infty$, t = 1 s"),
                          ("L2_t0.25", "^--", r"$u$, $L_2$, t = 0.25 s"),
                          ("tauerr_t1", "d-", r"$|\tau_w/\tau_{w,ex}-1|$, t = 1 s")]:
        ax.loglog(h, np.abs(conv[col]), sty, label=lab)
    y0 = conv.L2_t1.iloc[0]
    ax.loglog(h, y0 * (h / h[0]) ** 2, "k:", lw=.8)
    ax.text(h[-1], y0 * (h[-1] / h[0]) ** 2, " slope 2", fontsize=8, va="center")
    ax.set(xlabel=r"wall cell height $\Delta y_1$ [m] ($\Delta t \propto \Delta y$)", ylabel="error",
           title="Grid and time-step convergence")
    ax.legend(fontsize=8); ax.grid(True, which="both", alpha=.3)
    fig.tight_layout(); fig.savefig(outdir / "convergence.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.5, 4.2))
    tt = np.linspace(0.02, 1, 200)
    ax.plot(tt, wall_shear(tt, UW, NU), "k-", label=r"$\mu U_w/\sqrt{\pi\nu t}$")
    for N, m in zip((Ns[0], Ns[-1]), ("o", ".")):
        s = shear[shear.nY == N]
        ax.plot(s.t, s.tau_w, m, label=f"icoFoam nY={N}")
    ax.set(xlabel="t [s]", ylabel=r"$\tau_w/\rho$ [m$^2$/s$^2$]", title="Wall shear stress")
    ax.legend(fontsize=8); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(outdir / "wall_shear.png", dpi=150); plt.close(fig)


if __name__ == "__main__":
    conv, summary = main(*sys.argv[1:3])
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(conv.to_string(index=False, float_format=lambda v: f"{v:.3e}"))
    print(json.dumps(summary, indent=2))
