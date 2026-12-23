"""P18 post-processing: asymptotic suction profile, wall shear, thicknesses,
grid convergence.

Usage: python post/p18_post.py [runs_dir] [out_dir]
  defaults: cases/p18_asymptotic_suction/runs  results/p18
Writes profile_N####.csv, convergence.csv, summary.json, web.json and PNG plots.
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
import p18_asymptotic_suction as ref  # noqa: E402

U, V0, NU, H = ref.U, ref.V0, ref.NU, 2.0     # = caseParams
D99, DSTAR, THETA = ref.thicknesses()


def latest(case):
    return max((d for d in Path(case).iterdir() if d.is_dir() and d.name.isdigit() and d.name != "0"),
               key=lambda d: int(d.name))


def analyse(case):
    d = latest(case)
    y = ofio.read_internal(d / "C")[:, 1]
    order = np.argsort(y); y = y[order]
    u = ofio.read_internal(d / "U")[order]
    dy = np.empty_like(y); f = 0.0
    for i, yc in enumerate(y):
        dy[i] = 2 * (yc - f); f += dy[i]
    wss = next(Path(case, "postProcessing", "wallShearStress").glob("*/wallShearStress.dat"))
    row = [l for l in wss.read_text().splitlines() if l.strip() and not l.startswith("#")][-1]
    tau = -float(row.split("(")[1].split()[0])      # OpenFOAM: stress ON the wall -> sign flip
    return y, dy, u, tau


def main(runs=ROOT / "cases/p18_asymptotic_suction/runs", outdir=ROOT / "results/p18"):
    runs, outdir = Path(runs), Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    rows, data = [], {}
    for case in sorted(runs.glob("N*")):
        y, dy, u, tau = analyse(case)
        N = len(y)
        ue = ref.velocity(y)
        pd.DataFrame(dict(y=y, dy=dy, u=u[:, 0], v=u[:, 1], u_exact=ue)).to_csv(
            outdir / f"profile_{case.name}.csv", index=False, float_format="%.12e")
        e = u[:, 0] - ue
        # thicknesses from the cell values (midpoint rule, same order as the scheme)
        r = u[:, 0] / U
        dstar = float((dy * (1 - r)).sum()); theta = float((dy * r * (1 - r)).sum())
        # one-sided wall gradient from the wall cell, for comparison with wallShearStress
        tau_cell = NU * u[0, 0] / y[0]
        rows.append(dict(nY=N, dy_wall=dy[0],
                         L2_u=float(np.sqrt((dy * e**2).sum() / H)), Linf_u=float(np.abs(e).max()),
                         max_v_err=float(np.abs(u[:, 1] + V0).max()),
                         tau_w=tau, tau_err=tau / ref.wall_shear() - 1,
                         tau_cell=tau_cell, tau_cell_err=tau_cell / ref.wall_shear() - 1,
                         dstar=dstar, dstar_err=dstar / DSTAR - 1,
                         theta=theta, theta_err=theta / THETA - 1, H12=dstar / theta))
        data[N] = (y, u[:, 0])
    conv = pd.DataFrame(rows).sort_values("nY").reset_index(drop=True)
    for col in ("L2_u", "Linf_u", "dstar_err", "theta_err"):
        v = np.abs(conv[col].values)
        conv[f"p_{col}"] = np.r_[np.nan, np.log2(v[:-1] / v[1:])]
    conv.to_csv(outdir / "convergence.csv", index=False, float_format="%.6e")
    f = conv.iloc[-1]
    summary = dict(
        solver="simpleFoam, laminar, SIMPLEC (OpenFOAM ESI v2412)",
        U_m_s=U, V0_m_s=V0, nu_m2_s=NU, H_m=H, Re_suction=U * NU / NU / V0,
        delta99_m=D99, dstar_m=DSTAR, theta_m=THETA, Cf_exact=2 * V0 / U,
        levels_nY=[int(n) for n in conv.nY],
        finest_L2_u_m_s=f.L2_u, finest_Linf_u_m_s=f.Linf_u,
        order_L2_u_last=f.p_L2_u, order_Linf_u_last=f.p_Linf_u,
        tau_w_rel_err_all_meshes_max=float(conv.tau_err.abs().max()),
        tau_wallcell_rel_err_coarse=float(conv.tau_cell_err.iloc[0]),
        finest_dstar_err=f.dstar_err, finest_theta_err=f.theta_err, finest_shape_factor_H12=f.H12,
    )
    summary.pop("Re_suction")
    (outdir / "summary.json").write_text(json.dumps(summary, indent=2))
    web = {"meshes": {str(n): {"y": [float(f"{v:.6e}") for v in y[y < 0.8]],
                               "u": [float(f"{v:.10f}") for v in u[y < 0.8]]} for n, (y, u) in data.items()}}
    (outdir / "web.json").write_text(json.dumps(web, separators=(",", ":")))
    plots(data, conv, outdir)
    return conv, summary


def plots(data, conv, outdir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    Ns = sorted(data)
    yy = np.linspace(0, 0.8, 400)
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.3))
    ax[0].plot(ref.velocity(yy), yy, "k-", label=r"exact $1 - e^{-V_0 y/\nu}$")
    y, u = data[Ns[0]]
    ax[0].plot(u, y, "o", mfc="none", ms=4, label=f"simpleFoam, $n_y$={Ns[0]}")
    ax[0].axhline(DSTAR, color="C2", ls="--", lw=.8, label=r"$\delta^* = \nu/V_0$")
    ax[0].set(xlabel=r"$u/U_\infty$ [-]", ylabel="y [m]", ylim=(0, 0.8)); ax[0].legend(fontsize=8)
    for N in Ns:
        y, u = data[N]
        ax[1].plot(np.abs(u - ref.velocity(y)), y, label=f"$n_y$={N}")
    ax[1].set(xscale="log", xlabel=r"$|u - u_{exact}|$ [m/s]", ylabel="y [m]", ylim=(0, 0.8),
              title="velocity error"); ax[1].legend(fontsize=8)
    for a in ax: a.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(outdir / "profile_overlay.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.8, 4.4))
    h = conv.dy_wall.values
    for col, sty, lab in [("L2_u", "o-", r"$u$, $L_2$ [m/s]"), ("Linf_u", "s-", r"$u$, max [m/s]"),
                          ("dstar_err", "^-", r"$\delta^*$ (rel.)"), ("theta_err", "v-", r"$\theta$ (rel.)"),
                          ("tau_cell_err", "d--", r"$\tau_w$ from wall cell (rel.)")]:
        ax.loglog(h, np.abs(conv[col]), sty, label=lab)
    for order, y0 in ((1, abs(conv.tau_cell_err.iloc[0])), (2, conv.L2_u.iloc[0])):
        ax.loglog(h, y0 * (h / h[0]) ** order, "k:", lw=.8)
        ax.text(h[-1], y0 * (h[-1] / h[0]) ** order, f" slope {order}", fontsize=8, va="center")
    ax.set(xlabel=r"wall cell $\Delta y_1$ [m]", ylabel="error", title="Grid convergence")
    ax.legend(fontsize=8); ax.grid(True, which="both", alpha=.3)
    fig.tight_layout(); fig.savefig(outdir / "convergence.png", dpi=150); plt.close(fig)


if __name__ == "__main__":
    conv, summary = main(*sys.argv[1:3])
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(conv.to_string(index=False, float_format=lambda v: f"{v:.3e}"))
    print(json.dumps(summary, indent=2))
