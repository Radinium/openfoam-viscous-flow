"""P19 post-processing: velocity profiles, wall shear, flow rate, grid convergence.

Usage: python post/p19_post.py [runs_dir] [out_dir]
  defaults: cases/p19_porous_channel/runs  results/p19
Writes profile_<run>.csv, runs.csv, convergence.csv, summary.json and PNG plots.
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
import p19_porous_channel as ref  # noqa: E402

H, NU, K = 1.0, 0.01, 0.02      # must match cases/p19_porous_channel/system/caseParams


def latest_time(case):
    times = [d for d in Path(case).iterdir() if d.is_dir() and re.fullmatch(r"[0-9.eE+-]+", d.name)]
    return max(times, key=lambda d: float(d.name))


def analyse(case):
    """Profile and scalar errors of one run (cells sorted by y)."""
    t = latest_time(case)
    C, U = ofio.read_internal(t / "C"), ofio.read_internal(t / "U")
    k = np.argsort(C[:, 1])
    y, u, v = C[k, 1], U[k, 0], U[k, 1]
    N = len(y)
    Re = int(re.search(r"Re(\d+)", Path(case).name).group(1))
    V = Re * NU / H
    ue = ref.velocity(y, H, NU, K, V)
    dy = 2 * H / N
    # (a) the solver's own wall flux, snGrad = (u_P - 0)/(dy/2); this is also what
    #     the wallShearStress function object reports
    g_lo, g_hi = u[0] / (dy / 2), -u[-1] / (dy / 2)
    # (b) a 'textbook' 2nd-order one-sided difference through the wall and two cells
    s_lo = (9 * u[0] - u[1]) / (3 * dy)
    s_hi = -(9 * u[-1] - u[-2]) / (3 * dy)
    us = ref.u_scale(H, NU, K)
    row = dict(run=Path(case).name, N=N, Re_w=Re, V=V, dy=dy,
               L2_u=float(np.sqrt(np.mean((u - ue) ** 2))) / us,
               Linf_u=float(np.abs(u - ue).max()) / us,
               Q=float(u.sum() * dy), Q_exact=float(ref.flow_rate(H, NU, K, V)),
               tau_lo=NU * g_lo, tau_lo_exact=float(NU * ref.dudy(-H, H, NU, K, V)),
               tau_hi=NU * g_hi, tau_hi_exact=float(NU * ref.dudy(H, H, NU, K, V)),
               tau1s_lo=NU * s_lo, tau1s_hi=NU * s_hi,
               v_err=float(np.abs(v - V).max()))
    row["Q_relerr"] = row["Q"] / row["Q_exact"] - 1
    row["tau_lo_relerr"] = row["tau_lo"] / row["tau_lo_exact"] - 1
    row["tau_hi_relerr"] = row["tau_hi"] / row["tau_hi_exact"] - 1
    row["tau1s_lo_relerr"] = row["tau1s_lo"] / row["tau_lo_exact"] - 1
    row["tau1s_hi_relerr"] = row["tau1s_hi"] / row["tau_hi_exact"] - 1
    prof = pd.DataFrame(dict(y=y, u=u, v=v, u_exact=ue))
    return prof, row


def main(runs=ROOT / "cases/p19_porous_channel/runs", outdir=ROOT / "results/p19"):
    runs, outdir = Path(runs), Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    rows, profs = [], {}
    for case in sorted(runs.glob("N*_Re*")):
        prof, row = analyse(case)
        prof.to_csv(outdir / f"profile_{case.name}.csv", index=False, float_format="%.12e")
        profs[case.name] = prof
        rows.append(row)
    allruns = pd.DataFrame(rows)
    allruns.to_csv(outdir / "runs.csv", index=False, float_format="%.6e")

    conv = allruns[allruns.Re_w == 5].sort_values("N").reset_index(drop=True)
    for col in ("L2_u", "Linf_u", "Q_relerr", "tau_lo_relerr", "tau_hi_relerr", "tau1s_hi_relerr"):
        e = np.abs(conv[col].values)
        conv[f"p_{col}"] = np.r_[np.nan, np.log2(e[:-1] / e[1:])]
    conv.to_csv(outdir / "convergence.csv", index=False, float_format="%.6e")

    f = conv.iloc[-1]
    summary = dict(
        solver="pimpleFoam marched to steady state (OpenFOAM ESI v2412)",
        h_m=H, nu_m2_s=NU, K_m_s2=K, u_scale_m_s=ref.u_scale(H, NU, K),
        grid_study_Re_w=5, finest_N=int(f.N),
        finest_L2_u_over_uscale=f.L2_u, finest_Linf_u_over_uscale=f.Linf_u,
        finest_Q_relerr=f.Q_relerr, finest_tau_hi_relerr=f.tau_hi_relerr,
        observed_order_L2_u_last=f.p_L2_u, observed_order_tau_hi_last=f.p_tau_hi_relerr,
        finest_tau_hi_one_sided_relerr=f.tau1s_hi_relerr, observed_order_tau_hi_one_sided_last=f.p_tau1s_hi_relerr,
        max_v_error_m_s=float(allruns.v_err.max()),
    )
    (outdir / "summary.json").write_text(json.dumps(summary, indent=2))
    plots(profs, allruns, conv, outdir)
    return allruns, conv, summary


def plots(profs, allruns, conv, outdir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    us = ref.u_scale(H, NU, K)
    yy = np.linspace(-H, H, 401)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    for Re, c in zip((0, 1, 5, 20), ("C0", "C1", "C2", "C3")):
        V = Re * NU / H
        ax[0].plot(ref.velocity(yy, H, NU, K, V) / us, yy / H, "-", color=c, lw=1.4,
                   label=f"exact, $Re_w$ = {Re}")
        d = profs[f"N0128_Re{Re:02d}"].iloc[::4]
        ax[0].plot(d.u / us, d.y / H, "o", color=c, ms=3, mfc="none")
    ax[0].plot([], [], "ko", mfc="none", ms=3, label="pimpleFoam, N = 128 (every 4th cell)")
    ax[0].set(xlabel=r"$u / u_0$ [-],  $u_0 = K h^2 / 2\nu$", ylabel=r"$y/h$ [-]",
              title="Porous channel: injection at y = -h, suction at y = +h")
    ax[0].legend(fontsize=8); ax[0].grid(alpha=.3)
    for name in sorted(p for p in profs if p.endswith("Re05")):
        d = profs[name]
        ax[1].plot((d.u - d.u_exact) / us, d.y / H, lw=1, label=f"N = {len(d)}")
    ax[1].set(xlabel=r"$(u - u_{exact}) / u_0$ [-]", ylabel=r"$y/h$ [-]", title=r"Error, $Re_w$ = 5")
    ax[1].legend(fontsize=8); ax[1].grid(alpha=.3)
    fig.tight_layout(); fig.savefig(outdir / "profiles.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.5, 4.2))
    h = conv.dy.values / H
    for col, sty, lab in [("L2_u", "o-", r"$u$, $L_2$"), ("Linf_u", "s-", r"$u$, $L_\infty$"),
                          ("Q_relerr", "^-", r"flow rate $Q$"), ("tau_hi_relerr", "d-", r"$\tau_w$ suction wall, solver flux"),
                          ("tau1s_hi_relerr", "v--", r"$\tau_w$ suction wall, one-sided FD")]:
        ax.loglog(h, np.abs(conv[col]), sty, label=lab)
    y0 = conv.L2_u.iloc[0]
    ax.loglog(h, y0 * (h / h[0]) ** 2, "k:", lw=.8)
    ax.text(h[-1], y0 * (h[-1] / h[0]) ** 2, " slope 2", fontsize=8, va="center")
    ax.set(xlabel=r"$\Delta y / h$ [-]", ylabel="error (relative)", title=r"Grid convergence, $Re_w$ = 5")
    ax.legend(fontsize=8); ax.grid(True, which="both", alpha=.3)
    fig.tight_layout(); fig.savefig(outdir / "convergence.png", dpi=150); plt.close(fig)


if __name__ == "__main__":
    allruns, conv, summary = main(*sys.argv[1:3])
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(allruns.to_string(index=False, float_format=lambda v: f"{v:.3e}"))
        print(conv[[c for c in conv if c.startswith("p_")] + ["N"]].to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print(json.dumps(summary, indent=2))
