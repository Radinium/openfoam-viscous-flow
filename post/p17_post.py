"""P17 post-processing: oscillating-plate profiles, wall shear, start-up transient
and grid/time-step convergence.

Usage: python post/p17_post.py [runs_dir] [out_dir]
  defaults: cases/p17_stokes_second/runs  results/p17
Writes profiles_N####.csv, wall_shear.csv, startup.csv, convergence.csv,
summary.json, web.json and PNG plots.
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
import p17_stokes_second as ref  # noqa: E402

U0, NU, OMEGA, H = ref.U0, ref.NU, ref.OMEGA, 1.0   # = caseParams / 0.orig/U
T = 2 * np.pi / OMEGA                               # period [s]
PHASES = [2 + k / 8 for k in range(1, 9)]           # last period: t = 2.125 ... 3 s


def times(case):
    return sorted((float(d.name), d) for d in Path(case).iterdir()
                  if d.is_dir() and d.name.replace(".", "").isdigit() and float(d.name) > 0)


def column(case):
    y = ofio.read_internal(Path(case, "0/C"))[:, 1]
    order = np.argsort(y)
    y = y[order]
    dy = np.empty_like(y); f = 0.0
    for i, yc in enumerate(y):          # cells are stacked: centre is mid-way between faces
        dy[i] = 2 * (yc - f); f += dy[i]
    return y, dy, order


def shear(u, y, t):
    """Kinematic wall shear nu du/dy|0 two ways: one-sided over the wall cell
    (what wallShearStress/snGrad give) and a 3-point (wall + 2 cells) estimate."""
    uw = U0 * np.cos(OMEGA * t)
    one = NU * (u[0] - uw) / y[0]
    # quadratic through (0, uw), (y0, u0), (y1, u1)
    y0, y1 = y[0], y[1]
    two = NU * ((u[0] - uw) * y1**2 - (u[1] - uw) * y0**2) / (y0 * y1 * (y1 - y0))
    return one, two


def analyse(case):
    y, dy, order = column(case)
    prof, tw = {}, []
    for t, d in times(case):
        u = ofio.read_internal(d / "U")[order, 0]
        prof[round(t, 6)] = u
        one, two = shear(u, y, t)
        tw.append(dict(t=t, tau_1cell=one, tau_2cell=two, tau_exact=float(ref.wall_shear(t))))
    return y, dy, prof, pd.DataFrame(tw)


def main(runs=ROOT / "cases/p17_stokes_second/runs", outdir=ROOT / "results/p17"):
    runs, outdir = Path(runs), Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    rows, data, shears = [], {}, []
    tau_amp = np.sqrt(2) * NU * U0 * ref.wavenumber()      # amplitude of tau_w/rho
    for case in sorted(runs.glob("N*")):
        y, dy, prof, tw = analyse(case)
        N = len(y)
        cols = {"y": y, "dy": dy}
        for t in PHASES:
            cols[f"u_t{t:g}"] = prof[t]
            cols[f"uex_t{t:g}"] = ref.velocity(y, t)
        pd.DataFrame(cols).to_csv(outdir / f"profiles_{case.name}.csv", index=False, float_format="%.10e")
        shears.append(tw.assign(nY=N))
        e = np.array([prof[t] - ref.velocity(y, t) for t in PHASES])
        last = tw[tw.t > 2 + 1e-9]
        row = dict(nY=N, dy_wall=dy[0], dt=0.5 / N,
                   L2_u=float(np.sqrt((dy * e**2).sum(axis=1).max() / H)),   # worst phase
                   Linf_u=float(np.abs(e).max()),
                   tau1_err=float(np.abs(last.tau_1cell - last.tau_exact).max() / tau_amp),
                   tau2_err=float(np.abs(last.tau_2cell - last.tau_exact).max() / tau_amp))
        rows.append(row)
        data[N] = (y, prof)
    conv = pd.DataFrame(rows).sort_values("nY").reset_index(drop=True)
    for col in ("L2_u", "Linf_u", "tau1_err", "tau2_err"):
        v = conv[col].values
        conv[f"p_{col}"] = np.r_[np.nan, np.log2(v[:-1] / v[1:])]
    conv.to_csv(outdir / "convergence.csv", index=False, float_format="%.6e")
    shears = pd.concat(shears, ignore_index=True)
    shears.to_csv(outdir / "wall_shear.csv", index=False, float_format="%.10e")

    # start-up from rest: OpenFOAM vs the exact (Duhamel) solution and vs the periodic one
    rest = sorted(runs.glob("rest_N*"))
    su = None
    if rest:
        y, dy, prof, _ = analyse(rest[0])
        rec = []
        for t, u in prof.items():
            ex = ref.startup(y, t)
            per = ref.velocity(y, t)
            rec.append(dict(t=t, err_vs_startup=float(np.abs(u - ex).max()),
                            diff_from_periodic=float(np.abs(u - per).max()),
                            exact_diff_from_periodic=float(np.abs(ex - per).max())))
        su = pd.DataFrame(rec)
        su.to_csv(outdir / "startup.csv", index=False, float_format="%.6e")
        data["rest"] = (y, prof)

    f = conv.iloc[-1]
    summary = dict(
        solver="icoFoam (OpenFOAM ESI v2412), backward (BDF2) in time",
        U0_m_s=U0, omega_rad_s=OMEGA, period_s=T, nu_m2_s=NU, H_m=H,
        k_1_m=float(ref.wavenumber()), penetration_depth_m=float(1 / ref.wavenumber()),
        depth_1pct_m=float(ref.depth(0.01)), wavelength_m=float(ref.wavelength()),
        levels_nY=[int(n) for n in conv.nY],
        finest_nY=int(f.nY), finest_dt_s=f["dt"],
        finest_L2_u_m_s=f.L2_u, finest_Linf_u_m_s=f.Linf_u,
        finest_tau_err_1cell=f.tau1_err, finest_tau_err_2cell=f.tau2_err,
        order_L2_u_last=f.p_L2_u, order_Linf_u_last=f.p_Linf_u,
        order_tau_1cell_last=f.p_tau1_err, order_tau_2cell_last=f.p_tau2_err,
    )
    if su is not None:
        summary["startup_max_err_vs_exact_m_s"] = float(su.err_vs_startup.max())
        summary["startup_diff_from_periodic_t10_m_s"] = float(su.diff_from_periodic.iloc[-1])
    (outdir / "summary.json").write_text(json.dumps(summary, indent=2))
    plots(data, conv, shears, su, outdir)
    web(data, su, outdir)
    return conv, summary


def web(data, su, outdir, levels=(32, 128, 512)):
    """Compact data for the interactive page (tools/widgets/p17_compare.html)."""
    out = {"phases": PHASES, "meshes": {}}
    for N in levels:
        y, prof = data[N]
        k = y < 0.4
        out["meshes"][str(N)] = {"y": [float(f"{v:.6e}") for v in y[k]],
                                 "u": [[float(f"{v:.8f}") for v in prof[t][k]] for t in PHASES]}
    if "rest" in data:
        y, prof = data["rest"]
        k = y < 0.4
        ts = sorted(prof)
        out["rest"] = {"y": [float(f"{v:.5e}") for v in y[k]], "t": ts,
                       "u": [[float(f"{v:.6f}") for v in prof[t][k]] for t in ts]}
    (outdir / "web.json").write_text(json.dumps(out, separators=(",", ":")))


def plots(data, conv, shears, su, outdir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    Ns = sorted(n for n in data if n != "rest")
    yy = np.linspace(0, 0.4, 400)
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.4))
    y, prof = data[Ns[0]]
    for j, t in enumerate(PHASES[1::2]):
        ax[0].plot(ref.velocity(yy, t), yy, color=f"C{j}", label=fr"$\omega t = {(t - 2) * 360:.0f}°$")
        ax[0].plot(prof[t], y, "o", color=f"C{j}", ms=3, mfc="none")
    env = U0 * np.exp(-ref.wavenumber() * yy)
    ax[0].plot(env, yy, "k:", lw=.8); ax[0].plot(-env, yy, "k:", lw=.8, label=r"$\pm U_0 e^{-ky}$")
    ax[0].set(xlabel=r"$u/U_0$ [-]", ylabel="y [m]", ylim=(0, 0.4),
              title=f"exact (lines) and icoFoam $n_y$={Ns[0]} (circles)")
    ax[0].legend(fontsize=8)
    for N in Ns:
        y, prof = data[N]
        e = np.array([prof[t] - ref.velocity(y, t) for t in PHASES])
        ax[1].plot(np.abs(e).max(axis=0), y, label=f"$n_y$={N}")
    ax[1].set(xscale="log", xlabel=r"max over one period of $|u-u_{exact}|$ [m/s]", ylabel="y [m]",
              ylim=(0, 0.4), title="error over the last period")
    ax[1].legend(fontsize=8)
    for a in ax: a.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(outdir / "profile_overlay.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.8, 4.4))
    h = conv.dy_wall.values
    for col, sty, lab in [("L2_u", "o-", r"$u$, $L_2$ (worst phase)"), ("Linf_u", "s-", r"$u$, max"),
                          ("tau1_err", "d--", r"$\tau_w$, wall cell (rel. to amplitude)"),
                          ("tau2_err", "v-", r"$\tau_w$, 2-cell fit")]:
        ax.loglog(h, conv[col], sty, label=lab)
    for order, y0 in ((1, conv.tau1_err.iloc[0]), (2, conv.L2_u.iloc[0])):
        ax.loglog(h, y0 * (h / h[0]) ** order, "k:", lw=.8)
        ax.text(h[-1], y0 * (h[-1] / h[0]) ** order, f" slope {order}", fontsize=8, va="center")
    ax.set(xlabel=r"wall cell $\Delta y_1$ [m]  ($\Delta t \propto \Delta y_1$)", ylabel="error",
           title="Grid and time-step convergence")
    ax.legend(fontsize=8); ax.grid(True, which="both", alpha=.3)
    fig.tight_layout(); fig.savefig(outdir / "convergence.png", dpi=150); plt.close(fig)

    if su is not None:
        fig, ax = plt.subplots(figsize=(6.2, 4.2))
        ax.semilogy(su.t, su.diff_from_periodic, "o", ms=3, label="icoFoam from rest minus periodic")
        ax.semilogy(su.t, su.exact_diff_from_periodic, "k-", label="exact start-up minus periodic")
        ax.semilogy(su.t, su.err_vs_startup, "s", ms=3, label="icoFoam minus exact start-up")
        tt = su.t.values
        ax.semilogy(tt, 0.2 * tt ** -1.5, "k:", lw=.8, label=r"$\propto t^{-3/2}$")
        ax.set(xlabel="t [s]", ylabel="max over y [m/s]", title="Start-up transient (plate starts from rest)")
        ax.legend(fontsize=8); ax.grid(alpha=.3, which="both")
        fig.tight_layout(); fig.savefig(outdir / "startup.png", dpi=150); plt.close(fig)


if __name__ == "__main__":
    conv, summary = main(*sys.argv[1:3])
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(conv.to_string(index=False, float_format=lambda v: f"{v:.3e}"))
    print(json.dumps(summary, indent=2))
