"""P12 post-processing: u_theta(r), p(r), torque and grid convergence.

Usage: python post/p12_post.py [runs_dir] [out_dir]
  defaults: cases/p12_couette_cylinders/runs  results/p12
Writes profile_R###.csv, convergence.csv, summary.json, web.json and PNG plots.
Part 2 (Taylor vortices, cases/p12_taylor_vortices/runs): growth rate of the
vortex amplitude max|u_z| for each Re, critical Re where it changes sign,
saturated amplitudes; writes taylor.csv, taylor_history.csv, taylor.png and
taylor.json (fields for the web page).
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
import p12_couette_cylinders as ref  # noqa: E402

R1, R2, W1, W2, NU = ref.R1, ref.R2, ref.OMEGA1, ref.OMEGA2, ref.NU   # = caseParams
M_EXACT = ref.torque()                                               # [N m/m], rho = 1


def latest(case):
    ts = [d for d in Path(case).iterdir() if d.is_dir() and d.name.isdigit() and d.name != "0"]
    return max(ts, key=lambda d: int(d.name))


def moment_z(case, name):
    f = next(Path(case, "postProcessing", name).glob("*/moment.dat"))
    row = [l for l in f.read_text().splitlines() if l.strip() and not l.startswith("#")][-1]
    return float(row.split()[3])          # total_z


def analyse(case):
    case = Path(case)
    d = latest(case)
    C, V = ofio.read_internal(d / "C"), ofio.read_internal(d / "V")
    U, p = ofio.read_internal(d / "U"), ofio.read_internal(d / "p")
    x, y = C[:, 0], C[:, 1]
    r = np.hypot(x, y)
    ut = (-y * U[:, 0] + x * U[:, 1]) / r
    ur = (x * U[:, 0] + y * U[:, 1]) / r
    e_u = ut - ref.u_theta(r)
    # pressure is fixed only up to a constant: remove the volume-mean offset
    dp = p - ref.pressure(r)
    e_p = dp - np.average(dp, weights=V)
    # azimuthal averages on each ring of cells (rings are exact circles)
    ring = np.round((r - R1) / (R2 - R1) * 1e6).astype(int)
    prof = pd.DataFrame(dict(r=r, u_theta=ut, u_r=ur, p=p - np.average(dp, weights=V), ring=ring))
    prof = prof.groupby("ring").mean().reset_index(drop=True).sort_values("r")
    prof["u_theta_exact"] = ref.u_theta(prof.r.values)
    prof["p_exact"] = ref.pressure(prof.r.values)
    Mi, Mo = moment_z(case, "torqueInner"), moment_z(case, "torqueOuter")
    w = V / V.sum()
    return prof, dict(
        cells=len(r), iterations=int(d.name),
        L2_u=float(np.sqrt((w * e_u**2).sum())), Linf_u=float(np.abs(e_u).max()),
        max_ur=float(np.abs(ur).max()),
        L2_p=float(np.sqrt((w * e_p**2).sum())), Linf_p=float(np.abs(e_p).max()),
        # torque the inner cylinder exerts on the fluid is +M; OpenFOAM reports the
        # moment of the fluid on the wall, so inner -> -M, outer -> +M
        M_inner=-Mi, M_outer=Mo,
        err_M_inner=-Mi / M_EXACT - 1, err_M_outer=Mo / M_EXACT - 1,
    )


def amplitude(case):
    """Time history of max |u_z| over the cells (written by the case's volFieldValue)."""
    a = np.loadtxt(next(Path(case, "postProcessing", "amplitude").glob("*/volFieldValue.dat")))
    b = np.loadtxt(next(Path(case, "postProcessing", "amplitudeMin").glob("*/volFieldValue.dat")))
    return a[:, 0], np.maximum(np.abs(a[:, 1]), np.abs(b[:, 1]))


def growth_rate(t, A):
    """Exponential rate sigma [1/s] of A(t) while the disturbance is small and
    linear (1e-8 < A < 3e-3), after the initial kick has turned into the slowest
    mode (t > 60 s; if the amplitude leaves that band earlier, t > 2 s)."""
    for t0, hi in ((60, 3e-3), (2, 3e-3), (2, 2e-2)):
        k = (t > t0) & (A > 1e-8) & (A < hi)
        if k.sum() >= 5:
            return float(np.polyfit(t[k], np.log(A[k]), 1)[0])
    return float("nan")


def taylor(runs=ROOT / "cases/p12_taylor_vortices/runs", outdir=ROOT / "results/p12"):
    runs, outdir = Path(runs), Path(outdir)
    rows, hist, fields = [], {}, {}
    for case in sorted(runs.glob("Re*")):
        Re = int(case.name[2:])
        t, A = amplitude(case)
        hist[Re] = (t, A)
        rows.append(dict(Re=Re, Omega1=Re * NU / (R1 * (R2 - R1)), sigma=growth_rate(t, A),
                         A_final=float(A[-1]), t_end=float(t[-1])))
        d = latest(case)
        C, U = ofio.read_internal(d / "C"), ofio.read_internal(d / "U")
        o = np.lexsort((np.round(C[:, 0], 8), np.round(C[:, 2], 8)))   # z-major, r fastest (rounded: centres carry round-off)
        fields[Re] = dict(ur=U[o, 0], ut=U[o, 1], uz=U[o, 2])
        nr = len(np.unique(np.round(C[:, 0], 9)))
    tay = pd.DataFrame(rows).sort_values("Re").reset_index(drop=True)
    # Re_c: linear interpolation of sigma(Re) across its sign change
    s, R = tay.sigma.values, tay.Re.values
    i = int(np.where(np.diff(np.sign(s)) > 0)[0][0])
    re_c = float(R[i] - s[i] * (R[i + 1] - R[i]) / (s[i + 1] - s[i]))
    # supercritical (pitchfork) check: A_sat^2 ~ (Re - Re_c) just above onset
    sup = tay[tay.Re > re_c].iloc[:2]
    pA = np.polyfit(sup.Re, sup.A_final ** 2, 1)
    re_c_amp = float(-pA[1] / pA[0])
    tay.to_csv(outdir / "taylor.csv", index=False, float_format="%.6e")
    H = pd.DataFrame({"t": hist[R[0]][0]})
    for Re, (t, A) in hist.items():
        H[f"A_Re{Re}"] = np.interp(H.t, t, A)
    H.to_csv(outdir / "taylor_history.csv", index=False, float_format="%.4e")
    re_lin = ref.neutral_re(2 * np.pi / 1.0)       # linear theory at the case's wavelength Lz = 1 m
    res = dict(Re_c_growth_rate=re_c, Re_c_amplitude=re_c_amp, Re_c_linear_theory=ref.RE_C_ETA05,
               Re_c_linear_theory_at_Lz=re_lin, err_Re_c_vs_theory_at_Lz=re_c / re_lin - 1, mesh="24 x 48 (r x z), 5 deg wedge",
               Lz_m=1.0, dt_s=0.05, t_end_s=600.0)
    web = dict(nr=nr, nz=len(fields[R[0]]["ur"]) // nr, r1=R1, r2=R2, Lz=1.0, Re_c=re_c,
               Re=[int(r) for r in R], sigma=[float(v) for v in tay.sigma], A=[float(v) for v in tay.A_final],
               t=[float(v) for v in H.t[::4]],
               hist={str(Re): [float(f"{v:.4e}") for v in H[f"A_Re{Re}"][::4]] for Re in R},
               fields={str(Re): {k: [float(f"{v:.5f}") for v in f[k]] for k in ("ur", "ut", "uz")}
                       for Re, f in fields.items()})
    (outdir / "taylor.json").write_text(json.dumps(web, separators=(",", ":")))
    plot_taylor(tay, hist, re_c, re_c_amp, pA, outdir)
    return tay, res


def plot_taylor(tay, hist, re_c, re_c_amp, pA, outdir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
    for j, (Re, (t, A)) in enumerate(hist.items()):
        ax[0].semilogy(t, A, color=plt.cm.viridis(j / (len(hist) - 1)), label=f"Re = {Re}")
    ax[0].set(xlabel="t [s]", ylabel=r"max $|u_z|$ [m/s]", ylim=(1e-11, 1), title="vortex amplitude")
    ax[0].legend(fontsize=7, ncol=2)
    ax[1].plot(tay.Re, tay.sigma, "o-")
    ax[1].axhline(0, color="k", lw=.8)
    ax[1].axvline(ref.RE_C_ETA05, color="C3", ls="--", lw=1, label=f"linear theory, Re$_c$ = {ref.neutral_re(2 * np.pi):.2f}")
    ax[1].plot(re_c, 0, "k*", ms=12, label=f"pimpleFoam: Re$_c$ = {re_c:.2f}")
    ax[1].set(xlabel=r"Re = $\Omega_1 r_1 d/\nu$", ylabel=r"growth rate $\sigma$ [1/s]", title="linear growth rate")
    ax[1].legend(fontsize=8)
    sup = tay[tay.Re > re_c]
    rr = np.linspace(re_c_amp, sup.Re.max(), 50)
    ax[2].plot(sup.Re, sup.A_final ** 2, "o", label="saturated vortices")
    ax[2].plot(rr, np.polyval(pA, rr), "k:", label=f"line through first two: Re$_c$ = {re_c_amp:.2f}")
    ax[2].set(xlabel="Re", ylabel=r"(max $|u_z|$)$^2$ [m²/s²]", title=r"supercritical onset: $A^2 \propto Re - Re_c$")
    ax[2].legend(fontsize=8)
    for a in ax: a.grid(alpha=.3, which="both")
    fig.tight_layout(); fig.savefig(outdir / "taylor.png", dpi=150); plt.close(fig)


def main(runs=ROOT / "cases/p12_couette_cylinders/runs", outdir=ROOT / "results/p12"):
    runs, outdir = Path(runs), Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    rows, profs = [], {}
    for case in sorted(runs.glob("R*")):
        prof, row = analyse(case)
        nR = len(prof)
        prof.to_csv(outdir / f"profile_{case.name}.csv", index=False, float_format="%.12e")
        profs[nR] = prof
        rows.append(dict(nR=nR, N_theta=8 * nR, h=(R2 - R1) / nR, **row))
    conv = pd.DataFrame(rows).sort_values("nR").reset_index(drop=True)
    for col in ("L2_u", "Linf_u", "L2_p", "Linf_p", "err_M_inner", "err_M_outer"):
        e = np.abs(conv[col].values)
        conv[f"p_{col}"] = np.r_[np.nan, np.log2(e[:-1] / e[1:])]
    conv.to_csv(outdir / "convergence.csv", index=False, float_format="%.6e")

    f = conv.iloc[-1]
    summary = dict(
        solver="simpleFoam, laminar, SIMPLEC (OpenFOAM ESI v2412)",
        r1_m=R1, r2_m=R2, Omega1_rad_s=W1, Omega2_rad_s=W2, nu_m2_s=NU,
        Re=ref.reynolds(), Ta=ref.taylor(), Re_c=ref.RE_C_ETA05,
        torque_exact_Nm_per_m=M_EXACT,
        finest_nR=int(f.nR), finest_cells=int(f.cells),
        finest_L2_u_m_s=f.L2_u, finest_Linf_u_m_s=f.Linf_u,
        finest_L2_p_Pa=f.L2_p,
        finest_torque_inner=f.M_inner, finest_torque_outer=f.M_outer,
        finest_err_torque_inner=f.err_M_inner, finest_err_torque_outer=f.err_M_outer,
        order_L2_u_last=f.p_L2_u, order_L2_p_last=f.p_L2_p,
        order_torque_inner_last=f.p_err_M_inner, order_torque_outer_last=f.p_err_M_outer,
    )
    if Path(ROOT / "cases/p12_taylor_vortices/runs").is_dir():
        _, summary["taylor"] = taylor(outdir=outdir)
    (outdir / "summary.json").write_text(json.dumps(summary, indent=2))
    web = {"conv": {k: [float(v) for v in conv[k]] for k in
                    ("nR", "h", "L2_u", "Linf_u", "L2_p", "err_M_inner", "err_M_outer")},
           "meshes": {str(n): {k: [float(f"{v:.10e}") for v in p[k]] for k in ("r", "u_theta", "p")}
                      for n, p in profs.items()}}
    (outdir / "web.json").write_text(json.dumps(web, separators=(",", ":")))
    plots(profs, conv, outdir)
    return conv, summary


def plots(profs, conv, outdir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    Ns = sorted(profs)
    rr = np.linspace(R1, R2, 300)
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
    ax[0].plot(ref.u_theta(rr), rr, "k-", label=r"exact $Ar + B/r$")
    ax[0].plot(profs[Ns[0]].u_theta, profs[Ns[0]].r, "o", mfc="none", ms=4, label=f"simpleFoam, $n_r$={Ns[0]}")
    ax[0].set(xlabel=r"$u_\theta$ [m/s]", ylabel="r [m]", title="Azimuthal velocity"); ax[0].legend(fontsize=8)
    ax[1].plot(ref.pressure(rr), rr, "k-", label="exact")
    ax[1].plot(profs[Ns[0]].p, profs[Ns[0]].r, "o", mfc="none", ms=4, label=f"$n_r$={Ns[0]} (shifted)")
    ax[1].set(xlabel=r"$(p - p(r_1))/\rho$ [m²/s²]", ylabel="r [m]", title="Pressure"); ax[1].legend(fontsize=8)
    for n in Ns:
        d = profs[n]
        ax[2].plot(d.u_theta - d.u_theta_exact, d.r, label=f"$n_r$={n}")
    ax[2].set(xlabel=r"$u_\theta - u_{\theta,exact}$ [m/s]", ylabel="r [m]", title="Velocity error (ring average)")
    ax[2].legend(fontsize=8)
    for a in ax: a.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(outdir / "profile_overlay.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.8, 4.4))
    h = conv.h.values
    for col, sty, lab in [("L2_u", "o-", r"$u_\theta$, $L_2$ [m/s]"), ("Linf_u", "s-", r"$u_\theta$, max [m/s]"),
                          ("L2_p", "^-", r"$p/\rho$, $L_2$ [m²/s²]"),
                          ("err_M_inner", "d--", "torque, inner wall (rel.)"),
                          ("err_M_outer", "v--", "torque, outer wall (rel.)")]:
        ax.loglog(h, np.abs(conv[col]), sty, label=lab)
    for order, y0 in ((1, abs(conv.err_M_inner.iloc[0])), (2, conv.L2_u.iloc[0])):
        ax.loglog(h, y0 * (h / h[0]) ** order, "k:", lw=0.8)
        ax.text(h[-1], y0 * (h[-1] / h[0]) ** order, f" slope {order}", fontsize=8, va="center")
    ax.set(xlabel=r"radial cell size $h = (r_2-r_1)/n_r$ [m]", ylabel="error", title="Grid convergence")
    ax.legend(fontsize=8); ax.grid(True, which="both", alpha=0.3)
    fig.tight_layout(); fig.savefig(outdir / "convergence.png", dpi=150); plt.close(fig)


if __name__ == "__main__":
    conv, summary = main(*sys.argv[1:3])
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(conv.to_string(index=False, float_format=lambda v: f"{v:.3e}"))
    print(json.dumps(summary, indent=2))
