"""P31 post-processing: annular Couette profiles, flow rate, wall shear, grid study.

Usage: python post/p31_post.py [runs_dir] [out_dir]
  defaults: cases/p31_annular_couette/runs  results/p31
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
import p31_annular_couette as ref  # noqa: E402

R, U, NU = 1.0, 1.0, 0.01      # must match cases/p31_annular_couette/system/caseParams
LX, WEDGE = 0.1, np.radians(1.0)   # cell length along x [m], wedge angle [rad] (blockMeshDict)


def latest_time(case):
    times = [d for d in Path(case).iterdir() if d.is_dir() and re.fullmatch(r"[0-9.eE+-]+", d.name)]
    return max(times, key=lambda d: float(d.name))


def param(case, name):
    return float(re.search(rf"^{name}\s+(\S+);", (Path(case) / "system/caseParams").read_text(), re.M).group(1))


def analyse(case):
    t = latest_time(case)
    C, Uf, V = ofio.read_internal(t / "C"), ofio.read_internal(t / "U"), ofio.read_internal(t / "V")
    k, K, N = param(case, "k"), param(case, "K"), int(param(case, "N"))
    o = np.argsort(C[:, 1])
    r, u, vol = C[o, 1], Uf[o, 0], V[o]
    a = k * R
    dr = (R - a) / N
    g = K / NU                                   # G/mu = -(dp/dx)/mu
    ue = ref.velocity(r, U, g, R, k)
    # flow rate of the full annulus from the mesh volumes (2 pi / wedge angle copies, per Lx)
    Q = float((u * vol).sum() * (2 * np.pi / WEDGE) / LX)
    Qe = float(ref.flow_rate(U, g, R, k))
    # wall shear from the solver's flux, nu (u_P - u_wall)/(dr/2); force per unit length / rho
    F_rod = 2 * np.pi * a * NU * (u[0] - U) / (dr / 2)
    F_tube = 2 * np.pi * R * NU * (0 - u[-1]) / (dr / 2)       # fluid on tube: force on fluid is +, magnitude shown
    # (b) from the first interior face: r*du/dr is constant for G = 0, and with a pressure
    #     gradient it changes by K (r^2 - a^2)/(2 nu), which is added back exactly
    rf_a, rf_R = a + dr, R - dr
    F_rod_f = 2 * np.pi * NU * rf_a * (u[1] - u[0]) / dr + np.pi * K * (rf_a**2 - a**2)
    F_tube_f = 2 * np.pi * NU * rf_R * (u[-1] - u[-2]) / dr - np.pi * K * (R**2 - rf_R**2)
    F_rod_e = float(2 * np.pi * a * NU * ref.dudr(a, U, g, R, k))
    F_tube_e = float(2 * np.pi * R * NU * ref.dudr(R, U, g, R, k))
    row = dict(run=Path(case).name, N=N, k=k, K=K, dr=dr,
               L2_u=float(np.sqrt(np.sum((u - ue) ** 2 * vol) / vol.sum())) / U,
               Linf_u=float(np.abs(u - ue).max()) / U,
               Q=Q, Q_exact=Qe, F_rod_face=F_rod_f, F_tube_face=F_tube_f, F_rod=F_rod, F_rod_exact=F_rod_e, F_tube=F_tube, F_tube_exact=F_tube_e)
    row["Q_err"] = (Q - Qe) / max(abs(Qe), 1e-3 * U * np.pi * R**2) if abs(Qe) > 1e-12 else Q
    row["F_rod_relerr"] = F_rod / F_rod_e - 1
    row["F_tube_relerr"] = F_tube / F_tube_e - 1
    row["F_rod_face_relerr"] = F_rod_f / F_rod_e - 1
    row["F_tube_face_relerr"] = F_tube_f / F_tube_e - 1
    # force balance on the annulus of fluid per unit length: rod + tube + pressure = 0 (all / rho)
    row["force_balance"] = F_rod - F_tube + K * np.pi * (R**2 - a**2)   # sum should vanish up to O(dr^2) round
    return pd.DataFrame(dict(r=r, u=u, u_exact=ue)), row


def main(runs=ROOT / "cases/p31_annular_couette/runs", outdir=ROOT / "results/p31"):
    runs, outdir = Path(runs), Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    rows, profs = [], {}
    for case in sorted(runs.glob("N*_k*_K*")):
        p, row = analyse(case)
        p.to_csv(outdir / f"profile_{case.name}.csv", index=False, float_format="%.12e")
        profs[case.name] = (p, row)
        rows.append(row)
    allruns = pd.DataFrame(rows)
    allruns.to_csv(outdir / "runs.csv", index=False, float_format="%.6e")

    conv = allruns[(allruns.k == 0.5) & (allruns.K == 0)].sort_values("N").reset_index(drop=True)
    for col in ("L2_u", "Linf_u", "Q_err", "F_rod_relerr", "F_tube_relerr", "F_rod_face_relerr", "F_tube_face_relerr"):
        e = np.abs(conv[col].values)
        conv[f"p_{col}"] = np.r_[np.nan, np.log2(e[:-1] / e[1:])]
    conv.to_csv(outdir / "convergence.csv", index=False, float_format="%.6e")
    f = conv.iloc[-1]
    summary = dict(
        solver="pimpleFoam, axisymmetric 1-degree wedge, marched to steady state (OpenFOAM ESI v2412)",
        R_m=R, U_m_s=U, nu_m2_s=NU, grid_study=dict(k=0.5, K=0.0), finest_N=int(f.N),
        finest_L2_u_over_U=f.L2_u, finest_Linf_u_over_U=f.Linf_u, finest_Q_relerr=f.Q_err,
        finest_F_rod_wallflux_relerr=f.F_rod_relerr, finest_F_tube_wallflux_relerr=f.F_tube_relerr,
        finest_F_rod_facebalance_relerr=f.F_rod_face_relerr, finest_F_tube_facebalance_relerr=f.F_tube_face_relerr,
        observed_order_F_rod_facebalance_last=f.p_F_rod_face_relerr,
        observed_order_L2_u_last=f.p_L2_u, observed_order_F_rod_wallflux_last=f.p_F_rod_relerr,
        zero_flow_Q_max_abs=float(allruns[allruns.K < 0].Q.abs().max()),
        rod_force_per_length_over_rho_k05_G0=float(allruns[(allruns.k == 0.5) & (allruns.K == 0) & (allruns.N == 128)].F_rod.iloc[0]),
        rod_force_exact_k05_G0=-2 * np.pi * NU * U / np.log(2),
    )
    (outdir / "summary.json").write_text(json.dumps(summary, indent=2))
    plots(profs, allruns, conv, outdir)
    return allruns, conv, summary


def plots(profs, allruns, conv, outdir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    for (k, c) in ((0.1, "C0"), (0.5, "C1"), (0.9, "C2")):
        for K, ls, tag in ((0, "-", "G = 0 (Couette)"), (None, "--", "closed tube, Q = 0")):
            name = [n for n, (p, r) in profs.items() if r["N"] == 128 and r["k"] == k and ((r["K"] == 0) == (K == 0))][0]
            p, r = profs[name]
            rr = np.linspace(k * R, R, 400)
            g = r["K"] / NU
            ax[0].plot(ref.velocity(rr, U, g, R, k), rr, ls, color=c, lw=1.4, label=f"exact, k = {k}" if K == 0 else None)
            ax[0].plot(p.u[::6], p.r[::6], "o", color=c, ms=3, mfc="none")
    ax[0].plot([], [], "k--", lw=1.2, label="dashed: closed tube, net flow 0")
    ax[0].plot([], [], "ko", ms=3, mfc="none", label="pimpleFoam, N = 128")
    ax[0].set(xlabel="u [m/s]", ylabel="r [m]", title="Annular Couette flow, rod speed 1 m/s")
    ax[0].legend(fontsize=7); ax[0].grid(alpha=.3)
    for name in sorted(n for n in profs if n.endswith("_k0.5_K0") and not n.startswith("N0128_k0.5_K-")):
        p, r = profs[name]
        ax[1].plot(p.u - p.u_exact, p.r, lw=1, label=f"N = {r['N']}")
    ax[1].set(xlabel="u - u_exact [m/s]", ylabel="r [m]", title="Error, k = 0.5, G = 0"); ax[1].legend(fontsize=8); ax[1].grid(alpha=.3)
    fig.tight_layout(); fig.savefig(outdir / "profiles.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.5, 4.2))
    h = conv.dr.values / R
    for col, sty, lab in [("L2_u", "o-", r"$u$, $L_2$"), ("Linf_u", "s-", r"$u$, $L_\infty$"), ("Q_err", "^-", "flow rate"),
                          ("F_rod_relerr", "d--", "rod force, wall gradient"), ("F_rod_face_relerr", "v-", "rod force, interior-face balance")]:
        ax.loglog(h, np.abs(conv[col]), sty, label=lab)
    y0 = conv.L2_u.iloc[0]; ax.loglog(h, y0 * (h / h[0]) ** 2, "k:", lw=.8)
    ax.set(xlabel=r"$\Delta r / R$ [-]", ylabel="error", title="Grid convergence, $k$ = 0.5, $G$ = 0")
    ax.legend(fontsize=8); ax.grid(True, which="both", alpha=.3)
    fig.tight_layout(); fig.savefig(outdir / "convergence.png", dpi=150); plt.close(fig)


if __name__ == "__main__":
    allruns, conv, summary = main(*sys.argv[1:3])
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(allruns.drop(columns=["run", "dr"]).to_string(index=False, float_format=lambda v: f"{v:.3e}"))
        print(conv[["N"] + [c for c in conv if c.startswith("p_")]].to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print(json.dumps(summary, indent=2))
