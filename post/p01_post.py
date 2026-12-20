"""P1 post-processing: surface Cp, loads and grid convergence.

Usage: python post/p01_post.py [runs_dir] [out_dir]
  defaults: cases/p01_cylinder/runs  results/p01
Writes cp_N####.csv, convergence.csv, summary.json and PNG plots.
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
from p01_cylinder import cp_surface, velocity  # noqa: E402

A, UINF = 0.5, 1.0          # must match cases/p01_cylinder/system/caseParams
D, SPAN = 2 * A, 1.0        # diameter [m], mesh depth [m]


def analyse(case):
    case = Path(case)
    Cf, Sf, own = ofio.patch_geometry(case, "cylinder")
    Phi = ofio.read_internal(case / "0/Phi")
    U = ofio.read_internal(case / "0/U")
    p = ofio.read_internal(case / "0/p")

    theta = np.mod(np.arctan2(Cf[:, 1], Cf[:, 0]), 2 * np.pi)
    order = np.argsort(theta)
    theta, Sf, own = theta[order], Sf[order], own[order]

    # (A) from the velocity potential. U = -grad(Phi) in this set-up, so the
    # true potential is -Phi. zeroGradient => wall value = owner-cell value.
    phi_w = -Phi[own]
    th_p, th_m = np.roll(theta, -1), np.roll(theta, 1)
    th_p[-1] += 2 * np.pi; th_m[0] -= 2 * np.pi
    ut = (np.roll(phi_w, -1) - np.roll(phi_w, 1)) / (A * (th_p - th_m))
    cp_phi = 1.0 - ut**2 / UINF**2
    # (B) naive: speed of the owner cell (= slip-wall face value)
    cp_u = 1.0 - np.sum(U[own, :2] ** 2, axis=1) / UINF**2
    # (C) potentialFoam -writep approximate Euler pressure (zeroGradient wall)
    cp_p = p[own] / (0.5 * UINF**2)

    cp_ex = cp_surface(theta)
    out = dict(theta=theta, cp_exact=cp_ex, cp_phi=cp_phi, cp_u=cp_u, cp_p=cp_p)

    # loads per unit span, F = sum(p_f S_f) with S_f pointing into the body
    loads = {}
    for k in ("cp_exact", "cp_phi", "cp_u", "cp_p"):
        F = (out[k][:, None] * Sf[:, :2]).sum(axis=0) / (D * SPAN)
        loads[k] = dict(Cd=float(F[0]), Cl=float(F[1]))

    # volume-weighted velocity error over the whole field
    C = ofio.read_internal(case / "0/C"); V = ofio.read_internal(case / "0/V")
    ue, ve = velocity(C[:, 0], C[:, 1], A, UINF)
    eU = np.hypot(U[:, 0] - ue, U[:, 1] - ve)
    field = dict(L2_U=float(np.sqrt((V * eU**2).sum() / V.sum())),
                 Linf_U=float(eU.max()))
    return pd.DataFrame(out), loads, field, len(Phi)


def main(runs=ROOT / "cases/p01_cylinder/runs", outdir=ROOT / "results/p01"):
    runs, outdir = Path(runs), Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    rows, profiles = [], {}
    for case in sorted(runs.glob("N*")):
        df, loads, field, ncells = analyse(case)
        N = len(df)
        df.assign(theta_deg=np.degrees(df.theta)).to_csv(
            outdir / f"cp_{case.name}.csv", index=False, float_format="%.10e")
        profiles[N] = df
        row = dict(N_theta=N, cells=ncells, h_over_a=2 * np.pi / N)
        for k in ("cp_phi", "cp_u", "cp_p"):
            e = df[k] - df.cp_exact
            row[f"L2_{k}"] = float(np.sqrt(np.mean(e**2)))
            row[f"Linf_{k}"] = float(np.abs(e).max())
            row[f"Cd_{k}"] = loads[k]["Cd"]
            row[f"Cl_{k}"] = loads[k]["Cl"]
        row["Cd_exact_on_mesh"] = loads["cp_exact"]["Cd"]
        row.update(field)
        rows.append(row)
    conv = pd.DataFrame(rows).sort_values("N_theta").reset_index(drop=True)
    for col in [c for c in conv if c.startswith(("L2_", "Linf_"))]:
        conv[f"p_{col}"] = np.r_[np.nan, np.log2(conv[col].values[:-1] / conv[col].values[1:])]
    conv.to_csv(outdir / "convergence.csv", index=False, float_format="%.6e")

    fine = conv.iloc[-1]
    summary = dict(
        solver="potentialFoam (OpenFOAM ESI v2412)",
        a_m=A, Uinf_m_s=UINF, R_over_a=20,
        finest_N_theta=int(fine.N_theta),
        finest_L2_cp=fine.L2_cp_phi, finest_Linf_cp=fine.Linf_cp_phi,
        finest_Cd=fine.Cd_cp_phi, finest_Cl=fine.Cl_cp_phi,
        observed_order_L2_cp_last=fine.p_L2_cp_phi,
        observed_order_L2_U_field_last=fine.p_L2_U,
    )
    (outdir / "summary.json").write_text(json.dumps(summary, indent=2))
    plots(profiles, conv, outdir)
    return conv, summary


def plots(profiles, conv, outdir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    Ns = sorted(profiles)
    th = np.linspace(0, 2 * np.pi, 721)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(np.degrees(th), cp_surface(th), "k-", lw=1.5, label=r"exact $1-4\sin^2\theta$")
    for N, m in zip((Ns[0], Ns[-1]), ("o", ".")):
        d = profiles[N]
        ax[0].plot(np.degrees(d.theta), d.cp_phi, m, ms=3, label=f"potentialFoam, N={N}")
    ax[0].set(xlabel=r"$\theta$ [deg] (from +x, rear stagnation at 0)", ylabel=r"$C_p$ [-]",
              xlim=(0, 360), title="Surface pressure coefficient")
    ax[0].legend(fontsize=8)
    for N in Ns:
        d = profiles[N]
        ax[1].plot(np.degrees(d.theta), d.cp_phi - d.cp_exact, lw=1, label=f"N={N}")
    ax[1].set(xlabel=r"$\theta$ [deg]", ylabel=r"$C_p - C_{p,\mathrm{exact}}$ [-]",
              xlim=(0, 360), title="Cp error")
    ax[1].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(outdir / "cp_overlay.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.5, 4.2))
    h = conv.h_over_a.values
    series = [("L2_cp_phi", "o-", r"$C_p$ from $\Phi$, $L_2$"),
              ("Linf_cp_phi", "s-", r"$C_p$ from $\Phi$, $L_\infty$"),
              ("L2_cp_u", "^--", r"$C_p$ from wall-cell $U$, $L_2$"),
              ("L2_U", "d-", r"field $|U-U_{ex}|$, $L_2$")]
    for col, sty, lab in series:
        ax.loglog(h, conv[col], sty, label=lab)
    for order, y0 in ((1, conv.L2_cp_u.iloc[0]), (2, conv.L2_cp_phi.iloc[0])):
        ax.loglog(h, y0 * (h / h[0]) ** order, "k:", lw=0.8)
        ax.text(h[-1], y0 * (h[-1] / h[0]) ** order, f" slope {order}", fontsize=8, va="center")
    ax.set(xlabel=r"$h/a = 2\pi/N_\theta$ [-]", ylabel="error [-]", title="Grid convergence")
    ax.legend(fontsize=8); ax.grid(True, which="both", alpha=0.3)
    fig.tight_layout(); fig.savefig(outdir / "convergence.png", dpi=150); plt.close(fig)


if __name__ == "__main__":
    conv, summary = main(*sys.argv[1:3])
    cols = ["N_theta", "cells", "L2_cp_phi", "p_L2_cp_phi", "Linf_cp_phi", "p_Linf_cp_phi",
            "L2_cp_u", "p_L2_cp_u", "L2_cp_p", "p_L2_cp_p", "Cd_cp_phi", "Cl_cp_phi",
            "Cd_cp_p", "L2_U", "p_L2_U", "Cd_exact_on_mesh"]
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(conv[cols].to_string(index=False, float_format=lambda v: f"{v:.3e}"))
    print(json.dumps(summary, indent=2))
