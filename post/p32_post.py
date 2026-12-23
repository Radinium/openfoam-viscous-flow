"""P32 post-processing: triangle-duct velocity, flow rate, wall shear, friction factor, grid study.

Usage: python post/p32_post.py [runs_dir] [out_dir]
  defaults: cases/p32_triangle_duct/runs  results/p32
Writes field_N###.csv (cell data), wall_N###.csv, convergence.csv, summary.json, PNGs.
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
import p32_triangle_duct as ref  # noqa: E402

A_SIDE, NU, K = 1.0, 0.01, 0.36   # must match cases/p32_triangle_duct/system/caseParams
LZ = 0.1                          # mesh depth [m] (blockMeshDict)
G_MU = K / NU


def latest_time(case):
    times = [d for d in Path(case).iterdir() if d.is_dir() and re.fullmatch(r"[0-9.eE+-]+", d.name) and d.name != "0"]
    return max(times, key=lambda d: float(d.name))


def analyse(case):
    t = latest_time(case)
    C, T, V = ofio.read_internal(t / "C"), ofio.read_internal(t / "T"), ofio.read_internal(t / "V")
    N = int(re.search(r"^N\s+(\d+);", (Path(case) / "system/caseParams").read_text(), re.M).group(1))
    grad = "gauss" if case.name.endswith("_gauss") else "leastSquares"
    ue = ref.velocity(C[:, 0], C[:, 1], A_SIDE, G_MU)
    um = ref.u_max(A_SIDE, G_MU)
    area = ref.area(A_SIDE)
    # flow rate and global errors
    Q = float((T * V).sum() / LZ)
    Qe = float(ref.flow_rate(A_SIDE, G_MU))
    L2 = float(np.sqrt(np.sum((T - ue) ** 2 * V) / V.sum())) / um
    Linf = float(np.abs(T - ue).max()) / um
    # error away from the centroid, where three blocks meet in an irregular (valence-3) vertex
    far = np.hypot(C[:, 0], C[:, 1]) > 0.25 * A_SIDE
    near = ~far
    L2_far = float(np.sqrt(np.sum((T - ue)[far] ** 2 * V[far]) / V[far].sum())) / um
    L2_near = float(np.sqrt(np.sum((T - ue)[near] ** 2 * V[near]) / V[near].sum())) / um
    # wall shear from the solver's wall flux, tau/rho = nu u_P / d_n (d_n = normal distance of the cell centre)
    Cf, Sf, own = ofio.patch_geometry(case, "wall")
    mag = np.linalg.norm(Sf, axis=1)
    n = Sf / mag[:, None]
    dn = np.abs(np.einsum("ij,ij->i", C[own] - Cf, n))
    tau = NU * T[own] / dn
    d = np.sort(np.array(ref.distances(Cf[:, 0], Cf[:, 1], A_SIDE)), axis=0)
    tau_e = K / ref.height(A_SIDE) * d[1] * d[2]      # (K/h) d_j d_k, the wall distance d[0] ~ 0
    F = float((tau * mag).sum() / LZ)                  # total wall force per unit length / rho
    Fe = K * area                                      # force balance: perimeter integral of tau = K A
    Ub = Q / area
    fRe = 8 * (K * area / (3 * A_SIDE)) * (4 * area / (3 * A_SIDE)) / (NU * Ub)
    row = dict(grad=grad, N=N, cells=len(T), h=float(np.sqrt(area / len(T))), L2_u=L2, Linf_u=Linf, L2_u_far=L2_far, L2_u_centre=L2_near,
               Q=Q, Q_exact=Qe, Q_relerr=Q / Qe - 1,
               L2_tau=float(np.sqrt(np.sum((tau - tau_e) ** 2 * mag) / mag.sum())) / float(tau_e.max()),
               F=F, F_exact=Fe, F_relerr=F / Fe - 1, fRe=fRe, fRe_exact=ref.friction_Re(A_SIDE),
               tau_max=float(tau.max()), tau_max_exact=float(tau_e.max()),
               max_nonorth_note="see checkMesh log")
    cell = pd.DataFrame(dict(x=C[:, 0], y=C[:, 1], u=T, u_exact=ue))
    s = np.arctan2(Cf[:, 1], Cf[:, 0])
    wall = pd.DataFrame(dict(x=Cf[:, 0], y=Cf[:, 1], tau=tau, tau_exact=tau_e, angle_deg=np.degrees(s)))
    return cell, wall, row


def main(runs=ROOT / "cases/p32_triangle_duct/runs", outdir=ROOT / "results/p32"):
    runs, outdir = Path(runs), Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    rows, data = [], {}
    for case in sorted(runs.glob("N*")):
        cell, wall, row = analyse(case)
        data[(row["grad"], row["N"])] = (cell, wall)
        tag = f"N{row['N']:03d}" + ("_gauss" if row["grad"] == "gauss" else "")
        if row["N"] <= 32 and row["grad"] == "leastSquares":   # keep the repository small
            cell.to_csv(outdir / f"field_{tag}.csv", index=False, float_format="%.8e")
        if row["grad"] == "leastSquares":
            wall.to_csv(outdir / f"wall_{tag}.csv", index=False, float_format="%.8e")
        rows.append(row)
    allc = pd.DataFrame(rows).drop(columns="max_nonorth_note").sort_values(["grad", "N"]).reset_index(drop=True)
    cols = ("L2_u", "Linf_u", "L2_u_far", "L2_u_centre", "Q_relerr", "L2_tau", "F_relerr")
    out = []
    for g, d in allc.groupby("grad", sort=False):
        d = d.sort_values("N").reset_index(drop=True)
        for col in cols:
            e = np.abs(d[col].values)
            d[f"p_{col}"] = np.r_[np.nan, np.log2(e[:-1] / e[1:])]
        out.append(d)
    allc = pd.concat(out, ignore_index=True)
    allc.to_csv(outdir / "convergence.csv", index=False, float_format="%.6e")
    conv = allc[allc.grad == "leastSquares"].reset_index(drop=True)
    gconv = allc[allc.grad == "gauss"].reset_index(drop=True)
    f, g = conv.iloc[-1], gconv.iloc[-1]
    summary = dict(
        solver="laplacianFoam, steady (OpenFOAM ESI v2412); u = T, source K = -(1/rho) dp/dx; gradSchemes leastSquares",
        a_m=A_SIDE, nu_m2_s=NU, K_m_s2=K, u_max_exact_m_s=float(ref.u_max(A_SIDE, G_MU)),
        finest_N=int(f.N), finest_cells=int(f.cells),
        finest_L2_u_over_umax=f.L2_u, finest_Linf_u_over_umax=f.Linf_u, finest_Q_relerr=f.Q_relerr,
        finest_L2_tau=f.L2_tau, finest_force_balance_relerr=f.F_relerr, finest_fRe=f.fRe, fRe_exact=f.fRe_exact,
        observed_order_L2_u_last=f.p_L2_u, observed_order_Linf_u_last=f.p_Linf_u,
        observed_order_Q_last=f.p_Q_relerr, observed_order_tau_last=f.p_L2_tau,
        gauss_linear_gradient=dict(finest_L2_u=g.L2_u, finest_Linf_u=g.Linf_u, observed_order_L2_u_last=g.p_L2_u,
                                   observed_order_Linf_u_last=g.p_Linf_u, observed_order_L2_u_far_last=g.p_L2_u_far,
                                   observed_order_L2_u_centre_last=g.p_L2_u_centre),
    )
    (outdir / "summary.json").write_text(json.dumps(summary, indent=2))
    plots(data, conv, gconv, outdir)
    return allc, summary


def plots(data, conv, gconv, outdir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.tri import Triangulation

    Nmid = 16
    cell, wall = data[("leastSquares", Nmid)]
    fig, ax = plt.subplots(1, 3, figsize=(14, 4.2))
    tri = Triangulation(cell.x, cell.y)
    # drop the triangles that span outside the duct (convex, so only sliver triangles on the walls)
    cs = ax[0].tricontourf(tri, cell.u, levels=20, cmap="viridis")
    fig.colorbar(cs, ax=ax[0], label="u [m/s]"); ax[0].set(aspect="equal", title=f"u, N = {Nmid} per block edge", xlabel="x [m]", ylabel="y [m]")
    V = ref.vertices(A_SIDE); ax[0].plot(*np.r_[V, V[:1]].T, "k-", lw=1)
    sc = ax[1].scatter(cell.x, cell.y, c=(cell.u - cell.u_exact) / ref.u_max(A_SIDE, G_MU), s=6, cmap="RdBu_r")
    fig.colorbar(sc, ax=ax[1], label="(u - u_exact)/u_max [-]"); ax[1].set(aspect="equal", title="error", xlabel="x [m]")
    Nf = conv.N.max(); w = data[("leastSquares", Nf)][1]
    side = w[np.abs(w.y - (-A_SIDE / (2 * np.sqrt(3)))) < 1e-9].sort_values("x")     # bottom side (y = -r_i)
    ax[2].plot(side.x, side.tau_exact, "k-", lw=1.6, label="exact")
    ax[2].plot(side.x, side.tau, ".", ms=3, label=f"laplacianFoam, N = {Nf}")
    ax[2].set(xlabel="x along the bottom side [m]", ylabel=r"$\tau_w/\rho$ [m$^2$/s$^2$]", title="wall shear on one side")
    ax[2].legend(fontsize=8); ax[2].grid(alpha=.3)
    fig.tight_layout(); fig.savefig(outdir / "fields.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.5, 4.2))
    h = conv.h.values / A_SIDE
    for col, sty, lab in [("L2_u", "o-", r"$u$, $L_2$"), ("Linf_u", "s-", r"$u$, $L_\infty$"), ("L2_u_far", "o--", r"$u$, $L_2$, $r > a/4$"), ("Q_relerr", "^-", "flow rate"),
                          ("L2_tau", "d-", r"$\tau_w$, $L_2$"), ("F_relerr", "v-", "wall-force balance")]:
        ax.loglog(h, np.abs(conv[col]), sty, label=lab)
    ax.loglog(gconv.h / A_SIDE, gconv.Linf_u, "x:", color="gray", label=r"$u$, $L_\infty$, Gauss-linear gradient")
    y0 = conv.L2_u.iloc[0]; ax.loglog(h, y0 * (h / h[0]) ** 2, "k:", lw=.8); ax.text(h[-1], y0 * (h[-1] / h[0]) ** 2, " slope 2", fontsize=8)
    ax.set(xlabel=r"$h/a = \sqrt{A/n_{cells}}/a$ [-]", ylabel="error [-]", title="Grid convergence")
    ax.legend(fontsize=8); ax.grid(True, which="both", alpha=.3)
    fig.tight_layout(); fig.savefig(outdir / "convergence.png", dpi=150); plt.close(fig)


if __name__ == "__main__":
    conv, summary = main(*sys.argv[1:3])
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(conv.to_string(index=False, float_format=lambda v: f"{v:.4e}"))
    print(json.dumps(summary, indent=2))
