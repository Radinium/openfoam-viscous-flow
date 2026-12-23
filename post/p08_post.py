"""P8 post-processing: developed channel flow in u, omega and psi; entrance region.

Usage: python post/p08_post.py [runs_dir] [out_dir]
  defaults: cases/p08_channel_vorticity/runs  results/p08
Writes convergence.csv, profiles_N####.csv, development_N####.csv,
summary.json, page_data.json and PNG plots.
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
import p08_channel as ref  # noqa: E402

# must match cases/p08_channel_vorticity/system/caseParams
D, L, U0, NU = 1.0, 20.0, 1.0, 0.02
X0, X1 = 12.0, 18.0     # "developed" window used for the comparison [m]


def latest_time(case):
    t = [d for d in Path(case).iterdir() if re.fullmatch(r"[0-9.eE+-]+", d.name) and d.name != "0"]
    return max(t, key=lambda d: float(d.name))


def patch_vectors(field_path, patch):
    txt = ofio._strip(Path(field_path).read_text())
    blk = txt[txt.index("boundaryField"):]
    seg = blk[re.search(rf"\b{patch}\s*\{{", blk).end():]
    m = re.search(r"value\s+nonuniform", seg)
    _, body, _ = ofio._list_body(seg, m.end())
    return np.array([list(map(float, s.split())) for s in ofio._vectors(body)])


def analyse(case):
    case = Path(case)
    t = latest_time(case)
    C, U, p = ofio.read_internal(t / "C"), ofio.read_internal(t / "U"), ofio.read_internal(t / "p")
    W = ofio.read_internal(t / "vorticity")[:, 2]
    x, y = C[:, 0], C[:, 1]
    nyc = len(np.unique(np.round(y, 10)))
    nxc = len(x) // nyc
    # blockMesh numbering: x fastest, then y
    X, Y = x.reshape(nyc, nxc), y.reshape(nyc, nxc)
    Ux, Uy, P, Wz = (a.reshape(nyc, nxc) for a in (U[:, 0], U[:, 1], p, W))
    win = (X[0] >= X0) & (X[0] <= X1)
    ue, we = ref.velocity(Y, D, U0), ref.vorticity(Y, D, U0)
    eu, ew = (Ux - ue)[:, win], (Wz - we)[:, win]
    ewall = np.r_[ew[0], ew[-1]]                 # wall-adjacent rows
    ein = ew[1:-1]                               # interior rows
    # stream function at points
    pts = ofio.read_points(case / "constant/polyMesh")
    psi = ofio.read_internal(t / "streamFunction")
    front = pts[:, 2] < 0.5
    px, py, ps = pts[front, 0], pts[front, 1], psi[front]
    # OpenFOAM's streamFunction: interior points are right (u = dpsi/dy,
    # psi = 0 on the lower wall), but the points on the upper wall carry -Q
    # instead of +Q (sign flipped there and on the inlet). Record that, and
    # compare on all points except the upper wall.
    top = py > D / 2 - 1e-9
    psi_upper_wall_of = float(ps[top & (px > X0) & (px < X1)].mean())
    psi_below_top_of = float(ps[(np.abs(py - (D / 2 - D / len(np.unique(np.round(C[:, 1], 10))))) < 1e-9) & (px > X0) & (px < X1)].mean())
    pw = (px >= X0) & (px <= X1) & ~top
    ps_ex = ref.stream_function(py, D, U0)
    eps = ps[pw] - ps_ex[pw]
    # pressure gradient in the window (cross-section mean, least squares)
    pm = P.mean(axis=0)
    dpdx = np.polyfit(X[0][win], pm[win], 1)[0]
    # wall shear along both walls (OpenFOAM returns minus the stress on the wall)
    Cl, _, _ = ofio.patch_geometry(case, "lowerWall")
    tl = -patch_vectors(t / "wallShearStress", "lowerWall")[:, 0]
    tu = -patch_vectors(t / "wallShearStress", "upperWall")[:, 0]
    o = np.argsort(Cl[:, 0])
    xw, tl = Cl[o, 0], tl[o]
    Cu, _, _ = ofio.patch_geometry(case, "upperWall")
    tu = tu[np.argsort(Cu[:, 0])]
    wwin = (xw >= X0) & (xw <= X1)
    # centreline velocity (ny even: mean of the two middle rows)
    uc = 0.5 * (Ux[nyc // 2 - 1] + Ux[nyc // 2])
    xe = np.interp(0.99 * 1.5 * U0, uc, X[0]) if uc.max() > 0.99 * 1.5 * U0 else np.nan
    row = dict(
        ny=nyc, nx=nxc, cells=nxc * nyc, dy=D / nyc,
        L2_u=float(np.sqrt(np.mean(eu**2))), Linf_u=float(np.abs(eu).max()),
        max_v_window=float(np.abs(Uy[:, win]).max()),
        L2_omega_interior=float(np.sqrt(np.mean(ein**2))), Linf_omega_interior=float(np.abs(ein).max()),
        Linf_omega_wallcell=float(np.abs(ewall).max()),
        L2_psi=float(np.sqrt(np.mean(eps**2))), Linf_psi=float(np.abs(eps).max()),
        psi_upper_wall_openfoam=psi_upper_wall_of, psi_last_interior_row=psi_below_top_of,
        dpdx=float(dpdx), dpdx_exact=ref.pressure_gradient(D, U0, NU),
        tau_w_lower=float(tl[wwin].mean()), tau_w_upper=float(tu[wwin].mean()), tau_w_exact=ref.wall_shear(D, U0, NU),
        uc_end=float(uc[-1]), x_e99=float(xe),
    )
    row["err_dpdx_rel"] = row["dpdx"] / row["dpdx_exact"] - 1
    row["err_tau_w_rel"] = row["tau_w_lower"] / row["tau_w_exact"] - 1
    i = np.argmin(np.abs(X[0] - 15.0))
    prof = pd.DataFrame(dict(y=Y[:, i], u=Ux[:, i], omega=Wz[:, i], u_exact=ue[:, i], omega_exact=we[:, i]))
    psp = (np.abs(px - X[0][i]) == np.abs(px - X[0][i]).min()) & ~top
    psi_prof = pd.DataFrame(dict(y=py[psp], psi=ps[psp])).sort_values("y")
    dev = pd.DataFrame(dict(x=X[0], uc=uc, p_mean=pm, tau_lower=np.interp(X[0], xw, tl), omega_wall=np.interp(X[0], xw, tl) / NU))
    fields = dict(x=X[0], y=Y[:, 0], u=Ux, v=Uy, omega=Wz, p=P)
    return row, prof, psi_prof, dev, fields


def main(runs=ROOT / "cases/p08_channel_vorticity/runs", outdir=ROOT / "results/p08"):
    runs, outdir = Path(runs), Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    rows, profs, psis, devs, flds = [], {}, {}, {}, {}
    for case in sorted(runs.glob("N*")):
        row, prof, psp, dev, f = analyse(case)
        N = row["ny"]
        prof.to_csv(outdir / f"profiles_N{N:04d}.csv", index=False, float_format="%.10e")
        dev.to_csv(outdir / f"development_N{N:04d}.csv", index=False, float_format="%.8e")
        rows.append(row); profs[N] = prof; psis[N] = psp; devs[N] = dev; flds[N] = f
    conv = pd.DataFrame(rows).sort_values("ny").reset_index(drop=True)
    for col in ("L2_u", "Linf_u", "L2_omega_interior", "Linf_omega_interior", "Linf_omega_wallcell", "L2_psi", "Linf_psi", "err_dpdx_rel", "err_tau_w_rel"):
        v = np.abs(conv[col].values)
        conv[f"p_{col}"] = np.r_[np.nan, np.log2(v[:-1] / v[1:])]
    conv.to_csv(outdir / "convergence.csv", index=False, float_format="%.6e")
    fine = conv.iloc[-1]
    xe = conv.x_e99.values
    summary = dict(
        solver="simpleFoam, SIMPLEC (OpenFOAM ESI v2412)",
        D_m=D, L_m=L, U0_m_s=U0, nu_m2_s=NU, Re_D=U0 * D / NU,
        window_x_m=[X0, X1], finest_ny=int(fine.ny),
        finest_L2_u_m_s=fine.L2_u, finest_Linf_u_m_s=fine.Linf_u, order_L2_u_last=fine.p_L2_u,
        finest_L2_omega_interior_1_s=fine.L2_omega_interior, order_L2_omega_interior_last=fine.p_L2_omega_interior,
        finest_Linf_omega_wallcell_1_s=fine.Linf_omega_wallcell, order_omega_wallcell_last=fine.p_Linf_omega_wallcell,
        finest_Linf_psi_m2_s=fine.Linf_psi, order_Linf_psi_last=fine.p_Linf_psi,
        finest_err_dpdx_rel=fine.err_dpdx_rel, finest_err_tau_w_rel=fine.err_tau_w_rel,
        x_e99_by_mesh=dict(zip(map(int, conv.ny), map(float, xe))),
        x_e99_richardson=float(xe[-1] + (xe[-1] - xe[-2]) / 3),
    )
    (outdir / "summary.json").write_text(json.dumps(summary, indent=2))
    page_data(conv, profs, psis, devs, flds, summary, outdir)
    plots(conv, profs, psis, devs, outdir)
    return conv, summary


def page_data(conv, profs, psis, devs, flds, summary, outdir):
    r = lambda a, n=6: [float(f"{v:.{n}g}") for v in np.ravel(a)]
    Nf = 40 if 40 in flds else max(flds)
    f = flds[Nf]
    step = max(1, len(f["x"]) // 100)
    fx = f["x"][::step]
    d = dict(
        params=dict(D=D, L=L, U0=U0, nu=NU), summary=summary,
        conv={c: r(conv[c]) for c in conv.columns if not c.startswith("p_")},
        profiles={str(N): dict(y=r(p.y), u=r(p.u, 9), omega=r(p.omega, 9), psi_y=r(psis[N].y), psi=r(psis[N].psi, 9)) for N, p in profs.items()},
        dev={str(N): dict(x=r(dv.x[::max(1, len(dv) // 200)]), uc=r(dv.uc[::max(1, len(dv) // 200)], 7),
                          tau=r(dv.tau_lower[::max(1, len(dv) // 200)], 7), p=r(dv.p_mean[::max(1, len(dv) // 200)], 7)) for N, dv in devs.items()},
        field=dict(ny=Nf, x=r(fx), y=r(f["y"]), u=r(f["u"][:, ::step], 4), v=r(f["v"][:, ::step], 4),
                   omega=r(f["omega"][:, ::step], 4), p=r(f["p"][:, ::step], 4)),
    )
    (outdir / "page_data.json").write_text(json.dumps(d, separators=(",", ":")))


def plots(conv, profs, psis, devs, outdir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    yy = np.linspace(-D / 2, D / 2, 201)
    Ns = sorted(profs)
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    ax[0].plot(ref.velocity(yy, D, U0), yy, "k", label="exact")
    ax[1].plot(ref.vorticity(yy, D, U0), yy, "k", label="exact")
    ax[2].plot(ref.stream_function(yy, D, U0), yy, "k", label="exact")
    for N, m in ((Ns[0], "o"), (Ns[-1], ".")):
        ax[0].plot(profs[N].u, profs[N].y, m, ms=4, label=f"n_y={N}")
        ax[1].plot(profs[N].omega, profs[N].y, m, ms=4, label=f"n_y={N}")
        ax[2].plot(psis[N].psi, psis[N].y, m, ms=4, label=f"n_y={N}")
    for a, xl, t in zip(ax, ("u [m/s]", r"$\omega_z$ [1/s]", r"$\psi$ [m$^2$/s]"), ("velocity", "vorticity", "stream function")):
        a.set(xlabel=xl, ylabel="y [m]", title=f"{t} at x = 15 m"); a.legend(fontsize=8); a.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(outdir / "profiles.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    for N in Ns:
        ax[0].plot(devs[N].x, devs[N].uc, label=f"n_y={N}")
        ax[1].semilogy(devs[N].x, devs[N].omega_wall, label=f"n_y={N}")
    ax[0].axhline(1.5 * U0, color="k", ls=":"); ax[0].set(xlabel="x [m]", ylabel="u_c [m/s]", title="centreline velocity", xlim=(0, 8))
    ax[1].axhline(ref.wall_shear(D, U0, NU) / NU, color="k", ls=":")
    ax[1].set(xlabel="x [m]", ylabel=r"wall vorticity $|\omega_w|$ [1/s]", title="vorticity generated at the wall", xlim=(0, 8))
    for a in ax: a.legend(fontsize=8); a.grid(alpha=.3, which="both")
    fig.tight_layout(); fig.savefig(outdir / "development.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 4.5))
    h = 1 / conv.ny.values
    for col, sty, lab in (("L2_u", "o-", "u, L2 [m/s]"), ("L2_omega_interior", "s-", "omega interior, L2 [1/s]"),
                          ("Linf_omega_wallcell", "^--", "omega wall cells, max [1/s]"), ("Linf_psi", "d-", "psi, max [m^2/s]")):
        ax.loglog(h, np.abs(conv[col]), sty, label=lab)
    for order, y0 in ((1, conv.Linf_omega_wallcell.iloc[0]), (2, conv.L2_u.iloc[0])):
        ax.loglog(h, y0 * (h / h[0]) ** order, "k:", lw=.8)
        ax.text(h[-1], y0 * (h[-1] / h[0]) ** order, f" slope {order}", fontsize=8)
    ax.set(xlabel="dy/D = 1/n_y", ylabel="error", title="Grid convergence (x = 12-18 m)")
    ax.legend(fontsize=8); ax.grid(True, which="both", alpha=.3)
    fig.tight_layout(); fig.savefig(outdir / "convergence.png", dpi=150); plt.close(fig)


if __name__ == "__main__":
    conv, summary = main(*sys.argv[1:3])
    with pd.option_context("display.width", 250, "display.max_columns", 40):
        print(conv.T.to_string(float_format=lambda v: f"{v:.4e}"))
    print(json.dumps(summary, indent=2))
