"""P36 post-processing: rotating disk, F/G/H profiles, wall gradients, torque.

Usage: python post/p36_post.py [runs_dir] [out_dir]
  defaults: cases/p36_rotating_disk/runs  results/p36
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
from p36_rotating_disk import ZETA_TOP, case_profiles, constants, solve, torque_one_side  # noqa: E402

R, Z, OMEGA, NU = 0.1, 0.12, 1.0, 1e-4        # must match the case
L = np.sqrt(NU / OMEGA)                       # length scale [m]
WEDGE = np.radians(5.0)


def latest(case):
    t = [d for d in case.iterdir() if d.is_dir() and re.fullmatch(r"[0-9.eE+-]+", d.name)]
    return max(t, key=lambda d: float(d.name))


def analyse(case):
    case = Path(case); t = latest(case)
    U = ofio.read_internal(t / "U"); p = ofio.read_internal(t / "p")
    C = ofio.read_internal(t / "C"); V = ofio.read_internal(t / "V")
    r, z = np.hypot(C[:, 0], C[:, 1]), C[:, 2]
    er = np.c_[C[:, 0] / r, C[:, 1] / r]; et = np.c_[-C[:, 1] / r, C[:, 0] / r]
    ur = (U[:, :2] * er).sum(1); ut = (U[:, :2] * et).sum(1); uz = U[:, 2]
    zeta = z / L
    F, G, H = ur / (r * OMEGA), ut / (r * OMEGA), uz / np.sqrt(NU * OMEGA)
    Fe, Ge, He, Pie = case_profiles(zeta)
    Pi = p / (NU * OMEGA)
    w = V / V.sum()
    out = {}
    # errors in velocity units scaled by Omega R (radial, swirl) and sqrt(nu Omega)
    # (axial): F = u_r/(r Omega) itself would amplify the O(h) error of the
    # degenerate prism cells on the axis by 1/r
    for k, a, b, sc in (("F", ur, r * OMEGA * Fe, OMEGA * R), ("G", ut, r * OMEGA * Ge, OMEGA * R),
                        ("H", uz, np.sqrt(NU * OMEGA) * He, np.sqrt(NU * OMEGA)), ("Pi", Pi, Pie, 1.0)):
        e = (a - b) / sc
        out[f"L2_{k}"] = float(np.sqrt((w * e**2).sum())); out[f"Linf_{k}"] = float(np.abs(e).max())
        far = (r > R / 4) & (r < 0.9 * R)     # away from the axis and the outer patch
        out[f"L2far_{k}"] = float(np.sqrt((w[far] * e[far] ** 2).sum() / w[far].sum()))
    # wall gradients: quadratic through wall value and the first two cells of each column
    col = np.round(r / R * 1e6).astype(np.int64)
    cols = np.unique(col)
    Cd, Sd, own = ofio.patch_geometry(case, "disk")
    rd = np.hypot(Cd[:, 0], Cd[:, 1]); Ad = np.linalg.norm(Sd, axis=1)
    dFdz, dGdz, tau_t = [], [], []
    for k, rf in zip(cols, sorted(rd)):
        m = np.where(col == k)[0]
        m = m[np.argsort(z[m])][:2]
        zz = np.r_[0.0, z[m]]
        fr = np.r_[0.0, ur[m] / r[m]]         # u_r / r      -> Omega F
        gt = np.r_[OMEGA, ut[m] / r[m]]       # u_theta / r  -> Omega G
        dFdz.append(np.polyval(np.polyder(np.polyfit(zz, fr, 2)), 0.0) * L / OMEGA)
        dGdz.append(np.polyval(np.polyder(np.polyfit(zz, gt, 2)), 0.0) * L / OMEGA)
    dFdz, dGdz = np.array(dFdz), np.array(dGdz)
    rr = np.sort(rd); Aw = Ad[np.argsort(rd)]
    # drive torque on the disk face of radius R (whole circle): -sum r tau A
    tau = NU * rr * OMEGA * dGdz / L
    M = -(rr * tau * Aw).sum() * 2 * np.pi / WEDGE
    # the same sum with the exact wall shear: the torque the exact flow exerts on
    # this mesh's (faceted) disk; compare M with it so only the solver error is left
    Gp0 = case_constants()["Gp0"]
    M_mesh = -(rr * (NU * rr * OMEGA * Gp0 / L) * Aw).sum() * 2 * np.pi / WEDGE
    out.update(Fp0=float(np.average(dFdz, weights=rr**3 * Aw)),
               Gp0=float(np.average(dGdz, weights=rr**3 * Aw)),
               torque=float(M), torque_exact_on_mesh=float(M_mesh), Hinf=float(H[zeta == zeta.max()].mean()),
               zeta_top_cell=float(zeta.max()))
    # profile along the mid-radius column
    k = cols[np.argmin(np.abs(cols / 1e6 - 0.5))]
    m = np.where(col == k)[0]; m = m[np.argsort(z[m])]
    prof = pd.DataFrame(dict(zeta=zeta[m], F=F[m], G=G[m], H=H[m], Pi=Pi[m],
                             F_exact=Fe[m], G_exact=Ge[m], H_exact=He[m], Pi_exact=Pie[m]))
    return prof, out, len(U)


def case_constants():
    """F'(0), G'(0), H(top) of the truncated problem the case solves (F = G = 0 at zeta = 12)."""
    s = solve(ZETA_TOP)
    _, Fp, _, Gp, _ = s.sol(0.0)
    return dict(Fp0=float(Fp), Gp0=float(Gp), Htop=float(s.sol(ZETA_TOP)[4]))


def main(runs=ROOT / "cases/p36_rotating_disk/runs", outdir=ROOT / "results/p36"):
    runs, outdir = Path(runs), Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    ex = case_constants(); book = constants()
    M_ex = torque_one_side(R, OMEGA, NU) * ex["Gp0"] / book["Gp0"]
    rows, profs = [], {}
    for case in sorted(runs.glob("nr*")):
        if "End" not in (case / "log.simpleFoam").read_text()[-200:]:
            print("skipping unfinished run", case); continue
        prof, out, nc = analyse(case)
        nr = int(case.name[2:])
        prof.to_csv(outdir / f"profile_{case.name}.csv", index=False, float_format="%.10e")
        profs[nr] = prof
        rows.append(dict(nr=nr, nz=3 * nr, cells=nc, h_rel=1 / nr, **out,
                         err_Fp0=out["Fp0"] - ex["Fp0"], err_Gp0=out["Gp0"] - ex["Gp0"],
                         err_Hinf=out["Hinf"] - float(case_profiles(out["zeta_top_cell"])[2]), err_torque=out["torque"] / out["torque_exact_on_mesh"] - 1))
    conv = pd.DataFrame(rows).sort_values("nr").reset_index(drop=True)
    for c in [c for c in conv if c.startswith(("L2_", "L2far_", "Linf_", "err_"))]:
        v = conv[c].abs().values
        conv[f"p_{c}"] = np.r_[np.nan, np.log2(v[:-1] / v[1:])]
    # the wall fits are first order (O(h^2) cell values / O(h) spacing): Richardson on mesh pairs
    for k in ("Fp0", "Gp0"):
        v = conv[k].values
        conv[f"{k}_rich"] = np.r_[np.nan, 2 * v[1:] - v[:-1]]
        conv[f"err_{k}_rich"] = conv[f"{k}_rich"] - ex[k]
    conv.to_csv(outdir / "convergence.csv", index=False, float_format="%.6e")
    f = conv.iloc[-1]
    summary = dict(solver="simpleFoam, laminar, 5-deg wedge (OpenFOAM ESI v2412)",
                   R_m=R, Z_m=Z, Omega_rad_s=OMEGA, nu_m2_s=NU, Re=OMEGA * R**2 / NU,
                   exact_truncated=dict(ex, torque_N_m_per_rho=M_ex),
                   exact_infinite_domain=dict(book, torque_N_m_per_rho=torque_one_side(R, OMEGA, NU)),
                   finest=dict(nr=int(f.nr), nz=int(f.nz), cells=int(f.cells),
                               Fp0=f.Fp0, Gp0=f.Gp0, Hinf_top_cell=f.Hinf,
                               torque_rel_err=f.err_torque,
                               L2far_F=f.L2far_F, L2far_G=f.L2far_G, order_L2far_G=f.p_L2far_G,
                               L2_F=f.L2_F, L2_G=f.L2_G, L2_H=f.L2_H,
                               order_L2_F=f.p_L2_F, order_L2_G=f.p_L2_G, order_L2_H=f.p_L2_H,
                               order_Gp0=f.p_err_Gp0, order_Fp0=f.p_err_Fp0,
                               Fp0_richardson=f.Fp0_rich, Gp0_richardson=f.Gp0_rich,
                               L2far_H=f.L2far_H, L2far_Pi=f.L2far_Pi, order_L2far_H=f.p_L2far_H,
                               order_L2far_Pi=f.p_L2far_Pi, order_L2far_F=f.p_L2far_F, L2_Pi=f.L2_Pi))
    (outdir / "summary.json").write_text(json.dumps(summary, indent=2))
    r6 = lambda a: [float(f"{v:.7g}") for v in a]
    nan = lambda a: [None if not np.isfinite(v) else float(f"{v:.6g}") for v in a]
    zt = np.round(np.arange(0, 12.0001, 0.05), 4)
    Fe, Ge, He, Pie = case_profiles(zt)
    page = dict(exact=dict(zeta=r6(zt), F=r6(Fe), G=r6(Ge), H=r6(He), Pi=r6(Pie), **ex), book=book,
                prof={str(n): {k: r6(d[k]) for k in ("zeta", "F", "G", "H", "Pi")} for n, d in profs.items()},
                conv={k: nan(conv[k]) for k in ("nr", "nz", "cells", "L2_F", "L2_G", "L2_H", "L2_Pi", "Fp0", "Gp0", "Hinf",
                                               "err_torque", "p_L2_F", "p_L2_G", "p_L2_H", "p_err_Gp0", "p_err_torque",
                                               "L2far_F", "L2far_G", "L2far_H", "L2far_Pi", "p_L2far_F", "p_L2far_G",
                                               "p_L2far_H", "p_L2far_Pi", "p_L2_Pi", "Fp0_rich", "Gp0_rich", "err_Fp0", "p_err_Fp0")},
                consts=dict(R=R, Z=Z, Omega=OMEGA, nu=NU, torque_exact=M_ex))
    (outdir / "page_data.json").write_text(json.dumps(page, separators=(",", ":")))
    plots(profs, conv, outdir)
    return conv, summary


def plots(profs, conv, outdir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    zf = np.linspace(0, 12, 400)
    Fe, Ge, He, _ = case_profiles(zf)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    for y, lab, c in ((Fe, "F", "C0"), (Ge, "G", "C1"), (-He, "-H", "C2")):
        ax[0].plot(y, zf, c=c, label=f"exact {lab}")
    n0 = min(profs); d = profs[n0]
    ax[0].plot(d.F, d.zeta, "o", c="C0", ms=3); ax[0].plot(d.G, d.zeta, "o", c="C1", ms=3)
    ax[0].plot(-d.H, d.zeta, "o", c="C2", ms=3, label=f"OpenFOAM, nr={n0} (dots)")
    ax[0].set(xlabel="F, G, -H [-]", ylabel=r"$\zeta = z\sqrt{\Omega/\nu}$ [-]", ylim=(0, 12),
              title="von Karman profiles at r = R/2")
    ax[0].legend(fontsize=8); ax[0].grid(alpha=.3)
    for n in sorted(profs):
        d = profs[n]
        ax[1].plot(d.G - d.G_exact, d.zeta, label=f"G error, nr={n}")
    ax[1].set(xlabel="G - G_exact [-]", ylabel=r"$\zeta$ [-]", ylim=(0, 12), title="error")
    ax[1].legend(fontsize=8); ax[1].grid(alpha=.3)
    fig.tight_layout(); fig.savefig(outdir / "profiles.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.8, 4.4))
    h = conv.h_rel.values
    for c, s, lab in (("L2_F", "o-", "$L_2$ F"), ("L2_G", "s-", "$L_2$ G"), ("L2_H", "^-", "$L_2$ H"),
                      ("err_Gp0", "d--", "|G'(0) error|"), ("err_torque", "v--", "|torque rel. error|")):
        ax.loglog(h, conv[c].abs(), s, label=lab)
    y0 = conv.L2_G.iloc[0]
    ax.loglog(h, y0 * (h / h[0]) ** 2, "k:", lw=.8); ax.text(h[-1], y0 * (h[-1] / h[0]) ** 2, " slope 2", fontsize=8)
    ax.set(xlabel="1/nr (mesh size, relative) [-]", ylabel="error [-]", title="Grid convergence")
    ax.grid(True, which="both", alpha=.3); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(outdir / "convergence.png", dpi=150); plt.close(fig)


if __name__ == "__main__":
    conv, summary = main(*sys.argv[1:3])
    cols = ["nr", "cells", "L2_F", "p_L2_F", "L2_G", "p_L2_G", "L2_H", "p_L2_H", "L2far_G", "p_L2far_G", "L2_Pi", "p_L2_Pi",
            "Fp0", "Gp0", "p_err_Gp0", "Hinf", "err_torque", "p_err_torque"]
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(conv[cols].to_string(index=False, float_format=lambda v: f"{v:.4e}"))
