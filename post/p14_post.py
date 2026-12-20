"""P14 post-processing: Hiemenz similarity profiles, wall shear, pressure and
grid convergence.

Usage: python post/p14_post.py [runs_dir] [out_dir]
  defaults: cases/p14_hiemenz/runs  results/p14
Writes profile_N####.csv (column at x = L/2), wall_N####.csv, convergence.csv,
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
import p14_hiemenz as ref  # noqa: E402

A, NU, L, H = ref.A, ref.NU, 1.0, 0.6        # = caseParams
ELL = np.sqrt(NU / A)                          # viscous length [m]
XMID = 0.5 * L                                 # profile station [m]


def latest(case):
    return max((d for d in Path(case).iterdir() if d.is_dir() and d.name.isdigit() and d.name != "0"),
               key=lambda d: int(d.name))


def wall_shear(case, d):
    """tau_w(x) from OpenFOAM's wallShearStress field on the wall patch."""
    Cf, _, _ = ofio.patch_geometry(case, "wall")
    txt = ofio._strip((d / "wallShearStress").read_text())
    k = txt.index("wall", txt.index("boundaryField"))
    n, body, _ = ofio._list_body(txt, k)
    tw = np.array([list(map(float, s.split())) for s in ofio._vectors(body)])
    o = np.argsort(Cf[:, 0])
    return Cf[o, 0], -tw[o, 0]          # stress ON the wall -> sign flip


def analyse(case):
    case = Path(case)
    d = latest(case)
    C, V = ofio.read_internal(d / "C"), ofio.read_internal(d / "V")
    U, p = ofio.read_internal(d / "U"), ofio.read_internal(d / "p")
    x, y = C[:, 0], C[:, 1]
    ue, ve = ref.velocity(x, y)
    eu, ev = U[:, 0] - ue, U[:, 1] - ve
    dp = p - ref.pressure(x, y)
    w = V / V.sum()
    ep = dp - (w * dp).sum()
    inner = x < XMID
    wi = V[inner] / V[inner].sum()
    # column of cells nearest x = L/2
    xs = np.unique(np.round(x, 9))
    xc = xs[np.argmin(np.abs(xs - XMID))]
    m = np.isclose(x, xc)
    o = np.argsort(y[m])
    col = pd.DataFrame(dict(y=y[m][o], eta=y[m][o] / ELL, fp=U[m, 0][o] / (A * xc),
                            f=-U[m, 1][o] / np.sqrt(A * NU)))
    fs = ref.f(col.eta.values)
    col["fp_exact"], col["f_exact"] = fs[1], fs[0]
    # displacement thickness from the column: int (1 - u/ax) dy  (midpoint, cells stacked)
    dy = np.empty(len(col)); f0 = 0.0
    for i, yc in enumerate(col.y):
        dy[i] = 2 * (yc - f0); f0 += dy[i]
    dstar = float((dy * (1 - col.fp)).sum())
    xw, tw = wall_shear(case, d)
    tw_ex = ref.wall_shear(xw)
    kw = xw < XMID
    return col, pd.DataFrame(dict(x=xw, tau_w=tw, tau_exact=tw_ex)), dict(
        cells=len(x), iterations=int(d.name), x_column=float(xc),
        L2_u=float(np.sqrt((w * (eu**2 + ev**2)).sum())),
        Linf_u=float(np.sqrt(eu**2 + ev**2).max()),
        L2_u_inner=float(np.sqrt((wi * (eu[inner]**2 + ev[inner]**2)).sum())),
        Linf_u_inner=float(np.sqrt(eu[inner]**2 + ev[inner]**2).max()),
        x_of_Linf=float(x[np.argmax(eu**2 + ev**2)]),
        L2_p=float(np.sqrt((w * ep**2).sum())),
        err_fp_col=float(np.abs(col.fp - col.fp_exact).max()),
        err_f_col=float(np.abs(col.f - col.f_exact).max()),
        fpp0=float(np.interp(XMID, xw, tw) / (NU * A * XMID / ELL)),
        tau_err_inner=float(np.abs(tw[kw] / tw_ex[kw] - 1).max()),
        tau_err_all=float(np.abs(tw / tw_ex - 1).max()),
        dstar=dstar, dstar_err=dstar / (ref.BETA * ELL) - 1,
    )


def main(runs=ROOT / "cases/p14_hiemenz/runs", outdir=ROOT / "results/p14"):
    runs, outdir = Path(runs), Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    rows, cols, walls = [], {}, {}
    for case in sorted(runs.glob("N*")):
        col, wall, row = analyse(case)
        nY = int(case.name[1:])
        col.to_csv(outdir / f"profile_{case.name}.csv", index=False, float_format="%.12e")
        wall.to_csv(outdir / f"wall_{case.name}.csv", index=False, float_format="%.12e")
        cols[nY], walls[nY] = col, wall
        rows.append(dict(nY=nY, nX=nY // 2, h_wall_over_ell=col.y.iloc[0] * 2 / ELL, **row))
    conv = pd.DataFrame(rows).sort_values("nY").reset_index(drop=True)
    for c in ("L2_u", "Linf_u", "L2_u_inner", "Linf_u_inner", "L2_p", "err_fp_col", "tau_err_inner", "dstar_err"):
        v = np.abs(conv[c].values)
        conv[f"p_{c}"] = np.r_[np.nan, np.log2(v[:-1] / v[1:])]
    conv.to_csv(outdir / "convergence.csv", index=False, float_format="%.6e")
    f = conv.iloc[-1]
    d99, ds, th = ref.thicknesses()
    summary = dict(
        solver="simpleFoam, laminar, SIMPLEC (OpenFOAM ESI v2412)",
        a_1_s=A, nu_m2_s=NU, L_m=L, H_m=H, viscous_length_m=ELL, eta_top=H / ELL,
        fpp0_exact=ref.fpp0(), delta99_m=d99, dstar_m=ds, theta_m=th,
        levels_nY=[int(n) for n in conv.nY],
        finest_L2_u_m_s=f.L2_u, finest_Linf_u_m_s=f.Linf_u,
        finest_L2_u_inner_m_s=f.L2_u_inner, finest_Linf_u_inner_m_s=f.Linf_u_inner,
        finest_fpp0=f.fpp0, finest_tau_err_inner=f.tau_err_inner,
        finest_dstar_err=f.dstar_err, finest_err_fp_column=f.err_fp_col,
        order_L2_u_last=f.p_L2_u, order_L2_u_inner_last=f.p_L2_u_inner,
        order_tau_inner_last=f.p_tau_err_inner, order_fp_column_last=f.p_err_fp_col,
        order_L2_p_last=f.p_L2_p,
    )
    (outdir / "summary.json").write_text(json.dumps(summary, indent=2))
    web = {"conv": {k: [float(v) for v in conv[k]] for k in ("nY", "L2_u", "L2_u_inner", "tau_err_inner")},
           "meshes": {str(n): {"eta": [float(f"{v:.6e}") for v in c.eta], "fp": [float(f"{v:.9f}") for v in c.fp],
                               "f": [float(f"{v:.9f}") for v in c.f],
                               "xw": [float(f"{v:.5e}") for v in walls[n].x],
                               "tw": [float(f"{v:.9e}") for v in walls[n].tau_w]}
                      for n, c in cols.items()}}
    (outdir / "web.json").write_text(json.dumps(web, separators=(",", ":")))
    plots(cols, walls, conv, outdir)
    return conv, summary


def plots(cols, walls, conv, outdir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    Ns = sorted(cols)
    ee = np.linspace(0, 6, 400)
    fs = ref.f(ee)
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.3))
    c = cols[Ns[0]]
    ax[0].plot(fs[1], ee, "k-", label=r"$f'(\eta) = u/(ax)$")
    ax[0].plot(fs[0], ee, "k--", label=r"$f(\eta) = -v/\sqrt{a\nu}$")
    ax[0].plot(c.fp, c.eta, "o", mfc="none", ms=4, color="C0", label=f"simpleFoam $n_y$={Ns[0]}")
    ax[0].plot(c.f, c.eta, "s", mfc="none", ms=4, color="C1")
    ax[0].set(xlabel="[-]", ylabel=r"$\eta = y\sqrt{a/\nu}$ [-]", xlim=(0, 2), title="column at x = L/2")
    ax[0].legend(fontsize=8)
    for n in Ns:
        ax[1].plot(np.abs(cols[n].fp - cols[n].fp_exact), cols[n].eta, label=f"$n_y$={n}")
    ax[1].set(xscale="log", xlabel=r"$|f'_{OF} - f'|$ [-]", ylabel=r"$\eta$ [-]", title="error in u/(ax) at x = L/2")
    ax[1].legend(fontsize=8)
    xx = np.linspace(0, 1, 50)
    ax[2].plot(xx, ref.wall_shear(xx), "k-", label=r"exact $\mu a x\sqrt{a/\nu}\,f''(0)$")
    for n in (Ns[0], Ns[-1]):
        ax[2].plot(walls[n].x, walls[n].tau_w, "o" if n == Ns[0] else ".", ms=3, label=f"wallShearStress $n_y$={n}")
    ax[2].set(xlabel="x [m]", ylabel=r"$\tau_w/\rho$ [m²/s²]", title="wall shear"); ax[2].legend(fontsize=8)
    for a in ax: a.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(outdir / "profile_overlay.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.8, 4.4))
    h = 1 / conv.nY.values
    for col, sty, lab in [("L2_u", "o-", r"$|\mathbf{u}|$ err, $L_2$, whole domain"),
                          ("Linf_u", "s-", r"$|\mathbf{u}|$ err, max, whole domain"),
                          ("Linf_u_inner", "s--", r"max, $x < L/2$"),
                          ("err_fp_col", "^-", r"$f'$ at $x = L/2$, max"),
                          ("tau_err_inner", "d-", r"$\tau_w$ rel., $x < L/2$")]:
        ax.loglog(h, conv[col], sty, label=lab)
    for order, y0 in ((2, conv.L2_u.iloc[0]),):
        ax.loglog(h, y0 * (h / h[0]) ** order, "k:", lw=.8)
        ax.text(h[-1], y0 * (h[-1] / h[0]) ** order, f" slope {order}", fontsize=8, va="center")
    ax.set(xlabel=r"$1/n_y$ (mesh size, $n_x = n_y/2$)", ylabel="error", title="Grid convergence")
    ax.legend(fontsize=7); ax.grid(True, which="both", alpha=.3)
    fig.tight_layout(); fig.savefig(outdir / "convergence.png", dpi=150); plt.close(fig)


if __name__ == "__main__":
    conv, summary = main(*sys.argv[1:3])
    with pd.option_context("display.width", 300, "display.max_columns", 40):
        print(conv.to_string(index=False, float_format=lambda v: f"{v:.3e}"))
    print(json.dumps(summary, indent=2))
