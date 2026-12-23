"""P16 post-processing: stagnation-point temperature profiles, wall heat flux
(G(Pr) = Nu_x / Re_x^1/2) and grid convergence for Pr = 0.7, 1, 7.

Usage: python post/p16_post.py [runs_dir] [out_dir]
  defaults: cases/p16_stagnation_heat/runs  results/p16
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
import p16_stagnation_heat as ref  # noqa: E402

A, NU, L = ref.A, ref.NU, 1.0
ELL = np.sqrt(NU / A)
PRS = {"T07": 0.7, "T1": 1.0, "T7": 7.0}      # field -> Prandtl number (= controlDict)
XMID = 0.5 * L


def latest(case):
    return max((d for d in Path(case).iterdir() if d.is_dir() and d.name.isdigit() and d.name != "0"),
               key=lambda d: int(d.name))


def analyse(case):
    case = Path(case)
    d = latest(case)
    C, V = ofio.read_internal(d / "C"), ofio.read_internal(d / "V")
    x, y = C[:, 0], C[:, 1]
    eta = y / ELL
    # wall cells: the lowest cell of each column; one-sided flux = the scheme's own wall flux
    _, _, own = ofio.patch_geometry(case, "wall")
    xw, yw = x[own], y[own]
    o = np.argsort(xw); own, xw, yw = own[o], xw[o], yw[o]
    xs = np.unique(np.round(x, 9)); xc = xs[np.argmin(np.abs(xs - XMID))]
    m = np.isclose(x, xc); om = np.argsort(y[m])
    col = pd.DataFrame(dict(y=y[m][om], eta=eta[m][om]))
    wall = pd.DataFrame(dict(x=xw))
    w = V / V.sum()
    row = dict(cells=len(x), x_column=float(xc), h_wall_over_ell=float(2 * yw[0] / ELL))
    for fld, Pr in PRS.items():
        T = ofio.read_internal(d / fld)
        e = T - ref.theta(eta, Pr)
        col[fld] = T[m][om]
        col[fld + "_exact"] = ref.theta(col.eta.values, Pr)
        Gw = (1.0 - T[own]) / yw * ELL           # q_w / (k dT sqrt(a/nu)) at each wall face
        wall[fld + "_G"] = Gw
        k = xw < XMID
        row.update({f"L2_{fld}": float(np.sqrt((w * e**2).sum())), f"Linf_{fld}": float(np.abs(e).max()),
                    f"G_{fld}": float(Gw[k].mean()), f"Gerr_{fld}": float(Gw[k].mean() / ref.G(Pr) - 1),
                    f"Gspread_{fld}": float((Gw.max() - Gw.min()) / ref.G(Pr))})
    return col, wall, row


def main(runs=ROOT / "cases/p16_stagnation_heat/runs", outdir=ROOT / "results/p16"):
    runs, outdir = Path(runs), Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    rows, cols, walls = [], {}, {}
    for case in sorted(runs.glob("N*")):
        col, wall, row = analyse(case)
        nY = int(case.name[1:])
        col.to_csv(outdir / f"profile_{case.name}.csv", index=False, float_format="%.12e")
        wall.to_csv(outdir / f"wall_{case.name}.csv", index=False, float_format="%.12e")
        cols[nY], walls[nY] = col, wall
        rows.append(dict(nY=nY, nX=nY // 2, **row))
    conv = pd.DataFrame(rows).sort_values("nY").reset_index(drop=True)
    for c in [c for c in conv if c.startswith(("L2_", "Linf_", "Gerr_"))]:
        v = np.abs(conv[c].values)
        conv[f"p_{c}"] = np.r_[np.nan, np.log2(v[:-1] / v[1:])]
    conv.to_csv(outdir / "convergence.csv", index=False, float_format="%.6e")
    f = conv.iloc[-1]
    summary = dict(solver="simpleFoam + scalarTransport function objects (OpenFOAM ESI v2412)",
                   a_1_s=A, nu_m2_s=NU, levels_nY=[int(n) for n in conv.nY])
    for fld, Pr in PRS.items():
        summary[f"Pr{Pr:g}"] = dict(G_exact=ref.G(Pr), G_finest=f[f"G_{fld}"], G_rel_err_finest=f[f"Gerr_{fld}"],
                                    order_G_last=f[f"p_Gerr_{fld}"], L2_theta_finest=f[f"L2_{fld}"],
                                    order_L2_theta_last=f[f"p_L2_{fld}"],
                                    G_spread_along_wall_finest=f[f"Gspread_{fld}"])
    (outdir / "summary.json").write_text(json.dumps(summary, indent=2))
    web = {"Pr": list(PRS.values()), "fields": list(PRS),
           "meshes": {str(n): {"eta": [float(f"{v:.6e}") for v in c.eta],
                               **{fld: [float(f"{v:.9f}") for v in c[fld]] for fld in PRS},
                               "xw": [float(f"{v:.5e}") for v in walls[n].x],
                               **{fld + "_G": [float(f"{v:.8f}") for v in walls[n][fld + "_G"]] for fld in PRS}}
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
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.3))
    c = cols[Ns[0]]
    for j, (fld, Pr) in enumerate(PRS.items()):
        ax[0].plot(ref.theta(ee, Pr), ee, color=f"C{j}", label=f"exact, Pr = {Pr:g}")
        ax[0].plot(c[fld], c.eta, "o", mfc="none", ms=4, color=f"C{j}")
    ax[0].plot(ref.flow.f(ee)[1], ee, "k:", lw=1, label=r"$f'$ (velocity)")
    ax[0].set(xlabel=r"$\theta = (T-T_\infty)/(T_w-T_\infty)$ [-]", ylabel=r"$\eta$ [-]",
              title=f"x = L/2, circles: $n_y$={Ns[0]}"); ax[0].legend(fontsize=8)
    for j, (fld, Pr) in enumerate(PRS.items()):
        for n, ls in ((Ns[0], "--"), (Ns[-1], "-")):
            ax[1].plot(walls[n].x, walls[n][fld + "_G"] / ref.G(Pr), ls, color=f"C{j}",
                       label=f"Pr = {Pr:g}, $n_y$={n}")
    ax[1].axhline(1, color="k", lw=.8)
    ax[1].set(xlabel="x [m]", ylabel=r"$G_{OF}/G_{exact}$ [-]", title=r"wall heat flux $\propto$ $G(Pr)$, uniform in x")
    ax[1].legend(fontsize=7)
    pr = np.logspace(-2, 2, 60)
    ax[2].loglog(pr, [ref.G(p) for p in pr], "k-", label="exact G(Pr)")
    ax[2].loglog(pr, 0.661 * pr ** (1 / 3), "k:", lw=.8, label=r"$0.661\,Pr^{1/3}$ (large Pr)")
    ax[2].loglog(pr, np.sqrt(2 * pr / np.pi), "k--", lw=.8, label=r"$\sqrt{2Pr/\pi}$ (small Pr)")
    for j, (fld, Pr) in enumerate(PRS.items()):
        ax[2].loglog(Pr, conv[f"G_{fld}"].iloc[-1], "o", color=f"C{j}", ms=7)
    ax[2].set(xlabel="Pr [-]", ylabel=r"$G = Nu_x/Re_x^{1/2}$ [-]", title="dots: OpenFOAM, finest mesh")
    ax[2].legend(fontsize=7)
    for a in ax: a.grid(alpha=.3, which="both")
    fig.tight_layout(); fig.savefig(outdir / "profile_overlay.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.8, 4.4))
    h = 1 / conv.nY.values
    for j, (fld, Pr) in enumerate(PRS.items()):
        ax.loglog(h, conv[f"L2_{fld}"], "o-", color=f"C{j}", label=fr"$\theta$ $L_2$, Pr = {Pr:g}")
        ax.loglog(h, np.abs(conv[f"Gerr_{fld}"]), "s--", color=f"C{j}", label=f"G rel., Pr = {Pr:g}")
    y0 = conv["L2_T07"].iloc[0]
    ax.loglog(h, y0 * (h / h[0]) ** 2, "k:", lw=.8); ax.text(h[-1], y0 * (h[-1] / h[0]) ** 2, " slope 2", fontsize=8)
    ax.set(xlabel=r"$1/n_y$", ylabel="error", title="Grid convergence"); ax.legend(fontsize=7)
    ax.grid(True, which="both", alpha=.3)
    fig.tight_layout(); fig.savefig(outdir / "convergence.png", dpi=150); plt.close(fig)


if __name__ == "__main__":
    conv, summary = main(*sys.argv[1:3])
    with pd.option_context("display.width", 300, "display.max_columns", 40):
        print(conv.to_string(index=False, float_format=lambda v: f"{v:.3e}"))
    print(json.dumps(summary, indent=2))
