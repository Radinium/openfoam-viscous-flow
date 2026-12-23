"""P21 post-processing: Blasius similarity, Cf, delta*, theta, CD and grid convergence.

Usage: python post/p21_post.py [runs_dir] [out_dir]
  defaults: cases/p21_blasius/runs  results/p21
Run names: Re100000_N#### (grid study), ..._H2 (domain twice as tall).
Writes profiles.csv, wall_N####.csv, convergence.csv, summary.json, web.json and PNG plots.
"""
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ref"))
sys.path.insert(0, str(ROOT / "post"))
import ofio  # noqa: E402
import p21_blasius as ref  # noqa: E402

U0, L = 1.0, 1.0
STATIONS = (0.1, 0.25, 0.5, 0.75, 0.9)   # x/L for profiles and integral thicknesses
X_LO, X_HI = 0.1, 0.6                    # compare away from the leading and trailing edges
ETA_E = 8.0                              # integrate delta*, theta to eta = 8 (u/U_e - 1 < 1e-9 for Blasius)


def latest(case):
    return max((d for d in Path(case).iterdir() if re.fullmatch(r"[0-9.]+", d.name)), key=lambda d: float(d.name))


def patch_values(field_file, patch):
    txt = ofio._strip(Path(field_file).read_text())
    k = txt.index(patch, txt.index("boundaryField"))
    n, body, _ = ofio._list_body(txt, txt.index("value", k))
    return np.array([list(map(float, s.split())) for s in ofio._vectors(body)])


def analyse(case):
    case = Path(case)
    nu = float(re.search(r"^nu\s+([0-9.eE+-]+);", (case / "system/caseParams").read_text(), re.M).group(1))
    t = latest(case)
    C = ofio.read_internal(t / "C"); U = ofio.read_internal(t / "U")
    # wall shear: wallShearStress = -nu (grad U + grad U^T) . n, so tau_x = -value_x (kinematic)
    Cf_face, _, own = ofio.patch_geometry(case, "plate")
    tau = -patch_values(t / "wallShearStress", "plate")[:, 0]
    o = np.argsort(Cf_face[:, 0]); xw = Cf_face[o, 0]; tau = tau[o]
    xf = np.r_[0.0, 0.5 * (xw[1:] + xw[:-1]), L]           # face edges along the plate
    dx = np.diff(xf)
    CD = float((tau * dx).sum() / (0.5 * U0**2 * L))        # one side
    cf = tau / (0.5 * U0**2)
    rex = U0 * xw / nu
    wall = pd.DataFrame(dict(x=xw, dx=dx, Cf=cf, Cf_sqrtRex=cf * np.sqrt(rex)))

    # profiles: the column of cells nearest each station (structured mesh, plate block)
    cx = C[:, 0]
    cols = np.unique(np.round(cx[(cx > 0) & (cx < L)], 12))
    prof, integ = [], []
    for xs in STATIONS:
        xc = cols[np.argmin(abs(cols - xs))]
        m = np.isclose(cx, xc, atol=1e-10)
        y, u = C[m, 1], U[m, 0]
        k = np.argsort(y); y, u = y[k], u[k]
        s = np.sqrt(nu * xc / U0)
        eta = y / s
        ye = ETA_E * s
        Ue = float(np.interp(ye, y, u))
        # integrate with the cell values (midpoint rule) up to y_e, using the local edge speed
        yf = np.r_[0.0, 0.5 * (y[1:] + y[:-1])]
        dy = np.diff(np.r_[yf, 2 * y[-1] - yf[-1]])
        w = np.clip((ye - yf) / dy, 0, 1) * dy                # partial last cell
        r = u / Ue
        dstar = float((w * (1 - r)).sum()); theta = float((w * r * (1 - r)).sum())
        d99 = float(np.interp(0.99, r[: np.argmax(r > 0.999)], y[: np.argmax(r > 0.999)])) if (r > 0.999).any() else np.nan
        fp = ref.blasius(eta)[1]
        inl = eta <= ETA_E
        integ.append(dict(x=xc, Ue=Ue, delta99=d99, dstar=dstar, theta=theta,
                          d99_n=d99 / s, dstar_n=dstar / s, theta_n=theta / s, H=dstar / theta,
                          prof_maxerr=float(np.abs(r - fp)[inl].max()),
                          prof_maxerr_U0=float(np.abs(u / U0 - fp)[inl].max())))
        prof.append(pd.DataFrame(dict(x=xc, y=y, eta=eta, u=u, u_over_Ue=r, fp=fp)))
    integ = pd.DataFrame(integ)
    sel = (xw > X_LO) & (xw < X_HI)
    e_cf = cf[sel] * np.sqrt(rex[sel]) / ref.CF - 1
    return dict(nu=nu, ReL=U0 * L / nu, N=len(xw), wall=wall, prof=pd.concat(prof), integ=integ, CD=CD,
                cf_maxrel=float(np.abs(e_cf).max()), cf_meanrel=float(e_cf.mean()),
                cf_x05=float(np.interp(0.5, xw, cf * np.sqrt(rex)) / ref.CF - 1),
                cells=len(C))


def main(runs=ROOT / "cases/p21_blasius/runs", outdir=ROOT / "results/p21"):
    runs, outdir = Path(runs), Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    res = {c.name: analyse(c) for c in sorted(runs.iterdir()) if c.is_dir()}
    rows = []
    for name, r in res.items():
        r["wall"].to_csv(outdir / f"wall_{name}.csv", index=False, float_format="%.10e")
        r["prof"].to_csv(outdir / f"profiles_{name}.csv", index=False, float_format="%.10e")
        r["integ"].to_csv(outdir / f"integral_{name}.csv", index=False, float_format="%.8e")
        i5 = r["integ"].iloc[STATIONS.index(0.5)]
        rows.append(dict(run=name, N=r["N"], cells=r["cells"], tall=name.endswith("_H2"), CD=r["CD"],
                         CD_rel_blasius=r["CD"] / ref.cd_blasius(r["ReL"]) - 1,
                         CD_rel_te=r["CD"] / ref.cd_te(r["ReL"]) - 1,
                         cf_maxrel=r["cf_maxrel"], cf_meanrel=r["cf_meanrel"], cf_x05=r["cf_x05"],
                         dstar_x05=i5.dstar_n / ref.DSTAR - 1, theta_x05=i5.theta_n / ref.THETA - 1,
                         H_x05=i5.H, Ue_x05=i5.Ue, prof_maxerr_x05=i5.prof_maxerr,
                         prof_maxerr_U0_x05=i5.prof_maxerr_U0))
    conv = pd.DataFrame(rows).sort_values(["tall", "N"]).reset_index(drop=True)
    g = conv[~conv.tall]
    for col in ("CD", "cf_x05", "dstar_x05", "theta_x05"):
        # observed order from three successive grids (no exact value needed): p = log2(|f1-f2|/|f2-f3|)
        v = g[col].values
        p = [np.nan, np.nan] + [float(np.log2(abs(v[i - 2] - v[i - 1]) / abs(v[i - 1] - v[i]))) for i in range(2, len(v))]
        conv.loc[g.index, f"p_{col}"] = p
    conv.to_csv(outdir / "convergence.csv", index=False, float_format="%.6e")

    g = conv[~conv.tall]
    f = g.iloc[-1]; f2 = g.iloc[-2]
    p_cd = f.p_CD
    cd_rich = f.CD + (f.CD - f2.CD) / (2**p_cd - 1)
    tall = conv[conv.tall]
    ReL = res[f.run]["ReL"]
    summary = dict(
        solver="simpleFoam (laminar, SIMPLEC, linearUpwind), OpenFOAM ESI v2412",
        Re_L=ReL, levels_N=[int(n) for n in g.N], finest_N=int(f.N), finest_cells=int(f.cells),
        CD_finest=f.CD, CD_richardson=cd_rich, CD_observed_order=p_cd,
        CD_blasius=float(ref.cd_blasius(ReL)), CD_blasius_te=float(ref.cd_te(ReL)),
        CD_rich_rel_blasius=cd_rich / ref.cd_blasius(ReL) - 1, CD_rich_rel_te=cd_rich / ref.cd_te(ReL) - 1,
        cf_sqrtRex_maxrel_0p1_0p9=f.cf_maxrel, cf_sqrtRex_rel_x0p5=f.cf_x05,
        dstar_rel_x0p5=f.dstar_x05, theta_rel_x0p5=f.theta_x05, H_x0p5=f.H_x05, Ue_x0p5=f.Ue_x05,
        profile_maxerr_x0p5=f.prof_maxerr_x05,
        tall_domain_CD_change=(float(tall.CD.iloc[0] / g[g.N == tall.N.iloc[0]].CD.iloc[0] - 1) if len(tall) else None),
        tall_domain_Ue_x0p5=(float(tall.Ue_x05.iloc[0]) if len(tall) else None),
    )
    (outdir / "summary.json").write_text(json.dumps(summary, indent=2))
    plots(res, conv, outdir)
    web(res, outdir)
    return conv, summary


def web(res, outdir):
    e = np.linspace(0, 10, 201)
    out = {"stations": list(STATIONS), "runs": {},
           "blasius": {"eta": [round(v, 4) for v in e], "fp": [round(float(v), 8) for v in ref.blasius(e)[1]],
                       "fpp0": ref.FPP0, "d99": ref.DELTA99, "dstar": ref.DSTAR, "theta": ref.THETA}}
    for name, r in res.items():
        w = r["wall"]
        k = max(1, len(w) // 200)
        pr = {}
        for xs, (_, d) in zip(STATIONS, r["prof"].groupby("x", sort=True)):
            d = d[d.eta <= 10]
            pr[str(xs)] = {"x": float(d.x.iloc[0]), "eta": [round(v, 5) for v in d.eta], "u": [round(v, 7) for v in d.u]}
        out["runs"][name] = {"N": r["N"], "x": [round(v, 6) for v in w.x[::k]], "cf": [round(v, 6) for v in w.Cf_sqrtRex[::k]],
                             "prof": pr}
    (outdir / "web.json").write_text(json.dumps(out, separators=(",", ":")))


def plots(res, conv, outdir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = list(conv[~conv.tall].run)
    fine = res[names[-1]]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    e = np.linspace(0, 8, 300)
    ax[0].plot(ref.blasius(e)[1], e, "k", lw=1.5, label="Blasius $f'(\\eta)$")
    for i, (x, d) in enumerate(fine["prof"].groupby("x")):
        d = d[d.eta <= 8]
        ax[0].plot(d.u_over_Ue, d.eta, "o", ms=2.5, mfc="none", color=f"C{i}", label=f"x/L = {x:.2f}")
    ax[0].set(xlabel=r"$u/U_e$ [-]", ylabel=r"$\eta = y\sqrt{U/\nu x}$ [-]", ylim=(0, 8),
              title=f"Similarity, N = {fine['N']}")
    ax[0].legend(fontsize=8); ax[0].grid(alpha=.3)
    for n in names:
        w = res[n]["wall"]
        ax[1].plot(w.x, w.Cf_sqrtRex, lw=1, label=f"N = {res[n]['N']}")
    ax[1].axhline(ref.CF, color="k", ls="--", lw=1, label="Blasius 0.664")
    ax[1].axvspan(X_LO, X_HI, color="0.9", zorder=0)
    ax[1].set(xlabel="x/L [-]", ylabel=r"$C_f\sqrt{Re_x}$ [-]", ylim=(0.5, 0.9), xlim=(0, 1),
              title=r"Skin friction (grey: compared range)")
    ax[1].legend(fontsize=8); ax[1].grid(alpha=.3)
    fig.tight_layout(); fig.savefig(outdir / "similarity_cf.png", dpi=150); plt.close(fig)

    g = conv[~conv.tall]
    fig, ax = plt.subplots(figsize=(5.8, 4.4))
    h = 1.0 / g.N.values
    for col, sty, lab in (("cf_x05", "o-", r"$C_f$ at x = 0.5"), ("dstar_x05", "s-", r"$\delta^*$ at x = 0.5"),
                          ("theta_x05", "^-", r"$\theta$ at x = 0.5"), ("CD_rel_te", "d-", r"$C_D$ vs Blasius + TE")):
        ax.loglog(h, np.abs(g[col]), sty, label=lab)
    ax.set(xlabel="1/N (N = cells along the plate)", ylabel="|relative difference from theory| [-]",
           title=r"Grid study, $Re_L = 10^5$")
    ax.legend(fontsize=8); ax.grid(True, which="both", alpha=.3)
    fig.tight_layout(); fig.savefig(outdir / "convergence.png", dpi=150); plt.close(fig)


if __name__ == "__main__":
    conv, summary = main(*sys.argv[1:3])
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(conv.to_string(index=False, float_format=lambda v: f"{v:.4g}"))
    print(json.dumps(summary, indent=2))
