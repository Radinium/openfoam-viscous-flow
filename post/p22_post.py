"""P22 post-processing: Falkner-Skan similarity, wall shear, thicknesses, grid convergence.

Usage: python post/p22_post.py [runs_dir] [out_dir]
  defaults: cases/p22_falkner_skan/runs  results/p22
Run names: beta<+b.bbb>_N####. Writes wall_*.csv, profiles_*.csv, convergence.csv, sweep.csv,
summary.json, web.json and PNG plots.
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
import p22_falkner_skan as fs  # noqa: E402


def latest(case):
    return max((d for d in Path(case).iterdir() if re.fullmatch(r"[0-9.]+", d.name)), key=lambda d: float(d.name))


def patch_values(field_file, patch):
    txt = ofio._strip(Path(field_file).read_text())
    k = txt.index(patch, txt.index("boundaryField"))
    n, body, _ = ofio._list_body(txt, txt.index("value", k))
    return np.array([list(map(float, s.split())) for s in ofio._vectors(body)])


K, NU = 1.0, 1e-5
STATIONS = (0.3, 0.5, 0.7, 0.9)     # inlet at x0 = 0.2: compare from 1.5 x0 on
X_LO, X_HI = 0.3, 0.95
ETA_E = 8.0


def analyse(case):
    case = Path(case)
    m = float(re.search(r"^m\s+(\S+);", (case / "system/caseParams").read_text(), re.M).group(1))
    b = fs.beta_of_m(m)
    c = fs.constants(b)
    t = latest(case)
    C = ofio.read_internal(t / "C"); U = ofio.read_internal(t / "U")
    Cfc, _, _ = ofio.patch_geometry(case, "wall")
    tau = -patch_values(t / "wallShearStress", "wall")[:, 0]
    o = np.argsort(Cfc[:, 0]); xw = Cfc[o, 0]; tau = tau[o]
    Ue_th = K * xw**m
    cf_n = tau / (0.5 * Ue_th**2) * np.sqrt(Ue_th * xw / NU)          # C_f sqrt(Re_x)
    # second-order wall gradient: parabola through u(0) = 0 and the two wall-nearest cells.
    # (wallShearStress uses u_1/y_1, whose error is y_1 u_yy(0)/2 = y_1 (dp/dx)/(2 mu): first order here)
    o2 = np.lexsort((C[:, 1], np.round(C[:, 0], 10)))
    nx = len(xw); ny = len(C) // nx
    yy = C[o2, 1].reshape(nx, ny)[:, :2]; uu = U[o2, 0].reshape(nx, ny)[:, :2]
    (y1, y2), (u1, u2) = yy.T, uu.T
    tau2 = NU * (u1 * y2**2 - u2 * y1**2) / (y1 * y2 * (y2 - y1))
    cf2_n = tau2 / (0.5 * Ue_th**2) * np.sqrt(Ue_th * xw / NU)
    wall = pd.DataFrame(dict(x=xw, tau=tau, cf_sqrtRex=cf_n, cf2_sqrtRex=cf2_n, cf_theory=fs.cf_sqrtRex(m)))
    cx = C[:, 0]
    cols = np.unique(np.round(cx, 12))
    prof, integ = [], []
    for xs in STATIONS:
        xc = cols[np.argmin(abs(cols - xs))]
        k = np.isclose(cx, xc, atol=1e-10)
        y, u = C[k, 1], U[k, 0]
        j = np.argsort(y); y, u = y[j], u[j]
        s = fs.scale(xc, m, K, NU)
        eta = y / s
        Ue = float(np.interp(ETA_E * s, y, u))
        r = u / Ue
        yf = np.r_[0.0, 0.5 * (y[1:] + y[:-1])]
        dy = np.diff(np.r_[yf, 2 * y[-1] - yf[-1]])
        w = np.clip((ETA_E * s - yf) / dy, 0, 1) * dy
        dstar = float((w * (1 - r)).sum()) / s; theta = float((w * r * (1 - r)).sum()) / s
        fp = fs.profile(eta, b)[1]
        inl = eta <= ETA_E
        integ.append(dict(x=xc, Ue=Ue, Ue_theory=K * xc**m, Ue_rel=Ue / (K * xc**m) - 1,
                          dstar_rel=dstar / c["dstar"] - 1, theta_rel=theta / c["theta"] - 1,
                          H=dstar / theta, H_theory=c["H"], prof_maxerr=float(np.abs(r - fp)[inl].max())))
        prof.append(pd.DataFrame(dict(x=xc, y=y, eta=eta, u=u, u_over_Ue=r, fp=fp)))
    sel = (xw > X_LO) & (xw < X_HI)
    e = cf_n[sel] / fs.cf_sqrtRex(m) - 1
    e2 = cf2_n[sel] / fs.cf_sqrtRex(m) - 1
    return dict(m=m, beta=b, N=len(xw), wall=wall, prof=pd.concat(prof), integ=pd.DataFrame(integ),
                cf_maxrel=float(np.abs(e).max()), cf_meanrel=float(e.mean()),
                cf_x06=float(np.interp(0.6, xw, cf_n) / fs.cf_sqrtRex(m) - 1),
                cf2_maxrel=float(np.abs(e2).max()), cf2_x06=float(np.interp(0.6, xw, cf2_n) / fs.cf_sqrtRex(m) - 1),
                cells=len(C))


def main(runs=ROOT / "cases/p22_falkner_skan/runs", outdir=ROOT / "results/p22"):
    runs, outdir = Path(runs), Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    res = {c.name: analyse(c) for c in sorted(runs.iterdir()) if c.is_dir()}
    rows = []
    for name, r in res.items():
        r["wall"].to_csv(outdir / f"wall_{name}.csv", index=False, float_format="%.10e")
        r["prof"].to_csv(outdir / f"profiles_{name}.csv", index=False, float_format="%.10e")
        r["integ"].to_csv(outdir / f"integral_{name}.csv", index=False, float_format="%.8e")
        i = r["integ"]
        rows.append(dict(run=name, beta=r["beta"], m=r["m"], N=r["N"], cells=r["cells"],
                         fpp0=fs.fpp0(r["beta"]), cf_theory=fs.cf_sqrtRex(r["m"]),
                         cf_maxrel=r["cf_maxrel"], cf_meanrel=r["cf_meanrel"], cf_x06=r["cf_x06"],
                         cf2_maxrel=r["cf2_maxrel"], cf2_x06=r["cf2_x06"], prof_maxerr=float(i.prof_maxerr.max()), Ue_maxrel=float(np.abs(i.Ue_rel).max()),
                         dstar_maxrel=float(i.dstar_rel.abs().max()), theta_maxrel=float(i.theta_rel.abs().max()),
                         H_mean=float(i.H.mean()), H_theory=float(i.H_theory.iloc[0])))
    allr = pd.DataFrame(rows)
    b0 = allr.groupby("beta").N.count().idxmax()                     # the beta with a grid study
    conv = allr[np.isclose(allr.beta, b0)].sort_values("N").reset_index(drop=True)
    # The theory is the leading-order boundary-layer solution, so the Navier-Stokes answer need not
    # converge to it exactly. Observed order from three grids (no exact value needed) and the
    # Richardson-extrapolated grid-independent value:
    for col in ("cf_x06", "cf2_x06", "prof_maxerr", "dstar_maxrel"):
        v = conv[col].values
        p = [np.nan, np.nan] + [float(np.log2(abs(v[i - 2] - v[i - 1]) / abs(v[i - 1] - v[i]))) for i in range(2, len(v))]
        conv[f"p_{col}"] = p
        conv[f"rich_{col}"] = [np.nan, np.nan] + [v[i] + (v[i] - v[i - 1]) / (2**p[i] - 1) for i in range(2, len(v))]
    conv.to_csv(outdir / "convergence.csv", index=False, float_format="%.6e")
    Nsw = conv.N.iloc[len(conv) // 2] if len(conv) > 1 else conv.N.iloc[0]
    sweep = allr[allr.N == Nsw].sort_values("beta").reset_index(drop=True)
    sweep.to_csv(outdir / "sweep.csv", index=False, float_format="%.6e")
    f = conv.iloc[-1]
    summary = dict(
        solver="simpleFoam (laminar, SIMPLEC, linearUpwind), OpenFOAM ESI v2412; corner-flow + displacement top BC",
        K=K, nu=NU, Re_at_x1=K / NU, grid_study_beta=float(b0), levels_N=[int(n) for n in conv.N],
        finest_cf_rel_x0p6=f.cf_x06, finest_cf_maxrel=f.cf_maxrel, finest_profile_maxerr=f.prof_maxerr,
        finest_dstar_maxrel=f.dstar_maxrel, finest_theta_maxrel=f.theta_maxrel,
        finest_cf2_rel_x0p6=f.cf2_x06, observed_order_cf_x0p6=f.get("p_cf_x06"),
        observed_order_cf2_x0p6=f.get("p_cf2_x06"), richardson_cf_rel_x0p6=f.get("rich_cf_x06"),
        richardson_cf2_rel_x0p6=f.get("rich_cf2_x06"), sweep_N=int(Nsw),
        sweep={f"{r.beta:+.3f}": dict(m=r.m, cf_rel=r.cf_meanrel, prof_maxerr=r.prof_maxerr, H=r.H_mean, H_theory=r.H_theory)
               for r in sweep.itertuples()},
    )
    (outdir / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    plots(res, sweep, conv, outdir)
    web(res, outdir)
    return allr, conv, summary


def web(res, outdir):
    e = np.linspace(0, 10, 201)
    betas = sorted({round(r["beta"], 6) for r in res.values()} | {1.0, 0.2, -0.05, -0.19, -0.198})
    out = {"stations": list(STATIONS), "runs": {}, "fs": {}}
    for b in betas:
        c = fs.constants(b)
        out["fs"][f"{b:+.3f}"] = {"beta": b, "fp": [round(float(v), 7) for v in fs.profile(e, b)[1]], "fpp0": c["fpp0"],
                                  "dstar": c["dstar"], "theta": c["theta"]}
    out["eta"] = [round(v, 4) for v in e]
    for name, r in res.items():
        w = r["wall"]
        k = max(1, len(w) // 200)
        pr = {}
        for xs, (_, d) in zip(STATIONS, r["prof"].groupby("x", sort=True)):
            d = d[d.eta <= 10]
            pr[str(xs)] = {"x": float(d.x.iloc[0]), "eta": [round(v, 5) for v in d.eta], "r": [round(v, 7) for v in d.u_over_Ue]}
        out["runs"][name] = {"N": r["N"], "beta": r["beta"], "m": r["m"], "x": [round(v, 5) for v in w.x[::k]],
                             "cf": [round(v, 6) for v in w.cf_sqrtRex[::k]], "cf_th": float(fs.cf_sqrtRex(r["m"])), "prof": pr}
    (outdir / "web.json").write_text(json.dumps(out, separators=(",", ":")))


def plots(res, sweep, conv, outdir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    e = np.linspace(0, 8, 300)
    for i, rr in enumerate(sweep.itertuples()):
        r = res[rr.run]
        ax[0].plot(fs.profile(e, r["beta"])[1], e, "-", color=f"C{i}", lw=1.2, label=f"beta = {r['beta']:+.2f} (m = {r['m']:+.3f})")
        d = r["prof"][np.isclose(r["prof"].x, r["prof"].x.max())]
        d = d[d.eta <= 8]
        ax[0].plot(d.u_over_Ue[::2], d.eta[::2], "o", ms=2.5, mfc="none", color=f"C{i}")
        w = r["wall"]
        ax[1].plot(w.x, 100 * (w.cf_sqrtRex / fs.cf_sqrtRex(r["m"]) - 1), "-", color=f"C{i}", lw=1)
    ax[0].set(xlabel=r"$u/U_e$ [-]", ylabel=r"$\eta$ [-]", ylim=(0, 8), title="Profiles at x = 0.9 m (lines: Falkner-Skan)")
    ax[0].legend(fontsize=7); ax[0].grid(alpha=.3)
    ax[1].axhline(0, color="k", lw=.6)
    ax[1].set(xlabel="x [m]", ylabel=r"$C_f/C_{f,FS} - 1$ [%]", title=f"Skin friction vs Falkner-Skan, N = {sweep.N.iloc[0]}",
              xlim=(0.2, 1), ylim=(-2, 2))
    ax[1].grid(alpha=.3)
    fig.tight_layout(); fig.savefig(outdir / "profiles_cf.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.8, 4.4))
    h = 1.0 / conv.N.values
    for col, sty, lab in (("cf_x06", "o-", r"$C_f$ at x = 0.6, wallShearStress"),
                          ("cf2_x06", "o--", r"$C_f$ at x = 0.6, 2nd-order wall fit"), ("prof_maxerr", "s-", r"max $|u/U_e - f'|$"),
                          ("dstar_maxrel", "^-", r"$\delta^*$ (relative)")):
        ax.loglog(h, np.abs(conv[col]), sty, label=lab)
    y0 = abs(conv.cf_x06.iloc[0])
    ax.loglog(h, y0 * (h / h[0]) ** 2, "k:", lw=.8); ax.text(h[-1], y0 * (h[-1] / h[0]) ** 2, " slope 2", fontsize=8)
    ax.set(xlabel="1/N (N = cells along the wall)", ylabel="difference from theory [-]",
           title=f"Grid study, beta = {conv.beta.iloc[0]:+.2f}")
    ax.legend(fontsize=8); ax.grid(True, which="both", alpha=.3)
    fig.tight_layout(); fig.savefig(outdir / "convergence.png", dpi=150); plt.close(fig)


if __name__ == "__main__":
    allr, conv, summary = main(*sys.argv[1:3])
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(allr.to_string(index=False, float_format=lambda v: f"{v:.4g}"))
        print(conv.filter(regex="^(p_|rich_)").to_string(float_format=lambda v: f"{v:.4g}"))
    print(json.dumps(summary, indent=2, default=float))
