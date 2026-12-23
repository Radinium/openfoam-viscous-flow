"""P20/P23/P24 post-processing: laminar flat plate (simpleFoam) vs Blasius.

Usage: python post/p20_post.py [runs_dir] [out_dir]
  defaults: cases/p20_flat_plate/runs  results/p20
Per run (Re_L, N) it extracts, from the plate-block columns of the structured mesh:
  wall shear (the solver's own wall flux nu u_P / y_P), C_f(x),
  displacement and momentum thickness delta*(x), theta(x) (midpoint rule, U_inf = 1),
  drag C_D = int C_f dx, and three control-volume drag estimates at the trailing edge.
Writes cf_<run>.csv, integral_<run>.csv, drag.csv, convergence.csv, profiles.csv,
summary.json, web.json (compact data for the docs pages) and PNG plots.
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
import p20_flat_plate as bl  # noqa: E402

U_INF = 1.0                       # must match cases/p20_flat_plate (scaled: U = 1, L = 1, nu = 1/Re_L)
X_PROFILES = (0.05, 0.2, 0.5, 1.0)


def latest(case):
    return max((d for d in Path(case).iterdir() if d.is_dir() and re.fullmatch(r"\d+(\.\d+)?", d.name) and float(d.name) > 0),
               key=lambda d: float(d.name))


def columns(case):
    """Plate-block columns: x centres, y centres, cell heights, u, v (each (nX, nY))."""
    t = latest(case)
    C = ofio.read_internal(t / "C")
    U = ofio.read_internal(t / "U")
    p = ofio.read_internal(t / "p")
    m = (C[:, 0] > 0) & (C[:, 0] < 1)
    xs = np.unique(np.round(C[m, 0], 8))
    X, Y, DY, Uu, Vv = [], [], [], [], []
    for x in xs:
        k = np.where(m & np.isclose(C[:, 0], x, rtol=0, atol=2e-8))[0]
        k = k[np.argsort(C[k, 1])]
        y = C[k, 1]
        dy = np.empty_like(y); f = 0.0
        for i, yc in enumerate(y):
            dy[i] = 2 * (yc - f); f += dy[i]
        X.append(x); Y.append(y); DY.append(dy); Uu.append(U[k, 0]); Vv.append(U[k, 1])
    return np.array(X), np.array(Y), np.array(DY), np.array(Uu), np.array(Vv), C, U, p


def params(case):
    txt = Path(case, "system/caseParams").read_text()
    g = lambda k: float(re.search(rf"^{k}\s+([^;]+);", txt, re.M).group(1))
    return g("ReL"), g("nu"), g("H")


def _column(C, U, p, x):
    k = np.where(np.isclose(C[:, 0], x, rtol=0, atol=2e-8))[0]
    k = k[np.argsort(C[k, 1])]
    y = C[k, 1]; dy = np.empty_like(y); f = 0.0
    for i, yc in enumerate(y):
        dy[i] = 2 * (yc - f); f += dy[i]
    return dy, U[k, 0], p[k]


def box_cv(C, U, p):
    """Drag per unit span / rho from a momentum balance on the whole domain box:
    inlet column + outlet column + top row (cell values, midpoint rule; viscous normal stresses neglected).
    Also returns the wake momentum thickness at the outlet with U_inf = 1 (valid only if p = p_inf there)."""
    xs = np.unique(np.round(C[:, 0], 8))
    dyi, ui, pin = _column(C, U, p, xs[0])
    dyo, uo, po = _column(C, U, p, xs[-1])
    ytop = C[:, 1].max(); k = np.where(np.isclose(C[:, 1], ytop, rtol=0, atol=2e-8))[0]; k = k[np.argsort(C[k, 0])]
    xt = C[k, 0]; xe = np.r_[xt[0] - (xt[1] - xt[0]) / 2, (xt[1:] + xt[:-1]) / 2, xt[-1] + (xt[-1] - xt[-2]) / 2]
    dxt = np.diff(xe)
    M_in, M_out = np.sum(ui**2 * dyi), np.sum(uo**2 * dyo)
    P_in, P_out = np.sum(pin * dyi), np.sum(po * dyo)
    M_top = np.sum(U[k, 0] * U[k, 1] * dxt)
    return dict(D_box=float(M_in + P_in - M_out - P_out - M_top), P_in=float(P_in), P_out=float(P_out),
                M_top=float(M_top), theta_wake=float(np.sum(uo * (1 - uo) * dyo)), x_out=float(xs[-1]))


def analyse(case):
    ReL, nu, H = params(case)
    X, Y, DY, Uu, Vv, C, U, p = columns(case)
    # wall shear on the plate patch: nu u_P / y_P (what wallShearStress reports)
    Cf_, S, own = ofio.patch_geometry(case, "plate")
    order = np.argsort(Cf_[:, 0])
    xf, dx, own = Cf_[order, 0], np.abs(S[order, 1]) / 0.01, own[order]
    tau = nu * U[own, 0] / C[own, 1]
    cf = 2 * tau / U_INF**2
    CD = float(np.sum(cf * dx))                                     # one side, per unit span, / (q L)
    # integral thicknesses up to the edge of the layer, with the local edge velocity U_e
    # (the NS outer flow is not exactly U_inf: displacement and trailing-edge effects).
    # Edge: eta = y sqrt(U/(nu x)) = 8 (1.6 delta_99), the same for every column so the
    # thicknesses vary smoothly in x; U_e = u there (linear interpolation, partial last cell).
    nX = len(X)
    ue, dstar, theta, iedge = np.empty(nX), np.empty(nX), np.empty(nX), np.empty(nX, int)
    for j in range(nX):
        ye = min(8 * np.sqrt(nu * X[j] / U_INF), Y[j][-1])
        top = np.r_[0, np.cumsum(DY[j])][1:]                       # upper face of each cell
        i = int(np.searchsorted(top, ye)); i = min(i, len(top) - 1)
        iedge[j] = i; ue[j] = float(np.interp(ye, Y[j], Uu[j]))
        w = DY[j][:i + 1].copy(); w[i] = ye - (top[i] - DY[j][i])   # clip the last cell at y_e
        r = Uu[j][:i + 1] / ue[j]
        dstar[j], theta[j] = np.sum((1 - r) * w), np.sum(r * (1 - r) * w)
    # drag from the shear up to the last column centre (for the CV comparison at the same x)
    xe = X[-1]
    x_edges = np.r_[0, np.cumsum(dx)]
    D_shear_xe = float(np.sum(cf[x_edges[1:] <= xe + 1e-12] * dx[x_edges[1:] <= xe + 1e-12]) +
                       cf[np.searchsorted(x_edges, xe) - 1] * (xe - x_edges[np.searchsorted(x_edges, xe) - 1])) / 2
    i_e = iedge[-1]; u_e, dy_e = Uu[-1][:i_e + 1], DY[-1][:i_e + 1]
    D_theta = float(ue[-1]**2 * theta[-1])                          # rho U_e^2 theta (kinematic, per unit span)
    D_naive = float(np.sum((ue[-1]**2 - u_e**2) * dy_e))            # ignores the outflow through the top
    box = box_cv(C, U, p)
    return dict(**box, ReL=ReL, nu=nu, H=H, N=len(X), X=X, Y=Y, DY=DY, Uu=Uu, Vv=Vv, xf=xf, dx=dx, cf=cf, CD=CD,
                dstar=dstar, theta=theta, ue=ue, xe=xe, D_shear_xe=D_shear_xe, D_theta=D_theta, D_naive=D_naive)


def main(runs=ROOT / "cases/p20_flat_plate/runs", outdir=ROOT / "results/p20"):
    runs, outdir = Path(runs), Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    R = {}
    for case in sorted(runs.glob("Re*_N*")):
        a = analyse(case); R[(int(a["ReL"]), a["N"])] = a
        rex = a["xf"] / a["nu"]
        pd.DataFrame(dict(x=a["xf"], Re_x=rex, Cf=a["cf"], Cf_sqrtRex=a["cf"] * np.sqrt(rex), Cf_blasius=bl.cf(a["xf"], 1, a["nu"]))
                     ).to_csv(outdir / f"cf_{case.name}.csv", index=False, float_format="%.8e")
        rx = a["X"] / a["nu"]
        pd.DataFrame(dict(x=a["X"], Re_x=rx, U_e=a["ue"], dstar=a["dstar"], theta=a["theta"],
                          dstar_blasius=bl.DSTAR * a["X"] / np.sqrt(rx), theta_blasius=bl.THETA * a["X"] / np.sqrt(rx))
                     ).to_csv(outdir / f"integral_{case.name}.csv", index=False, float_format="%.8e")
    drag = pd.DataFrame([dict(ReL=k[0], N=k[1], CD=a["CD"], CD_blasius=float(bl.cd_blasius(k[0])), CD_te=float(bl.cd_te(k[0])),
                              x_e=a["xe"], D_shear=a["CD"] / 2, D_shear_xe=a["D_shear_xe"], D_theta=a["D_theta"], D_naive=a["D_naive"],
                              D_box=a["D_box"], P_in=a["P_in"], P_out=a["P_out"], M_top=a["M_top"], theta_wake=a["theta_wake"], x_out=a["x_out"])
                         for k, a in sorted(R.items())])
    drag.to_csv(outdir / "drag.csv", index=False, float_format="%.8e")
    g = drag[drag.ReL == 10000].sort_values("N")
    conv = g[["N", "CD"]].copy()
    cd = g.CD.values
    conv["CD_change"] = np.r_[np.nan, np.diff(cd)]
    conv.to_csv(outdir / "convergence.csv", index=False, float_format="%.8e")
    p_obs = float(np.log2(abs(cd[1] - cd[0]) / abs(cd[2] - cd[1]))) if len(cd) >= 3 else float("nan")
    cd_rich = float(cd[-1] + (cd[-1] - cd[-2]) / (2**p_obs - 1)) if len(cd) >= 3 else float("nan")
    fine = R[(10000, int(g.N.max()))]
    # profiles at a few stations for the finest Re = 1e4 grid and the Re = 100 run
    rows = []
    for key in [(10000, int(g.N.max())), (100, 200)]:
        if key not in R:
            continue
        a = R[key]
        for xs in X_PROFILES:
            j = int(np.argmin(abs(a["X"] - xs)))
            x = a["X"][j]
            ub, vb = bl.velocity(x, a["Y"][j], 1, a["nu"])
            for y, u, v, u0, v0 in zip(a["Y"][j], a["Uu"][j], a["Vv"][j], ub, vb):
                rows.append(dict(ReL=key[0], N=key[1], x=x, y=y, eta=y * np.sqrt(1 / (a["nu"] * x)), u=u, v=v, u_blasius=u0, v_blasius=v0))
    prof = pd.DataFrame(rows); prof.to_csv(outdir / "profiles.csv", index=False, float_format="%.8e")
    # profile error at x = 0.5, Re = 1e4 (eta < 8)
    q = prof[(prof.ReL == 10000) & np.isclose(prof.x, prof[prof.ReL == 10000].x.unique()[np.argmin(abs(prof[prof.ReL == 10000].x.unique() - 0.5))]) & (prof.eta < 8)]
    # von Karman check: d theta/dx vs Cf/2 on the finest grid, 0.1 < x < 0.9
    X, th, ue, ds = fine["X"], fine["theta"], fine["ue"], fine["dstar"]
    tw = np.interp(X, fine["xf"], fine["cf"]) / 2                     # tau_w / (rho U_inf^2)
    lhs = np.gradient(ue**2 * th, X) + ue * np.gradient(ue, X) * ds   # d(Ue^2 theta)/dx + Ue Ue' delta*
    sel = (X > 0.1) & (X < 0.6)
    vk = float(np.max(np.abs(lhs[sel] - tw[sel]) / tw[sel]))
    j9 = int(np.argmin(abs(X - 0.9))); vk9 = float(lhs[j9] / tw[j9] - 1)
    summary = dict(
        solver="simpleFoam (OpenFOAM ESI v2412), laminar, SIMPLEC, linearUpwind",
        scaling="U = 1 m/s, L = 1 m, nu = 1/Re_L; domain height and slip/wake lengths 50/sqrt(Re_L)",
        runs=[f"Re{k[0]}_N{k[1]}" for k in sorted(R)],
        CD_Re1e4={str(int(n)): float(c) for n, c in zip(g.N, g.CD)},
        CD_Re1e4_observed_order=p_obs, CD_Re1e4_richardson=cd_rich,
        CD_blasius_Re1e4=float(bl.cd_blasius(1e4)), CD_te_Re1e4=float(bl.cd_te(1e4)),
        profile_maxerr_u_x0p5_Re1e4=float(np.max(np.abs(q.u - q.u_blasius))),
        von_karman_max_rel_err_0p1_0p6=vk, von_karman_rel_err_x0p9=vk9,
        theta_L_Re1e4=float(fine["theta"][-1]), theta_L_blasius=float(bl.THETA * fine["X"][-1] / np.sqrt(fine["X"][-1] / fine["nu"])),
        D_shear_xe=fine["D_shear_xe"], D_theta_xe=fine["D_theta"], D_naive_xe=fine["D_naive"], x_e=fine["xe"],
    )
    (outdir / "summary.json").write_text(json.dumps(summary, indent=2))
    web(R, drag, outdir)
    plots(R, drag, prof, outdir)
    return drag, summary


def web(R, drag, outdir):
    """Compact data for the P20/P23/P24 docs pages (embedded in the HTML)."""
    out = {"drag": drag.round(10).to_dict("records"), "runs": {}}
    for (Re, N), a in sorted(R.items()):
        if N != 200 and Re != 10000:
            continue
        stride = max(1, len(a["X"]) // 100)
        cols = list(range(0, len(a["X"]), stride)) + [len(a["X"]) - 1]
        cols = sorted(set(cols))
        out["runs"][f"{Re}_{N}"] = dict(
            ReL=Re, N=N, H=a["H"],
            xf=[float(f"{v:.6e}") for v in a["xf"]], cf=[float(f"{v:.6e}") for v in a["cf"]],
            X=[float(f"{a['X'][j]:.6e}") for j in cols],
            dstar=[float(f"{a['dstar'][j]:.6e}") for j in cols], ue=[float(f"{a['ue'][j]:.6f}") for j in cols], theta=[float(f"{a['theta'][j]:.6e}") for j in cols],
            prof={f"{a['X'][j]:.4f}": dict(y=[float(f"{v:.5e}") for v in a["Y"][j]], u=[float(f"{v:.6f}") for v in a["Uu"][j]],
                                            v=[float(f"{v:.6e}") for v in a["Vv"][j]], dy=[float(f"{v:.5e}") for v in a["DY"][j]])
                  for j in [int(np.argmin(abs(a["X"] - xs))) for xs in (0.02, 0.05, 0.1, 0.2, 0.5, 1.0)]} if N == 200 or Re == 10000 else {})
    (outdir / "web.json").write_text(json.dumps(out, separators=(",", ":")))


def plots(R, drag, prof, outdir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    for (Re, N), a in sorted(R.items()):
        if N != 200:
            continue
        rex = a["xf"] / a["nu"]
        ax[0].semilogx(rex, a["cf"] * np.sqrt(rex), "-", lw=1.3, label=fr"$Re_L$ = {Re}")
    ax[0].axhline(2 * bl.FPP0, color="k", ls="--", lw=1, label="Blasius 0.664")
    ax[0].set(xlabel=r"$Re_x$", ylabel=r"$C_f\sqrt{Re_x}$", ylim=(0.4, 1.6), title="Local skin friction (N = 200)")
    ax[0].legend(fontsize=8); ax[0].grid(alpha=.3, which="both")
    d = drag[drag.N == 200].sort_values("ReL")
    re = np.logspace(1.3, 4.2, 100)
    ax[1].loglog(re, bl.cd_blasius(re), "k--", lw=1, label=r"Blasius $1.328/\sqrt{Re_L}$")
    ax[1].loglog(re, bl.cd_te(re), "k-", lw=1, label=r"$+\,2.660\,Re_L^{-7/8}$ (trailing edge)")
    ax[1].loglog(d.ReL, d.CD, "o", label="simpleFoam, N = 200")
    ax[1].set(xlabel=r"$Re_L$", ylabel=r"$C_D$ (one side)", title="Plate drag")
    ax[1].legend(fontsize=8); ax[1].grid(alpha=.3, which="both")
    fig.tight_layout(); fig.savefig(outdir / "cf_cd.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    ee = np.linspace(0, 8, 300)
    f, fp, _ = bl.blasius(ee)
    for i, Re in enumerate((10000, 100)):
        ax[i].plot(fp, ee, "k-", lw=1.5, label="Blasius")
        for x in sorted(prof[prof.ReL == Re].x.unique()):
            s = prof[(prof.ReL == Re) & (prof.x == x)]
            ax[i].plot(s.u, s.eta, ".", ms=3, label=f"x/L = {x:.3f}")
        ax[i].set(xlabel=r"$u/U$", ylabel=r"$\eta = y\sqrt{U/\nu x}$", ylim=(0, 8), title=fr"$Re_L$ = {Re}")
        ax[i].legend(fontsize=8); ax[i].grid(alpha=.3)
    fig.tight_layout(); fig.savefig(outdir / "profiles.png", dpi=150); plt.close(fig)


if __name__ == "__main__":
    drag, summary = main(*sys.argv[1:3])
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(drag.to_string(index=False, float_format=lambda v: f"{v:.5e}"))
    print(json.dumps(summary, indent=2))
