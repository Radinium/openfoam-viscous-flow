"""P27 post-processing: mixing-layer profiles vs the similarity solution, grid study.

Usage: python post/p27_post.py [runs_dir] [out_dir]
  defaults: cases/p27_shear_layer/runs  results/p27
Writes profile_<run>_x<x>.csv, delta_omega_<run>.csv, stations.csv, convergence.csv, summary.json, PNGs.
"""
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "ref"), str(ROOT / "post")]
import ofio  # noqa: E402
import p27_shear_layer as ref  # noqa: E402

U1, LAM, NU = 1.0, 0.5, 1e-4    # must match cases/p27_shear_layer/system/caseParams
STATIONS = (0.25, 0.5, 0.75)    # [m], Re_x = 2500, 5000, 7500; away from inlet and outlet
ETA_WIN = 8.0                   # error window |eta - c| < 8 (the layer; outside both are flat)


def latest_time(case):
    times = [d for d in Path(case).iterdir() if d.is_dir() and re.fullmatch(r"[0-9.eE+-]+", d.name)]
    return max(times, key=lambda d: float(d.name))


def fields(case):
    """Cell centres and U as (2*ny, nx) arrays (both blocks stacked, y increasing)."""
    params = (Path(case) / "system/caseParams").read_text()
    nx = int(re.search(r"^nx\s+(\d+);", params, re.M).group(1))
    ny = int(re.search(r"^ny\s+(\d+);", params, re.M).group(1))
    t = latest_time(case)
    C, U = ofio.read_internal(t / "C"), ofio.read_internal(t / "U")
    X = np.concatenate([C[:nx * ny].reshape(ny, nx, 3), C[nx * ny:].reshape(ny, nx, 3)])
    V = np.concatenate([U[:nx * ny].reshape(ny, nx, 3), U[nx * ny:].reshape(ny, nx, 3)])
    assert np.all(np.diff(X[:, 0, 1]) > 0)
    return nx, ny, X, V


def station(X, V, xs):
    """u(y) at x = xs, linear in x between the two neighbouring cell columns."""
    xc = X[0, :, 0]
    i = np.searchsorted(xc, xs) - 1
    w = (xs - xc[i]) / (xc[i + 1] - xc[i])
    return X[:, i, 1], (1 - w) * V[:, i, 0] + w * V[:, i + 1, 0]


def compare(y, u, xs):
    """Fit the eta-shift of the similarity shape to the edge-normalised profile."""
    eta = y * np.sqrt(U1 / (NU * xs))
    u_lo, u_hi = u[0], u[-1]                       # free-stream values at this station
    g = (u - u_lo) / (u_hi - u_lo)                 # 0 ... 1
    G = lambda c: (ref.fprime(eta - c, LAM) - LAM) / (1 - LAM)
    c = minimize_scalar(lambda c: np.sum((g - G(c))[np.abs(eta - c) < ETA_WIN] ** 2 * np.gradient(eta)[np.abs(eta - c) < ETA_WIN]),
                        bounds=(-3, 3), method="bounded", options=dict(xatol=1e-10)).x
    win = np.abs(eta - c) < ETA_WIN
    e = g - G(c)
    w = np.gradient(eta)
    dudy = np.gradient(u, y)
    d_om = (u_hi - u_lo) / dudy.max()
    return dict(eta=eta, g=g, G=G(c), err=e), dict(
        shift_eta=c, u_lo=u_lo, u_hi=u_hi,
        L2_shape=float(np.sqrt(np.sum(e[win] ** 2 * w[win]) / np.sum(w[win]))),
        Linf_shape=float(np.abs(e[win]).max()),
        delta_omega=float(d_om),
        delta_omega_ref=float(ref.vorticity_thickness(LAM) * np.sqrt(NU * xs / U1)),
    )


def main(runs=ROOT / "cases/p27_shear_layer/runs", outdir=ROOT / "results/p27"):
    runs, outdir = Path(runs), Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    rows, profs, grids = [], {}, {}
    for case in sorted(runs.glob("nx*")):
        nx, ny, X, V = fields(case)
        grids[nx] = (X, V)
        xc = X[0, :, 0]
        dom = (V[-1, :, 0] - V[0, :, 0]) / np.gradient(V[:, :, 0], X[:, 0, 1], axis=0).max(axis=0)
        pd.DataFrame(dict(x=xc, delta_omega=dom)).to_csv(outdir / f"delta_omega_{case.name}.csv",
                                                         index=False, float_format="%.8e")
        for xs in STATIONS:
            y, u = station(X, V, xs)
            p, r = compare(y, u, xs)
            pd.DataFrame(dict(y=y, u=u, eta=p["eta"], g=p["g"], g_sim=p["G"])).to_csv(
                outdir / f"profile_{case.name}_x{xs:.2f}.csv", index=False, float_format="%.10e")
            profs[(nx, xs)] = (y, u, p)
            rows.append(dict(nx=nx, ny_total=2 * ny, cells=nx * 2 * ny, x=xs, Re_x=U1 * xs / NU, **r))
    st = pd.DataFrame(rows)
    st["delta_omega_relerr"] = st.delta_omega / st.delta_omega_ref - 1
    st.to_csv(outdir / "stations.csv", index=False, float_format="%.6e")

    # self-convergence at each station: differences between successive grids
    nxs = sorted(grids)
    conv = []
    for xs in STATIONS:
        yf, uf, _ = profs[(nxs[-1], xs)]
        prev = None
        for nx in nxs:
            y, u, _ = profs[(nx, xs)]
            r = st[(st.nx == nx) & (st.x == xs)].iloc[0]
            row = dict(x=xs, nx=nx, delta_omega=r.delta_omega, L2_shape=r.L2_shape, shift_eta=r.shift_eta)
            if prev is not None:
                yp, up = prev
                yy = y[np.abs(y) < 0.15]
                row["dU_prev_L2"] = float(np.sqrt(np.mean((np.interp(yy, yp, up) - np.interp(yy, y, u)) ** 2)))
            prev = (y, u)
            conv.append(row)
    conv = pd.DataFrame(conv)
    for xs in STATIONS:
        m = conv.x == xs
        d = conv.loc[m, "dU_prev_L2"].values
        conv.loc[m, "p_dU"] = np.r_[np.nan, np.nan, np.log2(d[1:-1] / d[2:])] if len(d) >= 3 else np.nan
        dw = conv.loc[m, "delta_omega"].values
        conv.loc[m, "p_delta_omega"] = np.r_[np.nan, np.nan, np.log2(np.abs(dw[1] - dw[0]) / np.abs(dw[2] - dw[1]))]
        # Richardson-extrapolated vorticity thickness from the two finest grids
        p_ = conv.loc[m, "p_delta_omega"].values[-1]
        conv.loc[m, "delta_omega_rich"] = dw[2] + (dw[2] - dw[1]) / (2 ** p_ - 1)
    conv.to_csv(outdir / "convergence.csv", index=False, float_format="%.6e")

    f = st[st.nx == nxs[-1]]
    cm = conv[conv.nx == nxs[-1]]
    summary = dict(
        solver="simpleFoam (OpenFOAM ESI v2412), laminar, linearUpwind",
        U1_m_s=U1, U2_m_s=LAM * U1, nu_m2_s=NU, stations_m=list(STATIONS),
        finest_cells=int(f.cells.iloc[0]),
        finest_L2_shape=dict(zip(map(str, f.x), f.L2_shape.round(6))),
        finest_delta_omega_relerr=dict(zip(map(str, f.x), f.delta_omega_relerr.round(6))),
        shift_eta=dict(zip(map(str, f.x), f.shift_eta.round(4))),
        edge_speedup_fast=float(f.u_hi.max() / U1 - 1),
        observed_order_profile=dict(zip(map(str, cm.x), cm.p_dU.round(3))),
        observed_order_delta_omega=dict(zip(map(str, cm.x), cm.p_delta_omega.round(3))),
        delta_omega_ref_coeff=float(ref.vorticity_thickness(LAM)),
    )
    (outdir / "summary.json").write_text(json.dumps(summary, indent=2))
    plots(profs, st, conv, grids, nxs, outdir)
    return st, conv, summary


def plots(profs, st, conv, grids, nxs, outdir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    ee = np.linspace(-8, 8, 400)
    ax[0].plot((ref.fprime(ee, LAM) - LAM) / (1 - LAM), ee, "k-", lw=1.6, label="similarity")
    for xs, c in zip(STATIONS, ("C0", "C1", "C2")):
        _, _, p = profs[(nxs[-1], xs)]
        r = st[(st.nx == nxs[-1]) & (st.x == xs)].iloc[0]
        k = np.abs(p["eta"] - r.shift_eta) < 8
        ax[0].plot(p["g"][k][::3], (p["eta"] - r.shift_eta)[k][::3], "o", ms=3, mfc="none", color=c,
                   label=f"simpleFoam, x = {xs} m ($Re_x$ = {xs/NU:.0f})")
        ax[1].plot(p["err"][k], (p["eta"] - r.shift_eta)[k], color=c, label=f"x = {xs} m")
    ax[0].set(xlabel=r"$(u-u_2)/(u_1-u_2)$ [-]", ylabel=r"$\eta - c = y\sqrt{U_1/\nu x} - c$ [-]",
              title=f"Mixing layer, $U_2/U_1$ = {LAM}, finest grid")
    ax[0].legend(fontsize=8); ax[0].grid(alpha=.3)
    ax[1].set(xlabel="shape error [-]", ylabel=r"$\eta - c$ [-]", title="Difference from similarity, finest grid")
    ax[1].legend(fontsize=8); ax[1].grid(alpha=.3)
    fig.tight_layout(); fig.savefig(outdir / "profiles.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    xx = np.linspace(0.02, 1, 200)
    ax[0].plot(xx, ref.vorticity_thickness(LAM) * np.sqrt(NU * xx / U1) * 1e3, "k-", label=r"similarity $4.09\sqrt{\nu x/U_1}$")
    for nx in nxs:
        X, V = grids[nx]
        xs = X[0, :, 0]; keep = (xs > 0.02) & (xs < 0.97)
        dU = V[-1, :, 0] - V[0, :, 0]
        dom = dU / np.gradient(V[:, :, 0], X[:, 0, 1], axis=0).max(axis=0)
        ax[0].plot(xs[keep], dom[keep] * 1e3, "--", lw=1, label=f"simpleFoam, nx = {nx}")
    ax[0].set(xlabel="x [m]", ylabel=r"vorticity thickness $\delta_\omega$ [mm]", title="Growth of the layer")
    ax[0].legend(fontsize=8); ax[0].grid(alpha=.3)
    for xs, mk in zip(STATIONS, "os^"):
        d = conv[(conv.x == xs) & conv.dU_prev_L2.notna()]
        ax[1].loglog(1 / d.nx * 60, d.dU_prev_L2, mk + "-", label=f"x = {xs} m")
    h = np.array([0.5, 0.25]); y0 = conv.dU_prev_L2.dropna().max() * 1.15
    ax[1].loglog(h, y0 * (h / 0.5) ** 2, "k:", lw=.8); ax[1].text(0.25, y0 * 0.25, " slope 2", fontsize=8)
    ax[1].set(xlabel=r"$h/h_{60}$ of the finer grid in each pair [-]", ylabel=r"$\|u_{2h}-u_h\|_2$ [m/s]",
              title="Self-convergence of u(y)")
    ax[1].legend(fontsize=8); ax[1].grid(True, which="both", alpha=.3)
    fig.tight_layout(); fig.savefig(outdir / "convergence.png", dpi=150); plt.close(fig)


if __name__ == "__main__":
    st, conv, summary = main(*sys.argv[1:3])
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(st.drop(columns=["ny_total"]).to_string(index=False, float_format=lambda v: f"{v:.4e}"))
        print(conv.to_string(index=False, float_format=lambda v: f"{v:.4e}"))
    print(json.dumps(summary, indent=2))
