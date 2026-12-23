"""P35 post-processing: laminar plane jet and far wake.

Usage: python post/p35_post.py [cases_dir] [out_dir]
  defaults: cases  results/p35   (reads cases/p35_jet/runs and cases/p35_wake/runs)
Per mesh and per flow: centreline decay, half-width, conserved momentum
integral along x, profiles at stations, errors against the similarity solution.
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
from p35_jet_wake import Jet, Wake  # noqa: E402

Y_TOP = 0.15                 # domain height [m], both cases
FLOWS = {
    "jet": dict(ref=Jet(K=2e-4, nu=1e-5), x0=0.05, X=0.4, stations=(0.1, 0.2, 0.3)),
    "wake": dict(ref=Wake(U=1.0, m=5.6e-4, nu=1e-4), x0=0.1, X=1.0, stations=(0.2, 0.5, 0.8)),
}


def latest(case):
    t = [d for d in case.iterdir() if d.is_dir() and re.fullmatch(r"[0-9.eE+-]+", d.name)]
    return max(t, key=lambda d: float(d.name))


def columns(case):
    t = latest(case)
    U = ofio.read_internal(t / "U"); C = ofio.read_internal(t / "C"); V = ofio.read_internal(t / "V")
    P = ofio.read_internal(t / "p")
    xs = np.unique(np.round(C[:, 0], 12))
    cols = []
    for xc in xs:
        m = np.where(np.isclose(C[:, 0], xc, rtol=0, atol=1e-12))[0]
        m = m[np.argsort(C[m, 1])]
        cols.append((xc, C[m, 1], U[m, 0], U[m, 1], V[m], P[m]))
    return cols, len(U)


def axis_value(y, f):
    """Even function: fit f = a + b y^2 through the first two cells, return a."""
    y2 = y[:2] ** 2
    return f[0] - (f[1] - f[0]) / (y2[1] - y2[0]) * y2[0]


def analyse(kind, case, ref=None):
    fl = FLOWS[kind]; ref = ref or fl["ref"]
    cols, ncells = columns(case)
    rows = []
    for xc, y, u, v, Vc, p in cols:
        dy = Vc / (Vc.sum() / Y_TOP)       # cell heights (uniform x spacing per column)
        if kind == "jet":
            c = axis_value(y, u); inv = 2 * np.sum(u**2 * dy); inv_ns = 2 * np.sum((u**2 + p) * dy)
            half = np.interp(0.5, (u / c)[::-1], y[::-1])
            ce, inve, he = ref.uc(xc), ref.K, ref.half_width(xc)
        else:
            d = ref.U - u
            c = axis_value(y, d); inv = 2 * np.sum(u * d * dy); inv_ns = inv - 2 * np.sum(p * dy)
            half = np.interp(0.5, (d / c)[::-1], y[::-1])
            ce, he = ref.u1c(xc), ref.half_width(xc)
            # int u (U - u) dy of the inlet profile = U m - int u1^2 dy (exactly conserved
            # by the boundary-layer equations; the linear theory conserves U m)
            a, b = ref.u1c(fl["x0"]), ref.U / (4 * ref.nu * fl["x0"])
            inve = ref.U * ref.m - a**2 * np.sqrt(np.pi / (2 * b))
        rows.append(dict(x=xc, centre=c, centre_exact=ce, half=half, half_exact=he,
                         invariant=inv, invariant_ns=inv_ns, invariant_exact=inve))
    line = pd.DataFrame(rows)
    # power-law fits over the downstream part of the domain (x >= 2 x0, 10% away from the outlet)
    m = (line.x >= 2 * fl["x0"]) & (line.x <= 0.9 * fl["X"])
    p_c = np.polyfit(np.log(line.x[m]), np.log(line.centre[m]), 1)[0]
    p_h = np.polyfit(np.log(line.x[m]), np.log(line.half[m]), 1)[0]
    out = dict(exp_centre=float(p_c), exp_half=float(p_h),
               inv_drift=float(line.invariant[m].max() / line.invariant[m].min() - 1),
               inv_ns_drift=float(line.invariant_ns[m].max() / line.invariant_ns[m].min() - 1),
               centre_err_end=float(line.centre.iloc[-3] / line.centre_exact.iloc[-3] - 1),
               inv_rel_err_mean=float(line.invariant[m].mean() / line.invariant_exact[0] - 1))
    profs = {}
    for xs in fl["stations"]:
        xc, y, u, v, Vc, p = min(cols, key=lambda c: abs(c[0] - xs))
        ue = ref.u(xc, y)
        if kind == "jet":
            sc = ref.uc(xc); eta = ref.eta(xc, y)
        else:
            sc = ref.u1c(xc); eta = y / ref.half_width(xc)
        e = (u - ue) / sc
        w = Vc / Vc.sum()
        msk = eta < 3
        out[f"L2_u_x{xs}"] = float(np.sqrt((w[msk] * e[msk] ** 2).sum() / w[msk].sum()))
        profs[xs] = pd.DataFrame(dict(x=xc, y=y, eta=eta, u=u, v=v, u_exact=ue, v_exact=ref.v(xc, y)))
    return line, profs, out, ncells


def main(cases=ROOT / "cases", outdir=ROOT / "results/p35"):
    cases, outdir = Path(cases), Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    rows, store = [], {}
    for kind in FLOWS:
        for case in sorted((cases / f"p35_{kind}" / "runs").glob("nx*")):
            line, profs, out, nc = analyse(kind, case)
            nx = int(case.name[2:])
            line.to_csv(outdir / f"{kind}_line_{case.name}.csv", index=False, float_format="%.10e")
            for xs, d in profs.items():
                d.to_csv(outdir / f"{kind}_profile_x{xs}_{case.name}.csv", index=False, float_format="%.10e")
            store[kind, nx] = (line, profs)
            rows.append(dict(flow=kind, nx=nx, ny=2 * nx // 3, cells=nc, **out))
    conv = pd.DataFrame(rows).sort_values(["flow", "nx"]).reset_index(drop=True)
    for c in [c for c in conv if c.startswith("L2_")]:
        v = conv[c].values
        p = np.r_[np.nan, np.log2(v[:-1] / v[1:])]
        p[conv.flow.ne(conv.flow.shift()).values] = np.nan
        conv[f"p_{c}"] = p
    # mesh-to-mesh differences of the centreline value (Richardson): the model error
    # (boundary-layer / linear theory vs Navier-Stokes) does not shrink with h,
    # so the order of the scheme is measured against the next finer mesh instead
    conv["d_centre_next"] = np.nan
    for kind in FLOWS:
        ns = sorted(n for k, n in store if k == kind)
        xs = np.linspace(2 * FLOWS[kind]["x0"], 0.9 * FLOWS[kind]["X"], 200)
        cs = {n: np.interp(xs, store[kind, n][0].x, store[kind, n][0].centre) for n in ns}
        for a, b in zip(ns[:-1], ns[1:]):
            d = np.sqrt(np.mean(((cs[a] - cs[b]) / cs[b]) ** 2))
            conv.loc[(conv.flow == kind) & (conv.nx == a), "d_centre_next"] = d
        if len(ns) >= 3:
            d = conv[(conv.flow == kind)].d_centre_next.values
            conv.loc[(conv.flow == kind) & (conv.nx == ns[1]), "p_mesh"] = np.log2(d[0] / d[1])
    conv.to_csv(outdir / "convergence.csv", index=False, float_format="%.6e")
    # wake defect study: same mesh, inlet defect scaled by s
    drows = []
    base = conv[(conv.flow == "wake") & (conv.nx == 144)]
    if len(base):
        drows.append(dict(s=1.0, defect_inlet=FLOWS["wake"]["ref"].u1c(0.1), **base.iloc[0][["exp_centre", "exp_half", "centre_err_end", "inv_drift", "inv_ns_drift"]].to_dict()))
    for case in sorted((cases / "p35_wake" / "runs" / "defect").glob("s*")):
        sc = float(case.name[1:]); r0 = FLOWS["wake"]["ref"]
        rr = Wake(U=r0.U, m=r0.m * sc, nu=r0.nu)
        line, profs, out, nc = analyse("wake", case, rr)
        line.to_csv(outdir / f"wake_line_defect_{case.name}.csv", index=False, float_format="%.10e")
        drows.append(dict(s=sc, defect_inlet=rr.u1c(0.1), **{k: out[k] for k in ("exp_centre", "exp_half", "centre_err_end", "inv_drift", "inv_ns_drift")}))
    defect = pd.DataFrame(drows).sort_values("s").reset_index(drop=True)
    defect.to_csv(outdir / "wake_defect_study.csv", index=False, float_format="%.6e")
    summary = dict(solver="simpleFoam, laminar, 2D half domain (OpenFOAM ESI v2412)")
    for kind, fl in FLOWS.items():
        f = conv[conv.flow == kind].iloc[-1]; r = fl["ref"]
        summary[kind] = dict(
            finest_nx=int(f.nx), finest_cells=int(f.cells),
            exponent_centreline=f.exp_centre, exponent_centreline_exact=-1 / 3 if kind == "jet" else -0.5,
            exponent_half_width=f.exp_half, exponent_half_width_exact=2 / 3 if kind == "jet" else 0.5,
            invariant_drift=f.inv_drift, invariant_rel_err=f.inv_rel_err_mean,
            invariant_with_pressure_drift=f.inv_ns_drift,
            centreline_mesh_diff_rel=[float(v) for v in conv[conv.flow == kind].d_centre_next.dropna()],
            observed_order_mesh_to_mesh=float(conv[conv.flow == kind].p_mesh.dropna().iloc[0]) if conv[conv.flow == kind].p_mesh.notna().any() else None, centreline_rel_err_near_outlet=f.centre_err_end,
            **{k: f[k] for k in conv if k.startswith("L2_") and not np.isnan(f[k])})
        if kind == "jet":
            summary[kind].update(K_m3_s2=r.K, nu_m2_s=r.nu, Re_inlet=float(r.Re(fl["x0"])), Re_outlet=float(r.Re(fl["X"])))
        else:
            summary[kind].update(U_m_s=r.U, m_m=r.m, nu_m2_s=r.nu,
                                 defect_inlet=float(r.u1c(fl["x0"]) / r.U), defect_outlet=float(r.u1c(fl["X"]) / r.U))
    summary["wake_defect_study"] = defect.to_dict(orient="records")
    (outdir / "summary.json").write_text(json.dumps(summary, indent=2))
    page = {"line": {}, "prof": {}, "conv": {}, "defect": {}}
    r6 = lambda a: [float(f"{v:.6g}") for v in a]
    for (kind, nx), (line, profs) in store.items():
        sub = line.iloc[::max(1, len(line) // 72)]
        page["line"][f"{kind}_{nx}"] = {c: r6(sub[c]) for c in ("x", "centre", "centre_exact", "half", "half_exact",
                                                                "invariant", "invariant_ns", "invariant_exact")}
        for xs, d in profs.items():
            ref = FLOWS[kind]["ref"]
            if kind == "jet":
                q = d.u / ref.uc(d.x)
            else:
                q = (ref.U - d.u) / ref.u1c(d.x)
            m = d.eta < 4
            page["prof"][f"{kind}_{nx}_{xs}"] = dict(eta=r6(d.eta[m]), q=r6(q[m]))
    for kind in FLOWS:
        c = conv[conv.flow == kind]
        page["conv"][kind] = dict(nx=c.nx.tolist(), d=[None if np.isnan(v) else float(v) for v in c.d_centre_next],
                                  exp_c=r6(c.exp_centre), exp_h=r6(c.exp_half), inv=r6(c.inv_drift), inv_ns=r6(c.inv_ns_drift))
    for case in sorted((outdir).glob("wake_line_defect_s*.csv")):
        d = pd.read_csv(case).iloc[::4]
        page["defect"][case.stem.split("_")[-1]] = dict(x=r6(d.x), err=r6(d.centre / d.centre_exact - 1))
    l = store["wake", 144][0].iloc[::4]
    page["defect"]["s1.0"] = dict(x=r6(l.x), err=r6(l.centre / l.centre_exact - 1))
    page["defect_table"] = defect.to_dict(orient="list")
    page["summary"] = summary
    (outdir / "page_data.json").write_text(json.dumps(page, separators=(",", ":")))
    plots(store, conv, outdir)
    return conv, summary, defect


def plots(store, conv, outdir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(2, 2, figsize=(11, 8))
    for i, kind in enumerate(FLOWS):
        fl = FLOWS[kind]; ref = fl["ref"]
        nmax = conv[conv.flow == kind].nx.max()
        line, profs = store[kind, nmax]
        a = ax[i, 0]
        for xs, d in profs.items():
            if kind == "jet":
                a.plot(d.u / ref.uc(d.x), d.eta, "o", ms=3, label=f"x = {xs} m")
            else:
                a.plot((ref.U - d.u) / ref.u1c(d.x), d.eta, "o", ms=3, label=f"x = {xs} m")
        e = np.linspace(0, 3, 200)
        if kind == "jet":
            a.plot(1 / np.cosh(e) ** 2, e, "k-", label=r"exact sech$^2\eta$")
            a.set(xlabel=r"$u/u_c(x)$ [-]", ylabel=r"$\eta = By/x^{2/3}$ [-]", title="Jet: profile collapse")
        else:
            a.plot(np.exp(-np.log(2) * e**2), e, "k-", label="exact Gaussian")
            a.set(xlabel=r"$(U-u)/u_{1c}(x)$ [-]", ylabel=r"$y/y_{1/2}(x)$ [-]", title="Wake: profile collapse")
        a.set_ylim(0, 3); a.legend(fontsize=8); a.grid(alpha=.3)
        a = ax[i, 1]
        a.loglog(line.x, line.centre, "-", label="OpenFOAM centreline")
        a.loglog(line.x, line.centre_exact, "k--", label="exact " + (r"$\propto x^{-1/3}$" if kind == "jet" else r"$\propto x^{-1/2}$"))
        a.loglog(line.x, line.half, "-", label="OpenFOAM half-width")
        a.loglog(line.x, line.half_exact, "k:", label="exact " + (r"$\propto x^{2/3}$" if kind == "jet" else r"$\propto x^{1/2}$"))
        a.set(xlabel="x [m]", ylabel="m/s  or  m", title=f"{kind}: decay and spreading (nx={nmax})")
        a.legend(fontsize=8); a.grid(True, which="both", alpha=.3)
    fig.tight_layout(); fig.savefig(outdir / "profiles.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.8, 4.4))
    for kind, mk in (("jet", "o-"), ("wake", "s-")):
        d = conv[(conv.flow == kind) & conv.d_centre_next.notna()]
        ax.loglog(1 / d.nx, d.d_centre_next, mk, label=f"{kind}: centreline, mesh nx vs 2nx (rel. RMS)")
        xs = FLOWS[kind]["stations"][1]
        e = conv[conv.flow == kind]
        ax.loglog(1 / e.nx, e[f"L2_u_x{xs}"], mk[0] + ":", label=f"{kind}: profile error vs similarity, x = {xs} m")
    h = 1 / np.array([72, 144]); ax.loglog(h, 2e-4 * (h / h[0]) ** 2, "k--", lw=.8, label="slope 2")
    ax.set(xlabel="1/nx [-]", ylabel="relative error [-]", title="Mesh convergence vs model error")
    ax.grid(True, which="both", alpha=.3); ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(outdir / "convergence.png", dpi=150); plt.close(fig)


if __name__ == "__main__":
    conv, summary, defect = main(*sys.argv[1:3])
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(conv.to_string(index=False, float_format=lambda v: f"{v:.4e}"))
        print(defect.to_string(index=False, float_format=lambda v: f"{v:.4e}"))
