"""P10 post-processing: Couette-Poiseuille profiles for several P, wall shear,
flow rate, start-up and grid convergence.

Usage: python post/p10_post.py [runs_dir] [out_dir]
  defaults: cases/p10_couette_poiseuille/runs  results/p10
Run directories are named P<+-P>_N<ny>.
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
import p10_couette_poiseuille as ref  # noqa: E402

H, UW, NU = 0.01, 0.01, 1e-4     # must match cases/p10_couette_poiseuille/system/caseParams


def latest_time(case):
    t = [d for d in Path(case).iterdir() if re.fullmatch(r"[0-9.eE+-]+", d.name) and d.name != "0"]
    return max(t, key=lambda d: float(d.name))


def patch_x(field_path, patch):
    txt = ofio._strip(Path(field_path).read_text())
    blk = txt[txt.index("boundaryField"):]
    seg = blk[re.search(rf"\b{patch}\s*\{{", blk).end():]
    m = re.search(r"value\s+(nonuniform|uniform)", seg)
    if m.group(1) == "uniform":
        return float(re.search(r"uniform\s*\(([^()]*)\)", seg).group(1).split()[0])
    _, body, _ = ofio._list_body(seg, m.end())
    return float(np.mean([float(s.split()[0]) for s in ofio._vectors(body)]))


def analyse(case, P):
    t = latest_time(case)
    C, U, V = ofio.read_internal(t / "C"), ofio.read_internal(t / "U"), ofio.read_internal(t / "V")
    o = np.argsort(C[:, 1])
    y, u, v, V = C[o, 1], U[o, 0], U[o, 1], V[o]
    ue = ref.velocity(y, P, H, UW)
    e = u - ue
    dy = H / len(y)
    tl = -patch_x(t / "wallShearStress", "lowerWall")      # nu du/dy at y = 0
    tu = patch_x(t / "wallShearStress", "upperWall")       # nu du/dy at y = h
    tle, tue = ref.wall_shear(P, H, UW, NU)
    row = dict(P=P, ny=len(y), L2_u=float(np.sqrt((V * e**2).sum() / V.sum())), Linf_u=float(np.abs(e).max()),
               max_abs_v=float(np.abs(v).max()), q=float(u.sum() * dy), q_exact=ref.flow_rate(P, H, UW),
               tau_lower=tl, tau_lower_exact=tle, tau_upper=tu, tau_upper_exact=tue)
    rows = []
    sd = Path(case) / "postProcessing/startup"
    if sd.is_dir():
        for d in sorted(sd.iterdir(), key=lambda d: float(d.name)):
            a = np.loadtxt(next(d.glob("profile*")))
            tt = float(d.name)
            rows.append(pd.DataFrame(dict(t=tt, y=a[:, 0], u=a[:, 1], u_exact=ref.startup(a[:, 0], tt, P, H, UW, NU))))
    st = pd.concat(rows, ignore_index=True) if rows else None
    return row, pd.DataFrame(dict(y=y, u=u, u_exact=ue, err=e)), st


def main(runs=ROOT / "cases/p10_couette_poiseuille/runs", outdir=ROOT / "results/p10"):
    runs, outdir = Path(runs), Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    rows, profs, sts = [], {}, {}
    for case in sorted(runs.glob("P*_N*")):
        m = re.fullmatch(r"P([+-]\d+)_N(\d+)", case.name)
        P, N = int(m.group(1)), int(m.group(2))
        row, prof, st = analyse(case, P)
        rows.append(row); profs[(P, N)] = prof; sts[(P, N)] = st
    conv = pd.DataFrame(rows).sort_values(["P", "ny"]).reset_index(drop=True)
    conv["err_q_rel"] = (conv.q - conv.q_exact) / (UW * H)          # relative to Uw h (q_exact can be 0)
    conv["err_tau_lower"] = conv.tau_lower - conv.tau_lower_exact
    conv["err_tau_upper"] = conv.tau_upper - conv.tau_upper_exact
    conv["p_L2_u"] = np.nan
    for P, g in conv.groupby("P"):
        idx = g.index.values
        conv.loc[idx[1:], "p_L2_u"] = np.log2(g.L2_u.values[:-1] / g.L2_u.values[1:])
    conv.to_csv(outdir / "convergence.csv", index=False, float_format="%.6e")
    Nf = int(conv.ny.max())
    for (P, N), pr in profs.items():
        if N == Nf:
            pr.to_csv(outdir / f"profile_P{P:+d}_N{N:04d}.csv", index=False, float_format="%.10e")
    fine = conv[conv.ny == Nf].set_index("P")
    # the error of a 1D FV solution of u'' = const with Dirichlet walls
    # is zero at the cell centres only if the source is zero: check P = 0 separately
    summary = dict(
        solver="pimpleFoam to steady state (OpenFOAM ESI v2412)",
        h_m=H, Uw_m_s=UW, nu_m2_s=NU, Re=UW * H / NU, P_values=sorted(map(int, conv.P.unique())),
        finest_ny=Nf,
        finest_Linf_u_rel={str(int(P)): float(r.Linf_u / UW) for P, r in fine.iterrows()},
        order_L2_u_last={str(int(P)): float(r.p_L2_u) for P, r in fine.iterrows()},
        max_abs_tau_err_all=float(np.abs(conv[["err_tau_lower", "err_tau_upper"]]).values.max()),
        max_abs_q_err_rel_finest=float(np.abs(fine.err_q_rel).max()),
    )
    (outdir / "summary.json").write_text(json.dumps(summary, indent=2))
    page_data(conv, profs, sts, Nf, summary, outdir)
    plots(conv, profs, sts, Nf, outdir)
    return conv, summary


def page_data(conv, profs, sts, Nf, summary, outdir):
    r = lambda a, n=6: [float(f"{v:.{n}g}") for v in np.ravel(a)]
    d = dict(params=dict(h=H, Uw=UW, nu=NU), summary=summary,
             conv={c: r(conv[c], 8) for c in conv.columns},
             profiles={f"{P:+d}_{N}": dict(y=r(p.y), u=r(p.u, 10)) for (P, N), p in profs.items()},
             startup={f"{P:+d}": {f"{t:g}": dict(y=r(g.y[::2]), u=r(g.u[::2], 8)) for t, g in st.groupby("t")}
                      for (P, N), st in sts.items() if N == Nf and st is not None})
    (outdir / "page_data.json").write_text(json.dumps(d, separators=(",", ":")))


def plots(conv, profs, sts, Nf, outdir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    yy = np.linspace(0, H, 201)
    Ps = sorted(conv.P.unique())
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
    for k, P in enumerate(Ps):
        c = f"C{k}"
        ax[0].plot(ref.velocity(yy, P, H, UW) / UW, yy / H, "-", color=c, lw=1)
        p = profs[(P, 16)] if (P, 16) in profs else profs[(P, Nf)]
        ax[0].plot(p.u / UW, p.y / H, "o", ms=3, color=c, label=f"P = {P:+d}")
    ax[0].axvline(0, color="k", lw=.5)
    ax[0].set(xlabel="u/Uw [-]", ylabel="y/h [-]", title="lines: exact, dots: OpenFOAM (16 cells)")
    ax[0].legend(fontsize=8); ax[0].grid(alpha=.3)
    for k, P in enumerate(Ps):
        g = conv[conv.P == P]
        ax[1].loglog(1 / g.ny, g.L2_u / UW, "o-", color=f"C{k}", label=f"P = {P:+d}")
    h = 1 / conv[conv.P == Ps[-1]].ny.values
    ax[1].loglog(h, 3e-3 * (h / h[0]) ** 2, "k:", label="slope 2")
    ax[1].set(xlabel="dy/h = 1/n_y", ylabel="L2(u)/Uw [-]", title="grid convergence")
    ax[1].legend(fontsize=7); ax[1].grid(alpha=.3, which="both")
    fig.tight_layout(); fig.savefig(outdir / "profiles_convergence.png", dpi=150); plt.close(fig)


if __name__ == "__main__":
    conv, summary = main(*sys.argv[1:3])
    with pd.option_context("display.width", 250, "display.max_columns", 30, "display.max_rows", 100):
        print(conv[["P", "ny", "L2_u", "p_L2_u", "Linf_u", "max_abs_v", "err_q_rel", "err_tau_lower", "err_tau_upper"]].to_string(index=False, float_format=lambda v: f"{v:.3e}"))
    print(json.dumps(summary, indent=2))
