"""P5 post-processing: film velocity profile, flow rate, wall shear, start-up.

Usage: python post/p05_post.py [runs_dir] [out_dir]
  defaults: cases/p05_inclined_film/runs  results/p05
Writes profile_N####.csv, startup_N####.csv, convergence.csv, summary.json, PNGs.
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
import p05_inclined_film as ref  # noqa: E402

# must match cases/p05_inclined_film/system/caseParams
P = dict(h=0.002, nu=1e-4, beta_deg=10.0)


def latest_time(case):
    times = [d for d in Path(case).iterdir() if re.fullmatch(r"[0-9.eE+-]+", d.name) and d.name != "0"]
    return max(times, key=lambda d: float(d.name))


def patch_values(field_path, patch):
    """Values of a vector field on one patch (nonuniform or uniform)."""
    txt = ofio._strip(Path(field_path).read_text())
    blk = txt[txt.index("boundaryField"):]
    k = re.search(rf"\b{patch}\s*\{{", blk).end()
    seg = blk[k:]
    m = re.search(r"value\s+(nonuniform|uniform)", seg)
    if m.group(1) == "uniform":
        v = re.search(r"uniform\s*\(([^()]*)\)", seg).group(1)
        return np.array([list(map(float, v.split()))])
    n, body, _ = ofio._list_body(seg, m.end())
    return np.array([list(map(float, s.split())) for s in ofio._vectors(body)])


def analyse(case):
    t = latest_time(case)
    C = ofio.read_internal(t / "C")
    U = ofio.read_internal(t / "U")
    V = ofio.read_internal(t / "V")
    y, u, v = C[:, 1], U[:, 0], U[:, 1]
    o = np.argsort(y)
    y, u, v, V = y[o], u[o], v[o], V[o]
    h, nu, beta = P["h"], P["nu"], P["beta_deg"]
    ue = ref.velocity(y, h, nu, beta)
    e = u - ue
    dy = h / len(y)
    tw = -patch_values(t / "wallShearStress", "wall")[:, 0].mean()   # OpenFOAM sign: stress on the wall, minus
    us = ref.surface_velocity(h, nu, beta)
    row = dict(
        ny=len(y), h_over_dy=len(y), dy_m=dy,
        L2_u=float(np.sqrt((V * e**2).sum() / V.sum())), Linf_u=float(np.abs(e).max()),
        max_abs_v=float(np.abs(v).max()),
        q=float(np.sum(u) * dy), q_exact=ref.flow_rate(h, nu, beta),
        tau_w=float(tw), tau_w_exact=ref.wall_shear(h, nu, beta),
        u_top_cell=float(u[-1]), u_top_cell_exact=float(ue[-1]),
        u_s_exact=float(us), end_time=float(t.name),
    )
    row["err_q_rel"] = row["q"] / row["q_exact"] - 1
    row["err_tau_w_rel"] = row["tau_w"] / row["tau_w_exact"] - 1
    prof = pd.DataFrame(dict(y=y, u=u, v=v, u_exact=ue, err=e))

    # start-up profiles (sets function object, cell centres)
    rows = []
    for d in sorted((Path(case) / "postProcessing/startup").iterdir(), key=lambda d: float(d.name)):
        f = next(d.glob("profile*"))
        a = np.loadtxt(f)
        tt = float(d.name)
        ys, us_ = a[:, 0], a[:, 1]
        rows.append(pd.DataFrame(dict(t=tt, y=ys, u=us_, u_exact=ref.startup(ys, tt, h, nu, beta))))
    st = pd.concat(rows, ignore_index=True)
    return prof, st, row


def main(runs=ROOT / "cases/p05_inclined_film/runs", outdir=ROOT / "results/p05"):
    runs, outdir = Path(runs), Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    rows, profiles, startups = [], {}, {}
    for case in sorted(runs.glob("N*")):
        prof, st, row = analyse(case)
        prof.to_csv(outdir / f"profile_{case.name}.csv", index=False, float_format="%.10e")
        profiles[row["ny"]] = prof
        startups[row["ny"]] = st
        rows.append(row)
    conv = pd.DataFrame(rows).sort_values("ny").reset_index(drop=True)
    for col in ("L2_u", "Linf_u"):
        conv[f"p_{col}"] = np.r_[np.nan, np.log2(conv[col].values[:-1] / conv[col].values[1:])]
    conv.to_csv(outdir / "convergence.csv", index=False, float_format="%.6e")

    nfine = int(conv.ny.max())
    st = startups[nfine]
    st.to_csv(outdir / f"startup_N{nfine:04d}.csv", index=False, float_format="%.10e")
    st_err = st.assign(e=(st.u - st.u_exact).abs()).groupby("t").e.max()

    fine = conv.iloc[-1]
    summary = dict(
        solver="pimpleFoam to steady state (OpenFOAM ESI v2412)",
        h_m=P["h"], nu_m2_s=P["nu"], beta_deg=P["beta_deg"],
        Re=float(fine.q_exact / P["nu"]),
        u_surface_exact_m_s=float(fine.u_s_exact),
        finest_ny=nfine,
        finest_L2_u_m_s=fine.L2_u, finest_Linf_u_m_s=fine.Linf_u,
        finest_Linf_u_rel=fine.Linf_u / fine.u_s_exact,
        observed_order_L2_last=fine.p_L2_u,
        q_rel_err_finest=fine.err_q_rel,
        tau_w_rel_err_max_all_meshes=float(conv.err_tau_w_rel.abs().max()),
        max_abs_v_all_meshes_m_s=float(conv.max_abs_v.max()),
        startup_max_err_m_s={f"{k:g}": float(v) for k, v in st_err.items()},
    )
    (outdir / "summary.json").write_text(json.dumps(summary, indent=2))
    page_data(profiles, conv, st, summary, outdir)
    plots(profiles, conv, st, outdir)
    return conv, summary


def page_data(profiles, conv, st, summary, outdir):
    """Compact JSON for the interactive HTML page (docs/)."""
    r = lambda a, n=6: [float(f"{v:.{n}g}") for v in np.asarray(a)]
    d = dict(
        params=P, summary=summary,
        conv={c: r(conv[c]) for c in ("ny", "L2_u", "Linf_u", "q", "q_exact", "tau_w", "tau_w_exact", "err_q_rel", "err_tau_w_rel", "max_abs_v")},
        profiles={str(N): dict(y=r(p.y), u=r(p.u, 10)) for N, p in profiles.items()},
        startup={f"{t:g}": dict(y=r(g.y), u=r(g.u, 8)) for t, g in st.groupby("t")},
    )
    (outdir / "page_data.json").write_text(json.dumps(d, separators=(",", ":")))


def plots(profiles, conv, st, outdir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    h = P["h"]
    yy = np.linspace(0, h, 201)
    Ns = sorted(profiles)
    fig, ax = plt.subplots(1, 3, figsize=(14, 4))
    ax[0].plot(ref.velocity(yy, **P) * 1e3, yy / h, "k-", lw=1.5, label="exact")
    for N, m in zip((Ns[0], Ns[-1]), ("o", ".")):
        d = profiles[N]
        ax[0].plot(d.u * 1e3, d.y / h, m, ms=4, label=f"OpenFOAM, $n_y$={N}")
    ax[0].set(xlabel="u [mm/s]", ylabel="y/h [-]", title="Film velocity profile")
    ax[0].legend(fontsize=8); ax[0].grid(alpha=.3)
    for N in Ns:
        d = profiles[N]
        ax[1].plot(d.err * 1e3, d.y / h, label=f"$n_y$={N}")
    ax[1].set(xlabel=r"$u - u_{exact}$ [mm/s]", ylabel="y/h [-]", title="Error")
    ax[1].legend(fontsize=8); ax[1].grid(alpha=.3)
    for i, (t, g) in enumerate(st.groupby("t")):
        if i % 2:
            continue
        ax[2].plot(ref.startup(yy, t, **P) * 1e3, yy / h, "k-", lw=0.8)
        ax[2].plot(g.u * 1e3, g.y / h, ".", ms=3, label=f"t = {t*1e3:.0f} ms")
    ax[2].plot(ref.velocity(yy, **P) * 1e3, yy / h, "k--", lw=1, label="steady")
    ax[2].set(xlabel="u [mm/s]", ylabel="y/h [-]", title="Start-up (lines: series solution)")
    ax[2].legend(fontsize=7); ax[2].grid(alpha=.3)
    fig.tight_layout(); fig.savefig(outdir / "profile_overlay.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.5, 4.2))
    hh = 1 / conv.ny.values
    ax.loglog(hh, conv.L2_u, "o-", label=r"$L_2$ error in $u$")
    ax.loglog(hh, conv.Linf_u, "s-", label=r"$L_\infty$ error in $u$")
    ax.loglog(hh, conv.L2_u.iloc[0] * (hh / hh[0]) ** 2, "k:", lw=.8)
    ax.text(hh[-1], conv.L2_u.iloc[0] * (hh[-1] / hh[0]) ** 2, " slope 2", fontsize=8, va="center")
    ax.set(xlabel=r"$\Delta y / h = 1/n_y$ [-]", ylabel="error [m/s]", title="Grid convergence")
    ax.legend(fontsize=8); ax.grid(True, which="both", alpha=.3)
    fig.tight_layout(); fig.savefig(outdir / "convergence.png", dpi=150); plt.close(fig)


if __name__ == "__main__":
    conv, summary = main(*sys.argv[1:3])
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(conv.to_string(index=False, float_format=lambda v: f"{v:.4e}"))
    print(json.dumps(summary, indent=2))
