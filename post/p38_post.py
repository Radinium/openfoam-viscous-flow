"""P38 post-processing: porous-cylinder radial flow, three configurations.

Usage: python post/p38_post.py [runs_dir] [out_dir]
  defaults: cases/p38_porous_cylinder/runs  results/p38
Writes profile_<cfg>_N####.csv, convergence.csv, summary.json and PNG plots.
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
from p38_porous_cylinder import Flow  # noqa: E402

R, R2, NU = 0.5, 2.0, 0.01      # must match the case (caseParams, transportProperties)
CFGS = {"radial": "Re = +3, $\\Omega$ = 0", "blow": "Re = +3, $\\Omega$ = 0.2 rad/s",
        "suck": "Re = -3, $\\Omega$ = 0.2 rad/s"}


def latest(case):
    t = [d for d in case.iterdir() if d.is_dir() and re.fullmatch(r"[0-9.eE+-]+", d.name)]
    return max(t, key=lambda d: float(d.name))


def flow_of(case):
    d = dict(re.findall(r"(\w+)\s+([-0-9.eE+]+);", (case / "flowParams").read_text()))
    return Flow(R, R2, NU, float(d["Re"]), float(d["Omega"]))


def analyse(case):
    case, f = Path(case), flow_of(Path(case))
    t = latest(case)
    U = ofio.read_internal(t / "U"); p = ofio.read_internal(t / "p")
    C = ofio.read_internal(t / "C"); V = ofio.read_internal(t / "V")
    W = ofio.read_internal(t / "vorticity")
    x, y = C[:, 0], C[:, 1]
    r = np.hypot(x, y); er = np.c_[x / r, y / r]; et = np.c_[-y / r, x / r]
    vr = (U[:, :2] * er).sum(1); vt = (U[:, :2] * et).sum(1)
    # p is only defined up to a constant (velocity fixed on both walls):
    # compare after removing the volume-weighted mean offset, and quote
    # pressures relative to the outer wall
    pe = f.p(r)
    off = (V * (p - pe)).sum() / V.sum()
    p = p - off
    err = dict(vr=vr - f.vr(r), vt=vt - f.vt(r), p=p - pe, w=W[:, 2] - f.vorticity(r))
    ring0 = np.round(np.log(r / R) / np.log(R2 / R) * 1e6).astype(np.int64)
    rs_ = np.unique(ring0)
    inner_mask = ~np.isin(ring0, np.r_[rs_[:2], rs_[-2:]])
    err["p_int"] = np.where(inner_mask, err["p"], 0.0)
    scale = dict(p_int=np.ptp(pe), vr=abs(f.Q) / R, vt=f.Omega * R if f.Omega else np.nan,   # no swirl: only absolute v_theta error

                                  p=np.ptp(pe), w=np.abs(f.vorticity(r)).max() if f.Omega else np.nan)
    out = {}
    for k, e in err.items():
        Vk = V * inner_mask if k == "p_int" else V
        out[f"L2_{k}"] = float(np.sqrt((Vk * e**2).sum() / Vk.sum()))
        out[f"Linf_{k}"] = float(np.abs(e).max())
        out[f"rel_L2_{k}"] = out[f"L2_{k}"] / scale[k]
    # wall shear on the inner cylinder: quadratic fit of v_theta/r through the
    # wall value (exact BC) and the first two rings of cells, d/dr at the wall
    ring = np.round(np.log(r / R) / np.log(R2 / R) * 1e6).astype(np.int64)
    rings = np.unique(ring)[:2]
    rr = np.array([r[ring == k].mean() for k in rings])
    gg = np.array([(vt / r)[ring == k].mean() for k in rings])
    Cw, _, _ = ofio.patch_geometry(case, "inner")
    rw = np.hypot(Cw[:, 0], Cw[:, 1]).mean()
    c = np.polyfit(np.r_[rw, rr], np.r_[f.vt(rw) / rw, gg], 2)
    tau = NU * rw * np.polyval(np.polyder(c), rw)
    out["tau_inner"] = float(tau); out["tau_inner_exact"] = float(f.tau_rt(rw))
    out["err_tau"] = float(tau - f.tau_rt(rw))
    out["max_abs_w"] = float(np.abs(W[:, 2]).max())
    # radial profile: average over each ring of cells
    uniq = np.unique(ring)
    prof = pd.DataFrame(dict(
        r=[r[ring == k].mean() for k in uniq], vr=[vr[ring == k].mean() for k in uniq],
        vt=[vt[ring == k].mean() for k in uniq], p=[p[ring == k].mean() for k in uniq],
        w=[W[ring == k, 2].mean() for k in uniq]))
    prof["vr_exact"] = f.vr(prof.r); prof["vt_exact"] = f.vt(prof.r)
    prof["p_exact"] = f.p(prof.r); prof["w_exact"] = f.vorticity(prof.r)
    return prof, out, len(U), f


def main(runs=ROOT / "cases/p38_porous_cylinder/runs", outdir=ROOT / "results/p38"):
    runs, outdir = Path(runs), Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    rows, profiles, flows = [], {}, {}
    for cfg in CFGS:
        for case in sorted((runs / cfg).glob("N*")):
            if "End" not in (case / "log.simpleFoam").read_text()[-200:]:
                print("skipping unfinished run", case); continue
            prof, out, ncells, f = analyse(case)
            N = int(case.name[1:])
            prof.to_csv(outdir / f"profile_{cfg}_{case.name}.csv", index=False, float_format="%.10e")
            profiles[cfg, N] = prof; flows[cfg] = f
            rows.append(dict(config=cfg, Re=f.Re, Omega=f.Omega, N_theta=N, cells=ncells,
                             h=2 * np.pi / N, **out))
    conv = pd.DataFrame(rows).sort_values(["config", "N_theta"]).reset_index(drop=True)
    for col in [c for c in conv if c.startswith(("L2_", "Linf_", "err_tau"))]:
        v = conv[col].abs().values
        p = np.r_[np.nan, np.log2(v[:-1] / v[1:])]
        p[conv.config.ne(conv.config.shift()).values] = np.nan
        conv[f"p_{col}"] = p
    # wall shear converges at first order (one-sided wall gradient through cells
    # whose values carry an O(h^2) error): Richardson-extrapolate the last pair
    conv["tau_richardson"] = np.nan
    for c in CFGS:
        m = (conv.config == c).values
        t = conv.loc[m, "tau_inner"].values
        conv.loc[m, "tau_richardson"] = np.r_[np.nan, 2 * t[1:] - t[:-1]]
    conv["err_tau_richardson"] = conv.tau_richardson - conv.tau_inner_exact
    conv.to_csv(outdir / "convergence.csv", index=False, float_format="%.6e")

    summary = dict(solver="simpleFoam, laminar (OpenFOAM ESI v2412)", R_m=R, R2_m=R2, nu_m2_s=NU)
    for cfg in CFGS:
        d = conv[conv.config == cfg].iloc[-1]
        f = flows[cfg]
        summary[cfg] = dict(
            Re=f.Re, Omega_rad_s=f.Omega, Q_m2_s=f.Q, finest_N_theta=int(d.N_theta),
            rel_L2_vr=d.rel_L2_vr, rel_L2_p=d.rel_L2_p,
            rel_L2_vt=d.rel_L2_vt if f.Omega else None,
            max_abs_vorticity_1_s=d.max_abs_w, L2_vorticity_err_1_s=d.L2_w,
            tau_inner_m2_s2=d.tau_inner, tau_inner_exact_m2_s2=d.tau_inner_exact,
            order_L2_vr=d.p_L2_vr, order_L2_p=d.p_L2_p,
            order_L2_vt=d.p_L2_vt if f.Omega else None,
            order_tau=d.p_err_tau if f.Omega else None,
            tau_rel_err=d.err_tau / d.tau_inner_exact if f.Omega else None,
            tau_richardson_rel_err=d.err_tau_richardson / d.tau_inner_exact if f.Omega else None,
            rel_L2_p_interior=d.rel_L2_p_int, order_L2_p_interior=d.p_L2_p_int)
    (outdir / "summary.json").write_text(json.dumps(summary, indent=2))
    r6 = lambda a: [float(f"{v:.7g}") for v in a]
    nan = lambda a: [None if not np.isfinite(v) else float(f"{v:.6g}") for v in a]
    page = dict(prof={f"{c}_{n}": {k: r6(d[k]) for k in ("r", "vr", "vt", "p", "w")} for (c, n), d in profiles.items()},
                conv={c: {k: nan(conv[conv.config == c][k]) for k in
                          ("N_theta", "rel_L2_vr", "rel_L2_vt", "rel_L2_p", "L2_w", "max_abs_w", "err_tau",
                           "tau_inner", "tau_inner_exact", "tau_richardson", "p_L2_vr", "p_L2_vt", "p_L2_p", "p_err_tau",
                           "rel_L2_p_int", "p_L2_p_int")} for c in CFGS},
                cfg={c: dict(Re=flows[c].Re, Omega=flows[c].Omega) for c in CFGS},
                consts=dict(R=R, R2=R2, nu=NU))
    (outdir / "page_data.json").write_text(json.dumps(page, separators=(",", ":")))
    plots(profiles, conv, flows, outdir)
    return conv, summary


def plots(profiles, conv, flows, outdir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 3, figsize=(14, 4))
    rf = np.linspace(R, R2, 300)
    for cfg, col in zip(CFGS, ("C0", "C1", "C2")):
        f = flows[cfg]
        Nmin = conv[conv.config == cfg].N_theta.min()
        d = profiles[cfg, Nmin]
        ax[0].plot(rf, f.vr(rf), "-", c=col, lw=1)
        ax[0].plot(d.r, d.vr, "o", c=col, ms=3, label=f"{cfg}: {CFGS[cfg]}")
        ax[1].plot(rf, f.vt(rf), "-", c=col, lw=1); ax[1].plot(d.r, d.vt, "o", c=col, ms=3)
        ax[2].plot(rf, f.p(rf), "-", c=col, lw=1); ax[2].plot(d.r, d.p, "o", c=col, ms=3)
    ax[0].set(xlabel="r [m]", ylabel=r"$v_r$ [m/s]", title=r"radial velocity, exact $Q/r$ (lines)")
    ax[1].set(xlabel="r [m]", ylabel=r"$v_\theta$ [m/s]", title=r"swirl, exact $A/r + Br^{1+Re}$")
    ax[2].set(xlabel="r [m]", ylabel=r"$p/\rho$ [m$^2$/s$^2$]", title="pressure (0 on outer wall)")
    ax[0].legend(fontsize=8)
    for a in ax: a.grid(alpha=.3)
    fig.suptitle(f"OpenFOAM (dots, coarsest mesh $N_\\theta$={Nmin}) vs exact (lines)")
    fig.tight_layout(); fig.savefig(outdir / "profiles.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 4.5))
    for cfg, col in zip(CFGS, ("C0", "C1", "C2")):
        d = conv[conv.config == cfg]
        ax.loglog(d.h, d.rel_L2_vr, "o-", c=col, label=f"{cfg}: $v_r$")
        ax.loglog(d.h, d.rel_L2_p, "s--", c=col, label=f"{cfg}: $p$")
        if flows[cfg].Omega:
            ax.loglog(d.h, d.rel_L2_vt, "^:", c=col, label=f"{cfg}: $v_\\theta$")
    h = conv.h.unique(); h.sort()
    y0 = conv.rel_L2_p.max()
    ax.loglog(h, y0 * (h / h[-1]) ** 2, "k:", lw=.8); ax.text(h[0], y0 * (h[0] / h[-1]) ** 2, " slope 2", fontsize=8)
    ax.set(xlabel=r"$h = 2\pi/N_\theta$ (= $\Delta r/r$) [-]", ylabel="relative $L_2$ error [-]",
           title="Grid convergence")
    ax.grid(True, which="both", alpha=.3); ax.legend(fontsize=7, ncol=2)
    fig.tight_layout(); fig.savefig(outdir / "convergence.png", dpi=150); plt.close(fig)


if __name__ == "__main__":
    conv, summary = main(*sys.argv[1:3])
    cols = ["config", "N_theta", "cells", "rel_L2_vr", "p_L2_vr", "rel_L2_vt", "p_L2_vt",
            "rel_L2_p", "p_L2_p", "L2_w", "max_abs_w", "err_tau", "p_err_tau"]
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(conv[cols].to_string(index=False, float_format=lambda v: f"{v:.3e}"))
