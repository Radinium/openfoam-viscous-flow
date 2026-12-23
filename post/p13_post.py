"""P13 post-processing: Hagen-Poiseuille profile, flow rate, wall shear,
friction factor, dissipation balance, start-up and grid convergence.

Usage: python post/p13_post.py [runs_dir] [out_dir]
  defaults: cases/p13_hagen_poiseuille/runs  results/p13
Run directories are named N<nr>.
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
import p13_hagen_poiseuille as ref  # noqa: E402

R, NU, UMAX, WEDGE = 0.01, 1e-4, 0.01, 5.0   # must match cases/p13_hagen_poiseuille/system/caseParams
L = R                                         # periodic length (one cell)
TW = np.tan(np.radians(WEDGE / 2))
# wedge -> full pipe: a wedge cell at radius r has width 2 r tan(w/2), the full
# annulus 2 pi r, so the factor is pi/tan(w/2) = 71.952, not 360/w = 72
NSECT = np.pi / TW
G = ref.G_from_Umax(UMAX, R, NU)
UMEAN = UMAX / 2
RE = UMEAN * 2 * R / NU


def latest_time(case):
    t = [d for d in Path(case).iterdir() if re.fullmatch(r"[0-9.eE+-]+", d.name) and d.name != "0"]
    return max(t, key=lambda d: float(d.name))


def patch_mean_x(field_path, patch):
    txt = ofio._strip(Path(field_path).read_text())
    blk = txt[txt.index("boundaryField"):]
    seg = blk[re.search(rf"\b{patch}\s*\{{", blk).end():]
    m = re.search(r"value\s+(nonuniform|uniform)", seg)
    if m.group(1) == "uniform":
        return float(re.search(r"uniform\s*\(([^()]*)\)", seg).group(1).split()[0])
    _, body, _ = ofio._list_body(seg, m.end())
    return float(np.mean([float(s.split()[0]) for s in ofio._vectors(body)]))


def analyse(case):
    t = latest_time(case)
    C, U, V = ofio.read_internal(t / "C"), ofio.read_internal(t / "U"), ofio.read_internal(t / "V")
    o = np.argsort(C[:, 1])
    r, u, v, V = C[o, 1], U[o, 0], U[o, 1], V[o]
    N = len(r)
    ue = ref.velocity(r, UMAX, R)
    e = u - ue
    Q = (u * V).sum() / L * NSECT                       # full pipe
    tau = -patch_mean_x(t / "wallShearStress", "wall")  # ESI: force of wall on fluid -> negate
    f = 8 * tau / UMEAN_of(Q) ** 2
    # discrete dissipation: faces at r_f = j R / N, area L * 2 r_f tan(w/2), centroid spacing
    rf = np.arange(1, N) * R / N
    Af = L * 2 * rf * TW
    phi_in = (NU * Af * np.diff(u) ** 2 / np.diff(r)).sum()
    phi_w = NU * (L * 2 * R * TW) * u[-1] ** 2 / (R - r[-1])
    Phi = (phi_in + phi_w) / L * NSECT
    row = dict(nr=N, L2_u=float(np.sqrt((V * e**2).sum() / V.sum()) / UMAX), Linf_u=float(np.abs(e).max() / UMAX),
               axis_err=float(e[0] / UMAX), max_abs_v=float(np.abs(v).max()),
               Q=Q, err_Q=Q / ref.flow_rate(UMAX, R) - 1,
               tau_w=tau, err_tau=tau / ref.wall_shear(UMAX, R, NU) - 1,
               f=f, err_f=f / ref.friction_factor(RE) - 1,
               Phi=Phi, err_Phi=Phi / ref.dissipation(UMAX, R, NU) - 1, Phi_minus_GQ=Phi / (G * Q) - 1)
    rows = []
    sd = Path(case) / "postProcessing/startup"
    if sd.is_dir():
        for d in sorted(sd.iterdir(), key=lambda d: float(d.name)):
            a = np.loadtxt(next(d.glob("profile*")))
            assert len(a) == N           # one sample per cell, in radial order
            tt = float(d.name)
            rows.append(pd.DataFrame(dict(t=tt, r=r, u=a[:, 1], u_exact=ref.startup(r, tt, UMAX, R, NU))))
    st = pd.concat(rows, ignore_index=True) if rows else None
    return row, pd.DataFrame(dict(r=r, u=u, u_exact=ue, err=e)), st


def UMEAN_of(Q):
    return Q / (np.pi * R**2)


def main(runs=ROOT / "cases/p13_hagen_poiseuille/runs", outdir=ROOT / "results/p13"):
    runs, outdir = Path(runs), Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    rows, profs, sts = [], {}, {}
    for case in sorted(runs.glob("N[0-9]*"), key=lambda p: int(p.name[1:])):
        row, prof, st = analyse(case)
        rows.append(row); profs[row["nr"]] = prof; sts[row["nr"]] = st
    conv = pd.DataFrame(rows).sort_values("nr").reset_index(drop=True)
    for k in ["L2_u", "err_Q", "err_f"]:
        conv["p_" + k] = [np.nan] + list(np.log2(np.abs(conv[k].values[:-1] / conv[k].values[1:])))
    conv.to_csv(outdir / "convergence.csv", index=False, float_format="%.6e")
    Nf = int(conv.nr.max())
    profs[Nf].to_csv(outdir / f"profile_N{Nf:04d}.csv", index=False, float_format="%.10e")
    fine = conv.iloc[-1]
    summary = dict(
        solver="pimpleFoam to steady state, axisymmetric 5 deg wedge (OpenFOAM ESI v2412)",
        R_m=R, nu_m2_s=NU, Umax_m_s=UMAX, G_m_s2=G, Re=RE, meshes=[int(n) for n in conv.nr],
        finest=dict(nr=Nf, Linf_u=fine.Linf_u, L2_u=fine.L2_u, err_Q=fine.err_Q, err_f=fine.err_f),
        order_last=dict(L2_u=fine.p_L2_u, err_Q=fine.p_err_Q),
        max_abs_err_tau_all=float(np.abs(conv.err_tau).max()),
        max_abs_Phi_minus_GQ_all=float(np.abs(conv.Phi_minus_GQ).max()),
    )
    (outdir / "summary.json").write_text(json.dumps(summary, indent=2))
    rr = lambda a, n=6: [float(f"{v:.{n}g}") for v in np.ravel(a)]
    page = dict(params=dict(R=R, nu=NU, Umax=UMAX, G=G, Re=RE, wedge=WEDGE), summary=summary,
                conv={c: rr(conv[c], 8) for c in conv.columns},
                profiles={str(N): dict(r=rr(p.r), u=rr(p.u, 10)) for N, p in profs.items()},
                startup={f"{t:g}": dict(r=rr(g.r[::2]), u=rr(g.u[::2], 8)) for t, g in sts[Nf].groupby("t")})
    (outdir / "page_data.json").write_text(json.dumps(page, separators=(",", ":")))
    plots(conv, profs, sts, Nf, outdir)
    return conv, summary


def plots(conv, profs, sts, Nf, outdir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rr = np.linspace(0, R, 201)
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
    ax[0].plot(ref.velocity(rr, UMAX, R) / UMAX, rr / R, "k-", lw=1, label="exact")
    p = profs[8]
    ax[0].plot(p.u / UMAX, p.r / R, "o", ms=4, label="OpenFOAM, 8 cells")
    ax[0].set(xlabel="u/Umax", ylabel="r/R", title="steady profile"); ax[0].legend(); ax[0].grid(alpha=.3)
    st = sts[Nf]
    for k, (t, g) in enumerate(st.groupby("t")):
        if k % 2: continue
        ax[1].plot(ref.startup(rr, t, UMAX, R, NU) / UMAX, rr / R, "-", color=f"C{k//2}", lw=1)
        ax[1].plot(g.u[::6] / UMAX, g.r[::6] / R, "o", ms=3, color=f"C{k//2}", label=f"t = {t:g} s")
    ax[1].set(xlabel="u/Umax", ylabel="r/R", title=f"start-up: lines series, dots OpenFOAM ({Nf} cells)"); ax[1].legend(fontsize=7); ax[1].grid(alpha=.3)
    h = 1 / conv.nr
    ax[2].loglog(h, conv.L2_u, "o-", label="L2(u)/Umax")
    ax[2].loglog(h, np.abs(conv.err_Q), "s-", label="|Q error|")
    ax[2].loglog(h, np.abs(conv.err_f), "^-", label="|f error| (via Umean)")
    ax[2].loglog(h, conv.L2_u.iloc[0] * (h / h.iloc[0]) ** 2, "k:", label="slope 2")
    ax[2].set(xlabel="dr/R = 1/n_r", ylabel="relative error", title="grid convergence"); ax[2].legend(fontsize=8); ax[2].grid(alpha=.3, which="both")
    fig.tight_layout(); fig.savefig(outdir / "profiles_convergence.png", dpi=130); plt.close(fig)


if __name__ == "__main__":
    conv, summary = main(*sys.argv[1:3])
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(conv[["nr", "L2_u", "p_L2_u", "Linf_u", "axis_err", "err_Q", "p_err_Q", "err_tau", "err_f", "Phi_minus_GQ", "err_Phi"]].to_string(index=False, float_format=lambda v: f"{v:.3e}"))
    print(json.dumps(summary, indent=2))
