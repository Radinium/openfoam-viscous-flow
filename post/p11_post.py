"""P11 post-processing: temperature profiles, wall heat flux, energy balance, grid convergence.

Usage: python post/p11_post.py [runs_dir] [out_dir]
  defaults: cases/p11_couette_heating/runs  results/p11
Runs: N#### (graded, Br = 4), U#### (uniform, Br = 4), Br## (Brinkman sweep, graded nY = 128).
Writes profiles_<run>.csv, convergence.csv, sweep.csv, summary.json, web.json and PNG plots.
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
from p11_couette_heating import brinkman, temperature, theta_max, velocity, wall_heat_flux  # noqa: E402

H, UW, K, T0, T1 = 1.0, 1.0, 1.0, 300.0, 301.0   # must match system/caseParams


def latest(case):
    return max((d for d in Path(case).iterdir() if re.fullmatch(r"[0-9.]+", d.name)), key=lambda d: float(d.name))


def analyse(case):
    case = Path(case)
    mu = float(re.search(r"^mu\s+([0-9.eE+-]+);", (case / "system/caseParams").read_text(), re.M).group(1))
    tT = latest(case)
    tU = max((d for d in case.iterdir() if re.fullmatch(r"[0-9.]+", d.name) and (d / "U").exists()),
             key=lambda d: float(d.name))
    y = ofio.read_internal(tT / "C")[:, 1]
    o = np.argsort(y); y = y[o]
    T = ofio.read_internal(tT / "T")[o]
    U = ofio.read_internal(tU / "U")[o]
    dy = np.empty_like(y); f = 0.0
    for i, yc in enumerate(y):                     # cell centre is mid-way between its faces
        dy[i] = 2 * (yc - f); f += dy[i]
    Tex = temperature(y, H, UW, mu, K, T0, T1)
    e = T - Tex
    # wall heat flux into the fluid from the wall-cell value (what snGrad gives)
    qlo = -K * (T[0] - T0) / y[0]
    qup = K * (T1 - T[-1]) / (H - y[-1])
    qlo_ex, qup_ex = wall_heat_flux(H, UW, mu, K, T0, T1)
    Phi = mu * np.gradient(U[:, 0], y) ** 2        # for the energy balance only (u is linear: exact)
    return dict(mu=mu, Br=brinkman(mu, UW, K, T0, T1), y=y, dy=dy, T=T, Tex=Tex, u=U[:, 0], uy=U[:, 1],
                L2=float(np.sqrt((dy * e**2).sum() / H)), Linf=float(np.abs(e).max()),
                Linf_u=float(np.abs(U[:, 0] - velocity(y, H, UW)).max()),
                qlo=qlo, qup=qup, qlo_ex=qlo_ex, qup_ex=qup_ex,
                balance=float(qlo + qup + mu * UW**2 / H),        # 0 if all dissipated heat leaves
                Tmax=float(T.max()), ymax=float(y[T.argmax()]), Phi_int=float((Phi * dy).sum()))


def main(runs=ROOT / "cases/p11_couette_heating/runs", outdir=ROOT / "results/p11"):
    runs, outdir = Path(runs), Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    res = {c.name: analyse(c) for c in sorted(runs.iterdir()) if c.is_dir()}
    for name, r in res.items():
        pd.DataFrame({k: r[k] for k in ("y", "dy", "u", "T", "Tex")}).to_csv(
            outdir / f"profiles_{name}.csv", index=False, float_format="%.12e")

    rows = []
    for fam, label in (("N", "graded"), ("U", "uniform")):
        for name in sorted(n for n in res if n.startswith(fam) and n[1:].isdigit()):
            r = res[name]
            rows.append(dict(mesh=label, nY=len(r["y"]), dy_wall=r["dy"][0], dy_max=r["dy"].max(),
                             L2_T=r["L2"], Linf_T=r["Linf"], Linf_u=r["Linf_u"],
                             qlo_relerr=r["qlo"] / r["qlo_ex"] - 1, qup_relerr=r["qup"] / r["qup_ex"] - 1,
                             balance=r["balance"]))
    conv = pd.DataFrame(rows)
    # (the wall fluxes come out exact to round-off, so they have no observed order)
    for col in ("L2_T", "Linf_T"):
        conv[f"p_{col}"] = conv.groupby("mesh")[col].transform(
            lambda s: np.r_[np.nan, np.log2(np.abs(s.values[:-1]) / np.abs(s.values[1:]))])
    conv.to_csv(outdir / "convergence.csv", index=False, float_format="%.6e")

    sweep = pd.DataFrame([dict(Br=r["Br"], L2_T=r["L2"], Linf_T=r["Linf"], Tmax=r["Tmax"], ymax=r["ymax"],
                               Tmax_exact=T0 + (T1 - T0) * theta_max(r["Br"])[1],
                               ymax_exact=H * theta_max(r["Br"])[0],
                               q_lower=r["qlo"], q_lower_exact=r["qlo_ex"], q_upper=r["qup"],
                               q_upper_exact=r["qup_ex"], balance=r["balance"])
                          for n, r in res.items() if n.startswith("Br")]).sort_values("Br")
    sweep.to_csv(outdir / "sweep.csv", index=False, float_format="%.8e")

    g = conv[conv.mesh == "graded"].iloc[-1]
    u = conv[conv.mesh == "uniform"].iloc[-1]
    summary = dict(
        solver="icoFoam (flow) + laplacianFoam with coded viscous-dissipation fvOption (OpenFOAM ESI v2412)",
        h_m=H, Uw_m_s=UW, k_W_mK=K, T0_K=T0, T1_K=T1, Br_grid_study=4.0,
        finest_nY=int(g.nY), finest_graded_Linf_T_K=g.Linf_T, finest_graded_L2_T_K=g.L2_T,
        finest_uniform_Linf_T_K=u.Linf_T, observed_order_L2_T_graded=g.p_L2_T,
        observed_order_L2_T_uniform=u.p_L2_T,
        max_wall_flux_rel_err=float(np.abs(conv[["qlo_relerr", "qup_relerr"]]).max().max()),
        max_energy_balance_W_m2=float(np.abs(conv.balance).max()),
        max_velocity_error_m_s=float(conv.Linf_u.max()),
    )
    (outdir / "summary.json").write_text(json.dumps(summary, indent=2))
    plots(res, conv, sweep, outdir)
    web(res, outdir)
    return conv, sweep, summary


def web(res, outdir):
    """Profiles for the interactive page (tools/widgets/p11_compare.html)."""
    out = {}
    for name, r in res.items():
        out[name] = {"Br": r["Br"], "y": [float(f"{v:.8e}") for v in r["y"]],
                     "T": [float(f"{v:.10f}") for v in r["T"]]}
    (outdir / "web.json").write_text(json.dumps(out, separators=(",", ":")))


def plots(res, conv, sweep, outdir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    eta = np.linspace(0, 1, 200)
    for i, n in enumerate(sorted((n for n in res if n.startswith("Br")), key=lambda n: res[n]["Br"])):
        r = res[n]
        ax[0].plot(T0 + (T1 - T0) * (eta + 0.5 * r["Br"] * eta * (1 - eta)), eta, "-", color=f"C{i}",
                   label=f"Br = {r['Br']:g}")
        ax[0].plot(r["T"][::6], r["y"][::6], "o", color=f"C{i}", ms=3, mfc="none")
    ax[0].set(xlabel="T [K]", ylabel="y/h [-]", title="Temperature (lines: exact, circles: OpenFOAM)")
    ax[0].legend(fontsize=8); ax[0].grid(alpha=.3)
    for fam, ls in (("N", "-"), ("U", "--")):
        for n in sorted(x for x in res if x.startswith(fam) and x[1:].isdigit()):
            r = res[n]
            ax[1].plot(r["T"] - r["Tex"], r["y"], ls, lw=1,
                       label=f"{'graded' if fam == 'N' else 'uniform'} nY={len(r['y'])}")
    ax[1].set(xlabel=r"$T - T_{exact}$ [K]", ylabel="y/h [-]", title="Error, Br = 4")
    ax[1].legend(fontsize=7, ncol=2); ax[1].grid(alpha=.3)
    fig.tight_layout(); fig.savefig(outdir / "temperature_profiles.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.8, 4.4))
    for mesh, m in (("graded", "o"), ("uniform", "s")):
        c = conv[conv.mesh == mesh]
        h = 1.0 / c.nY.values
        ax.loglog(h, c.L2_T, m + "-", label=f"T, $L_2$, {mesh}")
        ax.loglog(h, c.Linf_T, m + ":", label=f"T, max, {mesh}")
    c = conv[conv.mesh == "uniform"]; h = 1.0 / c.nY.values
    y0 = c.L2_T.iloc[0]
    ax.loglog(h, y0 * (h / h[0]) ** 2, "k", lw=.6, alpha=.6)
    ax.text(h[-1], y0 * (h[-1] / h[0]) ** 2, " slope 2", fontsize=8, va="center")
    ax.set(xlabel=r"$1/n_y$ [-]", ylabel="temperature error [K]", title="Grid convergence, Br = 4")
    ax.legend(fontsize=7); ax.grid(True, which="both", alpha=.3)
    fig.tight_layout(); fig.savefig(outdir / "convergence.png", dpi=150); plt.close(fig)


if __name__ == "__main__":
    conv, sweep, summary = main(*sys.argv[1:3])
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(conv.to_string(index=False, float_format=lambda v: f"{v:.3e}"))
        print(sweep.to_string(index=False, float_format=lambda v: f"{v:.5g}"))
    print(json.dumps(summary, indent=2))
