"""P41 post-processing: simpleFoam + scalarTransport vs Blasius/Pohlhausen.

Reads cases/p41_thermal_bl/runs/M*/ and writes results/p41/:
wall_M*.csv (Cf and Nu along the plate), profiles_M*.csv, convergence.csv, *.png, summary.json, web.json
"""
import json
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "ref"), str(ROOT / "post")]
import p41_thermal_bl as ref  # noqa: E402
import ofio  # noqa: E402

CASE = ROOT / "cases" / "p41_thermal_bl"
OUT = ROOT / "results" / "p41"
STATIONS = (0.2, 0.4, 0.6, 0.8)      # x [m] where profiles are compared
WINDOW = (0.1, 0.9)                  # x range for the Nu / Cf error norms


def params(run=CASE):
    txt = (Path(run) / "system" / "caseParams").read_text()
    get = lambda k: float(re.search(rf"^{k}\s+([0-9.eE+-]+);", txt, re.M).group(1))
    P = {k: get(k) for k in ("L", "Lu", "H", "U", "nu", "Pr1", "Pr2", "depth")}
    m = (Path(run) / "system" / "meshParams").read_text()
    P.update({k: int(re.search(rf"^{k}\s+(\d+);", m, re.M).group(1)) for k in ("nXu", "nXp", "nY")})
    return P


def latest(run):
    return max((d for d in run.iterdir() if re.fullmatch(r"[0-9.e+-]+", d.name) and d.name != "0"),
               key=lambda d: float(d.name))


def patch_values(field_file, patch, vector=True):
    txt = ofio._strip(field_file.read_text())
    k = txt.index("boundaryField")
    m = re.search(rf"\b{patch}\s*\{{", txt[k:])
    n, body, _ = ofio._list_body(txt, txt.index("value", k + m.end()))
    if vector:
        return np.array([list(map(float, s.split())) for s in ofio._vectors(body)])
    return np.array(body.split(), dtype=float)


def analyse(run):
    P = params(run)
    U, nu = P["U"], P["nu"]
    t = latest(run)
    C = ofio.read_internal(t / "C")
    Uf = ofio.read_internal(t / "U")
    T = {s: ofio.read_internal(t / f"T_{s}") for s in ("Pr1", "Pr2")}
    # plate block cells: second block, numbered after the upstream block; cell = i + nXp*j
    nXu, nXp, nY = P["nXu"], P["nXp"], P["nY"]
    off = nXu * nY
    idx = off + np.arange(nY)[:, None] * nXp + np.arange(nXp)[None, :]     # (nY, nXp)
    xc = C[idx[0], 0]
    y1 = C[idx[0], 1]
    # wall quantities on the plate faces (one face per column, same x as the cells)
    Cf_, _, _ = ofio.patch_geometry(run, "plate")
    tau = -patch_values(t / "wallShearStress", "plate")[:, 0]   # ESI: wall on fluid -> negate
    order = np.argsort(Cf_[:, 0]); xf, tau = Cf_[order, 0], tau[order]
    Rex = U * xf / nu
    out = {"x": xf, "cf_sqrtRe": 2 * tau / U**2 * np.sqrt(Rex)}
    for s in ("Pr1", "Pr2"):
        th1 = T[s][idx[0]]
        grad = (1 - th1) / y1          # snGrad at the wall; theta''(0) = 0 makes it 2nd order
        out[f"nu_{s}"] = xf * grad / np.sqrt(Rex)
    prof = {}
    for xs in STATIONS:
        i = int(np.argmin(np.abs(xc - xs)))
        x0 = xc[i]
        y = C[idx[:, i], 1]
        eta = y * np.sqrt(U / (nu * x0))
        prof[xs] = dict(x=x0, eta=eta, u=Uf[idx[:, i], 0] / U, Pr1=T["Pr1"][idx[:, i]], Pr2=T["Pr2"][idx[:, i]])
    log = (run / "log.simpleFoam").read_text()
    it = re.search(r"SIMPLE solution converged in (\d+) iterations", log)
    return P, out, prof, int(it.group(1)) if it else -1


def norms(P, out, prof):
    w = (out["x"] >= WINDOW[0]) & (out["x"] <= WINDOW[1])
    r = {}
    ex = {"cf_sqrtRe": 2 * ref.FPP0, "nu_Pr1": ref.nu_coeff(P["Pr1"]), "nu_Pr2": ref.nu_coeff(P["Pr2"])}
    for k, e in ex.items():
        rel = out[k][w] / e - 1
        r[k + "_mean_err"] = float(np.mean(rel))
        r[k + "_at_0.5"] = float(np.interp(0.5, out["x"], out[k]))
    for xs, d in prof.items():
        m = d["eta"] < 8
        r[f"u_Linf_x{xs}"] = float(np.max(np.abs(d["u"][m] - ref.u_blasius(d["eta"][m]))))
        for s in ("Pr1", "Pr2"):
            r[f"{s}_Linf_x{xs}"] = float(np.max(np.abs(d[s][m] - ref.theta(d["eta"][m], P[s]))))
    return r


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    OUT.mkdir(parents=True, exist_ok=True)
    runs = sorted((CASE / "runs").glob("M*"), key=lambda r: int(r.name[1:]))
    rows, web, R = [], {"meshes": {}}, []
    for run in runs:
        P, out, prof, it = analyse(run)
        m = int(run.name[1:])
        n = norms(P, out, prof)
        R.append((m, P, out, prof, n))
        np.savetxt(OUT / f"wall_M{m}.csv", np.column_stack([out["x"], out["cf_sqrtRe"], out["nu_Pr1"], out["nu_Pr2"]]),
                   delimiter=",", header="x [m],Cf*sqrt(Re_x),Nu_x/sqrt(Re_x) Pr1,Nu_x/sqrt(Re_x) Pr2", comments="",
                   fmt="%.8g")
        cols, hdr = [], []
        for xs, d in prof.items():
            cols += [d["eta"], d["u"], d["Pr1"], d["Pr2"]]
            hdr += [f"eta@x={d['x']:.4f}", f"u/U@x={d['x']:.4f}", f"theta_Pr1@x={d['x']:.4f}", f"theta_Pr2@x={d['x']:.4f}"]
        np.savetxt(OUT / f"profiles_M{m}.csv", np.column_stack(cols), delimiter=",", header=",".join(hdr),
                   comments="", fmt="%.8g")
        rows.append([m, P["nXu"] + P["nXp"], P["nY"], it, n["cf_sqrtRe_at_0.5"], n["nu_Pr1_at_0.5"], n["nu_Pr2_at_0.5"],
                     n["cf_sqrtRe_mean_err"], n["nu_Pr1_mean_err"], n["nu_Pr2_mean_err"],
                     n["u_Linf_x0.6"], n["Pr1_Linf_x0.6"], n["Pr2_Linf_x0.6"]])
        step = max(1, len(out["x"]) // 160)
        sel = slice(0, None, step)
        web["meshes"][str(m)] = {
            "label": f"{P['nXu'] + P['nXp']} x {P['nY']}",
            "x": np.round(out["x"][sel], 5).tolist(),
            "cf": np.round(out["cf_sqrtRe"][sel], 5).tolist(),
            "nu1": np.round(out["nu_Pr1"][sel], 5).tolist(), "nu2": np.round(out["nu_Pr2"][sel], 5).tolist(),
            "prof": {f"{xs:g}": {k: np.round(d[k][d["eta"] < 12], 5).tolist() for k in ("eta", "u", "Pr1", "Pr2")}
                     for xs, d in prof.items()},
        }
    rows = np.array(rows)
    hdr = ("level,nX,nY,iterations,cf_sqrtRe_x0.5,nu_Pr1_x0.5,nu_Pr2_x0.5,cf_mean_err,nu_Pr1_mean_err,"
           "nu_Pr2_mean_err,u_Linf_x0.6,Pr1_Linf_x0.6,Pr2_Linf_x0.6")
    np.savetxt(OUT / "convergence.csv", rows, delimiter=",", header=hdr, comments="", fmt="%.8g")
    P = R[-1][1]
    exact = {"cf_sqrtRe": 2 * ref.FPP0, "nu_Pr1": ref.nu_coeff(P["Pr1"]), "nu_Pr2": ref.nu_coeff(P["Pr2"])}
    rich = {}
    for j, k in ((4, "cf_sqrtRe"), (5, "nu_Pr1"), (6, "nu_Pr2")):
        a, b, c = rows[-3:, j]
        p_obs = np.log2(abs(a - b) / abs(b - c)) if abs(b - c) > 0 else float("nan")
        ext = c + (c - b) / 3          # 2nd-order Richardson
        rich[k] = {"values_x0.5": [a, b, c], "observed_order": float(p_obs), "richardson_2nd": float(ext),
                   "exact": float(exact[k]), "richardson_err": float(ext / exact[k] - 1),
                   "finest_err": float(c / exact[k] - 1)}
    summ = {"params": {k: P[k] for k in ("L", "Lu", "H", "U", "nu", "Pr1", "Pr2")}, "Re_L": P["U"] * P["L"] / P["nu"],
            "exact": {"cf_sqrtRe": exact["cf_sqrtRe"], "nu_Pr1": exact["nu_Pr1"], "nu_Pr2": exact["nu_Pr2"],
                      "etaT99_Pr1": ref.delta_T99(P["Pr1"]), "etaT99_Pr2": ref.delta_T99(P["Pr2"])},
            "at_x0.5": rich, "finest": dict(zip(hdr.split(","), rows[-1].tolist()))}
    web.update({"Pr1": P["Pr1"], "Pr2": P["Pr2"], "nu": P["nu"], "U": P["U"], "exact": summ["exact"]})
    (OUT / "summary.json").write_text(json.dumps(summ, indent=1))
    (OUT / "web.json").write_text(json.dumps(web, separators=(",", ":")))

    # plots
    m, P, out, prof, _ = R[-1]
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
    e = np.linspace(0, 10, 300)
    d = prof[0.6]
    ax[0].plot(ref.u_blasius(e), e, "k", label="Blasius $f'$")
    ax[0].plot(ref.theta(e, P["Pr1"]), e, "C0", label=f"Pohlhausen, Pr = {P['Pr1']:g}")
    ax[0].plot(ref.theta(e, P["Pr2"]), e, "C3", label=f"Pohlhausen, Pr = {P['Pr2']:g}")
    s = slice(0, None, 3)
    ax[0].plot(d["u"][s], d["eta"][s], "ko", ms=3, mfc="none")
    ax[0].plot(d["Pr1"][s], d["eta"][s], "o", color="C0", ms=3, mfc="none")
    ax[0].plot(d["Pr2"][s], d["eta"][s], "o", color="C3", ms=3, mfc="none", label=f"OpenFOAM, x = {d['x']:.2f} m")
    ax[0].set(xlabel=r"$u/U$,  $\theta$", ylabel=r"$\eta = y\sqrt{U/(\nu x)}$", ylim=(0, 8)); ax[0].legend(fontsize=8)
    for key, c, lab in (("cf_sqrtRe", "k", r"$C_f\sqrt{Re_x}$"), ("nu_Pr1", "C0", r"$Nu_x/\sqrt{Re_x}$, Pr 0.7"),
                        ("nu_Pr2", "C3", r"$Nu_x/\sqrt{Re_x}$, Pr 7")):
        ax[1].plot(out["x"], out[key], color=c, label=lab)
        ax[1].axhline(exact[key], color=c, ls=":", lw=1)
    ax[1].set(xlabel="x [m]", ylim=(0, 0.8), title="dotted: similarity solution"); ax[1].legend(fontsize=8)
    plt.tight_layout(); plt.savefig(OUT / "overlay.png", dpi=120); plt.close()
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
