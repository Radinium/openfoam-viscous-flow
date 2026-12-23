"""P39 post-processing: simpleFoam slider bearing vs the Reynolds equation.

Reads cases/p39_slider_bearing/runs/N*/ and writes results/p39/:
pressure_N*.csv, shear_N*.csv, profile_N*.csv, convergence.csv/png, overlay png, summary.json, web.json
"""
import json
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "ref"), str(ROOT / "post")]
import p39_slider_bearing as ref  # noqa: E402
import ofio  # noqa: E402

CASE = ROOT / "cases" / "p39_slider_bearing"
OUT = ROOT / "results" / "p39"


def params():
    txt = (CASE / "system" / "caseParams").read_text()
    get = lambda k: float(re.search(rf"^{k}\s+([0-9.eE+-]+);", txt, re.M).group(1))
    return {k: get(k) for k in ("L", "h1", "h2", "U", "nu", "depth")}


def latest(run):
    return max((d for d in run.iterdir() if re.fullmatch(r"[0-9.e+-]+", d.name) and d.name != "0"),
               key=lambda d: float(d.name))


def patch_values(field_file, patch):
    """Non-uniform vector values of `patch` in a written vol field."""
    txt = ofio._strip(field_file.read_text())
    k = txt.index("boundaryField")
    m = re.search(rf"\b{patch}\s*\{{", txt[k:])
    start = k + m.end()
    n, body, _ = ofio._list_body(txt, txt.index("value", start))
    return np.array([list(map(float, s.split())) for s in ofio._vectors(body)])


def analyse(run, P):
    L, h1, h2, U, nu, dep = (P[k] for k in ("L", "h1", "h2", "U", "nu", "depth"))
    t = latest(run)
    nX = int(re.search(r"^nX\s+(\d+);", (run / "system/meshParams").read_text(), re.M).group(1))
    nY = int(re.search(r"^nY\s+(\d+);", (run / "system/meshParams").read_text(), re.M).group(1))
    C = ofio.read_internal(t / "C")
    p = ofio.read_internal(t / "p")
    Uf = ofio.read_internal(t / "U")
    # blockMesh numbering: cell = i + nX*j. Pressure is uniform across the film to O(eps^2):
    # take the column average.
    pc = p.reshape(nY, nX).mean(axis=0)
    xc = C[:nX, 0]
    pex = ref.pressure(xc, L, h1, h2, U, nu)
    pmax = ref.pressure(np.linspace(0, L, 100001), L, h1, h2, U, nu).max()
    dx = L / nX
    W = pc.sum() * dx                       # midpoint rule, kinematic, per unit width
    Wex = ref.load(L, h1, h2, U, nu)
    # wall shear (kinematic); the sign convention of wallShearStress is checked against the theory in main()
    Cr, Sr, _ = ofio.patch_geometry(run, "runner")
    Cp, Sp, _ = ofio.patch_geometry(run, "pad")
    tr = patch_values(t / "wallShearStress", "runner")[:, 0]
    tp = patch_values(t / "wallShearStress", "pad")[:, 0]
    ir, ip = np.argsort(Cr[:, 0]), np.argsort(Cp[:, 0])
    xr, tr = Cr[ir, 0], tr[ir]
    xp, tp = Cp[ip, 0], tp[ip]
    # area-weighted sums per unit width
    Fr = np.sum(tr * np.linalg.norm(Sr[ir], axis=1)) / dep
    Fp = np.sum(tp * np.linalg.norm(Sp[ip], axis=1)) / dep
    # flux through the outlet (log of the surfaceFieldValue function object)
    log = (run / "log.simpleFoam").read_text()
    Q = float(re.findall(r"sum\(outlet\) of phi = ([0-9.eE+-]+)", log)[-1]) / dep
    Qex = ref.flow_rate(U, h1, h2)
    # velocity profile at the column nearest x = L/2
    i = int(np.argmin(np.abs(xc - L / 2)))
    yc = C[i::nX, 1][:nY]
    uc = Uf[i::nX, 0][:nY]
    uex = ref.velocity(xc[i], yc, L, h1, h2, U, nu)
    hm = ref.h(xc[i], L, h1, h2)
    m = re.search(r"SIMPLE solution converged in (\d+) iterations", log)
    it = int(m.group(1)) if m else int(float(t.name))   # stopped at endTime / by hand: last written iteration
    e = pc - pex
    return dict(
        nX=nX, nY=nY, iters=it, dx=dx,
        p=(xc, pc, pex), shear=(xr, tr, xp, tp), prof=(xc[i], yc, uc, uex, hm),
        p_L2=float(np.sqrt(np.mean(e**2)) / pmax), p_max=float(np.max(np.abs(e)) / pmax),
        W=W, W_err=float(W / Wex - 1), Fr=Fr, Fp=Fp, Q=Q, Q_err=float(Q / Qex - 1),
        u_L2=float(np.sqrt(np.mean((uc - uex) ** 2)) / U),
    )


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    OUT.mkdir(parents=True, exist_ok=True)
    P = params()
    L, h1, h2, U, nu = (P[k] for k in ("L", "h1", "h2", "U", "nu"))
    Wex, Qex = ref.load(L, h1, h2, U, nu), ref.flow_rate(U, h1, h2)
    Frx, Fpx = ref.runner_friction(L, h1, h2, U, nu), ref.pad_friction(L, h1, h2, U, nu)
    runs = sorted((CASE / "runs").glob("N*"), key=lambda r: int(r.name[1:]))
    done = [r for r in runs if any(d.name != "0" and re.fullmatch(r"[0-9.e+-]+", d.name) for d in r.iterdir())]
    for r in set(runs) - set(done):
        print(f"skipping {r.name}: no solution written yet")
    runs = done
    R = [analyse(r, P) for r in runs]
    # sign convention of wallShearStress: compare with the theory once
    sgn_r = np.sign(R[-1]["Fr"]) * np.sign(-Frx)
    rows = []
    web = {"L": L, "h1": h1, "h2": h2, "U": U, "nu": nu, "meshes": {}}
    for r in R:
        xc, pc, pex = r["p"]
        np.savetxt(OUT / f"pressure_N{r['nY']:04d}.csv", np.column_stack([xc, pc, pex]), delimiter=",",
                   header="x [m],p/rho simpleFoam [m2/s2],p/rho Reynolds [m2/s2]", comments="", fmt="%.10g")
        xr, tr, xp, tp = r["shear"]
        np.savetxt(OUT / f"shear_N{r['nY']:04d}.csv",
                   np.column_stack([xr, tr, ref.wall_shear_runner(xr, L, h1, h2, U, nu) * sgn_r, tp,
                                    ref.wall_shear_pad(xp, L, h1, h2, U, nu) * sgn_r]), delimiter=",",
                   header="x [m],tau_runner/rho OF,tau_runner/rho Reynolds,tau_pad/rho OF,tau_pad/rho Reynolds",
                   comments="", fmt="%.10g")
        x0, yc, uc, uex, hm = r["prof"]
        np.savetxt(OUT / f"profile_N{r['nY']:04d}.csv", np.column_stack([yc, uc, uex]), delimiter=",",
                   header=f"y [m] at x = {x0:.6g} m (h = {hm:.6g} m),u simpleFoam [m/s],u Reynolds [m/s]",
                   comments="", fmt="%.10g")
        Fr_err = sgn_r * r["Fr"] / -Frx - 1
        Fp_err = sgn_r * r["Fp"] / Fpx - 1
        rows.append([r["nX"], r["nY"], r["dx"], r["iters"], r["p_L2"], r["p_max"], r["W_err"], Fr_err, Fp_err,
                     r["Q_err"], r["u_L2"]])
        step = max(1, r["nX"] // 100)
        web["meshes"][str(r["nY"])] = {
            "x": np.round(xc[::step], 8).tolist(), "p": np.round(pc[::step], 6).tolist(),
            "y": np.round(yc, 9).tolist(), "u": np.round(uc, 8).tolist(), "x0": x0, "h0": hm,
            "W_err": r["W_err"], "Fr_err": Fr_err, "Q_err": r["Q_err"]}
    rows = np.array(rows)
    hdr = "nX,nY,dx,iterations,p_L2_rel,p_max_rel,W_err,F_runner_err,F_pad_err,Q_err,u_L2_rel"
    np.savetxt(OUT / "convergence.csv", rows, delimiter=",", header=hdr, comments="", fmt="%.6g")
    order = lambda col: float(np.log2(abs(rows[-2, col]) / abs(rows[-1, col])))
    summ = {
        "params": P, "k": h1 / h2, "Re_star": U * h2**2 / (nu * L),
        "exact": {"W_kin": Wex, "F_runner_kin": Frx, "F_pad_kin": Fpx, "Q": Qex,
                  "x_cp_over_L": float(ref.centre_of_pressure(h1 / h2)),
                  "p_max_kin": float(ref.pressure(np.linspace(0, L, 100001), L, h1, h2, U, nu).max())},
        "finest": dict(zip(hdr.split(","), rows[-1].tolist())),
        "observed_order_last_pair": {"p_L2": order(4), "W": order(6), "F_runner": order(7), "F_pad": order(8),
                                     "u_L2": order(10)},
        "wallShearStress_sign": "fluid on wall" if sgn_r > 0 else "wall on fluid (negated here)",
    }
    (OUT / "summary.json").write_text(json.dumps(summ, indent=1))
    (OUT / "web.json").write_text(json.dumps(web, separators=(",", ":")))

    # plots
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
    xx = np.linspace(0, L, 400)
    ax[0].plot(xx * 1e3, ref.pressure(xx, L, h1, h2, U, nu) / 1e3, "k", label="Reynolds equation")
    for r, m in zip((R[0], R[-1]), ("o", ".")):
        xc, pc, _ = r["p"]
        s = max(1, r["nX"] // 50)
        ax[0].plot(xc[::s] * 1e3, pc[::s] / 1e3, m, mfc="none", label=f"simpleFoam {r['nX']}x{r['nY']}")
    ax[0].set(xlabel="x [mm]", ylabel=r"$p/\rho$ [10$^3$ m$^2$/s$^2$]", title="Film pressure")
    ax[0].legend()
    x0, yc, uc, uex, hm = R[-1]["prof"]
    yy = np.linspace(0, hm, 200)
    ax[1].plot(ref.velocity(x0, yy, L, h1, h2, U, nu), yy * 1e3, "k", label="Reynolds (Couette + Poiseuille)")
    ax[1].plot(uc[::4], yc[::4] * 1e3, "o", mfc="none", color="C3", label=f"simpleFoam {R[-1]['nX']}x{R[-1]['nY']}")
    ax[1].set(xlabel="u [m/s]", ylabel="y [mm]", title=f"Velocity at x = {x0*1e3:.1f} mm")
    ax[1].legend()
    plt.tight_layout(); plt.savefig(OUT / "pressure_overlay.png", dpi=120); plt.close()

    fig, ax = plt.subplots(figsize=(6, 4.5))
    h_ = rows[:, 2]
    for col, sty, lab in [(4, "o-", r"$p$, $L_2$"), (6, "s-", "load $W$"), (7, "^-", "runner drag"),
                          (9, "d-", "flow rate $Q$")]:
        ax.loglog(h_ * 1e3, np.abs(rows[:, col]), sty, label=lab)
    ax.loglog(h_ * 1e3, abs(rows[0, 4]) * (h_ / h_[0]) ** 2, "k:", label="slope 2")
    ax.set(xlabel=r"$\Delta x$ [mm]  ($\Delta y$ halves with it)", ylabel="relative error", title="P39 grid convergence")
    ax.legend(); plt.tight_layout(); plt.savefig(OUT / "convergence.png", dpi=120); plt.close()
    print(json.dumps(summ, indent=1))
    print(hdr); print(rows)


if __name__ == "__main__":
    main()
