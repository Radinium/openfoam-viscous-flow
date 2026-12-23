"""P9 post-processing: Stokes flow past a sphere on nested wedge meshes.

Drag (total, pressure, viscous), surface pressure and wall shear versus
theta, volume L2 errors of u and p against the exact Stokes solution, and
the observed order of accuracy.

Usage: python post/p09_post.py [runs_dir] [out_dir] [field_mesh]
  defaults: cases/p09_stokes_sphere/runs  results/p09  64
Run directories are named N<N_theta> (N cells over 180 deg and N radially).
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
import p09_stokes_sphere as ref  # noqa: E402

A, ROUT, U0, NU, WEDGE = 0.5, 10.0, 1.0, 1e5, 5.0   # must match system/caseParams
# wedge -> full sphere: a wedge face at mid-plane radius r is 2 r tan(w/2) wide,
# the full ring 2 pi r, so the factor is pi/tan(w/2) = 71.952, not 360/w = 72
NSECT = np.pi / np.tan(np.radians(WEDGE / 2))
D_EX, DP_EX, DV_EX = ref.drag(A, U0, NU)
SCALE_P = 1.5 * NU * U0 / A                         # surface pressure / shear scale


def latest_time(case):
    t = [d for d in Path(case).iterdir() if re.fullmatch(r"[0-9.eE+-]+", d.name) and d.name != "0"]
    return max(t, key=lambda d: float(d.name))


def patch_values(field_path, patch):
    """Nonuniform 'value' list of a patch in a written field (vectors -> (n,3))."""
    txt = ofio._strip(Path(field_path).read_text())
    blk = txt[txt.index("boundaryField"):]
    seg = blk[re.search(rf"\b{patch}\s*\{{", blk).end():]
    m = re.search(r"value\s+nonuniform", seg)
    _, body, _ = ofio._list_body(seg, m.end())
    if "(" in body:
        return np.array([list(map(float, s.split())) for s in ofio._vectors(body)])
    return np.array(body.split(), dtype=float)


def forces(case):
    """Last line of forces/0/force.dat, scaled to the full sphere: total, pressure, viscous x."""
    f = sorted(Path(case, "postProcessing", "forces").glob("*/force.dat"), key=lambda p: float(p.parent.name))[-1]
    last = [ln for ln in f.read_text().splitlines() if ln.strip() and not ln.startswith("#")][-1]
    v = np.array(last.split(), dtype=float)
    return v[1] * NSECT, v[4] * NSECT, v[7] * NSECT


def analyse(case):
    t = latest_time(case)
    C = ofio.read_internal(t / "C")
    V = ofio.read_internal(t / "V")
    U = ofio.read_internal(t / "U")
    p = ofio.read_internal(t / "p")
    x, y = C[:, 0], np.hypot(C[:, 1], C[:, 2])
    uex, vex, _ = ref.velocity(x, y, 0.0, A, U0)
    pex = ref.pressure(x, y, 0.0, A, U0, NU)
    # meridian-plane velocity: radial-from-axis component
    ur = (U[:, 1] * C[:, 1] + U[:, 2] * C[:, 2]) / np.where(y > 0, y, 1)
    off = np.sum(V * (p - pex)) / np.sum(V)          # p is defined up to a constant
    pc = p - off
    eu = np.sqrt((U[:, 0] - uex) ** 2 + (ur - vex) ** 2)
    L2u = np.sqrt(np.sum(V * eu**2) / np.sum(V)) / U0
    L2p = np.sqrt(np.sum(V * (pc - pex) ** 2) / np.sum(V)) / SCALE_P
    # surface: zeroGradient p -> owner-cell value; wall shear from the FO
    Cf, Sf, own = ofio.patch_geometry(case, "sphere")
    th = np.arctan2(np.hypot(Cf[:, 1], Cf[:, 2]), Cf[:, 0])
    ps = pc[own]
    tw = np.linalg.norm(patch_values(t / "wallShearStress", "sphere"), axis=1)
    o = np.argsort(th)
    th, ps, tw = th[o], ps[o], tw[o]
    eps = ps - ref.surface_pressure(th, A, U0, NU)
    etw = tw - ref.wall_shear(th, A, U0, NU)
    w = np.sin(th)                                    # area weight on the sphere
    Dt, Dp, Dv = forces(case)
    it = int(float(t.name))
    return dict(
        N=int(case.name[1:]), cells=len(V), iters=it,
        drag=Dt / D_EX, drag_p=Dp / D_EX, drag_v=Dv / D_EX,
        err_drag=Dt / D_EX - 1, err_drag_p=Dp / DP_EX - 1, err_drag_v=Dv / DV_EX - 1,
        L2_u=L2u, Linf_u=eu.max() / U0, L2_p=L2p,
        L2_ps=np.sqrt(np.sum(w * eps**2) / np.sum(w)) / SCALE_P,
        L2_tau=np.sqrt(np.sum(w * etw**2) / np.sum(w)) / SCALE_P,
    ), dict(theta=th, ps=ps / SCALE_P, tau=tw / SCALE_P), dict(C=C, U=U, ur=ur, p=pc, x=x, y=y)


def structured(fld, N):
    """Reorder the log-polar cells into an (N_theta, N_r) grid."""
    r = np.hypot(fld["x"], fld["y"])
    th = np.arctan2(fld["y"], fld["x"])
    shape = (N, N)
    o = np.argsort(th, kind="stable").reshape(shape)           # rows of equal theta
    o = np.take_along_axis(o, np.argsort(r[o], axis=1), axis=1)  # sort each row by r
    R, T = r[o], th[o]
    # cell centres of a row sit at the same theta; radii differ by < 1e-3 (relative)
    # between rows because face-decomposed centres of curved cells move slightly
    assert np.ptp(T, axis=1).max() < 1e-9 and np.abs(R / R.mean(0) - 1).max() < 2e-3
    g = lambda a: a[o]
    return R.mean(0), T[:, 0], g(fld["U"][:, 0]), g(fld["ur"]), g(fld["p"])


def order(e, N):
    e, N = np.abs(np.asarray(e)), np.asarray(N, float)
    return [None] + list(np.log(e[:-1] / e[1:]) / np.log(N[1:] / N[:-1]))


def main(runs=ROOT / "cases/p09_stokes_sphere/runs", out=ROOT / "results/p09", field_mesh=64):
    runs, out = Path(runs), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    rows, surf, fields = [], {}, {}
    for case in sorted(runs.glob("N[0-9]*"), key=lambda p: int(p.name[1:])):
        if not (case / "postProcessing" / "forces").exists():
            continue
        r, s, f = analyse(case)
        rows.append(r)
        surf[r["N"]] = s
        fields[r["N"]] = f
        print(f"N={r['N']:4d} it={r['iters']:5d}  D/Dex-1={r['err_drag']:+.3e}  "
              f"Dp {r['err_drag_p']:+.3e}  Dv {r['err_drag_v']:+.3e}  L2u {r['L2_u']:.3e}  L2p {r['L2_p']:.3e}")
    df = pd.DataFrame(rows)
    for k in ["err_drag", "err_drag_p", "err_drag_v", "L2_u", "L2_p", "L2_ps", "L2_tau"]:
        df["p_" + k] = order(df[k], df["N"])
    df.to_csv(out / "convergence.csv", index=False)
    Nf = max(df["N"])
    pd.DataFrame(surf[Nf]).to_csv(out / f"surface_N{Nf:04d}.csv", index=False)

    last = df.iloc[-1]
    summary = dict(
        solver="simpleFoam (SIMPLEC), axisymmetric 5 deg wedge, OpenFOAM ESI v2412",
        a_m=A, R_out_m=ROUT, U_m_s=U0, nu_m2_s=NU, Re=U0 * 2 * A / NU,
        meshes=[int(n) for n in df["N"]], cells=[int(c) for c in df["cells"]],
        finest=dict(N=int(last["N"]), drag_rel_err=last["err_drag"], pressure_drag_rel_err=last["err_drag_p"],
                    viscous_drag_rel_err=last["err_drag_v"], pressure_share=last["drag_p"] / last["drag"],
                    L2_u=last["L2_u"], L2_p=last["L2_p"]),
        order_last=dict(drag=last["p_err_drag"], drag_p=last["p_err_drag_p"], drag_v=last["p_err_drag_v"],
                        L2_u=last["p_L2_u"], L2_p=last["p_L2_p"], L2_ps=last["p_L2_ps"], L2_tau=last["p_L2_tau"]),
    )
    (out / "summary.json").write_text(json.dumps(summary, indent=2))

    # page data: convergence, surface distributions per mesh, one structured field
    Nm = field_mesh if field_mesh in fields else Nf
    rr, tt, ux, uy, pp = structured(fields[Nm], Nm)
    rnd = lambda a, k=5: [float(f"{v:.{k}g}") for v in np.ravel(a)]
    page = dict(
        a=A, R=ROUT, U=U0, nu=NU, wedge=WEDGE,
        conv={k: [None if v is None or (isinstance(v, float) and np.isnan(v)) else float(v) for v in df[k]]
              for k in df.columns},
        surface={str(n): dict(theta=rnd(s["theta"]), ps=rnd(s["ps"]), tau=rnd(s["tau"])) for n, s in surf.items()},
        field=dict(N=Nm, r=rnd(rr, 7), theta=rnd(tt, 7), ux=rnd(ux), uy=rnd(uy), p=rnd(pp / SCALE_P)),
    )
    (out / "page_data.json").write_text(json.dumps(page, separators=(",", ":")))

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 3, figsize=(14, 4))
        th = np.linspace(0, np.pi, 200)
        for n, s in surf.items():
            ax[0].plot(np.degrees(s["theta"]), s["ps"], ".", ms=3, label=f"N={n}")
            ax[1].plot(np.degrees(s["theta"]), s["tau"], ".", ms=3, label=f"N={n}")
        ax[0].plot(np.degrees(th), ref.surface_pressure(th, A, U0, NU) / SCALE_P, "k-", lw=1, label="exact")
        ax[1].plot(np.degrees(th), ref.wall_shear(th, A, U0, NU) / SCALE_P, "k-", lw=1, label="exact")
        ax[0].set(xlabel=r"$\theta$ [deg] from rear stagnation point", ylabel=r"$(p_s-p_\infty)\,a/(1.5\mu U)$")
        ax[1].set(xlabel=r"$\theta$ [deg]", ylabel=r"$\tau_w\,a/(1.5\mu U)$")
        for k, lab in [("err_drag", "total drag"), ("err_drag_p", "pressure drag"), ("err_drag_v", "viscous drag"),
                       ("L2_u", r"$L_2(u)$"), ("L2_p", r"$L_2(p)$")]:
            ax[2].loglog(df["N"], np.abs(df[k]), "o-", label=lab)
        n = np.array(df["N"], float)
        ax[2].loglog(n, 0.3 * (n[0] / n) ** 2 * abs(df["err_drag"].iloc[0]) / 0.3, "k--", lw=0.8, label="slope 2")
        ax[2].loglog(n, abs(df["err_drag_p"].iloc[0]) * (n[0] / n), "k:", lw=0.8, label="slope 1")
        ax[2].set(xlabel=r"$N_\theta$", ylabel="relative error")
        for a_ in ax:
            a_.legend(fontsize=8)
            a_.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(out / "surface_convergence.png", dpi=110)
    except ImportError:
        pass
    print(df[["N", "iters", "err_drag", "p_err_drag", "err_drag_p", "p_err_drag_p", "L2_u", "p_L2_u", "L2_p", "p_L2_p",
              "L2_ps", "L2_tau"]].to_string(index=False))


if __name__ == "__main__":
    a = sys.argv[1:]
    main(*(a[:2]), *(map(int, a[2:3])))
