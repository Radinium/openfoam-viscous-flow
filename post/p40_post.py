"""P40: exact (numerical) transpiration boundary layer vs the momentum-integral method.

Writes results/p40/{suction,blowing}.csv, profiles_*.csv, convergence.csv, summary.json and
p40_data.json (compact data embedded in docs/p40_momentum_integral_transpiration.html).
"""
import json, os, sys
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "ref"))
import p40_transpiration as ref

OUT = os.path.join(os.path.dirname(__file__), "..", "results", "p40")
os.makedirs(OUT, exist_ok=True)

PROFILES = {  # name: (theta/delta = a, tau_w delta/(mu U) = b, delta*/delta)
    "parabolic": (2 / 15, 2.0, 1 / 3),
    "cubic": (39 / 280, 1.5, 3 / 8),
    "sine": ((4 - np.pi) / (2 * np.pi), np.pi / 2, 1 - 2 / np.pi),
    "exponential": (0.5, 1.0, 1.0),
}


def mi_delta(X, a, b, s):
    """Closed-form momentum-integral thickness delta V/nu at X (s=+1 blowing, -1 suction)."""
    from scipy.optimize import brentq
    if X == 0:
        return 0.0
    if s < 0:
        g = lambda d: a * (-d - b * np.log1p(-d / b)) - X
        return brentq(g, 1e-14, b * (1 - 1e-15))
    g = lambda d: a * (d - b * np.log1p(d / b)) - X
    return brentq(g, 1e-14, 1e6)


def run(s, Xmax, nX, n, eta_max, X_first=1e-5):
    res, eta, _ = ref.march(s, Xmax, nX=nX, n=n, eta_max=eta_max, X_first=X_first)
    return res


def run_with_profiles(s, Xmax, nX, n, eta_max, stations):
    """March and keep u(eta) at the requested stations."""
    eta = ref.eta_grid(eta_max, n)
    z = np.zeros(3 * (n + 1))
    z[1::3] = np.tanh(eta / 2)
    z[0::3] = np.concatenate([[0], np.cumsum(0.5 * np.diff(eta) * (z[1::3][1:] + z[1::3][:-1]))])
    z[2::3] = 0.5 / np.cosh(eta / 2) ** 2
    z, _ = ref.newton(z, z.copy(), eta, 0.0, 0.0, s)
    Xs = np.unique(np.concatenate([[0.0], np.geomspace(1e-5, Xmax, nX), stations]))
    prof = {0.0: z[1::3].copy()}
    rows = [(0.0, z[2], 0.0, 0.0)]
    for X0, X1 in zip(Xs[:-1], Xs[1:]):
        zn, ok = ref.newton(z.copy(), z, eta, X1, X0, s)
        if not ok or zn[2] <= 0:
            break
        z = zn
        ds, th, h0 = ref.integrals(z, eta, X1)
        rows.append((X1, h0, ds, th))
        if np.any(np.isclose(stations, X1)):
            prof[float(X1)] = z[1::3].copy()
    return eta, prof, rows


def main():
    summary = {}
    # grid convergence of the reference solver at check stations
    conv = []
    for nX, n in [(100, 100), (200, 200), (400, 400)]:
        rs = run(-1, 4.0, nX, n, 12.0)
        rb = run(+1, 0.6, nX, n, 30.0)
        conv.append([nX, n, rs[1, 4] if False else ref.march(-1, 1e-9, nX=1, n=n)[0][0, 4],
                     float(np.interp(1.0, rs[:, 0], rs[:, 4])), float(np.interp(1.0, rs[:, 0], rs[:, 2])),
                     float(np.interp(0.3, rb[:, 0], rb[:, 4])), float(np.interp(0.3, rb[:, 0], rb[:, 2]))])
    np.savetxt(os.path.join(OUT, "convergence.csv"), np.array(conv), delimiter=",",
               header="nX,n_eta,fpp0_Blasius,fpp0_suction_X1,dstar_suction_X1,fpp0_blowing_X0.3,dstar_blowing_X0.3",
               comments="", fmt="%.8g")
    summary["solver_convergence"] = conv

    data = {"profiles": {k: list(v) for k, v in PROFILES.items()}}
    for name, s, Xmax, eta_max in [("suction", -1, 10.0, 12.0), ("blowing", +1, 0.7, 40.0)]:
        stations = np.concatenate([[1e-4, 3e-4], np.geomspace(1e-3, Xmax if s < 0 else 0.6, 34)])
        eta, prof, rows = run_with_profiles(s, Xmax, 800, 800 if s > 0 else 400, eta_max, stations)
        rows = np.array(rows)
        X, h0, ds, th = rows[:, 0], rows[:, 1], rows[:, 2], rows[:, 3]
        cfre = 2 * h0  # Cf sqrt(Re_x) = 2 f''(0)
        np.savetxt(os.path.join(OUT, f"{name}.csv"), np.column_stack([X, cfre, ds, th]), delimiter=",",
                   header="X=V^2x/(U nu),Cf*sqrt(Re_x),delta*V/nu,theta*V/nu", comments="", fmt="%.8g")
        # compact curve for the page: ~120 points, log spaced in X
        Xc = np.unique(np.concatenate([[0.0], np.geomspace(1e-4, X[-1], 120)]))
        data[name] = {
            "X": np.round(Xc, 7).tolist(),
            "cfre": np.round(np.interp(Xc, X, cfre), 5).tolist(),
            "ds": np.round(np.interp(Xc, X, ds), 5).tolist(),
            "th": np.round(np.interp(Xc, X, th), 5).tolist(),
            "Xend": float(X[-1]),
        }
        # profiles on a common eta grid (60 points)
        eg = np.linspace(0, eta_max if s > 0 else 10.0, 61)
        keys = sorted(prof)
        data[name]["pX"] = [round(k, 7) for k in keys]
        data[name]["eta"] = np.round(eg, 4).tolist()
        data[name]["u"] = [np.round(np.interp(eg, eta, prof[k]), 5).tolist() for k in keys]
        np.savetxt(os.path.join(OUT, f"profiles_{name}.csv"),
                   np.column_stack([eg] + [np.interp(eg, eta, prof[k]) for k in keys]), delimiter=",",
                   header="eta=Y/sqrt(X)," + ",".join(f"u/U@X={k:.5g}" for k in keys), comments="", fmt="%.6g")
        summary[name] = {"X_end": float(X[-1]), "Cf_sqrtRe_at_end": float(cfre[-1])}

    # worked problem numbers
    U, nu, rho, L = 10.0, 1.5e-5, 1.2, 1.0
    wp = {}
    for tag, V, s in [("suction", 0.01, -1), ("blowing", 0.005, +1)]:
        Lsc = U * nu / V**2
        XL = L / Lsc
        a, b, dsr = PROFILES["parabolic"]
        dh = mi_delta(XL, a, b, s)
        d = data[tag]
        ex_cf = float(np.interp(XL, d["X"], d["cfre"]))
        ex_ds = float(np.interp(XL, d["X"], d["ds"]))
        ex_th = float(np.interp(XL, d["X"], d["th"]))
        ReL = U * L / nu
        wp[tag] = dict(V=V, Lscale_m=Lsc, X_L=XL, delta_mm=dh * nu / V * 1e3,
                       theta_mm_MI=a * dh * nu / V * 1e3, theta_mm_exact=ex_th * nu / V * 1e3,
                       dstar_mm_MI=dsr * dh * nu / V * 1e3, dstar_mm_exact=ex_ds * nu / V * 1e3,
                       Cf_MI=2 * b * np.sqrt(XL) / dh / np.sqrt(ReL), Cf_exact=ex_cf / np.sqrt(ReL),
                       Cf_Blasius=0.664 / np.sqrt(ReL))
        # drag per unit width from the momentum balance: D = rho U^2 theta(L) - rho U int v_w dx
        for k in ("MI", "exact"):
            th = wp[tag][f"theta_mm_{k}"] * 1e-3
            wp[tag][f"drag_N_per_m_{k}"] = rho * U**2 * th - s * rho * U * V * L
    summary["worked"] = wp
    json.dump(summary, open(os.path.join(OUT, "summary.json"), "w"), indent=1, default=float)
    json.dump(data, open(os.path.join(OUT, "p40_data.json"), "w"), separators=(",", ":"))
    print(json.dumps(summary, indent=1, default=float))


if __name__ == "__main__":
    main()
