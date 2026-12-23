"""P22 reference: Falkner-Skan (wedge) boundary layers.

Outer flow U_e = K x^m along a flat wall (the inviscid flow into a corner of
half-angle beta*pi/2, beta = 2m/(m+1); m = 0 is Blasius, m = 1 Hiemenz).
With eta = y sqrt((m+1) U_e / (2 nu x)) and psi = sqrt(2 nu x U_e/(m+1)) f(eta):
    f''' + f f'' + beta (1 - f'^2) = 0,   f(0) = f'(0) = 0,  f'(inf) = 1.
Solved as a two-point BVP (scipy solve_bvp). Separation (f''(0) = 0) at beta = -0.19884, m = -0.0904.
"""
from functools import lru_cache

import numpy as np
from scipy.integrate import solve_bvp

ETA_MAX = 10.0


def beta_of_m(m):
    return 2.0 * m / (m + 1.0)


def m_of_beta(beta):
    return beta / (2.0 - beta)


def _rhs(beta):
    return lambda e, f: np.vstack([f[1], f[2], -f[0] * f[2] - beta * (1.0 - f[1] ** 2)])


@lru_cache(maxsize=64)
def _table(beta):
    """Solve the BVP on [0, ETA_MAX] (scipy solve_bvp), continuing from Blasius-like guesses."""
    eta = np.linspace(0, ETA_MAX, 401)
    g = np.vstack([eta - 1.2 + 1.2 * np.exp(-eta), 1 - np.exp(-eta), np.exp(-eta)])   # f, f', f''
    bc = lambda a, b: np.array([a[0], a[1], b[1] - 1.0])
    sol = solve_bvp(_rhs(beta), bc, eta, g, tol=1e-10, max_nodes=200000)
    if not sol.success or sol.sol(0.0)[2] < -1e-9:
        raise ValueError(f"no attached Falkner-Skan solution for beta = {beta}: {sol.message}")
    e = np.linspace(0, ETA_MAX, 4001)
    return e, sol.sol(e)


def fpp0(beta):
    """Wall shear f''(0) (attached branch, beta >= -0.1988)."""
    return float(_table(float(beta))[1][2, 0])


def profile(eta, beta):
    """f, f', f'' at eta."""
    e, F = _table(float(beta))
    eta = np.asarray(eta, float)
    f = np.where(eta <= ETA_MAX, np.interp(eta, e, F[0]), F[0, -1] + (eta - ETA_MAX))
    return [f, np.interp(eta, e, F[1]), np.interp(eta, e, F[2])]


def constants(beta):
    """Integral constants in eta units: delta*, theta, H, f''(0)."""
    e, F = _table(float(beta))
    dstar = float(np.trapezoid(1 - F[1], e))
    theta = float(np.trapezoid(F[1] * (1 - F[1]), e))
    return dict(fpp0=float(F[2, 0]), dstar=dstar, theta=theta, H=dstar / theta)


def scale(x, m, K=1.0, nu=1e-5):
    """Length scale sqrt(2 nu x / ((m+1) U_e)) [m]: y = scale * eta."""
    x = np.asarray(x, float)
    return np.sqrt(2.0 * nu * x / ((m + 1.0) * K * x**m))


def velocity(x, y, m, K=1.0, nu=1e-5):
    """u, v [m/s] of the similarity layer."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    b = beta_of_m(m)
    Ue = K * x**m
    eta = y / scale(x, m, K, nu)
    f, fp, _ = profile(eta, b)
    v = -np.sqrt(nu * K * (m + 1) / 2) * x ** ((m - 1) / 2) * (f + (m - 1) / (m + 1) * eta * fp)
    return Ue * fp, v


def cf_sqrtRex(m):
    """C_f sqrt(Re_x) with Re_x = U_e x / nu: 2 f''(0) sqrt((m+1)/2)."""
    return 2.0 * fpp0(beta_of_m(m)) * np.sqrt((m + 1.0) / 2.0)


def inviscid(x, y, m, K=1.0):
    """Corner potential flow u - i v = K z^m: (u, v, p/rho - p0) on and off the wall."""
    z = np.asarray(x, float) + 1j * np.asarray(y, float)
    w = K * z**m
    return w.real, -w.imag, -0.5 * np.abs(w) ** 2


def reference(y, x, params=None):
    """Notebook-template entry point: u(y) at station x. params: dict(m=..., K=..., nu=...)."""
    p = dict(m=0.1, K=1.0, nu=1e-5, **(params or {}))
    return velocity(x, y, p["m"], p["K"], p["nu"])[0]


if __name__ == "__main__":
    for b in (1.0, 0.5, 0.2, 0.0, -0.1, -0.15, -0.19, -0.1988):
        c = constants(b)
        print(f"beta = {b:+.4f}  m = {m_of_beta(b):+.4f}  f''(0) = {c['fpp0']:.5f}  H = {c['H']:.4f}")
