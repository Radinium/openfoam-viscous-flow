"""P21 reference: Blasius flat-plate boundary layer (same solver as ref/p20_flat_plate.py).

Boundary-layer equations with dp/dx = 0, u = U f'(eta), eta = y sqrt(U/(nu x)):
    2 f''' + f f'' = 0,  f(0) = f'(0) = 0,  f'(inf) = 1.
Solved here by shooting on f''(0) (no tables). For a finite plate the trailing
edge (triple-deck interaction) adds the next term of the drag expansion:
C_D = 1.328 Re_L^(-1/2) + 2.660 Re_L^(-7/8) + o(1/Re_L)  (Melnik & Chow, NASA CR, 1975;
they report it within a few percent of Navier-Stokes drag down to Re_L = 10).
"""
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

ETA_MAX = 12.0


def _shoot(fpp0, eta=None):
    rhs = lambda e, f: [f[1], f[2], -0.5 * f[0] * f[2]]
    return solve_ivp(rhs, (0, ETA_MAX), [0.0, 0.0, fpp0], t_eval=eta, rtol=1e-12, atol=1e-14)


FPP0 = brentq(lambda s: _shoot(s).y[1, -1] - 1.0, 0.2, 0.5, xtol=1e-14)   # 0.332057...
_ETA = np.linspace(0, ETA_MAX, 4801)
_F = _shoot(FPP0, _ETA).y                                                 # f, f', f''

# integral constants (per x / sqrt(Re_x))
DSTAR = float(_ETA[-1] - _F[0, -1])                                       # 1.7208
THETA = float(np.trapezoid(_F[1] * (1 - _F[1]), _ETA))                    # 0.6641 (= 2 f''(0))
DELTA99 = float(np.interp(0.99, _F[1], _ETA))                             # 4.91
V_EDGE = float(0.5 * (_ETA[-1] * _F[1, -1] - _F[0, -1]))                  # 0.8604 = v sqrt(Re_x)/U at the edge
CF = 2 * FPP0                                                             # C_f sqrt(Re_x) = 0.664


def blasius(eta):
    """f, f', f'' at eta (arrays)."""
    eta = np.asarray(eta, float)
    f = np.where(eta <= ETA_MAX, np.interp(eta, _ETA, _F[0]), _F[0, -1] + (eta - ETA_MAX))   # f' = 1 beyond
    return [f, np.interp(eta, _ETA, _F[1]), np.interp(eta, _ETA, _F[2])]


def velocity(x, y, U=1.0, nu=1e-5):
    """u, v [m/s] of the Blasius layer at (x, y)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    eta = y * np.sqrt(U / (nu * x))
    f, fp, _ = blasius(eta)
    return U * fp, 0.5 * np.sqrt(nu * U / x) * (eta * fp - f)


def cf(x, U=1.0, nu=1e-5):
    """Local skin-friction coefficient 0.664/sqrt(Re_x)."""
    return CF / np.sqrt(U * np.asarray(x, float) / nu)


def thicknesses(x, U=1.0, nu=1e-5):
    """delta99, delta*, theta [m] at x."""
    s = np.sqrt(nu * np.asarray(x, float) / U)
    return DELTA99 * s, DSTAR * s, THETA * s


def cd_blasius(ReL):
    return 2 * CF / np.sqrt(ReL)          # 1.328/sqrt(Re_L), one side


def cd_te(ReL):
    """Blasius + trailing-edge correction 2.660 Re_L^(-7/8)."""
    return cd_blasius(ReL) + 2.660 * np.asarray(ReL, float) ** (-7 / 8)


def reference(y, x, params=None):
    """Notebook-template entry point: u(y) at station x. params: dict(U=..., nu=...)."""
    p = dict(U=1.0, nu=1e-5, **(params or {}))
    return velocity(x, y, p["U"], p["nu"])[0]


if __name__ == "__main__":
    print(f"f''(0) = {FPP0:.6f}, delta*/x sqrt(Re) = {DSTAR:.4f}, theta = {THETA:.4f}, "
          f"delta99 = {DELTA99:.3f}, v_e = {V_EDGE:.4f}, H = {DSTAR/THETA:.4f}")
