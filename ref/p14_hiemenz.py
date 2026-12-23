"""P14 reference: Hiemenz plane stagnation-point flow (exact Navier-Stokes solution).

Outer (inviscid) flow u = a x, v = -a y toward a wall at y = 0. With
eta = y sqrt(a/nu):  u = a x f'(eta),  v = -sqrt(a nu) f(eta), and
    f''' + f f'' + 1 - f'^2 = 0,   f(0) = f'(0) = 0,  f'(inf) = 1.
"""
from functools import lru_cache

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

A, NU, RHO = 1.0, 0.01, 1.0      # must match cases/p14_hiemenz/system/caseParams


def _rhs(t, y):
    return [y[1], y[2], -y[0] * y[2] - 1.0 + y[1] ** 2]


@lru_cache(maxsize=None)
def fpp0(eta_inf=7.0):
    """f''(0) by shooting on f'(eta_inf) = 1 (1.2325876568...)."""
    F = lambda s: solve_ivp(_rhs, [0, eta_inf], [0, 0, s], method="DOP853",
                            rtol=1e-13, atol=1e-14).y[1, -1] - 1.0
    return brentq(F, 1.2, 1.26, xtol=1e-15)


@lru_cache(maxsize=None)
def _sol():
    return solve_ivp(_rhs, [0, 7.0], [0, 0, fpp0()], method="DOP853",
                     rtol=1e-13, atol=1e-14, dense_output=True)


BETA = 0.6479004743896875   # lim (eta - f): displacement thickness / sqrt(nu/a)


def f(eta):
    """f, f', f'' at eta (arrays). For eta > 7 the asymptote f = eta - BETA."""
    eta = np.asarray(eta, dtype=float)
    shape = eta.shape
    eta = eta.ravel()
    s = _sol().sol(np.minimum(eta, 7.0))
    big = eta > 7.0
    s[0] = np.where(big, eta - BETA, s[0])
    s[1] = np.where(big, 1.0, s[1]); s[2] = np.where(big, 0.0, s[2])
    return s.reshape((3,) + shape)


def velocity(x, y, a=A, nu=NU):
    """(u, v) [m/s]."""
    fs = f(np.asarray(y) * np.sqrt(a / nu))
    return a * np.asarray(x) * fs[1], -np.sqrt(a * nu) * fs[0]


def pressure(x, y, a=A, nu=NU, rho=RHO):
    """p - p0 [Pa] (p0 = stagnation pressure at the origin):
    p0 - p = rho a^2 x^2 / 2 + rho a nu (f' + f^2/2)."""
    fs = f(np.asarray(y) * np.sqrt(a / nu))
    return -(rho * a**2 * np.asarray(x) ** 2 / 2 + rho * a * nu * (fs[1] + fs[0] ** 2 / 2))


def wall_shear(x, a=A, nu=NU, rho=RHO):
    """tau_w = mu a x sqrt(a/nu) f''(0)  [Pa]."""
    return rho * nu * a * np.asarray(x) * np.sqrt(a / nu) * fpp0()


def eta99():
    """eta where f' = 0.99 (2.3796)."""
    return brentq(lambda e: f(e)[1] - 0.99, 1.5, 4.0, xtol=1e-12)


def thicknesses(a=A, nu=NU):
    """delta_99, displacement and momentum thickness [m]; all independent of x."""
    L = np.sqrt(nu / a)
    e = np.linspace(0, 7, 7001)
    fp = f(e)[1]
    theta = np.trapezoid(fp * (1 - fp), e)
    return eta99() * L, BETA * L, theta * L


def reference(eta, params=None):
    """Notebook-template entry point: f'(eta) = u/(a x)."""
    return f(eta)[1]
