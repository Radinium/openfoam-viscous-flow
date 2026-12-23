"""P27 reference: laminar free shear layer (mixing layer) between two streams.

Two parallel streams, U1 for y > 0 and U2 = lam*U1 for y < 0, meet at x = 0.
Boundary-layer equations with dp/dx = 0 and the similarity variables

    eta = y sqrt(U1 / (nu x)),   psi = sqrt(nu U1 x) f(eta),   u = U1 f'(eta)

give f''' + f f''/2 = 0 with f'(+inf) = 1 and f'(-inf) = lam. A third condition
is needed and is not fixed by the boundary-layer equations (classical: Lock,
von Karman, Ting). Every choice gives the SAME profile shape, shifted in eta:
if f(eta) is a solution, so is f(eta + c). This module returns the shape with
f'' maximal at eta = 0; comparisons fit the shift c.

This holds for 0 < lam < 1. For lam = 0 (a stream mixing with fluid at rest)
the free constant is the entrainment f(-inf) instead of a shift, and the third
condition really changes the profile; that case is not used here.
"""
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import fsolve
from scipy.interpolate import CubicSpline

_cache = {}


def similarity(lam=0.5, L=None, n=1401):
    """(eta, f, f', f'') on [-L, L], centred so that f'' peaks at eta = 0."""
    if not 0 < lam < 1:
        raise ValueError("need 0 < lam < 1")
    if L is None:   # f'' decays like exp(-lam eta^2/4) on the slow side
        L = max(14.0, 9.0 / np.sqrt(lam))
    key = (round(lam, 10), L, n)
    if key in _cache:
        return _cache[key]

    def shoot(pq, keep=False):
        # integrate both ways from eta = 0 with f(0) = 0, f'(0) = p, f''(0) = q
        ode = lambda e, F: [F[1], F[2], -0.5 * F[0] * F[2]]
        kw = dict(method="DOP853", rtol=1e-12, atol=1e-14, dense_output=keep)
        up = solve_ivp(ode, (0, L), [0.0, pq[0], pq[1]], **kw)
        lo = solve_ivp(ode, (0, -L), [0.0, pq[0], pq[1]], **kw)
        if keep:
            return up, lo
        return [up.y[1, -1] - 1.0, lo.y[1, -1] - lam]

    pq = fsolve(shoot, [0.5 * (1 + lam), 0.28 * (1 - lam)], xtol=1e-13)
    up, lo = shoot(pq, keep=True)

    def F(e):
        e = np.atleast_1d(e)
        return np.where(e >= 0, up.sol(np.clip(e, 0, L)), lo.sol(np.clip(e, -L, 0)))

    # recentre on the f'' peak
    fine = np.linspace(-L / 2, L / 2, 400001)
    e0 = fine[np.argmax(F(fine)[2])]
    eta = np.linspace(-L + abs(e0), L - abs(e0), n)
    f, fp, fpp = F(eta + e0)
    out = (eta, f, fp, fpp)
    _cache[key] = out
    return out


def fprime(eta, lam=0.5):
    """u/U1 as a function of eta (centred shape), extended by the free-stream values."""
    e, f, fp, fpp = similarity(lam)
    s = CubicSpline(e, fp)
    eta = np.asarray(eta, dtype=float)
    return np.where(eta > e[-1], 1.0, np.where(eta < e[0], lam, s(np.clip(eta, e[0], e[-1]))))


def vorticity_thickness(lam=0.5):
    """delta_omega / sqrt(nu x / U1) = (1 - lam) / max f''  [-]."""
    e, f, fp, fpp = similarity(lam)
    return (1 - lam) / fpp.max()


def velocity(x, y, lam=0.5, U1=1.0, nu=1e-4, shift=0.0):
    """u(x, y) [m/s]; shift is the eta-offset of the layer centre."""
    eta = y * np.sqrt(U1 / (nu * x))
    return U1 * fprime(eta - shift, lam)
