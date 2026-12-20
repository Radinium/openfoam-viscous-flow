"""P19 reference: fully developed flow between porous plates.

Plates at y = -h (fluid injected, v = +V) and y = +h (fluid sucked out, v = +V),
mean pressure gradient K = -(1/rho) dp/dx. Continuity gives v = V everywhere and
x-momentum reduces to the linear ODE

    V du/dy = K + nu d2u/dy2,   u(-h) = u(+h) = 0,

with the wall Reynolds number Re_w = V h / nu as the only parameter.
"""
import numpy as np


def velocity(y, h=1.0, nu=0.01, K=0.02, V=0.05):
    """u(y) [m/s]. V = 0 gives plane Poiseuille flow."""
    y = np.asarray(y, dtype=float)
    Re = V * h / nu
    if abs(Re) < 1e-8:
        return K / (2 * nu) * (h**2 - y**2)
    # expm1 keeps the small-Re limit accurate; the ratio is <= 1 for y <= h
    return K / V * ((y + h) - 2 * h * np.expm1(Re * (1 + y / h)) / np.expm1(2 * Re))


def dudy(y, h=1.0, nu=0.01, K=0.02, V=0.05):
    """du/dy [1/s]."""
    y = np.asarray(y, dtype=float)
    Re = V * h / nu
    if abs(Re) < 1e-8:
        return -K * y / nu
    return K / V * (1 - 2 * Re * np.exp(Re * (1 + y / h)) / np.expm1(2 * Re))


def flow_rate(h=1.0, nu=0.01, K=0.02, V=0.05):
    """Q = integral of u over the gap, per unit depth [m^2/s]."""
    Re = V * h / nu
    if abs(Re) < 1e-8:
        return 2 * K * h**3 / (3 * nu)
    return K * h**2 / V * (2 - 2 / Re + 4 / np.expm1(2 * Re))


def u_scale(h=1.0, nu=0.01, K=0.02):
    """Centreline speed of the impermeable (V = 0) channel, K h^2 / (2 nu) [m/s]."""
    return K * h**2 / (2 * nu)
