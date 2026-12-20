"""P1 reference: 2D inviscid (potential) flow past a circular cylinder.

Uniform stream U (along +x) + doublet of strength U a^2, radius a.
theta is the polar angle from +x (theta = pi is the front stagnation point).
"""
import numpy as np


def potential(r, theta, a=0.5, U=1.0):
    """Velocity potential Phi = U (r + a^2/r) cos(theta)  [m^2/s]."""
    return U * (r + a**2 / r) * np.cos(theta)


def velocity(x, y, a=0.5, U=1.0):
    """Cartesian velocity (u, v) [m/s] for r >= a."""
    r2 = x**2 + y**2
    with np.errstate(divide="ignore", invalid="ignore"):   # r = 0 is inside the body
        u = U * (1.0 - a**2 * (x**2 - y**2) / r2**2)
        v = -U * 2.0 * a**2 * x * y / r2**2
    return u, v


def surface_speed(theta, U=1.0):
    """Tangential surface speed u_theta(a) = -2 U sin(theta) [m/s]."""
    return -2.0 * U * np.sin(theta)


def cp_surface(theta):
    """Surface pressure coefficient Cp = 1 - 4 sin^2(theta)  [-]."""
    return 1.0 - 4.0 * np.sin(theta) ** 2


def cp_field(x, y, a=0.5, U=1.0):
    """Pressure coefficient anywhere in the flow, from Bernoulli."""
    u, v = velocity(x, y, a, U)
    return 1.0 - (u**2 + v**2) / U**2


def reference(theta, params=None):
    """Notebook-template entry point: surface Cp at angle(s) theta [rad]."""
    return cp_surface(np.asarray(theta))


# Integrated loads (exact): Cd = -(1/D) \oint Cp n_x ds = 0, Cl = 0  (d'Alembert)
CD_EXACT = 0.0
CL_EXACT = 0.0
