"""P15 reference: Stokes' first problem (suddenly moved infinite plate).

Fluid at rest in y > 0; at t = 0 the plate y = 0 starts moving at U_w along x.
u_t = nu u_yy,  u(0,t) = U_w,  u(y,0) = 0,  u(inf,t) = 0.
Similarity variable eta = y / (2 sqrt(nu t)) gives u/U_w = erfc(eta).
"""
import numpy as np
from scipy.special import erfc, erfcinv

ETA99 = float(erfcinv(0.01))          # u/U_w = 0.01 at eta = 1.8214


def velocity(y, t, Uw=1.0, nu=0.01):
    """u(y, t) [m/s] for t > 0."""
    return Uw * erfc(np.asarray(y) / (2.0 * np.sqrt(nu * t)))


def wall_shear(t, Uw=1.0, nu=0.01, rho=1.0):
    """Wall shear stress tau_w = mu U_w / sqrt(pi nu t) [Pa] (rho = 1 -> kinematic, m^2/s^2)."""
    return rho * nu * Uw / np.sqrt(np.pi * nu * np.asarray(t))


def delta99(t, nu=0.01):
    """Distance where u falls to 1% of U_w: 2 erfcinv(0.01) sqrt(nu t) = 3.643 sqrt(nu t) [m]."""
    return 2.0 * ETA99 * np.sqrt(nu * np.asarray(t))


def displacement(t, nu=0.01):
    """Integral of u/U_w over y: 2 sqrt(nu t / pi) [m] (volume dragged along per unit area)."""
    return 2.0 * np.sqrt(nu * np.asarray(t) / np.pi)


def reference(y, t, params=None):
    """Notebook-template entry point. params: dict(Uw=..., nu=...)."""
    p = dict(Uw=1.0, nu=0.01, **(params or {}))
    return velocity(y, t, p["Uw"], p["nu"])
