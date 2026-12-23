"""P10 reference: Couette-Poiseuille flow between parallel plates.

Lower plate at rest (y = 0), upper plate moving at Uw along +x (y = h), constant
pressure gradient dp/dx. With G = -(dp/dx)/rho and P = G h^2 / (2 nu Uw):

    u/Uw = eta + P eta (1 - eta),   eta = y/h.

P = 0 is plain Couette flow; P > 0 (favourable gradient) adds a Poiseuille
bulge; P < -1 gives backflow near the fixed plate (the wall shear there
vanishes at P = -1).
"""
import numpy as np


def G_from_P(P, h=0.01, Uw=0.01, nu=1e-4):
    """Kinematic driving gradient G = -(dp/dx)/rho = 2 nu Uw P / h^2  [m/s^2]."""
    return 2 * nu * Uw * P / h**2


def velocity(y, P, h=0.01, Uw=0.01):
    """u(y) = Uw [eta + P eta (1 - eta)]  [m/s]."""
    eta = np.asarray(y) / h
    return Uw * (eta + P * eta * (1 - eta))


def flow_rate(P, h=0.01, Uw=0.01):
    """q = Uw h (1/2 + P/6)  [m^2/s]; zero net flow at P = -3."""
    return Uw * h * (0.5 + P / 6.0)


def wall_shear(P, h=0.01, Uw=0.01, nu=1e-4):
    """Kinematic du/dy times nu at the lower and upper plate: nu Uw/h (1 + P), nu Uw/h (1 - P)."""
    return nu * Uw / h * (1 + P), nu * Uw / h * (1 - P)


def u_max(P, h=0.01, Uw=0.01):
    """Maximum velocity and its position eta* = (1 + P)/(2P) if inside the gap."""
    if P == 0:
        return Uw, 1.0
    eta = (1 + P) / (2 * P)
    if 0 < eta < 1:
        return float(velocity(eta * h, P, h, Uw)), eta
    return Uw, 1.0


def startup(y, t, P, h=0.01, Uw=0.01, nu=1e-4, nterms=400):
    """Start-up from rest (plate and gradient switched on at t = 0) [m/s].

    u = u_s - sum b_n sin(n pi y/h) exp(-nu (n pi/h)^2 t),
    b_n = 2 Uw (-1)^(n+1)/(n pi) + 4 P Uw (1 - (-1)^n)/(n pi)^3.
    """
    y = np.asarray(y, float)
    u = velocity(y, P, h, Uw)
    for n in range(1, nterms + 1):
        k = n * np.pi
        b = 2 * Uw * (-1) ** (n + 1) / k + 4 * P * Uw * (1 - (-1) ** n) / k**3
        u = u - b * np.sin(k * y / h) * np.exp(-nu * (k / h) ** 2 * t)
    return u


def reference(y, t=None, params=None):
    p = dict(P=2.0, h=0.01, Uw=0.01)
    p.update(params or {})
    return velocity(y, **p) if t is None else startup(y, t, **p)
