"""P16 reference: heat transfer at a plane (Hiemenz) stagnation point.

Flow: the exact Hiemenz solution (ref/p14_hiemenz.py), eta = y sqrt(a/nu).
Wall at T_w, free stream at T_inf, no viscous heating. With
theta = (T - T_inf)/(T_w - T_inf) = theta(eta) the energy equation
u T_x + v T_y = alpha T_yy reduces to
    theta'' + Pr f theta' = 0,   theta(0) = 1,  theta(inf) = 0,
so  theta = 1 - int_0^eta g / int_0^inf g,  g = exp(-Pr int_0^eta f).
Wall heat flux q_w = k (T_w - T_inf) sqrt(a/nu) G(Pr), G = -theta'(0), so
h is uniform along the wall and Nu_x = h x / k = G(Pr) Re_x^(1/2), Re_x = a x^2/nu.
"""
from functools import lru_cache

import numpy as np
from scipy.integrate import cumulative_trapezoid

import p14_hiemenz as flow

A, NU = flow.A, flow.NU
_E = np.linspace(0.0, 60.0, 300001)       # fine grid; eta_max = 60 covers Pr >= 0.01


@lru_cache(maxsize=None)
def _table(Pr):
    f = flow.f(_E)[0]
    g = np.exp(-Pr * cumulative_trapezoid(f, _E, initial=0.0))
    I = cumulative_trapezoid(g, _E, initial=0.0)
    return 1.0 - I / I[-1], 1.0 / I[-1]


def theta(eta, Pr):
    """theta(eta) [-]."""
    th, _ = _table(float(Pr))
    return np.interp(np.asarray(eta, float), _E, th)


def G(Pr):
    """G(Pr) = -theta'(0) = Nu_x / Re_x^(1/2)  [-]."""
    return _table(float(Pr))[1]


def wall_heat_flux(Pr, a=A, nu=NU):
    """Dimensionless q_w / (k (T_w - T_inf)) = sqrt(a/nu) G(Pr)  [1/m]."""
    return np.sqrt(a / nu) * G(Pr)


def reference(eta, params=None):
    """Notebook-template entry point: theta(eta) for params['Pr'] (default 0.7)."""
    return theta(eta, (params or {}).get("Pr", 0.7))
