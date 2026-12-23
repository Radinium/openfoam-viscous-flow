"""P33 reference: power-law (Ostwald-de Waele) fluid between parallel plates.

Kinematic stress  tau/rho = kc |du/dy|^(n-1) du/dy,  nu_eff = kc |du/dy|^(n-1).
Plates at y = -h and y = +h.

Plane Poiseuille flow, both plates fixed, K = -(1/rho) dp/dx:
    tau/rho = -K y   =>   u = n/(n+1) (K/kc)^(1/n) [h^((n+1)/n) - |y|^((n+1)/n)].

Plane Couette flow, K = 0, upper plate at Uw: tau is uniform, so is the shear rate:
    u = Uw (y + h)/(2h),  tau_w/rho = kc (Uw/2h)^n.
"""
import numpy as np


def poiseuille(y, h=1.0, kc=0.01, n=1.0, K=0.02):
    y = np.asarray(y, dtype=float)
    m = (n + 1.0) / n
    return n / (n + 1.0) * (K / kc) ** (1.0 / n) * (h**m - np.abs(y) ** m)


def poiseuille_shear_rate(y, h=1.0, kc=0.01, n=1.0, K=0.02):
    """du/dy [1/s]."""
    y = np.asarray(y, dtype=float)
    return -np.sign(y) * (K * np.abs(y) / kc) ** (1.0 / n)


def poiseuille_flow_rate(h=1.0, kc=0.01, n=1.0, K=0.02):
    """Q = integral of u dy over -h..h [m^2/s]."""
    m = (n + 1.0) / n
    return n / (n + 1.0) * (K / kc) ** (1.0 / n) * (2 * h**m * h - 2 * h ** (m + 1) / (m + 1))


def poiseuille_wall_stress(h=1.0, K=0.02):
    """|tau_w|/rho = K h, independent of n [m^2/s^2]."""
    return K * h


def poiseuille_umax(h=1.0, kc=0.01, n=1.0, K=0.02):
    return n / (n + 1.0) * (K / kc) ** (1.0 / n) * h ** ((n + 1.0) / n)


def couette(y, h=1.0, Uw=1.0):
    return Uw * (np.asarray(y, dtype=float) + h) / (2 * h)


def couette_wall_stress(h=1.0, kc=0.01, n=1.0, Uw=1.0):
    return kc * (Uw / (2 * h)) ** n
