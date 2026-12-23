"""P31 reference: axial flow in an annulus, inner rod pulled along its axis.

Rod of radius kR moves along x with speed U inside a fixed tube of radius R.
Fully developed, so u = u(r) only and x-momentum reduces to

    (1/r) d/dr (r du/dr) = -G/mu,   u(kR) = U,  u(R) = 0,   G = -dp/dx.

G = 0 is annular Couette flow, u = U ln(r/R)/ln(k). This module also gives
the general Couette-Poiseuille solution and the G that makes the net flow
zero (a rod pulled through a closed tube).
"""
import numpy as np


def velocity(r, U=1.0, G_over_mu=0.0, R=1.0, k=0.5):
    """u(r) [m/s] for kR <= r <= R; G_over_mu = -(dp/dx)/mu [1/(m s)]."""
    r = np.asarray(r, dtype=float)
    a = R * k
    # u = -g r^2/4 + A ln r + B with g = G/mu
    g = G_over_mu
    A = (U + g * (a**2 - R**2) / 4) / np.log(a / R)
    B = g * R**2 / 4 - A * np.log(R)
    return -g * r**2 / 4 + A * np.log(r) + B


def dudr(r, U=1.0, G_over_mu=0.0, R=1.0, k=0.5):
    r = np.asarray(r, dtype=float)
    a = R * k
    g = G_over_mu
    A = (U + g * (a**2 - R**2) / 4) / np.log(a / R)
    return -g * r / 2 + A / r


def flow_rate(U=1.0, G_over_mu=0.0, R=1.0, k=0.5):
    """Q = integral of 2 pi r u dr over the annulus [m^3/s]."""
    a = R * k
    g = G_over_mu
    A = (U + g * (a**2 - R**2) / 4) / np.log(a / R)
    B = g * R**2 / 4 - A * np.log(R)
    I_r3 = (R**4 - a**4) / 4
    I_rlnr = (R**2 * (2 * np.log(R) - 1) - a**2 * (2 * np.log(a) - 1)) / 4
    I_r = (R**2 - a**2) / 2
    return 2 * np.pi * (-g / 4 * I_r3 + A * I_rlnr + B * I_r)


def zero_flow_G(U=1.0, R=1.0, k=0.5):
    """G/mu that makes the net flow rate zero (closed tube)."""
    q0 = flow_rate(U, 0.0, R, k)
    q1 = flow_rate(0.0, 1.0, R, k)
    return -q0 / q1


def rod_force(U=1.0, G_over_mu=0.0, R=1.0, k=0.5, mu=1.0):
    """Viscous force on the rod per unit length, F = 2 pi kR mu du/dr|_{kR} [N/m] (negative = drag)."""
    return 2 * np.pi * k * R * mu * dudr(k * R, U, G_over_mu, R, k)
