"""P13 reference: Hagen-Poiseuille flow in a round pipe, and its start-up.

Pipe of radius R, constant driving gradient G = -(dp/dx)/rho, eta = r/R:

    u(r)   = Umax (1 - eta^2),            Umax = G R^2 / (4 nu)
    Q      = pi R^2 Umax / 2,             Umean = Umax / 2
    tau_w  = 2 mu Umax / R = rho G R / 2  (force balance on a slug of fluid)
    f      = 8 tau_w / (rho Umean^2) = 64 / Re,   Re = Umean 2R / nu   (Darcy)
    Phi    = int mu (du/dr)^2 dA = rho G Q    (dissipation per unit length = pump power)

Start-up from rest (Szymanski 1932), lambda_n = zeros of J0:

    u/Umax = (1 - eta^2) - sum_n 8 J0(lambda_n eta) / (lambda_n^3 J1(lambda_n)) exp(-lambda_n^2 nu t / R^2)

Kinematic quantities (divided by rho) throughout, as in incompressible OpenFOAM.
"""
import numpy as np
from scipy.special import j0, j1, jn_zeros

LAMBDA = jn_zeros(0, 200)


def G_from_Umax(Umax=0.01, R=0.01, nu=1e-4):
    """Driving gradient G = -(dp/dx)/rho = 4 nu Umax / R^2  [m/s^2]."""
    return 4 * nu * Umax / R**2


def velocity(r, Umax=0.01, R=0.01):
    return Umax * (1 - (np.asarray(r) / R) ** 2)


def flow_rate(Umax=0.01, R=0.01):
    return np.pi * R**2 * Umax / 2


def wall_shear(Umax=0.01, R=0.01, nu=1e-4):
    """tau_w / rho = nu |du/dr| at r = R."""
    return 2 * nu * Umax / R


def friction_factor(Re):
    """Darcy friction factor, laminar: 64/Re."""
    return 64 / np.asarray(Re, float)


def dissipation(Umax=0.01, R=0.01, nu=1e-4):
    """Phi/rho per unit length = int nu (du/dr)^2 2 pi r dr = G Q = 2 pi nu Umax^2  [m^4/s^3]."""
    return G_from_Umax(Umax, R, nu) * flow_rate(Umax, R)


def startup(r, t, Umax=0.01, R=0.01, nu=1e-4, nterms=200):
    """Velocity during start-up from rest (Szymanski series)."""
    eta = np.asarray(r, float) / R
    lam = LAMBDA[:nterms]
    s = (8 * j0(np.outer(eta, lam)) / (lam**3 * j1(lam)) * np.exp(-lam**2 * nu * t / R**2)).sum(axis=1)
    return Umax * ((1 - eta**2) - s)


if __name__ == "__main__":
    Um = 0.01
    print("G =", G_from_Umax(), " Q =", flow_rate(), " tau_w/rho =", wall_shear(), " Phi/rho =", dissipation())
    print("start-up at t=0 (should be ~0):", np.abs(startup(np.linspace(0, 0.01, 11), 0.0)).max())
    print("slowest time constant R^2/(lambda1^2 nu) =", 0.01**2 / (LAMBDA[0] ** 2 * 1e-4), "s")
