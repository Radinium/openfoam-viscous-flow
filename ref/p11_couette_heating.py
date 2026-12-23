"""P11 reference: plane Couette flow with viscous heating (constant properties).

Lower plate y = 0 at rest and at T0; upper plate y = h moves at U_w and is at T1.
Flow:    u = U_w y/h                     (any T: properties are constant)
Energy:  k T'' + mu (du/dy)^2 = 0,  i.e.  k T'' = -mu U_w^2/h^2
Solution with eta = y/h and Br = mu U_w^2 / (k (T1 - T0)):
    (T - T0)/(T1 - T0) = eta + (Br/2) eta (1 - eta)
"""
import numpy as np


def brinkman(mu, Uw, k, T0, T1):
    """Br = mu U_w^2 / (k (T1 - T0)) [-]: viscous heating / conduction across the gap."""
    return mu * Uw**2 / (k * (T1 - T0))


def velocity(y, h=1.0, Uw=1.0):
    """u(y) [m/s]."""
    return Uw * np.asarray(y) / h


def theta(eta, Br):
    """Dimensionless temperature (T - T0)/(T1 - T0) [-] at eta = y/h."""
    eta = np.asarray(eta)
    return eta + 0.5 * Br * eta * (1.0 - eta)


def temperature(y, h=1.0, Uw=1.0, mu=4.0, k=1.0, T0=300.0, T1=301.0):
    """T(y) [K]."""
    Br = brinkman(mu, Uw, k, T0, T1)
    return T0 + (T1 - T0) * theta(np.asarray(y) / h, Br)


def wall_heat_flux(h=1.0, Uw=1.0, mu=4.0, k=1.0, T0=300.0, T1=301.0):
    """Heat flux INTO the fluid through each wall [W/m^2]: (q_lower, q_upper).

    The conductive flux along +y is -k dT/dy, so the flux into the fluid is
    -k dT/dy at y = 0 and +k dT/dy at y = h. Their sum is -mu U_w^2/h: all the
    power the moving plate puts in leaves as heat through the walls.
    """
    dT = T1 - T0
    Br = brinkman(mu, Uw, k, T0, T1)
    dTdy0 = dT / h * (1.0 + Br / 2)
    dTdyh = dT / h * (1.0 - Br / 2)
    return -k * dTdy0, k * dTdyh


def theta_max(Br):
    """Location eta* and value of the maximum of theta (inside the gap only if Br > 2)."""
    eta = np.clip(0.5 + 1.0 / Br if Br else 1.0, 0.0, 1.0)
    return eta, float(theta(eta, Br))


def reference(y, t=None, params=None):
    """Notebook-template entry point: T(y) [K] (steady, t unused)."""
    return temperature(y, **(params or {}))
