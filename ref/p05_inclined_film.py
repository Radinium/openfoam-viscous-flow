"""P5 reference: steady laminar film flowing down an inclined plane.

y is measured from the wall (y = 0) to the free surface (y = h); x points
downhill along the plate, beta is the inclination from the horizontal.
Free surface: zero shear (air drag neglected), pressure = atmospheric.
"""
import numpy as np

G = 9.81  # gravity [m/s^2]


def velocity(y, h=0.002, nu=1e-4, beta_deg=10.0, g=G):
    """u(y) = (g sin(beta) / nu) (h y - y^2 / 2)  [m/s]."""
    gs = g * np.sin(np.radians(beta_deg))
    return gs / nu * (h * y - 0.5 * y**2)


def surface_velocity(h=0.002, nu=1e-4, beta_deg=10.0, g=G):
    """u(h) = g sin(beta) h^2 / (2 nu)  [m/s]."""
    return g * np.sin(np.radians(beta_deg)) * h**2 / (2 * nu)


def flow_rate(h=0.002, nu=1e-4, beta_deg=10.0, g=G):
    """Volume flow rate per unit width q = g sin(beta) h^3 / (3 nu)  [m^2/s]."""
    return g * np.sin(np.radians(beta_deg)) * h**3 / (3 * nu)


def wall_shear(h=0.002, nu=1e-4, beta_deg=10.0, g=G):
    """Kinematic wall shear stress tau_w/rho = g sin(beta) h  [m^2/s^2]."""
    return g * np.sin(np.radians(beta_deg)) * h


def hydrostatic_pressure(y, h=0.002, beta_deg=10.0, rho=1.0, g=G):
    """p - p_atm = rho g cos(beta) (h - y)  [Pa if rho in kg/m^3]."""
    return rho * g * np.cos(np.radians(beta_deg)) * (h - y)


def thickness_from_flow_rate(q, nu=1e-4, beta_deg=10.0, g=G):
    """Invert q(h): h = (3 nu q / (g sin(beta)))^(1/3)  [m]."""
    return (3 * nu * q / (g * np.sin(np.radians(beta_deg)))) ** (1 / 3)


def startup(y, t, h=0.002, nu=1e-4, beta_deg=10.0, g=G, nterms=200):
    """Start-up from rest when gravity is switched on at t = 0 [m/s].

    u = u_s(y) - sum_n (2 g sin(beta) / (h nu lambda_n^3)) sin(lambda_n y) exp(-nu lambda_n^2 t),
    lambda_n = (2n - 1) pi / (2h), from separation of variables with
    u(0) = 0 and du/dy(h) = 0.
    """
    y = np.asarray(y, float)
    gs = g * np.sin(np.radians(beta_deg))
    u = velocity(y, h, nu, beta_deg, g)
    for n in range(1, nterms + 1):
        lam = (2 * n - 1) * np.pi / (2 * h)
        u = u - 2 * gs / (h * nu * lam**3) * np.sin(lam * y) * np.exp(-nu * lam**2 * t)
    return u


def reference(y, t=None, params=None):
    """Notebook-template entry point: steady profile (or start-up if t given)."""
    p = dict(h=0.002, nu=1e-4, beta_deg=10.0)
    p.update(params or {})
    return velocity(y, **p) if t is None else startup(y, t, **p)
