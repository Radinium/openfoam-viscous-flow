"""P37 reference: fully developed liquid film on a belt moving up out of a bath.

Belt at x = 0 moves up (+y) at speed V; free surface at x = h (no shear);
gravity g acts down (-y). Steady, laminar, fully developed (u = u(x) only,
no pressure gradient along the film):
    u(x)   = V - (g/nu) (h x - x^2/2)
    u_s    = u(h) = V - g h^2 / (2 nu)                 (surface speed)
    Q      = int_0^h u dx = V h - g h^3 / (3 nu)        (flow rate per unit width)
    tau_w  = mu du/dx(0) = -rho g h                     (belt carries the film's weight)
Q is largest at h* = sqrt(nu V / g), Q_max = (2/3) V h*; Q = 0 at h = sqrt(3) h*.
"""
import numpy as np

G = 9.81


def u(x, h, V=0.1, nu=1e-4, g=G):
    x = np.asarray(x, float)
    return V - g / nu * (h * x - x**2 / 2)


def flow_rate(h, V=0.1, nu=1e-4, g=G):
    h = np.asarray(h, float)
    return V * h - g * h**3 / (3 * nu)


def surface_speed(h, V=0.1, nu=1e-4, g=G):
    return V - g * np.asarray(h, float) ** 2 / (2 * nu)


def wall_shear(h, rho=1.0, g=G):
    """tau_w on the belt [Pa for rho in kg/m^3]; negative = fluid pulls the belt down."""
    return -rho * g * np.asarray(h, float)


def h_star(V=0.1, nu=1e-4, g=G):
    return np.sqrt(nu * V / g)


def reference(x, h, params=None):
    """Notebook-template entry point."""
    return u(x, h, **(params or {}))
