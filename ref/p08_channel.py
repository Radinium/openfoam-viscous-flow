"""P8 reference: fully developed plane Poiseuille flow in velocity,
vorticity and stream-function form.

Walls at y = -D/2 and y = +D/2, mean velocity U0 (= uniform inlet velocity),
flow along +x. Vorticity omega_z = dv/dx - du/dy, stream function with
u = dpsi/dy, v = -dpsi/dx and psi = 0 on the lower wall.
"""
import numpy as np


def velocity(y, D=1.0, U0=1.0):
    """u(y) = (3/2) U0 (1 - (2y/D)^2)  [m/s]."""
    return 1.5 * U0 * (1.0 - (2.0 * y / D) ** 2)


def vorticity(y, D=1.0, U0=1.0):
    """omega_z = -du/dy = 12 U0 y / D^2  [1/s]: linear, zero on the centreline."""
    return 12.0 * U0 * y / D**2


def stream_function(y, D=1.0, U0=1.0):
    """psi(y) = int_{-D/2}^{y} u dy  [m^2/s]; psi(D/2) = U0 D (the flow rate)."""
    s = y + D / 2
    return 1.5 * U0 * (s - (4.0 / (3.0 * D**2)) * (y**3 + D**3 / 8))


def pressure_gradient(D=1.0, U0=1.0, nu=0.02):
    """Kinematic dp/dx = -12 nu U0 / D^2  [m/s^2]."""
    return -12.0 * nu * U0 / D**2


def wall_shear(D=1.0, U0=1.0, nu=0.02):
    """Kinematic wall shear tau_w/rho = 6 nu U0 / D  [m^2/s^2]; wall vorticity = tau_w/nu."""
    return 6.0 * nu * U0 / D


def friction_factor(Re_Dh):
    """Darcy friction factor of a plane channel, f = 96 / Re_Dh with D_h = 2D."""
    return 96.0 / Re_Dh


def reference(y, t=None, params=None):
    """Notebook-template entry point: developed u(y)."""
    p = dict(D=1.0, U0=1.0)
    p.update(params or {})
    return velocity(np.asarray(y), **p)
