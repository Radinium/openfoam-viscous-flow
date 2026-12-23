"""P9 reference: Stokes (creeping) flow past a sphere.

Sphere of radius a at the origin, uniform stream U along +x far away,
Re = U 2a / nu -> 0. With r = |x| and theta measured from the downstream
axis (+x), the exact solution (Stokes 1851) is

    u   = U - (3a/4) [U/r + x (U.x)/r^3] - (a^3/4) [U/r^3 - 3 x (U.x)/r^5]
    p   = p_inf - (3/2) mu U a cos(theta) / r^2
    psi = (U/2) r^2 sin^2(theta) (1 - 3a/(2r) + a^3/(2r^3))   (Stokes stream function)

On the surface the traction is uniform: f = -(3 mu U / 2a) e_x, so
    surface pressure  p_s - p_inf = -(3/2) mu U cos(theta) / a
    wall shear        tau_w      =  (3/2) mu U sin(theta) / a   (magnitude)
    drag              D = 6 pi mu a U,  1/3 from pressure, 2/3 from shear
    drag coefficient  C_D = D / (rho U^2 pi a^2 / 2) = 24 / Re.
Oseen's first correction: C_D = 24/Re (1 + 3 Re / 16).
Everything here is kinematic (divided by rho), as in incompressible OpenFOAM.
"""
import numpy as np


def velocity(x, y, z=0.0, a=0.5, U=1.0):
    """Exact Stokes velocity (ux, uy, uz) at points (x, y, z); U along +x."""
    x, y, z = np.broadcast_arrays(np.asarray(x, float), np.asarray(y, float), np.asarray(z, float))
    r = np.sqrt(x**2 + y**2 + z**2)
    c1 = 1 - 0.75 * a / r - 0.25 * a**3 / r**3
    c2 = 0.75 * a / r**3 - 0.75 * a**3 / r**5
    return U * (c1 - c2 * x * x), -U * c2 * x * y, -U * c2 * x * z


def pressure(x, y, z=0.0, a=0.5, U=1.0, nu=1e5):
    """Exact kinematic pressure p/rho - p_inf/rho = -(3/2) nu U a x / r^3."""
    r = np.sqrt(np.asarray(x)**2 + np.asarray(y)**2 + np.asarray(z)**2)
    return -1.5 * nu * U * a * np.asarray(x) / r**3


def stream_function(x, y, a=0.5, U=1.0):
    """Stokes stream function psi in a meridian plane (y = distance from axis)."""
    r2 = x**2 + y**2
    r = np.sqrt(r2)
    return 0.5 * U * y**2 * (1 - 1.5 * a / r + 0.5 * a**3 / r**3)


def surface_pressure(theta, a=0.5, U=1.0, nu=1e5):
    """p_s - p_inf on r = a (kinematic); theta from the downstream axis."""
    return -1.5 * nu * U * np.cos(theta) / a


def wall_shear(theta, a=0.5, U=1.0, nu=1e5):
    """|tau_w| / rho on r = a."""
    return 1.5 * nu * U * np.sin(theta) / a


def drag(a=0.5, U=1.0, nu=1e5):
    """(total, pressure, viscous) drag / rho for the full sphere."""
    D = 6 * np.pi * nu * a * U
    return D, D / 3, 2 * D / 3


def cd(Re, oseen=False):
    """Drag coefficient based on frontal area: 24/Re (x (1 + 3Re/16) for Oseen)."""
    Re = np.asarray(Re, float)
    return 24 / Re * (1 + 3 * Re / 16 if oseen else 1)


if __name__ == "__main__":
    D, Dp, Dv = drag()
    print(f"drag/rho = {D:.6e} (pressure {Dp:.6e}, viscous {Dv:.6e}) for a=0.5, U=1, nu=1e5")
    print("u at (0, 1, 0):", velocity(0.0, 1.0), " Cd(Re=1e-5) =", cd(1e-5))
