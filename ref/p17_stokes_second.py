"""P17 reference: Stokes' second problem (plate oscillating in its own plane).

Plate at y = 0 moves with u = U0 cos(omega t); fluid above, no pressure
gradient. The periodic (long-time) solution of u_t = nu u_yy is
    u = U0 exp(-k y) cos(omega t - k y),   k = sqrt(omega / (2 nu)).
"""
import numpy as np

U0, NU, OMEGA = 1.0, 0.01, 2 * np.pi     # must match cases/p17_stokes_second


def wavenumber(omega=OMEGA, nu=NU):
    """k = sqrt(omega/2nu) [1/m]; 1/k is the penetration depth."""
    return np.sqrt(omega / (2 * nu))


def velocity(y, t, U0=U0, nu=NU, omega=OMEGA):
    """Periodic solution u(y, t) [m/s]."""
    k = wavenumber(omega, nu)
    return U0 * np.exp(-k * np.asarray(y)) * np.cos(omega * np.asarray(t) - k * np.asarray(y))


def wall_shear(t, U0=U0, nu=NU, omega=OMEGA, rho=1.0):
    """tau_w = mu du/dy|0 = mu U0 k (sin wt - cos wt) = sqrt2 mu U0 k sin(wt - pi/4) [Pa]:
    the wall shear peaks 3T/8 after the plate velocity (phase lag 135 degrees)."""
    k = wavenumber(omega, nu)
    t = np.asarray(t)
    return rho * nu * U0 * k * (np.sin(omega * t) - np.cos(omega * t))


def depth(fraction=0.01, omega=OMEGA, nu=NU):
    """Height where the amplitude has fallen to `fraction` of U0: ln(1/fraction)/k [m]."""
    return np.log(1 / fraction) / wavenumber(omega, nu)


def wavelength(omega=OMEGA, nu=NU):
    """Distance between in-phase layers, 2 pi / k [m]."""
    return 2 * np.pi / wavenumber(omega, nu)


def startup(y, t, U0=U0, nu=NU, omega=OMEGA, n=40001):
    """Plate started from rest at t = 0 with u = U0 cos(omega t), fluid at rest.
    u = periodic + w, where w solves w_t = nu w_yy, w(0,t) = 0,
    w(y,0) = -U0 exp(-ky) cos(ky). By the Fourier sine transform
        w = (2/pi) int_0^inf W(s) exp(-nu s^2 t) sin(s y) ds,
        W(s) = -(U0/2) [ (s+k)/(k^2+(s+k)^2) + (s-k)/(k^2+(s-k)^2) ],
    integrated with the trapezoid rule up to s = 12/sqrt(nu t) (error < 1e-9)."""
    y = np.atleast_1d(np.asarray(y, float))
    k = wavenumber(omega, nu)
    s = np.linspace(0.0, 12.0 / np.sqrt(nu * t), n)
    W = -0.5 * U0 * ((s + k) / (k**2 + (s + k) ** 2) + (s - k) / (k**2 + (s - k) ** 2))
    g = W * np.exp(-nu * s**2 * t)
    w = (2 / np.pi) * np.trapezoid(g[None, :] * np.sin(np.outer(y, s)), s, axis=1)
    return velocity(y, t, U0, nu, omega) + w


def reference(y, t, params=None):
    """Notebook-template entry point: periodic u(y, t)."""
    return velocity(y, t, **(params or {}))
