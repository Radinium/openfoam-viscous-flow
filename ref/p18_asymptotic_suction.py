"""P18 reference: flat plate with uniform suction, asymptotic suction profile.

Far downstream of the leading edge of a porous plate with suction speed V0
the boundary layer stops growing: u = u(y) only, continuity gives v = -V0
everywhere, and x-momentum reduces to  -V0 u' = nu u''  with u(0) = 0,
u(inf) = U. Hence
    u/U = 1 - exp(-V0 y / nu).
"""
import numpy as np

U, V0, NU, RHO = 1.0, 0.1, 0.01, 1.0     # must match cases/p18_asymptotic_suction/system/caseParams


def velocity(y, U=U, V0=V0, nu=NU):
    """u(y) [m/s]."""
    return U * (1.0 - np.exp(-V0 * np.asarray(y) / nu))


def wall_shear(U=U, V0=V0, rho=RHO):
    """tau_w = mu u'(0) = rho U V0 [Pa], independent of nu (Cf = 2 V0/U)."""
    return rho * U * V0


def thicknesses(V0=V0, nu=NU):
    """delta_99 = ln(100) nu/V0, displacement nu/V0, momentum nu/(2 V0) [m]; H = 2."""
    L = nu / V0
    return np.log(100.0) * L, L, 0.5 * L


def reference(y, params=None):
    """Notebook-template entry point: u(y) [m/s]."""
    return velocity(np.asarray(y), **(params or {}))
