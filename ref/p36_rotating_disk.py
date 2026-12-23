"""P36 reference: von Karman flow above an infinite disk rotating at Omega.

Similarity form (zeta = z sqrt(Omega/nu)):
    u_r     = r Omega F(zeta)
    u_theta = r Omega G(zeta)
    u_z     = sqrt(nu Omega) H(zeta)
    p       = p_wall_axis + rho nu Omega Pi(zeta),   Pi = H' - H^2/2   (Pi(0) = 0)
ODEs:
    H' = -2F
    F'' = F^2 - G^2 + H F'
    G'' = 2 F G + H G'
BCs: F(0) = 0, G(0) = 1, H(0) = 0;  F, G -> 0 as zeta -> infinity.
Key numbers: F'(0) = 0.5102, G'(0) = -0.6159, H(inf) = -0.8845.

The OpenFOAM case is cut at zeta = ZETA_TOP = 12, where its top patch sets
u_r = u_theta = 0. The same ODEs with F = G = 0 at zeta = 12 are then the exact
solution of the truncated problem (they differ from the infinite one by ~1e-5),
so the grid study compares against case_profiles(); profiles() is the
infinite-domain solution used for the textbook constants.
"""
from functools import lru_cache

import numpy as np
from scipy.integrate import solve_bvp


@lru_cache(maxsize=4)
def solve(zmax=30.0, n=3001, tol=1e-10):
    """Solve the boundary-value problem; returns the scipy solution object."""
    def rhs(z, y):
        F, Fp, G, Gp, H = y
        return np.vstack([Fp, F**2 - G**2 + H * Fp, Gp, 2 * F * G + H * Gp, -2 * F])

    def bc(a, b):
        return np.array([a[0], a[2] - 1, a[4], b[0], b[2]])

    z = np.linspace(0, zmax, n)
    y0 = np.vstack([0.5 * z * np.exp(-z), 0.5 * np.exp(-z) * (1 - z), np.exp(-z),
                    -np.exp(-z), -0.88 * (1 - np.exp(-z))])
    sol = solve_bvp(rhs, bc, z, y0, tol=tol, max_nodes=200000)
    assert sol.success, sol.message
    return sol


ZETA_TOP = 12.0


def profiles(zeta, zmax=30.0):
    """(F, G, H, Pi) at zeta [-] (zeta beyond the solved range uses the far-field values)."""
    s = solve(zmax)
    z = np.clip(np.asarray(zeta, float), 0, s.x[-1])
    F, Fp, G, Gp, H = s.sol(z)
    Pi = -2 * F - H**2 / 2          # H' = -2F
    return F, G, H, Pi


def case_profiles(zeta):
    """(F, G, H, Pi) of the truncated problem (F = G = 0 at zeta = ZETA_TOP)."""
    return profiles(zeta, ZETA_TOP)


def constants():
    s = solve()
    F, Fp, G, Gp, H = s.sol(0.0)
    return dict(Fp0=float(Fp), Gp0=float(Gp), Hinf=float(s.sol(s.x[-1])[4]),
                Pi_inf=float(-s.sol(s.x[-1])[4] ** 2 / 2))


def velocity(r, z, Omega=1.0, nu=1e-4):
    """(u_r, u_theta, u_z) [m/s] at radius r and height z [m]."""
    zeta = np.asarray(z) * np.sqrt(Omega / nu)
    F, G, H, _ = profiles(zeta)
    return r * Omega * F, r * Omega * G, np.sqrt(nu * Omega) * H


def torque_one_side(R, Omega=1.0, nu=1e-4, rho=1.0):
    """Torque on one face of a disk of radius R [N m] (rho in kg/m^3).
    tau_z_theta(wall) = rho nu r Omega sqrt(Omega/nu) G'(0); M = -int 2 pi r^2 tau dr."""
    Gp0 = constants()["Gp0"]
    return -np.pi / 2 * rho * R**4 * np.sqrt(nu * Omega**3) * Gp0


def reference(zeta, params=None):
    """Notebook-template entry point: F, G, H at zeta."""
    return profiles(zeta)[:3]


if __name__ == "__main__":
    print(constants())
