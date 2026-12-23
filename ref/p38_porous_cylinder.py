"""P38 reference: steady radial flow between two porous cylinders.

Fluid crosses both walls with v_r = Q/r (Q = U0 R, Re = Q/nu). The inner
cylinder (radius R) turns at Omega, the outer one (radius R2) is fixed.
Exact Navier-Stokes solution (derived in the notebook):

    v_r     = Q/r
    v_theta = A/r + B r^n,      n = 1 + Re
    omega_z = (1/r) d(r v_theta)/dr = B (n + 1) r^(n-1)
    tau_rt  = mu r d(v_theta/r)/dr  = mu (-2A/r^2 + (n - 1) B r^(n-1))
    p       from dp/dr = rho (v_theta^2/r + Q^2/r^3), p(r_ref) = p_ref

Units: SI. Pressure is kinematic (p/rho, m^2/s^2) unless rho is given.
Valid for n not in {-1, 0, 1} (Re not in {-2, -1, 0}); Omega = 0 is always fine.
"""
import numpy as np


def coeffs(R, R2, Re, Omega):
    """(A, B, n) of v_theta = A/r + B r^n with v_theta(R) = Omega R, v_theta(R2) = 0."""
    n = 1.0 + Re
    B = Omega * R / (R**n - R2 ** (n + 1) / R)
    A = -B * R2 ** (n + 1)
    return A, B, n


class Flow:
    def __init__(self, R=0.5, R2=2.0, nu=0.01, Re=3.0, Omega=0.0):
        self.R, self.R2, self.nu, self.Re, self.Omega = R, R2, nu, Re, Omega
        self.Q = Re * nu
        self.A, self.B, self.n = coeffs(R, R2, Re, Omega)

    def vr(self, r):
        return self.Q / np.asarray(r, float)

    def vt(self, r):
        r = np.asarray(r, float)
        return self.A / r + self.B * r**self.n

    def vorticity(self, r):
        r = np.asarray(r, float)
        return self.B * (self.n + 1) * r ** (self.n - 1)

    def tau_rt(self, r, rho=1.0):
        """Shear stress tau_r_theta [Pa if rho in kg/m^3; m^2/s^2 for rho = 1]."""
        r = np.asarray(r, float)
        return rho * self.nu * (-2 * self.A / r**2 + (self.n - 1) * self.B * r ** (self.n - 1))

    def tau_rr(self, r, rho=1.0):
        """Viscous normal stress 2 mu dv_r/dr."""
        return -2 * rho * self.nu * self.Q / np.asarray(r, float) ** 2

    def _P(self, r):
        """An antiderivative of dp/dr / rho."""
        A, B, n, Q = self.A, self.B, self.n, self.Q
        r = np.asarray(r, float)
        out = -(A**2 + Q**2) / (2 * r**2) + B**2 * r ** (2 * n) / (2 * n)
        out = out + 2 * A * B * r ** (n - 1) / (n - 1)
        return out

    def p(self, r, r_ref=None, p_ref=0.0, rho=1.0):
        """Pressure with p(r_ref) = p_ref (default: zero on the outer cylinder)."""
        r_ref = self.R2 if r_ref is None else r_ref
        return p_ref + rho * (self._P(r) - self._P(r_ref))

    def torque_inner(self, rho=1.0):
        """Torque per unit length the fluid exerts on the inner cylinder [N m/m]."""
        return 2 * np.pi * self.R**2 * self.tau_rt(self.R, rho)


def reference(r, params=None):
    """Notebook-template entry point: (v_r, v_theta, p) at radius r."""
    f = Flow(**(params or {}))
    return f.vr(r), f.vt(r), f.p(r)
