"""P35 reference: laminar plane jet (Bickley) and far plane wake.

Plane jet into fluid at rest, kinematic momentum flux K = int u^2 dy [m^3/s^2]:
    u   = u_c(x) sech^2(eta),           u_c = (3 K^2 / (32 nu x))^(1/3)
    eta = B y / x^(2/3),                B   = (K / (48 nu^2))^(1/3)
    psi = c x^(1/3) tanh(eta),          c   = (9 K nu / 2)^(1/3)
    v   = -(c/3) x^(-2/3) (tanh(eta) - 2 eta sech^2(eta))
    volume flux Q = 2 c x^(1/3), half-width (u = u_c/2) y_h = 0.8814 x^(2/3)/B

Far wake behind a 2D body, defect u1 = U - u << U, drag per unit span D':
    u1  = (m / sqrt(4 pi nu x / U)) exp(-U y^2 / (4 nu x)),   m = D'/(rho U) = int u1 dy
    v   = (nu/U) du1/dy   (linearised continuity, v = 0 on the axis)
Exact invariants of the boundary-layer equations (dp/dx = 0):
    jet:  int u^2 dy = K,     wake:  int u (U - u) dy = D'/rho.
"""
import numpy as np

ASINH1 = np.arcsinh(1.0)   # sech^2(eta) = 1/2  at  eta = asinh(1) = 0.8814


class Jet:
    def __init__(self, K=2e-4, nu=1e-5):
        self.K, self.nu = K, nu
        self.B = (K / (48 * nu**2)) ** (1 / 3)
        self.c = (4.5 * K * nu) ** (1 / 3)

    def uc(self, x):
        return (3 * self.K**2 / (32 * self.nu * np.asarray(x, float))) ** (1 / 3)

    def eta(self, x, y):
        return self.B * np.asarray(y, float) / np.asarray(x, float) ** (2 / 3)

    def u(self, x, y):
        return self.uc(x) / np.cosh(self.eta(x, y)) ** 2

    def v(self, x, y):
        e = self.eta(x, y)
        return -(self.c / 3) * np.asarray(x, float) ** (-2 / 3) * (np.tanh(e) - 2 * e / np.cosh(e) ** 2)

    def half_width(self, x):
        return ASINH1 * np.asarray(x, float) ** (2 / 3) / self.B

    def flux(self, x):
        return 2 * self.c * np.asarray(x, float) ** (1 / 3)

    def Re(self, x):
        """Local Reynolds number u_c y_h / nu."""
        return self.uc(x) * self.half_width(x) / self.nu


class Wake:
    def __init__(self, U=1.0, m=5.6e-4, nu=1e-4):
        """U [m/s], m = D'/(rho U) [m^2/s], nu [m^2/s]."""
        self.U, self.m, self.nu = U, m, nu

    def u1(self, x, y):
        x, y = np.asarray(x, float), np.asarray(y, float)
        return self.m / np.sqrt(4 * np.pi * self.nu * x / self.U) * np.exp(-self.U * y**2 / (4 * self.nu * x))

    def u(self, x, y):
        return self.U - self.u1(x, y)

    def v(self, x, y):
        x, y = np.asarray(x, float), np.asarray(y, float)
        return (self.nu / self.U) * self.u1(x, y) * (-self.U * y / (2 * self.nu * x))

    def u1c(self, x):
        return self.m / np.sqrt(4 * np.pi * self.nu * np.asarray(x, float) / self.U)

    def half_width(self, x):
        """y where the defect is half the centreline value."""
        return np.sqrt(4 * np.log(2) * self.nu * np.asarray(x, float) / self.U)


def reference(y, x, params=None):
    """Notebook-template entry point: jet u(x, y)."""
    return Jet(**(params or {})).u(x, y)


if __name__ == "__main__":
    j = Jet()
    for x in (0.05, 0.4):
        print(f"jet x={x}: uc={j.uc(x):.4f} m/s  y_h={j.half_width(x)*1e3:.3f} mm  Re={j.Re(x):.1f}  v_inf={-(j.c/3)*x**(-2/3):.5f}")
    print("jet B, c, c/3:", repr(j.B), repr(j.c), repr(j.c / 3))
    w = Wake()
    for x in (0.1, 1.0):
        print(f"wake x={x}: u1c={w.u1c(x):.4f}  y_h={w.half_width(x)*1e3:.2f} mm")
    yy = np.linspace(0, 0.3, 200001)
    print("jet K check:", 2 * np.trapezoid(j.u(0.1, yy) ** 2, yy), j.K)
