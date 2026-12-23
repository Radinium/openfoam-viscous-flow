"""P39 reference: plane-inclined slider bearing from the Reynolds lubrication equation.

Lower wall (runner) moves at +U, upper wall (pad) is fixed. The film thickness
falls linearly from h1 at x = 0 to h2 at x = L (k = h1/h2 > 1), both ends at
ambient pressure. Per unit width, with Q the volume flow rate:

    u(x, y) = U (1 - y/h) - (dp/dx) y (h - y) / (2 mu)
    Q       = U h/2 - h^3/(12 mu) dp/dx = const      (Reynolds equation)
    Q       = U h1 h2 / (h1 + h2)
    p(x)    = 6 mu U L (h1 - h)(h - h2) / ((h1^2 - h2^2) h^2)

Use mu for dynamic pressure, or nu for the kinematic p/rho that OpenFOAM writes.
"""
import numpy as np


def h(x, L, h1, h2):
    return h1 - (h1 - h2) * x / L


def flow_rate(U, h1, h2):
    return U * h1 * h2 / (h1 + h2)


def pressure(x, L, h1, h2, U, mu):
    hh = h(x, L, h1, h2)
    return 6 * mu * U * L * (h1 - hh) * (hh - h2) / ((h1**2 - h2**2) * hh**2)


def dpdx(x, L, h1, h2, U, mu):
    hh = h(x, L, h1, h2)
    Q = flow_rate(U, h1, h2)
    return 6 * mu * U / hh**2 - 12 * mu * Q / hh**3


def velocity(x, y, L, h1, h2, U, mu):
    hh = h(x, L, h1, h2)
    return U * (1 - y / hh) - dpdx(x, L, h1, h2, U, mu) * y * (hh - y) / (2 * mu)


def load(L, h1, h2, U, mu):
    """W per unit width = integral of p over the pad."""
    k = h1 / h2
    return mu * U * L**2 / h2**2 * 6 * ((k + 1) * np.log(k) - 2 * (k - 1)) / ((k - 1) ** 2 * (k + 1))


def runner_friction(L, h1, h2, U, mu):
    """Drag on the moving wall per unit width (opposes its motion): int (mu U/h + h/2 dp/dx) dx."""
    k = h1 / h2
    return mu * U * L / h2 * (4 * np.log(k) / (k - 1) - 6 / (k + 1))


def pad_friction(L, h1, h2, U, mu):
    """Shear force the fluid puts on the fixed pad, in +x, per unit width: int (mu U/h - h/2 dp/dx) dx."""
    k = h1 / h2
    return mu * U * L / h2 * (6 / (k + 1) - 2 * np.log(k) / (k - 1))


def wall_shear_runner(x, L, h1, h2, U, mu):
    """Shear stress the fluid exerts on the runner, in +x (negative: it drags the runner back)."""
    hh = h(x, L, h1, h2)
    return -(mu * U / hh + hh / 2 * dpdx(x, L, h1, h2, U, mu))


def wall_shear_pad(x, L, h1, h2, U, mu):
    """Shear stress the fluid exerts on the pad, in +x."""
    hh = h(x, L, h1, h2)
    return mu * U / hh - hh / 2 * dpdx(x, L, h1, h2, U, mu)


def centre_of_pressure(k):
    """x_cp / L."""
    lk = np.log(k)
    return (2 * k * (k + 2) * lk - 5 * k**2 + 4 * k + 1) / (2 * ((k**2 - 1) * lk - 2 * (k - 1) ** 2))


def k_optimum():
    from scipy.optimize import minimize_scalar
    f = lambda k: -6 * ((k + 1) * np.log(k) - 2 * (k - 1)) / ((k - 1) ** 2 * (k + 1))
    r = minimize_scalar(f, bounds=(1.01, 10), method="bounded", options={"xatol": 1e-10})
    return r.x, -r.fun


if __name__ == "__main__":
    L, h1, h2, U, mu = 0.1, 4.4e-4, 2e-4, 0.1, 1.26
    print("k_opt, W* =", k_optimum())
    print("W =", load(L, h1, h2, U, mu), "N/m;  F_runner =", runner_friction(L, h1, h2, U, mu),
          "N/m;  F_pad =", pad_friction(L, h1, h2, U, mu), "N/m;  x_cp/L =", centre_of_pressure(h1 / h2))
    x = np.linspace(0, L, 200001)
    print("check W:", np.trapezoid(pressure(x, L, h1, h2, U, mu), x))
    print("check F_runner:", -np.trapezoid(wall_shear_runner(x, L, h1, h2, U, mu), x),
          " F_pad:", np.trapezoid(wall_shear_pad(x, L, h1, h2, U, mu), x))
    print("check dp/dx:", np.max(np.abs(np.gradient(pressure(x, L, h1, h2, U, mu), x) - dpdx(x, L, h1, h2, U, mu))))
