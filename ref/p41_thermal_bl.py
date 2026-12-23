"""P41 reference: laminar thermal boundary layer on an isothermal flat plate (Pohlhausen).

Blasius flow, eta = y sqrt(U/(nu x)), psi = sqrt(nu U x) f(eta):
    f''' + f f''/2 = 0,             f(0) = f'(0) = 0, f'(inf) = 1
Energy with theta = (T - T_inf)/(T_w - T_inf), no viscous heating, constant properties:
    theta'' + (Pr/2) f theta' = 0,  theta(0) = 1, theta(inf) = 0
which has the quadrature solution
    theta(eta) = 1 - I(eta)/I(inf),   I(eta) = int_0^eta exp(-(Pr/2) int_0^s f) ds,
so Nu_x / sqrt(Re_x) = -theta'(0) = 1 / I(inf).
"""
import numpy as np
from scipy.integrate import solve_ivp, cumulative_trapezoid

FPP0 = 0.332057336215


def blasius(eta_max=40.0, n=40001):
    eta = np.linspace(0, eta_max, n)
    sol = solve_ivp(lambda e, z: [z[1], z[2], -0.5 * z[0] * z[2]], (0, eta_max), [0, 0, FPP0],
                    t_eval=eta, rtol=1e-12, atol=1e-14, method="DOP853")
    return eta, sol.y[0], sol.y[1]


_ETA, _F, _FP = blasius()
_IF = cumulative_trapezoid(_F, _ETA, initial=0)


def theta(eta, Pr):
    g = np.exp(-0.5 * Pr * _IF)
    I = cumulative_trapezoid(g, _ETA, initial=0)
    return np.interp(eta, _ETA, 1 - I / I[-1])


def nu_coeff(Pr):
    """-theta'(0) = Nu_x / sqrt(Re_x)."""
    g = np.exp(-0.5 * Pr * _IF)
    # Simpson on the uniform grid (n odd)
    h = _ETA[1] - _ETA[0]
    I = h / 3 * (g[0] + g[-1] + 4 * g[1:-1:2].sum() + 2 * g[2:-1:2].sum())
    return 1.0 / I


def u_blasius(eta):
    return np.interp(eta, _ETA, _FP)


def delta_T99(Pr):
    """eta where theta = 0.01."""
    e = np.linspace(0, 30, 30001)
    return float(np.interp(0.01, theta(e, Pr)[::-1], e[::-1]))


if __name__ == "__main__":
    for Pr in (0.01, 0.1, 0.7, 0.71, 1, 7, 100):
        c = nu_coeff(Pr)
        print(f"Pr = {Pr:6g}: -theta'(0) = {c:.6f},  /Pr^(1/3) = {c / Pr ** (1 / 3):.5f},  "
              f"/Pr^(1/2) = {c / Pr ** 0.5:.5f},  eta_T99 = {delta_T99(Pr):.3f}")
