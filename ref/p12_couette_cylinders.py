"""P12 reference: steady circular Couette flow between rotating cylinders.

Inner cylinder radius r1 turning at Omega1, outer r2 at Omega2, fluid in
between, no axial flow, no end effects. The exact Navier-Stokes solution is
u_theta = A r + B / r,  u_r = u_z = 0.
"""
import numpy as np

# Default parameters (must match cases/p12_couette_cylinders/system/caseParams)
R1, R2, OMEGA1, OMEGA2, NU, RHO = 0.5, 1.0, 1.0, 0.0, 0.01, 1.0


def coeffs(r1=R1, r2=R2, w1=OMEGA1, w2=OMEGA2):
    """A [1/s] and B [m^2/s] of u_theta = A r + B/r."""
    A = (w2 * r2**2 - w1 * r1**2) / (r2**2 - r1**2)
    B = (w1 - w2) * r1**2 * r2**2 / (r2**2 - r1**2)
    return A, B


def u_theta(r, r1=R1, r2=R2, w1=OMEGA1, w2=OMEGA2):
    """Azimuthal velocity [m/s]."""
    A, B = coeffs(r1, r2, w1, w2)
    return A * r + B / r


def shear_stress(r, nu=NU, rho=RHO, **kw):
    """tau_r_theta = mu r d(u_theta/r)/dr = -2 mu B / r^2  [Pa]."""
    _, B = coeffs(**kw)
    return -2.0 * rho * nu * B / r**2


def torque(nu=NU, rho=RHO, **kw):
    """Torque per unit length the fluid needs from the inner cylinder,
    M = 4 pi mu B  [N m / m]. The outer cylinder takes the same torque back."""
    _, B = coeffs(**kw)
    return 4.0 * np.pi * rho * nu * B


def pressure(r, rho=RHO, r1=R1, r2=R2, w1=OMEGA1, w2=OMEGA2):
    """p(r) - p(r1) [Pa] from dp/dr = rho u_theta^2 / r."""
    A, B = coeffs(r1, r2, w1, w2)
    F = lambda s: A**2 * s**2 / 2 + 2 * A * B * np.log(s) - B**2 / (2 * s**2)
    return rho * (F(r) - F(r1))


def reynolds(nu=NU, r1=R1, r2=R2, w1=OMEGA1):
    """Re = Omega1 r1 d / nu, d = r2 - r1 (inner cylinder rotating)."""
    return w1 * r1 * (r2 - r1) / nu


def taylor(nu=NU, r1=R1, r2=R2, w1=OMEGA1):
    """Taylor number Ta = Omega1^2 r1 d^3 / nu^2 (outer cylinder at rest)."""
    d = r2 - r1
    return w1**2 * r1 * d**3 / nu**2


def rayleigh_unstable(r1=R1, r2=R2, w1=OMEGA1, w2=OMEGA2):
    """Rayleigh's inviscid criterion: unstable if (r u_theta)^2 decreases outward
    somewhere, i.e. if Omega2 r2^2 < Omega1 r1^2 (for same-sense rotation)."""
    return abs(w2) * r2**2 < abs(w1) * r1**2


def _cheb(N):
    x = np.cos(np.pi * np.arange(N + 1) / N)
    c = np.r_[2, np.ones(N - 1), 2] * (-1) ** np.arange(N + 1)
    X = np.tile(x, (N + 1, 1)).T
    D = np.outer(c, 1 / c) / (X - X.T + np.eye(N + 1))
    return D - np.diag(D.sum(axis=1)), x


def neutral_re(k, r1=R1, r2=R2, w2_over_w1=0.0, N=None):
    """Re = Omega1 r1 d / nu on the neutral curve for axisymmetric disturbances
    exp(i k z) [k in 1/m], from linear stability of circular Couette flow.

    Steady onset (exchange of stabilities), so with L = D(D + 1/r) - k^2:
        nu (L) v = 2 A u,      nu L^2 u = (2 V / r) k^2 v
    (v, u: azimuthal and radial disturbance). Eliminating u gives
        L^3 v = (Omega1/nu)^2 * 4 Ahat Vhat(r) k^2 / r * v,
    with v = Lv = D(Lv) = 0 on both walls (no slip). Solved by Chebyshev
    collocation in units of d. Checked: N = 16-30 agree to ~1e-5 for
    r1/r2 >= 0.35; wider gaps use N = 40 (36-48 agree to ~1e-4)."""
    if N is None:                        # wide gaps need more points; 6th order limits N
        N = 20 if r1 / r2 >= 0.35 else 40
    w1 = 1.0
    d = r2 - r1                          # work in units of d: better conditioned
    r1, r2, k = r1 / d, r2 / d, k * d
    Ah, Bh = coeffs(r1, r2, w1, w2_over_w1)
    D, x = _cheb(N)
    r = (r1 + r2) / 2 + (r2 - r1) / 2 * x
    D = D * 2 / (r2 - r1)
    I = np.eye(N + 1)
    L = D @ (D + np.diag(1 / r)) - k**2 * I
    M = L @ L @ L
    Bm = np.diag(4 * Ah * (Ah * r + Bh / r) * k**2 / r)
    for i, row in zip((0, 1, 2, N, N - 1, N - 2), (I[0], L[0], (D @ L)[0], I[N], L[N], (D @ L)[N])):
        M[i], Bm[i] = row, 0.0
    import scipy.linalg as sl
    lam = sl.eigvals(M, Bm)
    lam = lam[np.isfinite(lam) & (np.abs(lam.imag) < 1e-8 * np.abs(lam))].real
    return float(np.sqrt(lam[lam > 0].min()) * r1)


def critical_re(r1=R1, r2=R2):
    """(Re_c, k_c d): minimum of the neutral curve over k. For r1/r2 = 0.5,
    outer cylinder at rest: Re_c = 68.19, k_c d = 3.162 (Taylor 1923 problem;
    tabulated e.g. by DiPrima & Swinney 1985)."""
    from scipy.optimize import minimize_scalar
    d = r2 - r1
    res = minimize_scalar(lambda kd: neutral_re(kd / d, r1, r2), bounds=(2.0, 5.0),
                          method="bounded", options={"xatol": 1e-7})
    return res.fun, res.x


RE_C_ETA05 = 68.19          # rounded value of critical_re() for r1/r2 = 0.5


def reference(r, params=None):
    """Notebook-template entry point: u_theta(r) [m/s]."""
    p = params or {}
    return u_theta(np.asarray(r), **p)
