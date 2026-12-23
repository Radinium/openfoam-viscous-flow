"""P40 reference: laminar flat-plate boundary layer with uniform wall transpiration.

Scaled variables (V = |v_w|): X = V^2 x/(U nu), Y = V y/nu, u/U, v/V.
Transformation psi = sqrt(X) f(X, eta), eta = Y/sqrt(X) gives

    f''' + f f''/2 = X (f' df'/dX - f'' df/dX),
    f(X,0) = -s sqrt(X),  f'(X,0) = 0,  f'(X,inf) = 1,

with s = +1 for blowing and s = -1 for suction. X = 0 is Blasius.
Solved with the Keller box scheme (Crank-Nicolson in X, box in eta) and Newton.
Outputs per station: X, Cf/2*(U/V) = f''(0)/sqrt(X), delta*V/nu, theta V/nu.
"""
import numpy as np
from scipy.sparse import csc_matrix
from scipy.sparse.linalg import spsolve


def eta_grid(eta_max, n, stretch=3.0):
    s = np.linspace(0, 1, n + 1)
    return eta_max * (np.exp(stretch * s) - 1) / (np.exp(stretch) - 1)


def residual(z, zo, eta, X1, X0, s):
    f, g, h = z[0::3], z[1::3], z[2::3]
    fo, go, ho = zo[0::3], zo[1::3], zo[2::3]
    k = np.diff(eta)
    dX = X1 - X0
    Xm = 0.5 * (X1 + X0)
    av = lambda a: 0.5 * (a[1:] + a[:-1])
    r1 = f[1:] - f[:-1] - 0.5 * k * (g[1:] + g[:-1])
    r2 = g[1:] - g[:-1] - 0.5 * k * (h[1:] + h[:-1])
    L1 = (h[1:] - h[:-1]) / k + 0.5 * av(f * h)
    L0 = (ho[1:] - ho[:-1]) / k + 0.5 * av(fo * ho)
    gm, hm = 0.5 * (av(g) + av(go)), 0.5 * (av(h) + av(ho))
    rhs = Xm * (gm * (av(g) - av(go)) - hm * (av(f) - av(fo))) / dX if dX > 0 else 0.0
    r3 = (0.5 * (L1 + L0) - rhs) if dX > 0 else L1
    bc = [f[0] + s * np.sqrt(X1), g[0], g[-1] - 1.0]
    out = np.empty(3 * len(eta))
    out[:3] = bc[:2] + [0.0]
    out[2] = bc[2]
    r = np.empty((len(k), 3))
    r[:, 0], r[:, 1], r[:, 2] = r1, r2, r3
    out[3:] = r.ravel()
    return out


def jac(z, zo, eta, X1, X0, s, eps=1e-7):
    """Sparse finite-difference Jacobian with column colouring (bandwidth 6)."""
    n = z.size
    r0 = residual(z, zo, eta, X1, X0, s)
    rows, cols, vals = [], [], []
    ncol = 7
    for c in range(ncol):
        dz = np.zeros(n)
        dz[c::ncol] = eps
        dr = (residual(z + dz, zo, eta, X1, X0, s) - r0) / eps
        for i in np.nonzero(dr)[0]:
            if i < 3:
                cand = [{0: 0, 1: 1, 2: n - 2}[i]]
            else:
                jb = (i - 3) // 3 + 1  # box index: nodes jb-1, jb
                cand = range(3 * (jb - 1), 3 * jb + 3)
            for j in cand:
                if j % ncol == c:
                    rows.append(i); cols.append(j); vals.append(dr[i])
                    break
    return csc_matrix((vals, (rows, cols)), shape=(n, n)), r0


def newton(z, zo, eta, X1, X0, s, tol=1e-10, maxit=30):
    for it in range(maxit):
        J, r = jac(z, zo, eta, X1, X0, s)
        dz = spsolve(J, -r)
        z = z + dz
        if np.max(np.abs(dz)) < tol:
            return z, True
    return z, False


def integrals(z, eta, X):
    f, g, h = z[0::3], z[1::3], z[2::3]
    sx = np.sqrt(X)
    dstar = sx * np.trapezoid(1 - g, eta)
    theta = sx * np.trapezoid(g * (1 - g), eta)
    return dstar, theta, h[0]


def march(s, Xmax, nX=400, n=400, eta_max=12.0, X_first=1e-6):
    eta = eta_grid(eta_max, n)
    # Blasius start (X = 0): solve with X1 = X0 = 0
    z = np.zeros(3 * (n + 1))
    z[1::3] = np.tanh(eta / 2)  # guess g
    z[0::3] = np.concatenate([[0], np.cumsum(0.5 * np.diff(eta) * (z[1::3][1:] + z[1::3][:-1]))])
    z[2::3] = 0.5 / np.cosh(eta / 2) ** 2
    z, ok = newton(z, z.copy(), eta, 0.0, 0.0, s)
    out = [(0.0, np.inf, 0.0, 0.0, z[2])]
    Xs = np.concatenate([[0.0], np.geomspace(X_first, Xmax, nX)])
    for X0, X1 in zip(Xs[:-1], Xs[1:]):
        znew, ok = newton(z.copy(), z, eta, X1, X0, s)
        if not ok or znew[2] <= 0:
            print(f"stopped at X = {X1:.5g} (ok={ok}, f''(0)={znew[2]:.3g})")
            break
        z = znew
        ds, th, h0 = integrals(z, eta, X1)
        out.append((X1, h0 / np.sqrt(X1), ds, th, h0))
    return np.array(out), eta, z


if __name__ == "__main__":
    import sys
    s = int(sys.argv[1]) if len(sys.argv) > 1 else -1
    res, eta, z = march(s, 8.0 if s < 0 else 1.0, nX=int(sys.argv[2]) if len(sys.argv) > 2 else 200,
                        n=int(sys.argv[3]) if len(sys.argv) > 3 else 200)
    for row in res[::20]:
        print("%.5f  Cf/2 U/V=%.6f  d*=%.6f  th=%.6f  f''0=%.6f" % tuple(row))
    print("last", res[-1])
