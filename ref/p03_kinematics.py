"""P3 reference: six steady 2D incompressible fields with exact gradient, stream function, kinematics.

Each field: V(x, y) -> (u, v); G(x, y) -> [[u_x, u_y], [v_x, v_y]]; psi(x, y); mask(x, y) (outside the flow).
Constants as on the original P3 page (nondimensional).
"""
import numpy as np

UC, H, UM, K, OM, GAM, UCYL, A = 1.0, 1.5, 1.0, 0.6, 0.8, 1.0, 1.0, 1.0   # GAM = Gamma / (2 pi)


def _z(x):
    return np.zeros_like(np.asarray(x, float))


def _chan(x, y):
    return np.abs(y) > H


def _none(x, y):
    return np.zeros_like(np.asarray(x, float), bool)


def _cyl_V(x, y):
    w = UCYL*(1 - A**2/(x + 1j*y)**2)
    return w.real, -w.imag


def _cyl_G(x, y):
    wp = 2*UCYL*A**2/(x + 1j*y)**3          # w' = u_x - i v_x
    ux, vx = wp.real, -wp.imag
    return np.array([[ux, vx], [vx, -ux]])


def _vort_G(x, y):
    r2 = x**2 + y**2
    d = (y**2 - x**2)/r2**2
    return np.array([[2*GAM*x*y/r2**2, GAM*d], [GAM*d, -2*GAM*x*y/r2**2]])


FIELDS = {
    "couette": dict(name="Couette", walls=True, mask=_chan,
                    V=lambda x, y: (UC*y/H, _z(x)),
                    G=lambda x, y: np.array([[_z(x), UC/H + _z(x)], [_z(x), _z(x)]]),
                    psi=lambda x, y: UC*y**2/(2*H),
                    seeds=[(-1.8, .9), (0, 0), (1.8, -.9)]),
    "pois": dict(name="Plane Poiseuille", walls=True, mask=_chan,
                 V=lambda x, y: (UM*(1 - y**2/H**2), _z(x)),
                 G=lambda x, y: np.array([[_z(x), -2*UM*y/H**2], [_z(x), _z(x)]]),
                 psi=lambda x, y: UM*(y - y**3/(3*H**2)),
                 seeds=[(-2.4, 1.0), (-2.4, 0), (-2.4, -.6)]),
    "stag": dict(name="Plane stagnation", walls=False, mask=_none,
                 V=lambda x, y: (K*x, -K*y),
                 G=lambda x, y: np.array([[K + _z(x), _z(x)], [_z(x), -K + _z(x)]]),
                 psi=lambda x, y: K*x*y,
                 seeds=[(-.3, 1.7), (.6, 1.7), (-1.2, -1.7)]),
    "rot": dict(name="Rigid rotation", walls=False, mask=_none,
                V=lambda x, y: (-OM*y, OM*x),
                G=lambda x, y: np.array([[_z(x), -OM + _z(x)], [OM + _z(x), _z(x)]]),
                psi=lambda x, y: -.5*OM*(x**2 + y**2),
                seeds=[(.6, 0), (1.5, 0), (-1.2, .6)]),
    "vortex": dict(name="Free vortex", walls=False, mask=lambda x, y: x**2 + y**2 < .3**2,
                   V=lambda x, y: (-GAM*y/(x**2 + y**2), GAM*x/(x**2 + y**2)),
                   G=_vort_G, psi=lambda x, y: -.5*GAM*np.log(x**2 + y**2),
                   seeds=[(.8, 0), (1.4, 0), (-1.9, 0)]),
    "cyl": dict(name="Cylinder (P1)", walls=False, mask=lambda x, y: x**2 + y**2 < A**2,
                V=_cyl_V, G=_cyl_G, psi=lambda x, y: UCYL*y*(1 - A**2/(x**2 + y**2)),
                seeds=[(-2.6, .25), (-2.6, .7), (-2.6, -1.2)]),
}


def kin(g):
    """Strain rate, vorticity, principal rates/angle, divergence and Phi/mu from a gradient g[i][j] = du_i/dx_j."""
    sxx, syy, sxy = g[0][0], g[1][1], .5*(g[0][1] + g[1][0])
    om = g[1][0] - g[0][1]
    m, r = .5*(sxx + syy), np.hypot(.5*(sxx - syy), sxy)
    return dict(Sxx=sxx, Syy=syy, Sxy=sxy, om=om, l1=m + r, l2=m - r,
                th=.5*np.arctan2(2*sxy, sxx - syy), div=sxx + syy,
                phi=2*(sxx**2 + syy**2 + 2*sxy**2))       # Phi/mu = 2 S:S (incompressible)


def grad_lines(F, x, y, eps=1e-3, h=1e-3):
    """Gradient from two short material segments (along x and y) tracked +-h with RK4. Velocity only."""
    from afd.num import rk4
    V = lambda x, y, t: F["V"](x, y)
    cols = []
    for nx, ny in ((1, 0), (0, 1)):
        ax, ay, bx, by = x - .5*eps*nx, y - .5*eps*ny, x + .5*eps*nx, y + .5*eps*ny
        (apx, apy), (bpx, bpy) = rk4(V, ax, ay, 0, h), rk4(V, bx, by, 0, h)
        (amx, amy), (bmx, bmy) = rk4(V, ax, ay, 0, -h), rk4(V, bx, by, 0, -h)
        cols.append((((bpx - apx) - (bmx - amx))/(2*h*eps), ((bpy - apy) - (bmy - amy))/(2*h*eps)))
    return np.array([[cols[0][0], cols[1][0]], [cols[0][1], cols[1][1]]])
