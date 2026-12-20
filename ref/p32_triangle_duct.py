"""P32 reference: fully developed laminar flow in an equilateral-triangle duct.

Poisson problem  nabla^2 u = -G/mu  in the triangle,  u = 0 on the three sides.
With d1, d2, d3 the distances to the sides (d1 + d2 + d3 = h, the height),
nabla^2(d1 d2 d3) = -h because the unit normals are 120 degrees apart
(n_i . n_j = -1/2), so the exact solution is

    u = G d1 d2 d3 / (mu h).

Geometry: side a, centroid at the origin, vertices at polar angles 90, 210, 330 deg.
Lengths [m], G/mu [1/(m s)], u [m/s].
"""
import numpy as np


def vertices(a=1.0):
    Rc = a / np.sqrt(3)
    ang = np.radians([90.0, 210.0, 330.0])
    return np.c_[Rc * np.cos(ang), Rc * np.sin(ang)]


def distances(y, z, a=1.0):
    """Distances (d1, d2, d3) to the three sides; side i is opposite vertex i."""
    V = vertices(a)
    y, z = np.asarray(y, dtype=float), np.asarray(z, dtype=float)
    d = []
    for i in range(3):
        p, q = V[(i + 1) % 3], V[(i + 2) % 3]
        t = (q - p) / np.linalg.norm(q - p)
        n = np.array([-t[1], t[0]])
        if n @ (V[i] - p) < 0:
            n = -n                       # inward
        d.append((y - p[0]) * n[0] + (z - p[1]) * n[1])
    return d


def height(a=1.0):
    return np.sqrt(3) / 2 * a


def velocity(y, z, a=1.0, G_over_mu=1.0):
    d1, d2, d3 = distances(y, z, a)
    inside = (d1 >= 0) & (d2 >= 0) & (d3 >= 0)
    return np.where(inside, G_over_mu * d1 * d2 * d3 / height(a), 0.0)


def u_max(a=1.0, G_over_mu=1.0):
    """At the centroid: G h^2 / (27 mu)."""
    return G_over_mu * height(a) ** 2 / 27


def flow_rate(a=1.0, G_over_mu=1.0):
    """Q = sqrt(3) G a^4 / (320 mu)  [m^3/s]."""
    return np.sqrt(3) * G_over_mu * a**4 / 320


def area(a=1.0):
    return np.sqrt(3) / 4 * a**2


def wall_shear(s, a=1.0, G_over_mu=1.0, mu=1.0):
    """tau_w [Pa] along a side, s in [-a/2, a/2] from its midpoint: tau = (G/h) d2 d3."""
    h = height(a)
    d2 = (a / 2 + s) * np.sqrt(3) / 2        # distance to the side adjacent at the s = -a/2 end
    d3 = (a / 2 - s) * np.sqrt(3) / 2
    return mu * G_over_mu / h * d2 * d3


def friction_Re(a=1.0):
    """Darcy friction factor times Re based on D_h = 4A/P: f Re = 8 tau_mean D_h / (mu U_mean) = 160/3 = 53.33."""
    Dh = 4 * area(a) / (3 * a)
    tau_mean_over_G = area(a) / (3 * a)             # force balance: tau_mean P = G A
    return 8 * tau_mean_over_G * Dh / (flow_rate(a, 1.0) / area(a))
