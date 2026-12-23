"""P2 reference: five 2D velocity fields with their exact particle acceleration DV/Dt.

Each field: V(x, y, t) -> (u, v); acc(x, y, t) -> (local, convective), each an (ax, ay) pair.
Nondimensional constants as in the original P2 page: k = Omega = Gamma' = U = a = 1,
unsteady stagnation k = 0.5, A = 1, omega = 2.  (Gamma' = Gamma / 2 pi.)
"""
import numpy as np

K, OM, G, U, R = 1.0, 1.0, 1.0, 1.0, 1.0
KU, AU, W = 0.5, 1.0, 2.0
Z = 0.0


def _zero(x):
    return np.zeros_like(np.asarray(x, float))


def _cyl_V(x, y, t=0):
    z = x + 1j*y
    w = U*(1 - R**2/z**2)                     # complex velocity u - i v
    return w.real, -w.imag


def _cyl_A(x, y, t=0):
    z = x + 1j*y
    w = U*(1 - R**2/z**2)
    c = np.conj(w)*2*U*R**2/z**3              # a_x - i a_y = conj(w) dw/dz
    return (_zero(x), _zero(x)), (c.real, -c.imag)


FIELDS = {
    "stag": dict(
        name="Plane stagnation", steady=True, mask=lambda x, y: np.zeros_like(x, bool),
        V=lambda x, y, t=0: (K*x, -K*y),
        A=lambda x, y, t=0: ((_zero(x), _zero(x)), (K*K*x, K*K*y))),
    "rot": dict(
        name="Rigid rotation", steady=True, mask=lambda x, y: np.zeros_like(x, bool),
        V=lambda x, y, t=0: (-OM*y, OM*x),
        A=lambda x, y, t=0: ((_zero(x), _zero(x)), (-OM**2*x, -OM**2*y))),
    "vortex": dict(
        name="Free vortex", steady=True, mask=lambda x, y: x**2 + y**2 < .3**2,
        V=lambda x, y, t=0: (-G*y/(x**2 + y**2), G*x/(x**2 + y**2)),
        A=lambda x, y, t=0: ((_zero(x), _zero(x)), (-G**2*x/(x**2 + y**2)**2, -G**2*y/(x**2 + y**2)**2))),
    "cyl": dict(
        name="Cylinder (P1)", steady=True, mask=lambda x, y: x**2 + y**2 < R**2,
        V=_cyl_V, A=_cyl_A),
    "unsteady": dict(
        name="Unsteady stagnation", steady=False, mask=lambda x, y: np.zeros_like(x, bool),
        V=lambda x, y, t=0: (KU*x + AU*np.sin(W*t), -KU*y),
        A=lambda x, y, t=0: ((AU*W*np.cos(W*t) + _zero(x), _zero(x)),
                             (KU*(KU*x + AU*np.sin(W*t)), KU*KU*y))),
}


def total(acc):
    (lx, ly), (cx, cy) = acc
    return lx + cx, ly + cy


def euler_fd(F, x, y, t, h=1e-4):
    """Eulerian estimate dV/dt + u dV/dx + v dV/dy by central differences."""
    V = F["V"]
    u, v = V(x, y, t)
    d = lambda a, b: ((a[0] - b[0])/(2*h), (a[1] - b[1])/(2*h))
    dt, dx, dy = d(V(x, y, t + h), V(x, y, t - h)), d(V(x + h, y, t), V(x - h, y, t)), d(V(x, y + h, t), V(x, y - h, t))
    return dt[0] + u*dx[0] + v*dy[0], dt[1] + u*dx[1] + v*dy[1]


def lagr_fd(F, x, y, t, h=1e-4):
    """Lagrangian estimate: track the particle +-h with RK4, difference the velocity it sees."""
    from afd.num import rk4
    V = F["V"]
    xp, yp = rk4(V, x, y, t, h)
    xm, ym = rk4(V, x, y, t, -h)
    a, b = V(xp, yp, t + h), V(xm, ym, t - h)
    return (a[0] - b[0])/(2*h), (a[1] - b[1])/(2*h)
