"""Small vectorised numerics used by several sections (all numpy, all shapes broadcast)."""
import numpy as np


def rk4(V, x, y, t, dt):
    """One RK4 step of dX/dt = V(x, y, t) -> (x, y). V returns (u, v)."""
    k1 = V(x, y, t)
    k2 = V(x + .5*dt*k1[0], y + .5*dt*k1[1], t + .5*dt)
    k3 = V(x + .5*dt*k2[0], y + .5*dt*k2[1], t + .5*dt)
    k4 = V(x + dt*k3[0], y + dt*k3[1], t + dt)
    return (x + dt*(k1[0] + 2*k2[0] + 2*k3[0] + k4[0])/6,
            y + dt*(k1[1] + 2*k2[1] + 2*k3[1] + k4[1])/6)


def track(V, x, y, t0, t1, n):
    """Positions at n+1 equally spaced times from t0 to t1 (RK4). Returns (T, X, Y) with X.shape = (n+1, *x.shape)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    T = np.linspace(t0, t1, n + 1)
    X, Y = [x], [y]
    for i in range(n):
        x, y = rk4(V, x, y, T[i], T[i+1] - T[i])
        X.append(x); Y.append(y)
    return T, np.array(X), np.array(Y)


def grad_fd(V, x, y, t=0.0, h=1e-4):
    """Central-difference velocity gradient [[u_x, u_y], [v_x, v_y]]."""
    px, mx, py, my = V(x + h, y, t), V(x - h, y, t), V(x, y + h, t), V(x, y - h, t)
    return np.array([[(px[0] - mx[0])/(2*h), (py[0] - my[0])/(2*h)],
                     [(px[1] - mx[1])/(2*h), (py[1] - my[1])/(2*h)]])


def simpson(f, a, b, n=64):
    """Composite Simpson rule for f(s) on [a, b] (a, b may be arrays). n even."""
    s = np.linspace(0.0, 1.0, n + 1)
    w = np.ones(n + 1); w[1:-1:2] = 4; w[2:-1:2] = 2
    a, b = np.asarray(a, float), np.asarray(b, float)
    pts = a[..., None] + (b - a)[..., None]*s
    return (f(pts)*w).sum(-1)*(b - a)/(3*n)


def square(cx, cy, size, n=40):
    """Boundary points of a square material element (counter-clockwise), 4n points."""
    c = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1], [-1, -1]], float)*size/2
    s = np.linspace(0, 1, n, endpoint=False)[:, None]
    pts = np.vstack([c[i] + s*(c[i+1] - c[i]) for i in range(4)])
    return cx + pts[:, 0], cy + pts[:, 1]


def shoelace(x, y):
    """Signed polygon area (last axis = vertices)."""
    return .5*(x*np.roll(y, -1, -1) - np.roll(x, -1, -1)*y).sum(-1)


def rand_points(n, xlim, ylim, keep=None, seed=12345):
    """n reproducible random points in a box, optionally filtered by keep(x, y) -> bool."""
    rng = np.random.default_rng(seed)
    out = []
    while sum(len(o) for o in out) < n:
        x = rng.uniform(*xlim, 4*n); y = rng.uniform(*ylim, 4*n)
        if keep is not None:
            m = keep(x, y); x, y = x[m], y[m]
        out.append(np.c_[x, y])
    p = np.vstack(out)[:n]
    return p[:, 0], p[:, 1]
