"""P4 reference: converging/diverging channel walls y = +-h(x), locally parabolic u, v from continuity.

u = 3Q/(4h) (1 - eta^2), v = 3 Q h'/(4h) eta (1 - eta^2), eta = y/h(x); psi = Q/4 (3 eta - eta^3).
Inlet half-height 1, length L = 4, Q = 2 (mean inlet speed 1 for the taper); closure beta.
model "ok": v from continuity; model "zero": v = 0 (wrong on purpose).
"""
import numpy as np

L, Q = 4.0, 2.0

SHAPES = {
    "taper": ("Linear taper", lambda x, b: 1 - b*x/L, lambda x, b: -b/L + 0*x),
    "venturi": ("Venturi", lambda x, b: 1 - .5*b*(1 - np.cos(2*np.pi*x/L)),
                lambda x, b: -.5*b*(2*np.pi/L)*np.sin(2*np.pi*x/L)),
    "diffuser": ("Diffuser", lambda x, b: 1 - b + b*x/L, lambda x, b: b/L + 0*x),
    "wavy": ("Wavy wall", lambda x, b: 1 - .5*b*(1 - np.cos(4*np.pi*x/L)),
             lambda x, b: -.5*b*(4*np.pi/L)*np.sin(4*np.pi*x/L)),
}


def field(shape, beta=0.5, model="ok"):
    """Dict with h, hp, u, V, G (u_x, u_y, v_x unused, v_y, div), psi, inside, name."""
    name, h0, hp0 = SHAPES[shape]
    ok = model == "ok"
    h, hp = (lambda x: h0(x, beta)), (lambda x: hp0(x, beta))

    def u(x, y):
        H = h(x); e = y/H
        return 3*Q/(4*H)*(1 - e*e)

    def V(x, y, t=0):
        H = h(x); e = y/H
        return 3*Q/(4*H)*(1 - e*e), (3*Q*hp(x)/(4*H)*e*(1 - e*e) if ok else 0*x)

    def G(x, y):
        H, P, e = h(x), hp(x), y/h(x)
        ux = 3*Q*P/(4*H*H)*(3*e*e - 1)
        return dict(ux=ux, uy=-3*Q*e/(2*H*H), vy=-ux if ok else 0*ux, div=0*ux if ok else ux)

    return dict(name=name + ("" if ok else ", v = 0"), ok=ok, h=h, hp=hp, u=u, V=V, G=G,
                psi=lambda x, y: .25*Q*(3*(y/h(x)) - (y/h(x))**3),
                inside=lambda x, y: (x >= 0) & (x <= L) & (np.abs(y) < h(x)))
