# %% [markdown]
# ## P4: Continuity: missing velocity component, converging channel
#
# **Goal.** Use conservation of mass to find a velocity component you were not given, and apply it to flow in a channel whose walls close in. Check it by tracking fluid elements: with the right $v$ they keep their area and follow the walls; with $v = 0$ they don't. No OpenFOAM here: the "solver" is a particle tracker in this notebook.

# %% [markdown]
# ### 1. Notes
#
# #### Mass balance on a small box
#
# Take a fixed box $dx\,dy\,dz$. The mass inside changes only by what flows through its faces. Net outflow through the two $x$ faces is $\partial(\rho u)/\partial x\,dx\,dy\,dz$, and the same for $y$ and $z$, so
#
# $$\frac{\partial\rho}{\partial t} + \nabla\cdot(\rho\mathbf V) = 0 \qquad\Longleftrightarrow\qquad \frac{D\rho}{Dt} + \rho\,\nabla\cdot\mathbf V = 0 .$$
#
# The second form says what $\nabla\cdot\mathbf V$ means: the rate at which a fluid element's volume grows, per unit volume (P3). If the density of each particle does not change, $D\rho/Dt = 0$, then
#
# $$\nabla\cdot\mathbf V = \frac{\partial u}{\partial x} + \frac{\partial v}{\partial y} + \frac{\partial w}{\partial z} = 0 .$$
#
# "Incompressible" means $D\rho/Dt = 0$, not $\rho$ = const everywhere: a stratified lake has $\rho$ varying with depth and still $\nabla\cdot\mathbf V = 0$. Steady compressible flow keeps the divergence form, $\nabla\cdot(\rho\mathbf V) = 0$.
#
# #### Other coordinates
#
# $$\text{cylindrical } (r,\theta,z):\quad \frac{\partial\rho}{\partial t} + \frac1r\frac{\partial(r\rho u_r)}{\partial r} + \frac1r\frac{\partial(\rho u_\theta)}{\partial\theta} + \frac{\partial(\rho u_z)}{\partial z} = 0 .$$
# $$\text{spherical } (r,\theta,\phi):\quad \frac{\partial\rho}{\partial t} + \frac1{r^2}\frac{\partial(r^2\rho u_r)}{\partial r} + \frac1{r\sin\theta}\frac{\partial(\rho u_\theta\sin\theta)}{\partial\theta} + \frac1{r\sin\theta}\frac{\partial(\rho u_\phi)}{\partial\phi} = 0 .$$
#
# The factors $r$ and $r^2$ are the growth of the face area with radius. A purely radial incompressible flow therefore has $r u_r$ = const in 2D (line source, $u_r \propto 1/r$) and $r^2 u_r$ = const in 3D (point source, $u_r \propto 1/r^2$).
#
# #### Finding a missing component
#
# Typical question: "$u(x,y)$ is given, the flow is 2D, steady and incompressible; find $v$." Recipe:
#
# 1. Write continuity for the unknown: $\partial v/\partial y = -\partial u/\partial x$.
# 2. Integrate in $y$ only. The "constant" is a function of the other variables: $v = -\displaystyle\int \frac{\partial u}{\partial x}\,dy + f(x)$.
# 3. Fix $f(x)$ with a boundary condition: no penetration at a wall ($v = 0$ at $y = 0$), symmetry ($v = 0$ on the centreline), or a known far field.
# 4. Check: substitute back, and check the other boundaries (e.g. the second wall) are satisfied too. If they aren't, the given $u$ is inconsistent.
#
# In 3D with two components given, the missing one comes with $f(x,y)$. In compressible flow integrate $\partial(\rho v)/\partial y = -\partial(\rho u)/\partial x$ instead; e.g. steady flow with $v = 0$, $u = U_0(1 + x/L)$ forces $\rho u$ = const, so $\rho = \rho_0/(1 + x/L)$.
#
# In 2D the stream function does this automatically: $\psi = \int u\,dy$, then $v = -\partial\psi/\partial x$, and the same $f(x)$ appears as the integration "constant" in $\psi$.
#
# #### Converging channel
#
# Plane channel between walls $y = \pm h(x)$ that change slowly, $|h'| \ll 1$, with flow rate $Q$ per unit depth. Each section carries the same $Q$, so the mean velocity is $\bar u(x) = Q/(2h)$: halve the gap, double the speed. Assume the local profile stays parabolic, as in plane Poiseuille flow:
#
# $$u(x,y) = \frac{3Q}{4h}\left(1 - \eta^2\right), \qquad \eta = \frac{y}{h(x)} .$$
#
# $u$ now depends on $x$ through $h$, so $\partial u/\partial x \ne 0$ and continuity requires a $v$. With $\partial\eta/\partial x = -\eta h'/h$:
#
# $$\frac{\partial u}{\partial x} = \frac{3Q\,h'}{4h^2}\left(3\eta^2 - 1\right), \qquad v = -\int_0^y \frac{\partial u}{\partial x}\,dy = \frac{3Q\,h'}{4h}\,\eta\left(1 - \eta^2\right),$$
#
# with $f(x) = 0$ from symmetry ($v = 0$ at $y = 0$). Checks:
#
# * At the walls $\eta = \pm1$: $u = v = 0$, no slip and no penetration, with no extra condition needed.
# * Stream function $\psi = \int_0^y u\,dy = \tfrac{Q}{4}\left(3\eta - \eta^3\right)$ depends on $\eta$ only, so the streamlines are $y/h(x)$ = const: each streamline is a scaled copy of the wall. Equivalently $v/u = \eta h'$, the slope of the line $y = \eta h(x)$.
# * For a converging channel $h' < 0$, so $v$ points to the centreline in the top half. $|v|$ peaks at $\eta = 1/\sqrt3$, where $|v|/u_c = \tfrac{2}{3\sqrt3}|h'| = 0.385|h'|$ ($u_c$ the local centreline speed).
# * The flow is steady but particles accelerate: on the centreline $Du/Dt = u_c\,du_c/dx = -\left(\tfrac{3Q}{4}\right)^2 h'/h^3$ (P2).
#
# This field satisfies continuity exactly, for any $h(x)$. It satisfies the momentum equation only approximately, to the order of $|h'|$ and $Re\,|h'|$ (lubrication approximation). For straight walls meeting at an apex the exact Navier-Stokes solution is radial, Jeffery-Hamel flow, where continuity forces $r u_r = F(\theta)$; that is a later problem.
#
# **Classic traps.**
# (1) Integrating $\partial v/\partial y$ and adding a plain constant $C$ instead of $f(x)$. The constant must be allowed to depend on every variable you did not integrate over.
# (2) Taking $v = 0$ in a converging or diverging channel "because the flow is along $x$". Then $\nabla\cdot\mathbf V = \partial u/\partial x \ne 0$ and fluid goes straight through the walls; try it in section 3.
# (3) Forgetting the $r$ in $\partial(r u_r)/\partial r$ in polar coordinates. Check with a line source: $u_r = m/r$ must give zero divergence.
# (4) Reading "incompressible" as "$\rho$ = const". It means $D\rho/Dt = 0$.
# (5) Sign of $h'$: converging means $h' < 0$ for flow in $+x$.

# %% [markdown]
# ### 2. Reference solutions
#
# Missing components found with the recipe above, all incompressible.
#
# | Given | Condition | Missing component | Comment |
# | --- | --- | --- | --- |
# | $u = kx$ | $v = 0$ at $y = 0$ | $v = -ky$ | plane stagnation flow |
# | $u = a(x^2 - y^2)$ | $v = 0$ at $y = 0$ | $v = -2axy$ | corner flow, $\psi = a(x^2y - y^3/3)$ |
# | $u_r = U\cos\theta\left(1 - \dfrac{a^2}{r^2}\right)$ | uniform far field | $u_\theta = -U\sin\theta\left(1 + \dfrac{a^2}{r^2}\right)$ | cylinder (P1) |
# | $u_r = \dfrac{m}{r}$, $u_\theta = 0$ |  | (check only) | 2D line source/sink: $\partial(r u_r)/\partial r = 0$ |
# | $u = \dfrac{3Q}{4h}(1 - \eta^2)$, walls $y = \pm h(x)$ | symmetry, $v(x,0) = 0$ | $v = \dfrac{3Qh'}{4h}\eta(1 - \eta^2)$ | converging channel, any $h(x)$ |
#
# The tracker in section 3 uses four wall shapes, with inlet half-height $h_0 = 1$, length $L = 4$ and a closure parameter $\beta$: linear taper $h = 1 - \beta x/L$; Venturi $h = 1 - \tfrac\beta2\left(1 - \cos\tfrac{2\pi x}{L}\right)$ (throat $1 - \beta$ at $x = L/2$); diffuser $h = 1 - \beta + \beta x/L$; wavy $h = 1 - \tfrac\beta2\left(1 - \cos\tfrac{4\pi x}{L}\right)$.
#
# #### Worked check: water in a tapered channel
#
# Water, $\nu = 1.0\times10^{-6}$ m²/s. Half-height closes linearly from $h_0 = 10$ mm to $h_1 = 5$ mm over $L = 100$ mm, so $h' = -0.05$. Flow rate $Q = 1.0\times10^{-3}$ m²/s per metre of depth.
#
# * Mean speed $\bar u = Q/2h$: 0.05 m/s at the inlet, 0.10 m/s at the exit. Centreline $u_c = 1.5\bar u$: 0.075 and 0.15 m/s. $Re = \bar u\,2h/\nu = 1000$ at both ends ($\bar u h$ = const), laminar.
# * Largest $v$ at $y = h/\sqrt3$: $|v| = 0.385 \times 0.05 \times u_c = 1.44$ mm/s at the inlet and 2.89 mm/s at the exit, toward the centreline. Small (1.9 % of $u_c$) but not zero; that's what keeps the flow inside the walls.
# * Centreline acceleration $u_c\,du_c/dx$: 0.028 m/s² at the inlet, 0.225 m/s² at the exit ($\propto h^{-3}$). Steady flow, accelerating particles.

# %%
import p04_continuity as ref4         # ref/p04_continuity.py: wall shapes, u, v from continuity, psi

# %% [markdown]
# ### 3. Try it
#
# Small squares of fluid are tracked point by point with RK4: yours, released at $x_0$ and
# $\eta_0 = y_0/h(x_0)$ (element 1, dark outline), plus three preset ones near the inlet. Switch the model to "$v = 0$" to see what happens without the
# continuity-consistent $v$: the elements change area and pile up against the wall (an outline turns red
# if it gets through). The plot
# below the channel shows $h(x)$, $\bar u(x)$ and their product, which continuity keeps fixed.

# %%
def p4_play(shape="taper", model="ok", beta=0.5, background="none", size=0.25, t=1.0, presets=True,
            x0=0.8, eta0=0.3, stream=True):
    F = ref4.field(shape, beta, model)
    fig, (ax, bx) = plt.subplots(2, 1, figsize=(10, 7.2), height_ratios=[2.2, 1], sharex=True)
    xs = np.linspace(0, ref4.L, 401)
    hx = F["h"](xs)
    gx, gy = np.meshgrid(np.linspace(0, ref4.L, 321), np.linspace(-1.05, 1.05, 169))
    inside = F["inside"](gx, gy)
    with np.errstate(all="ignore"):
        if background != "none":
            Gd = F["G"](gx, gy)
            val = {"u": F["V"](gx, gy)[0], "v": F["V"](gx, gy)[1] + 0*gx, "div": Gd["div"]}[background]
            val = np.ma.array(val, mask=~inside)
            sc = np.nanmax(np.abs(val)) or 1.0
            im = ax.imshow(val, extent=(0, ref4.L, -1.05, 1.05), origin="lower", aspect="auto", alpha=.6,
                           cmap="viridis" if background == "u" else "RdBu_r",
                           vmin=0 if background == "u" else -sc, vmax=sc)
            fig.colorbar(im, cax=ax.inset_axes([1.01, .1, .015, .8]), label={"u": "u", "v": "v", "div": r"$\nabla\cdot V$"}[background])
        if stream:
            if F["ok"]:
                ax.contour(gx, gy, np.ma.array(F["psi"](gx, gy), mask=~inside), levels=np.linspace(-.95, .95, 13)*ref4.Q/2,
                           colors="0.55", linewidths=.7)
            else:                           # with v = 0 the "streamlines" are straight lines y = const
                for yy in np.linspace(-.9, .9, 13):
                    ax.plot(xs, 0*xs + yy, color="0.55", lw=.7)
    ax.fill_between(xs, hx, 1.05, color="0.75"); ax.fill_between(xs, -1.05, -hx, color="0.75")
    ax.plot(xs, hx, "k", xs, -hx, "k", lw=1.5)
    seeds = [(x0, eta0*F["h"](x0))] + ([(0.25, e*F["h"](0.25)) for e in (-.55, 0, .55)] if presets else [])
    n = max(2, int(t/0.01))
    for k, (cx, cy) in enumerate(seeds):
        sx, sy = num.square(cx, cy, size, 40)
        if not F["inside"](sx, sy).all():
            ax.plot(np.r_[sx, sx[0]], np.r_[sy, sy[0]], "--", color="#cf222e", lw=1, zorder=5)
            print(f"element {k + 1} at ({cx:.2f}, {cy:.2f}): does not fit inside the channel there "
                  "(dashed); make it smaller or move it")
            continue
        T, X, Y = num.track(F["V"], sx, sy, 0.0, t, n)
        crossed = (~F["inside"](X, Y) & (X > 0) & (X < ref4.L)).any()
        xb, yb = X[-1], Y[-1]
        ax.fill(xb, yb, color="#ffebe9" if crossed else "#ddf4ff", alpha=.85, zorder=4)
        ax.plot(np.r_[xb, xb[0]], np.r_[yb, yb[0]], color="#cf222e" if crossed else ("#1f2328" if k == 0 else "#0969da"),
                lw=1.8 if k == 0 else 1.2, zorder=5)
        a = num.shoelace(xb, yb)/num.shoelace(sx, sy)
        if xb.max() >= ref4.L:
            print(f"element {k + 1} from ({cx:.2f}, {cy:.2f}): partly past the exit (the field is not defined there)")
        else:
            print(f"element {k + 1} from ({cx:.2f}, {cy:.2f}): area A/A0 = {a:.5f}" + ("  (crossed a wall)" if crossed else ""))
    ax.set(xlim=(0, ref4.L), ylim=(-1.05, 1.05), ylabel="y", title=f"{F['name']}, β = {beta:.2f}, t = {t:.2f}")
    flux = num.simpson(lambda yy: F["u"](xs[:, None], yy), -hx, hx, 64)
    ub = flux/(2*hx)
    bx.plot(xs, hx/hx[0], color="0.2", label=r"$h(x)/h(0)$")
    bx.plot(xs, ub/ub[0], color="#0969da", label=r"$\bar u(x)/\bar u(0)$")
    bx.plot(xs, ub*hx/(ub[0]*hx[0]), color="#1a7f37", lw=2, label=r"$\bar u h/(\bar u h)_0$ from $\int u\,dy$")
    bx.set(xlabel="x", ylim=(0, max(2.2, 1.1*(ub/ub[0]).max())))
    bx.legend(fontsize=8, ncol=3, loc="upper left")
    plt.tight_layout()

p4_t = ui.slider(0.0, 3.0, 0.1, 1.0, "time t")
ui.panel(p4_play, extra=[ui.play(p4_t)],
         shape=ui.choice([(v[0], k) for k, v in ref4.SHAPES.items()], "wall shape"),
         model=ui.choice([("from continuity", "ok"), ("v = 0 (wrong)", "zero")], "model for v"),
         beta=ui.slider(0.0, 0.7, 0.05, 0.5, "closure β"),
         background=ui.choice([("none", "none"), ("u", "u"), ("v", "v"), ("div V", "div")], "background"),
         size=ui.slider(0.1, 0.5, 0.05, 0.25, "element size"), t=p4_t,
         presets=ui.toggle(True, "add 3 preset elements"),
         x0=ui.slider(0.05, 3.5, 0.05, 0.8, "x₀"), eta0=ui.slider(-0.9, 0.9, 0.05, 0.3, "η₀ = y₀/h"),
         stream=ui.toggle(True, "streamlines"));

# %% [markdown]
# With $v = 0$ the "streamlines" are horizontal and run into the walls. Note the green line stays at 1 in both models: $u$ is the same, so the flux through each section balances either way. A global flux check can't catch a missing $v$; only the local equation $\nabla\cdot\mathbf V = 0$ can.

# %% [markdown]
# ### 4. Verification
#
# For each wall shape with $\beta = 0.5$, the analytical field is checked against independent numerical estimates:
#
# * **$\nabla\cdot\mathbf V$:** central differences of $\mathbf V$, step $10^{-4}$, at 200 random points inside the channel, relative to $|\nabla\mathbf V|$.
# * **$v$ by quadrature:** the recipe done numerically, $v = -\int_0^y \partial u/\partial x\,dy$ with $\partial u/\partial x$ by central differences of $u$ only and Simpson's rule (64 intervals), relative to $|\mathbf V|$. This never uses the formula for $v$.
# * **Flux:** $\int_{-h}^{h} u\,dy$ by Simpson's rule at 9 sections, relative to $Q$.
# * **Streamlines:** particles released at $\eta_0 = 0.2, 0.5, 0.8$ and tracked with RK4 to the exit; largest drift $|\eta - \eta_0|$.
# * **Area:** material squares (400 boundary points) tracked for 1.2 time units; $|A/A_0 - 1|$ from the shoelace formula.

# %%
def p4_verify(beta=0.5):
    rows = []
    for shape, model in [("taper", "ok"), ("venturi", "ok"), ("diffuser", "ok"), ("wavy", "ok"), ("taper", "zero")]:
        F = ref4.field(shape, beta, model)
        rng = np.random.default_rng(12345)
        x = .05 + (ref4.L - .1)*rng.random(200); y = (2*rng.random(200) - 1)*.95*F["h"](x)
        d = 1e-4
        V = F["V"]
        g = np.array([(V(x + d, y)[0] - V(x - d, y)[0])/(2*d), (V(x, y + d)[0] - V(x, y - d)[0])/(2*d),
                      (V(x + d, y)[1] - V(x - d, y)[1])/(2*d), (V(x, y + d)[1] - V(x, y - d)[1])/(2*d)])
        s = np.maximum(np.sqrt((g**2).sum(0)), 1e-12)
        e1 = np.max(np.abs(g[0] + g[3])/s)
        uxfd = lambda yy: (F["u"](x[:, None] + d, yy) - F["u"](x[:, None] - d, yy))/(2*d)
        vq = -num.simpson(uxfd, 0*y, y, 64)
        u, v = V(x, y)
        e2 = np.max(np.abs(vq - v)/np.maximum(np.hypot(u, v), 1e-12))
        xs = np.linspace(0, ref4.L, 9); hs = F["h"](xs)
        e3 = np.max(np.abs(num.simpson(lambda yy: F["u"](xs[:, None], yy), -hs, hs, 200) - ref4.Q)/ref4.Q)
        e4 = 0.0
        for e0 in (.2, .5, .8):                       # streamline drift: track to the exit
            px, py, it = .02, e0*F["h"](.02), 0
            while px < ref4.L - .02 and it < 20000:      # with v = 0, u -> 0 at the wall: stop at 99.9% of h
                px, py = num.rk4(V, px, py, 0, .002); it += 1
                if abs(py) >= .999*F["h"](px):
                    e4 = max(e4, 1 - e0); break
                e4 = max(e4, abs(py/F["h"](px) - e0))
        e5 = 0.0
        for e0 in (0, .4):                            # area of a material square after 1.2 time units
            sx, sy = num.square(.3, e0*F["h"](.3), .15, 100)
            _, X, Y = num.track(V, sx, sy, 0, 1.2, 600)
            e5 = max(e5, abs(num.shoelace(X[-1], Y[-1])/num.shoelace(sx, sy) - 1))
        ok = e1 < 1e-6 and e2 < 1e-6 and e3 < 1e-10 and e4 < 1e-6 and e5 < 1e-3
        rows.append([F["name"], e1, e2, e3, e4, e5, "pass" if ok else ("fails, as it should" if model == "zero" else "CHECK")])
    return pd.DataFrame(rows, columns=["shape, model", "div V", "v by quadrature", "flux Q(x)", "streamline drift", "area change", "status"])

p4_tab = p4_verify()
assert (p4_tab.status != "CHECK").all(), p4_tab
ui.table(p4_tab, "{:.2e}")

# %% [markdown]
# The continuity-consistent rows sit at round-off or truncation level (the area to $10^{-5}$ or better, limited by the straight-edged polygon). The $v = 0$ row passes the flux check, as it must, and fails every local one: the divergence is of order 1, particles drift across streamlines into the wall, and elements lose area by tens of percent.

# %% [markdown]
# ### 5. Exercises
#
# Try first, then open the hint, then the answer.
#
# **E1.** (a) 2D incompressible flow with $u = a(x^2 - y^2)$, $a = 0.5$ 1/(m·s), and a wall along $y = 0$. Find $v$ and its value at $(x,y) = (1, 2)$ m. (b) 3D incompressible flow with $u = 2bxz$, $v = -byz$, $b = 1$ 1/(m·s), and a wall at $z = 0$. Find $w$.
#
# <details><summary>Hint</summary>
#
# Integrate continuity in the direction of the missing component; the "constant" is a function of the other coordinates. The wall gives no penetration.
#
# </details>
#
# <details><summary>Answer</summary>
#
# (a) $\partial v/\partial y = -2ax$, so $v = -2axy + f(x)$. Wall: $v(x,0) = 0$ gives $f = 0$, $v = -2axy$. At $(1,2)$: $v = -2(0.5)(1)(2) = -2$ m/s. Check: $\partial_x u + \partial_y v = 2ax - 2ax = 0$ ✓.  
# (b) $\partial w/\partial z = -(\partial_x u + \partial_y v) = -(2bz - bz) = -bz$, so $w = -\tfrac12 bz^2 + g(x,y)$. Wall: $w(x,y,0) = 0$ gives $g = 0$, $w = -\tfrac12 bz^2$ m/s with $z$ in m.
#
# </details>
#
# **E2.** Plane flow past a cylinder of radius $a$ has $u_r = U\cos\theta\,(1 - a^2/r^2)$. Find $u_\theta$, given that the flow becomes uniform, $\mathbf V \to U\mathbf e_x$, far away. Evaluate on the surface at $\theta = 90°$ for $U = 2$ m/s.
#
# <details><summary>Hint</summary>
#
# Polar continuity: $\partial(r u_r)/\partial r + \partial u_\theta/\partial\theta = 0$. Uniform flow in polar components is $u_r = U\cos\theta$, $u_\theta = -U\sin\theta$.
#
# </details>
#
# <details><summary>Answer</summary>
#
# $r u_r = U\cos\theta\,(r - a^2/r)$, so $\partial(r u_r)/\partial r = U\cos\theta\,(1 + a^2/r^2)$ and $\partial u_\theta/\partial\theta = -U\cos\theta\,(1 + a^2/r^2)$.  
# Integrate in $\theta$: $u_\theta = -U\sin\theta\,(1 + a^2/r^2) + f(r)$. Far field $u_\theta \to -U\sin\theta$ for every $\theta$, so $f(r) \to 0$; and $f(r)$ must be zero at all $r$ if there is no circulation (any $f = \Gamma/2\pi r$ would add a vortex, still divergence-free: continuity alone can't rule it out).  
# At $r = a$, $\theta = 90°$: $u_\theta = -2U = -4$ m/s, the P1 surface maximum. $u_r(a) = 0$ ✓ no penetration.
#
# </details>
#
# **E3.** Water flows through a 2D channel whose half-height closes linearly from 4 mm to 2 mm over 20 mm, with $Q = 2.0\times10^{-4}$ m²/s per metre depth. Assume the locally parabolic profile. At the exit, find $\bar u$, $u_c$, the largest $|v|$ and where it occurs, and the centreline acceleration. Is the $v = 0$ assumption acceptable here?
#
# <details><summary>Hint</summary>
#
# $h' = -(4 - 2)/20 = -0.1$. Use $|v|_{max} = 0.385|h'|u_c$ at $\eta = 1/\sqrt3$ and $Du/Dt = -(3Q/4)^2h'/h^3$.
#
# </details>
#
# <details><summary>Answer</summary>
#
# $\bar u = Q/2h = 2\times10^{-4}/0.004 = 0.050$ m/s (0.025 m/s at the inlet). $u_c = 1.5\bar u = 0.075$ m/s.  
# $|v|_{max} = 0.385 \times 0.1 \times 0.075 = 2.9\times10^{-3}$ m/s at $y = \pm h/\sqrt3 = \pm1.15$ mm, pointing toward the centreline.  
# $Du/Dt = (1.5\times10^{-4})^2 \times 0.1/(0.002)^3 = 0.28$ m/s² (0.035 m/s² at the inlet).  
# $v$ is 3.9 % of $u_c$: small for the momentum balance, but $v = 0$ is still wrong for mass. Over the 20 mm length a particle at $\eta = 0.5$ moves 1 mm toward the centreline; with $v = 0$ it would stay at $y = 2$ mm, which is on the exit wall.
#
# </details>

# %% [markdown]
# ### 6. Takeaways
#
# * Continuity is a local constraint: integrate it in the direction of the missing component, and fix the integration "constant" (a function of the other variables) with a wall, symmetry or far-field condition.
# * In a converging channel $\bar u h$ = const and $v = \tfrac{3Qh'}{4h}\eta(1-\eta^2)$, small ($0.385|h'|u_c$) but essential: it is what turns the streamlines to follow the walls. The tracker keeps element areas to $10^{-5}$ with it.
# * A flux balance across sections cannot detect a missing $v$; $v = 0$ passes it and still pushes fluid through the walls and changes element areas by tens of percent.
