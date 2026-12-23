# %% [markdown]
# ## P2: Material derivative and particle acceleration
#
# **Goal.** Get the acceleration of a fluid particle from an Eulerian velocity field, and check the formula by actually tracking particles (Lagrangian finite differences). No OpenFOAM here: the "solver" is a particle tracker in this notebook.

# %% [markdown]
# ### 1. Notes
#
# #### Eulerian field, Lagrangian particle
#
# We usually know the velocity as a field, $\mathbf V(\mathbf x,t)$: what you'd measure at a fixed point. A particle follows its own path $\mathbf X(t)$ with
#
# $$\frac{d\mathbf X}{dt} = \mathbf V(\mathbf X(t),t).$$
#
# Its acceleration is the time derivative of the velocity *it* sees. The chain rule gives
#
# $$\mathbf a = \frac{d}{dt}\mathbf V(\mathbf X(t),t) = \underbrace{\frac{\partial \mathbf V}{\partial t}}_{\text{local}} + \underbrace{(\mathbf V\cdot\nabla)\mathbf V}_{\text{convective}} \equiv \frac{D\mathbf V}{Dt}.$$
#
# Same operator for any property $q$ (temperature, density, concentration):
#
# $$\frac{Dq}{Dt} = \frac{\partial q}{\partial t} + \mathbf V\cdot\nabla q .$$
#
# Local part: the field changes in time at a fixed point. Convective part: the particle moves to a place where the field is different. A steady flow ($\partial/\partial t = 0$) can still accelerate particles, and an unsteady flow can have zero particle acceleration.
#
# #### Cartesian components (2D)
#
# $$a_x = \frac{\partial u}{\partial t} + u\frac{\partial u}{\partial x} + v\frac{\partial u}{\partial y}, \qquad
# a_y = \frac{\partial v}{\partial t} + u\frac{\partial v}{\partial x} + v\frac{\partial v}{\partial y}.$$
#
# #### Polar components
#
# The unit vectors $\mathbf e_r,\mathbf e_\theta$ rotate as the particle moves, which adds two extra terms:
#
# $$a_r = \frac{Du_r}{Dt} - \frac{u_\theta^2}{r}, \qquad a_\theta = \frac{Du_\theta}{Dt} + \frac{u_r u_\theta}{r}, \qquad
# \frac{D}{Dt} = \frac{\partial}{\partial t} + u_r\frac{\partial}{\partial r} + \frac{u_\theta}{r}\frac{\partial}{\partial \theta}.$$
#
# **Classic trap.** Dropping $-u_\theta^2/r$. A rigid rotation $u_\theta=\Omega r$ has $Du_\theta/Dt = 0$ and $u_r=0$, yet every particle has centripetal acceleration $-\Omega^2 r$. That term is the whole answer.
#
# #### Useful identity
#
# $$(\mathbf V\cdot\nabla)\mathbf V = \nabla\!\left(\tfrac12|\mathbf V|^2\right) - \mathbf V\times\boldsymbol\omega, \qquad \boldsymbol\omega = \nabla\times\mathbf V.$$
#
# So in irrotational flow $\mathbf a = \partial\mathbf V/\partial t + \nabla(\tfrac12 V^2)$: for steady potential flow, particles accelerate toward higher speed. This is exactly what drives Bernoulli.
#
# #### Complex-variable shortcut (2D, steady, potential)
#
# With complex velocity $w(z) = u - iv = dW/dz$, $\tfrac12|\mathbf V|^2 = \tfrac12 w\bar w$ and $\partial_x - i\partial_y = 2\partial_z$, so
#
# $$a_x - i\,a_y = \bar w\,\frac{dw}{dz}.$$
#
# One line, no polar bookkeeping. The playground below uses it for the cylinder.

# %% [markdown]
# ### 2. Reference solutions
#
# The five fields used in the playground. Everything is nondimensional ($k$, $\Omega$, $U$, $a$, $\Gamma$ set to simple values in the code).
#
# | Field | Velocity | Acceleration | Comment |
# | --- | --- | --- | --- |
# | Plane stagnation | $u = kx,\; v = -ky$ | $\mathbf a = k^2(x,\,y)$ | Steady, but particles speed up in $x$ and slow down in $y$. All convective. |
# | Rigid rotation | $u_\theta = \Omega r$ | $a_r = -\Omega^2 r$ | Rotational ($\omega_z = 2\Omega$). Only the $-u_\theta^2/r$ term. |
# | Free vortex | $u_\theta = \dfrac{\Gamma}{2\pi r}$ | $a_r = -\dfrac{\Gamma^2}{4\pi^2 r^3}$ | Irrotational; check: $\nabla(\tfrac12V^2)$ gives the same. |
# | Cylinder (P1) | $w = U\!\left(1-\dfrac{a^2}{z^2}\right)$ | $a_x - i a_y = \bar w\,\dfrac{2Ua^2}{z^3}$ | On the surface: $a_\theta = \dfrac{2U^2}{a}\sin2\theta$, $a_r = -\dfrac{4U^2}{a}\sin^2\theta$. |
# | Unsteady stagnation | $u = kx + A\sin\omega t,\; v = -ky$ | $a_x = A\omega\cos\omega t + k\,u$, $a_y = k^2 y$ | Both parts nonzero; local part is uniform in space. |
#
# #### Worked check: cylinder surface
#
# On $r=a$: $u_r = 0$, $u_\theta = -2U\sin\theta$ ($\theta$ from the rear stagnation point). Then
#
# $$a_\theta = \frac{u_\theta}{a}\frac{\partial u_\theta}{\partial\theta} = \frac{(-2U\sin\theta)(-2U\cos\theta)}{a} = \frac{2U^2}{a}\sin 2\theta,
# \qquad a_r = -\frac{u_\theta^2}{a} = -\frac{4U^2}{a}\sin^2\theta .$$
#
# For $U = 10$ m/s, $a = 5$ cm: peak centripetal acceleration at the shoulder is $4U^2/a = 8000$ m/s$^2$ (about 800 g). That's why inviscid theory and real separation disagree so badly behind the cylinder: the particle has to decelerate tangentially at up to $2U^2/a = 4000$ m/s$^2$ against a rising pressure.

# %%
import p02_material_derivative as ref2      # ref/p02_material_derivative.py: fields and exact DV/Dt

P2_SEEDS = {                                 # starting points for "seed a row" (as on the old page)
    "stag": [((i - 4)*.35, 1.95 if i % 2 else -1.95) for i in range(9)],
    "rot": [(i*.22, 0) for i in range(1, 9)],
    "vortex": [(.45 + i*.25, 0) for i in range(8)],
    "cyl": [(-2.9, (i - 4)*.22 + .03) for i in range(9)],
    "unsteady": [((i - 4)*.3, 1.9 if i % 2 else -1.9) for i in range(9)],
}

# %% [markdown]
# ### 3. Try it
#
# Pick a field and a starting point $(x_0, y_0)$, then move the time slider (or press play). The particle
# is tracked with RK4 from $t = 0$. Arrows at its current position: velocity (blue), acceleration (red),
# and with the split on, the local part $\partial\mathbf V/\partial t$ (orange, dashed) and the convective
# part $(\mathbf V\cdot\nabla)\mathbf V$ (green, dashed). "Seed a row" releases a row of particles instead.
# The readout compares the formula with a Lagrangian estimate: the velocity seen by the tracked particle,
# differentiated along its own path.

# %%
def p2_arrow(ax, x, y, vx, vy, scale, color, dashed=False):
    L = np.hypot(vx, vy)*scale
    f = np.minimum(1, 1.2/np.maximum(L, 1e-12))               # cap long arrows at 1.2 length units
    style = dict(facecolor="none", edgecolor=color, linewidth=1.2) if dashed else dict(color=color)
    ax.quiver(x, y, vx*scale*f, vy*scale*f, angles="xy", scale_units="xy", scale=1, width=.005, zorder=5, **style)

def p2_play(field="stag", x0=-1.0, y0=1.5, t=1.0, row=False, split=True, acc_grid=False):
    F = ref2.FIELDS[field]
    V = F["V"]
    seeds = np.array(P2_SEEDS[field] if row else [(x0, y0)], float)
    if F["mask"](seeds[:, 0], seeds[:, 1]).any():
        print("start point is inside the body / vortex core: move it"); return
    n = max(2, int(t/0.02))
    T, X, Y = num.track(V, seeds[:, 0], seeds[:, 1], 0.0, t, n)
    fig, ax = plt.subplots(figsize=(10, 6.2))
    gx, gy = np.meshgrid(np.linspace(-2.88, 2.88, 25), np.linspace(-1.88, 1.88, 17))
    keep = ~F["mask"](gx, gy) & (gx**2 + gy**2 > (.35**2 if field == "vortex" else 0))
    gx, gy = gx[keep], gy[keep]
    if acc_grid:
        ax_, ay_ = ref2.total(F["A"](gx, gy, t))
        p2_arrow(ax, gx, gy, ax_, ay_, .08, (.81, .13, .18, .35))
    else:
        u, v = V(gx, gy, t)
        p2_arrow(ax, gx, gy, u, v, .12, "0.75")
    if field == "cyl":
        ax.add_patch(plt.Circle((0, 0), ref2.R, color="0.8", zorder=3))
    ax.plot(X, Y, "-", color="0.35", lw=1)
    x, y = X[-1], Y[-1]
    inside = (np.abs(x) < 3) & (np.abs(y) < 2)
    x, y = x[inside], y[inside]
    (lx, ly), (cx, cy) = F["A"](x, y, t)
    u, v = V(x, y, t)
    ax.plot(x, y, "o", color="k", ms=5, zorder=6)
    p2_arrow(ax, x, y, u, v, .35, "#0969da")
    if split:
        p2_arrow(ax, x, y, lx, ly, .15, "#bc4c00", dashed=True)
        p2_arrow(ax, x, y, cx, cy, .15, "#1a7f37", dashed=True)
    p2_arrow(ax, x, y, lx + cx, ly + cy, .15, "#cf222e")
    ax.set(xlim=(-3, 3), ylim=(-2, 2), aspect="equal", xlabel="x", ylabel="y",
           title=f"{F['name']}, t = {t:.2f}")
    from matplotlib.lines import Line2D
    ax.legend(handles=[Line2D([], [], color=c, ls=s, label=l) for c, s, l in
                       [("#0969da", "-", "velocity"), ("#cf222e", "-", "acceleration"),
                        ("#bc4c00", ":", r"local $\partial V/\partial t$ (hollow)"), ("#1a7f37", ":", r"convective $(V\cdot\nabla)V$ (hollow)")]],
              loc="upper right", fontsize=8, framealpha=.9)
    plt.tight_layout()
    if not row and inside.all():
        # Lagrangian estimate along the tracked path: d/dt of the velocity the particle sees
        h = 1e-3
        (xp, yp), (xm, ym) = num.rk4(V, x, y, t, h), num.rk4(V, x, y, t, -h)
        a_l = (np.r_[V(xp, yp, t + h)] - np.r_[V(xm, ym, t - h)])/(2*h)
        a_f = np.r_[lx + cx, ly + cy]
        print(f"particle at ({x[0]:.3f}, {y[0]:.3f}):  a formula = ({a_f[0]:.5f}, {a_f[1]:.5f}),  "
              f"a along path = ({a_l[0]:.5f}, {a_l[1]:.5f}),  local = ({lx[0]:.3f}, {ly[0]:.3f}),  "
              f"convective = ({cx[0]:.3f}, {cy[0]:.3f})")

p2_t = ui.slider(0.0, 6.0, 0.1, 1.0, "time t")
ui.panel(p2_play, extra=[ui.play(p2_t)],
         field=ui.choice([(f["name"], k) for k, f in ref2.FIELDS.items()], "field"),
         x0=ui.slider(-3.0, 3.0, 0.05, -1.0, "x₀"), y0=ui.slider(-2.0, 2.0, 0.05, 1.5, "y₀"),
         t=p2_t, row=ui.toggle(False, "seed a row"), split=ui.toggle(True, "local / convective split"),
         acc_grid=ui.toggle(False, "acceleration field (grid)"));

# %% [markdown]
# ### 4. Verification
#
# Same idea as the OpenFOAM problems, just cheaper: compare the analytical $D\mathbf V/Dt$ against two independent numerical estimates, at 200 random points per field ($-3 < x < 3$, $-2 < y < 2$, $0 < t < 5$, away from the body and the vortex core).
#
# * **Eulerian FD:** $\partial_t\mathbf V + u\,\partial_x\mathbf V + v\,\partial_y\mathbf V$ with central differences, step $h = 10^{-4}$.
# * **Lagrangian FD:** track the particle with RK4 for $\pm h$ from the point, then $\big[\mathbf V(\mathbf X(t+h),t+h) - \mathbf V(\mathbf X(t-h),t-h)\big]/2h$. This one never uses the formula.

# %%
def p2_verify():
    rows = []
    for key, F in ref2.FIELDS.items():
        x, y = num.rand_points(200, (-3, 3), (-2, 2), keep=lambda x, y: ~F["mask"](x, y) & (x**2 + y**2 >= .25))
        t = np.random.default_rng(7).uniform(0, 5, x.size)
        ax_, ay_ = ref2.total(F["A"](x, y, t))
        s = np.maximum(np.hypot(ax_, ay_), 1e-12)
        e = [np.max(np.hypot(*(np.array([ax_, ay_]) - np.array(est(F, x, y, t))))/s) for est in (ref2.euler_fd, ref2.lagr_fd)]
        rows.append([F["name"], *e, "pass" if max(e) < 1e-6 else "CHECK"])
    return pd.DataFrame(rows, columns=["field", "max rel. error, Eulerian FD", "max rel. error, Lagrangian FD", "status"])

p2_tab = p2_verify()
assert (p2_tab.status == "pass").all(), p2_tab
ui.table(p2_tab, "{:.2e}")

# %% [markdown]
# Errors of $10^{-12}$ to $10^{-8}$ are the $O(h^2)$ truncation plus round-off of the finite differences. If the formula were missing the convective term or the $-u_\theta^2/r$ term, the Lagrangian column would jump to order 1.

# %% [markdown]
# ### 5. Exercises
#
# Try first, then open the hint, then the answer.
#
# **E1.** $u = xt$, $v = -yt$ (SI units, $t$ in s). Find the particle acceleration at $(x,y) = (1,1)$ m, $t = 2$ s. Is the flow incompressible?
#
# <details><summary>Hint</summary>
#
# Write $a_x = \partial_t u + u\,\partial_x u + v\,\partial_y u$ term by term; $\partial_y u = 0$ here.
#
# </details>
#
# <details><summary>Answer</summary>
#
# $a_x = x + (xt)(t) = x(1+t^2) = 5$ m/s$^2$, $\;a_y = -y + (-yt)(-t) = y(t^2-1) = 3$ m/s$^2$. So $\mathbf a = (5,\,3)$ m/s$^2$, $|\mathbf a| \approx 5.83$ m/s$^2$. $\nabla\cdot\mathbf V = t - t = 0$: yes, incompressible at every instant.
#
# </details>
#
# **E2.** Free vortex and rigid rotation have the same speed $V_0$ at radius $R$. Compare the particle accelerations at $R$, then at $2R$. Which one also satisfies $\mathbf a = \nabla(\tfrac12V^2)$, and why does the other not?
#
# <details><summary>Hint</summary>
#
# Both are purely centripetal: $a_r = -u_\theta^2/r$. For the second part, look at $\mathbf V\times\boldsymbol\omega$.
#
# </details>
#
# <details><summary>Answer</summary>
#
# At $R$ both give $a_r = -V_0^2/R$. At $2R$: rigid rotation $u_\theta = 2V_0$, so $a_r = -4V_0^2/(2R) = -2V_0^2/R$; free vortex $u_\theta = V_0/2$, so $a_r = -V_0^2/(8R)$. Ratio 16.  
# Free vortex: $\tfrac12V^2 \propto r^{-2}$, gradient $-V_0^2R^2/r^3 = -u_\theta^2/r$ ✓. Rigid rotation: $\tfrac12V^2 = \tfrac12\Omega^2r^2$, gradient $+\Omega^2 r$, wrong sign. The missing piece is $-\mathbf V\times\boldsymbol\omega = -(\Omega r)(2\Omega)\,\mathbf e_r = -2\Omega^2 r\,\mathbf e_r$, which brings it to $-\Omega^2 r$ ✓. The identity only drops that term when $\boldsymbol\omega = 0$.
#
# </details>
#
# **E3.** A drifting float moves with an ocean current $u = 0.3$ m/s in $+x$. The water temperature is $T(x,t) = T_0 - Gx + \beta t$ with $G = 0.5$ K/km and $\beta = 1$ K/h. Does the float's thermometer read rising or falling temperature, and at what rate in K/h?
#
# <details><summary>Hint</summary>
#
# $DT/Dt = \partial_t T + u\,\partial_x T$. Get $uG$ into K/h before adding.
#
# </details>
#
# <details><summary>Answer</summary>
#
# $uG = 0.3\ \text{m/s}\times 5\times10^{-4}\ \text{K/m} = 1.5\times10^{-4}$ K/s $= 0.54$ K/h. $DT/Dt = 1 - 0.54 = 0.46$ K/h: rising, but at under half the rate a fixed buoy would record. It would read falling if $u > \beta/G = 0.56$ m/s.
#
# </details>

# %% [markdown]
# ### 6. Takeaways
#
# * $D\mathbf V/Dt$ is just the chain rule along a path. The Lagrangian tracker above matches the formula to $10^{-8}$ or better, so it isn't a modelling choice.
# * Steady does not mean "no acceleration": stagnation and cylinder flows are steady with large convective acceleration. In polar form, the $-u_\theta^2/r$ and $u_ru_\theta/r$ terms are where most mistakes come from.
# * For irrotational flow, $\mathbf a = \partial_t\mathbf V + \nabla(\tfrac12V^2)$ (or $\bar w\,w'$ in 2D). For rotational flow you need the $\mathbf V\times\boldsymbol\omega$ term too.
