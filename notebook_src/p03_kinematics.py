# %% [markdown]
# ## P3: Kinematics: strain rate, vorticity, stresses, dissipation, stream function
#
# **Goal.** Take a velocity field apart into what moves a small fluid element (translation), spins it (vorticity) and deforms it (strain rate), then get the viscous stresses and the dissipation from the strain rate. Check it by watching material lines actually rotate and stretch. No OpenFOAM here: the "solver" is a material-element tracker in this notebook.

# %% [markdown]
# ### 1. Notes
#
# #### Velocity gradient = strain rate + rotation
#
# Near a point, the velocity differs from its value at the point by $d\mathbf V = (\nabla\mathbf V)\,d\mathbf x$ to first order. Split the gradient into its symmetric and antisymmetric parts:
#
# $$\frac{\partial u_i}{\partial x_j} = \underbrace{\tfrac12\!\left(\frac{\partial u_i}{\partial x_j} + \frac{\partial u_j}{\partial x_i}\right)}_{S_{ij}\ \text{(strain rate)}} + \underbrace{\tfrac12\!\left(\frac{\partial u_i}{\partial x_j} - \frac{\partial u_j}{\partial x_i}\right)}_{\Omega_{ij}\ \text{(rotation)}} .$$
#
# So the motion of a small element is translation $+$ rigid rotation $+$ pure strain. The rotation part is $\Omega_{ij}\,dx_j = \tfrac12(\boldsymbol\omega\times d\mathbf x)_i$ with the vorticity
#
# $$\boldsymbol\omega = \nabla\times\mathbf V, \qquad \text{2D: } \omega_z = \frac{\partial v}{\partial x} - \frac{\partial u}{\partial y}.$$
#
# The element spins with angular velocity $\boldsymbol\omega/2$, not $\boldsymbol\omega$.
#
# #### What each piece of $S$ does to material lines
#
# * **Stretching:** a line along unit vector $\mathbf n$ grows at the rate $\dfrac{1}{\ell}\dfrac{d\ell}{dt} = \mathbf n\cdot S\,\mathbf n$. Along $x$: $S_{xx} = \partial u/\partial x$.
# * **Shearing:** two perpendicular lines $\mathbf n_1, \mathbf n_2$ close their right angle at the rate $-\dfrac{d\alpha}{dt} = 2\,\mathbf n_1\cdot S\,\mathbf n_2$. For $x,y$: $2S_{xy} = \partial u/\partial y + \partial v/\partial x$.
# * **Volume change:** $\dfrac{1}{\mathcal V}\dfrac{d\mathcal V}{dt} = S_{kk} = \nabla\cdot\mathbf V$, zero for incompressible flow.
# * **Rotation:** a line along $x$ turns at $\partial v/\partial x$, a line along $y$ at $-\partial u/\partial y$. Their average is $\omega_z/2$, for any pair of perpendicular lines.
#
# **Principal axes.** $S$ is symmetric, so it has orthogonal eigenvectors: lines along them only stretch or shrink, with no shearing. In 2D,
#
# $$\lambda_{1,2} = \frac{S_{xx}+S_{yy}}{2} \pm \sqrt{\left(\frac{S_{xx}-S_{yy}}{2}\right)^2 + S_{xy}^2}, \qquad \tan 2\theta_p = \frac{2S_{xy}}{S_{xx}-S_{yy}} .$$
#
# #### Polar components (2D)
#
# $$S_{rr} = \frac{\partial u_r}{\partial r}, \quad S_{\theta\theta} = \frac1r\frac{\partial u_\theta}{\partial\theta} + \frac{u_r}{r}, \quad S_{r\theta} = \frac12\left[r\frac{\partial}{\partial r}\!\left(\frac{u_\theta}{r}\right) + \frac1r\frac{\partial u_r}{\partial\theta}\right], \quad \omega_z = \frac1r\frac{\partial(r u_\theta)}{\partial r} - \frac1r\frac{\partial u_r}{\partial\theta}.$$
#
# The $r\,\partial(u_\theta/r)/\partial r$ form matters: rigid rotation $u_\theta = \Omega r$ gives $S_{r\theta} = 0$, as it must, while $\partial u_\theta/\partial r = \Omega \neq 0$.
#
# #### Stresses (Newtonian fluid)
#
# Stress depends on how the element deforms, not on how it spins, so only $S$ enters:
#
# $$\sigma_{ij} = -p\,\delta_{ij} + 2\mu S_{ij} + \lambda\,(\nabla\cdot\mathbf V)\,\delta_{ij}, \qquad \lambda = -\tfrac23\mu \ \text{(Stokes' hypothesis)} .$$
#
# For incompressible flow the viscous part is just $\tau_{ij} = 2\mu S_{ij}$, e.g. $\tau_{xy} = \mu(\partial u/\partial y + \partial v/\partial x)$. The fluid is isotropic, so principal stress axes coincide with principal strain-rate axes.
#
# #### Dissipation
#
# The work the viscous stresses do on deformation, per unit volume and time, turns into heat:
#
# $$\Phi = \tau_{ij}\frac{\partial u_i}{\partial x_j} = 2\mu\,S_{ij}S_{ij} + \lambda(\nabla\cdot\mathbf V)^2 \;\ge 0 .$$
#
# (The rotation part drops out because $S_{ij}\Omega_{ij} = 0$.) In 2D incompressible Cartesian form:
#
# $$\Phi = \mu\left[2\left(\frac{\partial u}{\partial x}\right)^2 + 2\left(\frac{\partial v}{\partial y}\right)^2 + \left(\frac{\partial u}{\partial y} + \frac{\partial v}{\partial x}\right)^2\right].$$
#
# This is the source term $\mu U^2/h^2$ in the Couette heating problem (P11).
#
# #### Stream function (2D incompressible)
#
# $\nabla\cdot\mathbf V = 0$ is satisfied automatically by
#
# $$u = \frac{\partial\psi}{\partial y}, \quad v = -\frac{\partial\psi}{\partial x}; \qquad u_r = \frac1r\frac{\partial\psi}{\partial\theta}, \quad u_\theta = -\frac{\partial\psi}{\partial r}.$$
#
# * $\psi$ is constant along a streamline ($\mathbf V\cdot\nabla\psi = 0$).
# * The volume flow rate (per unit depth) between two streamlines is $\psi_2 - \psi_1$.
# * Vorticity: $\omega_z = -\nabla^2\psi$. Irrotational flow means $\nabla^2\psi = 0$.
#
# **Classic traps.**
# (1) Element angular velocity is $\omega/2$; vorticity is twice the spin.
# (2) Engineering shear rate $\dot\gamma_{xy} = \partial u/\partial y + \partial v/\partial x = 2S_{xy}$; mixing the two loses a factor 2 in $\tau$ and a factor 4 in $\Phi$.
# (3) Straight streamlines can be rotational (Couette: $\omega_z = -U/h$), and circular streamlines can be irrotational (free vortex). Streamline shape tells you nothing about $\omega$.
# (4) Sign convention of $\psi$: some books use $u = -\partial\psi/\partial y$. Check $u$ once before trusting a $\psi$ from elsewhere.

# %% [markdown]
# ### 2. Reference solutions
#
# The six fields used in the tracker, all 2D, steady and incompressible ($\nabla\cdot\mathbf V = 0$).
#
# | Field | Velocity | Stream function $\psi$ | Strain rate $S$ | Vorticity $\omega_z$ | Dissipation $\Phi$ |
# | --- | --- | --- | --- | --- | --- |
# | Couette (plates at $y=\pm h$ moving at $\pm U$) | $u = U y/h$ | $\dfrac{U y^2}{2h}$ | $S_{xy} = \dfrac{U}{2h}$ | $-\dfrac{U}{h}$ | $\mu\dfrac{U^2}{h^2}$ |
# | Plane Poiseuille | $u = u_m\!\left(1-\dfrac{y^2}{h^2}\right)$ | $u_m\!\left(y - \dfrac{y^3}{3h^2}\right)$ | $S_{xy} = -\dfrac{u_m y}{h^2}$ | $\dfrac{2u_m y}{h^2}$ | $\dfrac{4\mu u_m^2 y^2}{h^4}$ |
# | Plane stagnation | $u = kx,\ v = -ky$ | $kxy$ | $S_{xx} = k,\ S_{yy} = -k$ | $0$ | $4\mu k^2$ |
# | Rigid rotation | $u_\theta = \Omega r$ | $-\tfrac12\Omega r^2$ | $0$ | $2\Omega$ | $0$ |
# | Free vortex | $u_\theta = \dfrac{\Gamma}{2\pi r}$ | $-\dfrac{\Gamma}{2\pi}\ln r$ | $S_{r\theta} = -\dfrac{\Gamma}{2\pi r^2}$ | $0$ | $\dfrac{\mu\Gamma^2}{\pi^2 r^4}$ |
# | Cylinder (P1) | $w = U\!\left(1-\dfrac{a^2}{z^2}\right)$ | $U\!\left(r-\dfrac{a^2}{r}\right)\sin\theta$ | $S_{xx} - iS_{xy} = \dfrac{dw}{dz}$ | $0$ | $\dfrac{16\mu U^2 a^4}{r^6}$ |
#
# Rigid rotation is the only one with zero dissipation: it is all spin, no deformation. The free vortex and the cylinder are the opposite: irrotational, yet they deform and dissipate. For potential flow $\mu\nabla^2\mathbf V = -\mu\nabla\times\boldsymbol\omega = 0$, so viscosity exerts no net force on any element, but the stresses still do work and $\Phi \neq 0$; the energy has to be fed in at the boundaries.
#
# #### Worked check: oil in a Couette gap
#
# Take oil with $\mu = 0.29$ Pa·s (roughly SAE 30 at 20 °C) sheared at a relative plate speed of 1 m/s across a 1 mm gap. Shear rate $\dot\gamma = 1/0.001 = 1000$ s$^{-1}$, so
#
# $$\tau_{xy} = \mu\dot\gamma = 290\ \text{Pa}, \qquad \Phi = \mu\dot\gamma^2 = 2.9\times10^{5}\ \text{W/m}^3 .$$
#
# With $\rho c_p \approx 890 \times 1900 \approx 1.7\times10^6$ J/(m³·K), an insulated gap would heat at $\Phi/\rho c_p \approx 0.17$ K/s, i.e. 10 K per minute. That's why journal bearings need oil flow for cooling, and it's the case P11 checks with OpenFOAM. The element itself spins at $|\omega|/2 = 500$ rad/s, which costs nothing.

# %%
import p03_kinematics as ref3        # ref/p03_kinematics.py: fields, exact gradient, psi, kinematics

# %% [markdown]
# ### 3. Try it
#
# Small squares of fluid, each made of material points tracked with RK4, so you see their real
# deformation. The orange and purple lines inside started along $x$ and $y$. At release they turn at a
# mean rate of exactly $\omega_z/2$, so for short times their mean rotation follows $\int \omega_z/2\,dt$
# along the element's path. Over longer times the two drift apart even for a tiny element: the lines
# stop being perpendicular, and finite rotations of sheared lines don't add up like rates (in Couette
# flow the $x$-line never turns, while the $y$-line turns by $\arctan(\dot\gamma t)$, not $\dot\gamma t$).
# So compare them at small $t$. The red and blue bars are the principal strain-rate axes at the
# element's centre (stretching and compression). Grey curves are streamlines (contours of $\psi$,
# equally spaced, so closer lines mean faster flow). Your element starts at $(x_0, y_0)$; the field's
# three preset elements can be added. The readout gives $\nabla\mathbf V$, $S$, $\omega_z$, the
# principal rates and $\Phi/\mu$ at the centre of your element (element 1).

# %%
def p3_play(field="couette", background="none", size=0.4, t=2.0, presets=True, x0=-1.5, y0=0.5, stream=True):
    F = ref3.FIELDS[field]
    V = lambda x, y, t=0: F["V"](x, y)
    seeds = [(x0, y0)] + (F["seeds"] if presets else [])     # your element first, then the presets
    fig, ax = plt.subplots(figsize=(10, 6.2))
    gx, gy = np.meshgrid(np.linspace(-3, 3, 241), np.linspace(-2, 2, 161))
    m = F["mask"](gx, gy)
    with np.errstate(all="ignore"):
        if background != "none":
            q = ref3.kin(F["G"](gx, gy))
            val = np.ma.array(q["om"] if background == "omega" else q["phi"], mask=m)
            sc = np.nanpercentile(np.abs(val.compressed()), 95) or 1.0
            im = ax.imshow(val, extent=(-3, 3, -2, 2), origin="lower", alpha=.55, aspect="equal",
                           cmap="RdBu_r" if background == "omega" else "magma_r",
                           vmin=-sc if background == "omega" else 0, vmax=sc)
            fig.colorbar(im, ax=ax, shrink=.8, label=r"$\omega_z$" if background == "omega" else r"$\Phi/\mu$")
        if stream:
            psi = np.ma.array(F["psi"](gx, gy), mask=m)
            ax.contour(gx, gy, psi, levels=24, colors="0.6", linewidths=.7)
    if F["walls"]:
        for yw in (-ref3.H, ref3.H):
            ax.axhline(yw, color="0.3", lw=3)
    if field == "cyl":
        ax.add_patch(plt.Circle((0, 0), ref3.A, color="0.8", zorder=3))
    n = max(2, int(t/0.02))
    for k, (cx, cy) in enumerate(seeds):
        if F["mask"](np.array(cx), np.array(cy)):
            print(f"element {k + 1} at ({cx:.2f}, {cy:.2f}): start point is outside the flow, skipped"); continue
        bx, by = num.square(cx, cy, size, 40)
        s = np.linspace(-size/2, size/2, 21)
        px = np.r_[bx, cx + s, cx + 0*s, cx]
        py = np.r_[by, cy + 0*s, cy + s, cy]
        T, X, Y = num.track(V, px, py, 0.0, t, n)
        nb = bx.size
        xb, yb = X[-1, :nb], Y[-1, :nb]
        lx, ly = (X[-1, nb:nb + 21], Y[-1, nb:nb + 21]), (X[-1, nb + 21:nb + 42], Y[-1, nb + 21:nb + 42])
        ccx, ccy = X[:, -1], Y[:, -1]                       # centre path
        ax.fill(xb, yb, color="#ddf4ff", alpha=.8, zorder=4)
        ax.plot(np.r_[xb, xb[0]], np.r_[yb, yb[0]], color="#1f2328" if k == 0 else "#0969da", lw=1.8 if k == 0 else 1, zorder=5)
        ax.plot(*lx, color="#bc4c00", lw=2, zorder=6)
        ax.plot(*ly, color="#8250df", lw=2, zorder=6)
        ax.plot(ccx, ccy, ":", color="0.4", lw=1)
        q = ref3.kin(F["G"](ccx[-1], ccy[-1]))
        L = .35*size/max(abs(q["l1"]), abs(q["l2"]), 1e-12)
        for lam, ang, col in ((q["l1"], q["th"], "#cf222e"), (q["l2"], q["th"] + np.pi/2, "#0969da")):
            d = L*abs(lam)*np.array([np.cos(ang), np.sin(ang)])
            ax.plot([ccx[-1] - d[0], ccx[-1] + d[0]], [ccy[-1] - d[1], ccy[-1] + d[1]], color=col, lw=3, alpha=.7, zorder=7)
        # line rotation (unwrapped along the path) against the integral of omega/2 along the centre path
        ang_x = np.unwrap(np.arctan2(Y[:, nb + 20] - Y[:, nb], X[:, nb + 20] - X[:, nb]))
        ang_y = np.unwrap(np.arctan2(Y[:, nb + 41] - Y[:, nb + 21], X[:, nb + 41] - X[:, nb + 21])) - np.pi/2
        omc = ref3.kin(F["G"](ccx, ccy))["om"]
        spin = np.trapezoid(omc/2, T)
        area = num.shoelace(xb, yb)/num.shoelace(bx, by)
        if k == 0:
            g = F["G"](ccx[-1], ccy[-1])
            print(f"element 1 centre ({ccx[-1]:.3f}, {ccy[-1]:.3f}):  grad V = [[{g[0][0]:.3f}, {g[0][1]:.3f}], [{g[1][0]:.3f}, {g[1][1]:.3f}]]\n"
                  f"  S_xx = {q['Sxx']:.3f}, S_yy = {q['Syy']:.3f}, S_xy = {q['Sxy']:.3f},  ω_z = {q['om']:.3f},  "
                  f"λ1,2 = {q['l1']:.3f}, {q['l2']:.3f} at θp = {np.degrees(q['th']):.1f} deg,  div V = {q['div']:.1e},  Φ/μ = {q['phi']:.3f}")
        print(f"element {k + 1}: mean line rotation = {np.degrees((ang_x[-1] + ang_y[-1])/2):8.2f} deg,  "
              f"∫ω/2 dt = {np.degrees(spin):8.2f} deg,  area A/A0 = {area:.5f}")
    ax.set(xlim=(-3, 3), ylim=(-2, 2), aspect="equal", xlabel="x", ylabel="y", title=f"{F['name']}, t = {t:.2f}")
    from matplotlib.lines import Line2D
    ax.legend(handles=[Line2D([], [], color=c, lw=w, label=l) for c, w, l in
                       [("#bc4c00", 2, "line started along x"), ("#8250df", 2, "line started along y"),
                        ("#cf222e", 3, "stretching axis"), ("#0969da", 3, "compression axis")]],
              loc="upper right", fontsize=8, framealpha=.9)
    plt.tight_layout()

p3_t = ui.slider(0.0, 8.0, 0.2, 2.0, "time t")
ui.panel(p3_play, extra=[ui.play(p3_t)],
         field=ui.choice([(f["name"], k) for k, f in ref3.FIELDS.items()], "field"),
         background=ui.choice([("none", "none"), ("vorticity ω_z", "omega"), ("dissipation Φ/μ", "phi")], "background"),
         size=ui.slider(0.1, 0.8, 0.05, 0.4, "element size"), t=p3_t,
         presets=ui.toggle(True, "add the field's 3 preset elements"),
         x0=ui.slider(-2.8, 2.8, 0.05, -1.5, "x₀"), y0=ui.slider(-1.8, 1.8, 0.05, 0.5, "y₀"),
         stream=ui.toggle(True, "streamlines"));

# %% [markdown]
# ### 4. Verification
#
# For each field, at 200 random points, the analytical $\nabla\mathbf V$, $\psi$ and $\omega_z$ are checked against independent numerical estimates:
#
# * **Eulerian FD:** $\nabla\mathbf V$ from central differences of $\mathbf V$, step $10^{-4}$.
# * **Material lines:** two short centred segments (length $\varepsilon = 10^{-3}$, along $x$ and $y$) are tracked with RK4 for $\pm h$ ($h = 10^{-3}$). Then $\big[\boldsymbol\ell(t+h) - \boldsymbol\ell(t-h)\big]/(2h\varepsilon) = (\nabla\mathbf V)\,\mathbf n$, one column of the gradient per segment. This uses only the velocity, never the formulas.
# * **$\psi$:** $u = \partial_y\psi$, $v = -\partial_x\psi$ by central differences.
# * **$\omega_z = -\nabla^2\psi$:** five-point Laplacian of $\psi$, step $10^{-3}$.
#
# Errors are relative to $|\nabla\mathbf V|$ (Frobenius norm) at the point; the $\psi$ column is relative to $|\mathbf V|$.

# %%
def p3_verify():
    rows = []
    for key, F in ref3.FIELDS.items():
        rmin2 = 1.1 if key == "cyl" else .25
        x, y = num.rand_points(200, (-3, 3), (-2, 2), keep=lambda x, y: ~F["mask"](x, y) & (x**2 + y**2 >= rmin2))
        V = lambda x, y, t=0: F["V"](x, y)
        g = F["G"](x, y)
        fro = lambda d: np.sqrt((d**2).sum(axis=(0, 1)))
        s = np.maximum(fro(g), 1e-12)
        u, v = V(x, y); sV = np.maximum(np.hypot(u, v), 1e-12)
        e1 = np.max(fro(num.grad_fd(V, x, y) - g)/s)
        e2 = np.max(fro(ref3.grad_lines(F, x, y) - g)/s)
        h, P = 1e-4, F["psi"]
        up, vp = (P(x, y + h) - P(x, y - h))/(2*h), -(P(x + h, y) - P(x - h, y))/(2*h)
        e3 = np.max(np.hypot(up - u, vp - v)/sV)
        h = 1e-3
        lap = (P(x + h, y) + P(x - h, y) + P(x, y + h) + P(x, y - h) - 4*P(x, y))/h**2
        e4 = np.max(np.abs(-lap - ref3.kin(g)["om"])/s)
        rows.append([F["name"], e1, e2, e3, e4, "pass" if max(e1, e2, e3, e4) < 1e-4 else "CHECK"])
    return pd.DataFrame(rows, columns=["field", "∇V, Eulerian FD", "∇V, material lines", "V from ψ", "ω_z = -∇²ψ", "status"])

p3_tab = p3_verify()
assert (p3_tab.status == "pass").all(), p3_tab
ui.table(p3_tab, "{:.2e}")

# %% [markdown]
# Linear fields (Couette, stagnation, rotation) come out at round-off level; curved ones show the $O(h^2)$ and $O(\varepsilon^2)$ truncation, $10^{-8}$ to $10^{-5}$, largest near the vortex core and the cylinder where $\nabla\mathbf V$ changes fastest. A missing factor of 2 in $\omega$ or $S$ would show up as an error of order 1.

# %% [markdown]
# ### 5. Exercises
#
# Try first, then open the hint, then the answer.
#
# **E1.** $u = 2xy$, $v = -y^2$ (coefficients in 1/(m·s), water with $\mu = 1.0\times10^{-3}$ Pa·s). At $(x,y) = (1,1)$ m find $S$, $\omega_z$, the principal strain rates and their direction, $\tau_{xy}$ and $\Phi$. Then find $\psi$.
#
# <details><summary>Hint</summary>
#
# Check $\nabla\cdot\mathbf V = 0$ first. For $\psi$: integrate $\partial_y\psi = u$ in $y$, then fix the function of $x$ with $-\partial_x\psi = v$.
#
# </details>
#
# <details><summary>Answer</summary>
#
# $\partial_x u = 2y = 2$, $\partial_y u = 2x = 2$, $\partial_x v = 0$, $\partial_y v = -2y = -2$ (all s$^{-1}$); divergence $2 - 2 = 0$ ✓.  
# $S_{xx} = 2$, $S_{yy} = -2$, $S_{xy} = \tfrac12(2 + 0) = 1$ s$^{-1}$; $\omega_z = 0 - 2 = -2$ s$^{-1}$ (clockwise spin at 1 rad/s).  
# $\lambda_{1,2} = \pm\sqrt{2^2 + 1^2} = \pm 2.24$ s$^{-1}$, $\tan 2\theta_p = 2/4$, $\theta_p = 13.3°$ from $x$ for the stretching axis.  
# $\tau_{xy} = 2\mu S_{xy} = 2.0\times10^{-3}$ Pa. $\Phi = \mu[2(2)^2 + 2(-2)^2 + (2+0)^2] = 20\mu = 0.020$ W/m³.  
# $\psi = xy^2 + f(x)$; $-\partial_x\psi = -y^2 - f'(x) = v = -y^2$, so $f$ = const and $\psi = xy^2$.
#
# </details>
#
# **E2.** Simple shear $u = \dot\gamma y$, $v = 0$. Split it into pure strain and rigid rotation. Which material line does not rotate at all, and how does that square with the element spinning at $\omega_z/2$? Where are the principal axes?
#
# <details><summary>Hint</summary>
#
# Write $S$ and $\Omega$ as $2\times2$ matrices. Rotation rate of a line along $x$ is $\partial v/\partial x$; along $y$ it is $-\partial u/\partial y$.
#
# </details>
#
# <details><summary>Answer</summary>
#
# $S = \begin{pmatrix}0 & \dot\gamma/2\\ \dot\gamma/2 & 0\end{pmatrix}$, $\omega_z = -\dot\gamma$. Pure strain with principal rates $\pm\dot\gamma/2$ at $45°$ (stretching) and $135°$ (compression), plus clockwise rotation at $\dot\gamma/2$.  
# The line along $x$ does not turn ($\partial v/\partial x = 0$); the line along $y$ turns at $-\dot\gamma$. The mean is $-\dot\gamma/2 = \omega_z/2$ ✓. Spin is an average over directions, not the rotation of every line. Try it in the tracker with Couette.
#
# </details>
#
# **E3.** Plane Poiseuille flow between $y = \pm h$ with $u = u_m(1 - y^2/h^2)$. Show that the total dissipation across the gap, $\int_{-h}^{h}\Phi\,dy$, equals the pumping power per unit area, $(-dp/dx)\,Q$, where $Q$ is the flow rate per unit width. Evaluate for water, $\mu = 1.0\times10^{-3}$ Pa·s, $h = 1$ mm, $u_m = 0.1$ m/s.
#
# <details><summary>Hint</summary>
#
# From the momentum balance, $-dp/dx = 2\mu u_m/h^2$. $Q = \int u\,dy$.
#
# </details>
#
# <details><summary>Answer</summary>
#
# $\Phi = \mu(\partial u/\partial y)^2 = 4\mu u_m^2 y^2/h^4$, so $\int_{-h}^{h}\Phi\,dy = \dfrac{4\mu u_m^2}{h^4}\cdot\dfrac{2h^3}{3} = \dfrac{8\mu u_m^2}{3h}$.  
# $Q = \tfrac43 u_m h$ and $(-dp/dx)\,Q = \dfrac{2\mu u_m}{h^2}\cdot\dfrac{4u_m h}{3} = \dfrac{8\mu u_m^2}{3h}$ ✓. All the pumping work ends up as heat.  
# Numbers: $-dp/dx = 200$ Pa/m, $Q = 1.33\times10^{-4}$ m²/s, total $= 0.0267$ W per m² of channel (per metre length and metre width). Peak $\Phi$ at the walls: $4\mu u_m^2/h^2 = 40$ W/m³; zero on the centreline.
#
# </details>

# %% [markdown]
# ### 6. Takeaways
#
# * $\nabla\mathbf V = S + \Omega$: $S$ stretches and shears the element, $\Omega$ spins it at $\omega/2$. The material-line tracker reproduces both to $10^{-5}$ or better, so they are measurable motions, not definitions on paper.
# * Only $S$ makes stress and heat: $\tau = 2\mu S$, $\Phi = 2\mu S_{ij}S_{ij}$. Rigid rotation is stress-free; irrotational flows (free vortex, cylinder) still dissipate.
# * In 2D incompressible flow $\psi$ does the bookkeeping: streamlines, flow rate between them, and $\omega_z = -\nabla^2\psi$. Streamline shape alone says nothing about rotationality.
