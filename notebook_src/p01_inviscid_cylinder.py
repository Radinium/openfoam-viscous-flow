# %% [markdown]
# ## P1: Inviscid flow past a circular cylinder
#
# **Goal.** Solve 2D potential flow around a cylinder with OpenFOAM (`potentialFoam`, ESI v2412), check the surface pressure coefficient against $C_p = 1 - 4\sin^2\theta$, confirm that the drag is zero (d'Alembert's paradox), and measure the observed order of accuracy on four meshes.

# %% [markdown]
# ### 1. Notes
#
# **Assumptions.** Steady, incompressible, inviscid, irrotational 2D flow; uniform stream $U_\infty$ along $+x$; cylinder of radius $a$.
#
# **Governing equation.** Irrotational means $\mathbf{u} = \nabla\Phi$; continuity $\nabla\cdot\mathbf{u}=0$ then gives Laplace's equation
#
# $$\nabla^2\Phi = 0 .$$
#
# **Boundary conditions.** No flow through the wall, $\partial\Phi/\partial r = 0$ at $r=a$; far away $\Phi \to U_\infty x = U_\infty r\cos\theta$.
#
# **Solution.** Try $\Phi = f(r)\cos\theta$. Laplace's equation gives $r^2 f'' + r f' - f = 0$, so $f = A r + B/r$. The far-field fixes $A = U_\infty$ and the wall condition $f'(a)=0$ gives $B = U_\infty a^2$:
#
# $$\Phi = U_\infty\left(r + \frac{a^2}{r}\right)\cos\theta, \qquad u_r = U_\infty\left(1-\frac{a^2}{r^2}\right)\cos\theta, \qquad u_\theta = -U_\infty\left(1+\frac{a^2}{r^2}\right)\sin\theta .$$
#
# This is a uniform stream plus a doublet.
#
# **Surface pressure.** At $r=a$, $u_r=0$ and $u_\theta = -2U_\infty\sin\theta$. Bernoulli along the (irrotational) flow, $p + \tfrac12\rho|\mathbf{u}|^2 = p_\infty + \tfrac12\rho U_\infty^2$, gives
#
# $$C_p \equiv \frac{p-p_\infty}{\tfrac12\rho U_\infty^2} = 1 - \frac{|\mathbf{u}|^2}{U_\infty^2} = 1 - 4\sin^2\theta .$$
#
# $C_p = 1$ at both stagnation points ($\theta = 0, \pi$) and $C_p = -3$ at the shoulders ($\theta = \pm\pi/2$).
#
# **Loads (d'Alembert).** Per unit span, with outward normal $\mathbf{n} = (\cos\theta, \sin\theta)$,
#
# $$C_D = -\frac{1}{2}\int_0^{2\pi} C_p\cos\theta\,d\theta = 0, \qquad C_L = -\frac{1}{2}\int_0^{2\pi} C_p\sin\theta\,d\theta = 0 ,$$
#
# because $C_p(\theta)$ is symmetric fore-aft ($\theta \to \pi-\theta$) and top-bottom ($\theta\to-\theta$). A real cylinder has drag because viscosity makes the boundary layer separate, and the wake breaks the fore-aft symmetry.
#
# Here $\theta$ is measured from $+x$, so the front stagnation point is at $\theta = \pi$.

# %%
import p01_cylinder as ref1      # ref/p01_cylinder.py

A1, U1 = 0.5, 1.0                # cylinder radius [m], free-stream speed [m/s] (as in the case)
RES1 = env.results("p01")

# %% [markdown]
# ### 2. Reference solution
#
# `ref/p01_cylinder.py` holds the exact potential, velocity and $C_p$. Below: surface $C_p$ and the streamlines (contours of the stream function $\psi = U_\infty(r - a^2/r)\sin\theta$).

# %%
th = np.linspace(0, 2*np.pi, 721)
x, y = np.meshgrid(np.linspace(-2, 2, 401), np.linspace(-1.5, 1.5, 301))
r, t = np.hypot(x, y), np.arctan2(y, x)
psi = np.where(r >= A1, U1*(r - A1**2/np.maximum(r, 1e-9))*np.sin(t), np.nan)
cpf = np.where(r >= A1, ref1.cp_field(x, y, A1, U1), np.nan)

fig, ax = plt.subplots(1, 2, figsize=(12, 4))
ax[0].plot(np.degrees(th), ref1.cp_surface(th), "k")
ax[0].set(xlabel=r"$\theta$ [deg]", ylabel=r"$C_p$ [-]", xlim=(0, 360), title=r"Surface: $C_p = 1-4\sin^2\theta$")
ax[0].grid(alpha=.3)
cs = ax[1].contourf(x, y, cpf, levels=np.linspace(-3, 1, 21), cmap="RdBu_r")
ax[1].contour(x, y, psi, levels=np.linspace(-1.5, 1.5, 25), colors="k", linewidths=.6)
ax[1].add_patch(plt.Circle((0, 0), A1, color="0.6"))
ax[1].set(aspect="equal", xlabel="x [m]", ylabel="y [m]", title=r"Streamlines and $C_p$ field")
fig.colorbar(cs, ax=ax[1], label=r"$C_p$ [-]")
plt.tight_layout(); plt.show()

# %% [markdown]
# ### 3. Try it
#
# **Radius.** $C_p$ on a circle of radius $r$ around the cylinder. Away from the body,
# $C_p = 2(a/r)^2\cos 2\theta - (a/r)^4$, so the disturbance dies off like $(a/r)^2$. That decay is
# why a uniform-velocity far-field at radius $R$ would add an error of order $(a/R)^2$ to the
# simulation (see the case set-up below).
#
# **Circulation.** Add a vortex, $\Phi \to \Phi - \dfrac{\Gamma}{2\pi}\theta$, with
# $g = \Gamma/(4\pi a U_\infty)$. The stagnation points slide down the wall to $\sin\theta_s = -g$,
# meet at the bottom for $g = 1$ and leave the wall for $g > 1$. Drag stays zero; lift is
# $C_L = 4\pi g$ (Kutta-Joukowski, exercise E3).

# %%
def p1_explore(r_over_a=1.0, g=0.0):
    th = np.linspace(0, 2*np.pi, 721)
    G = 4*np.pi*A1*U1*g                                     # circulation Gamma [m^2/s]
    def vel(x, y):                                          # doublet + stream + vortex (clockwise for G > 0)
        r2 = x**2 + y**2
        u, v = ref1.velocity(x, y, A1, U1)
        return u + G/(2*np.pi)*y/r2, v - G/(2*np.pi)*x/r2
    rr = r_over_a*A1
    u, v = vel(rr*np.cos(th), rr*np.sin(th))
    cp = 1 - (u**2 + v**2)/U1**2
    cd = -np.trapezoid(cp*np.cos(th), th)*r_over_a/2         # loads on the circle (only meaningful at r = a)
    cl = -np.trapezoid(cp*np.sin(th), th)*r_over_a/2

    fig, ax = plt.subplots(1, 2, figsize=(12, 3.8))
    ax[0].plot(np.degrees(th), ref1.cp_surface(th), "k:", label="surface, no circulation")
    ax[0].plot(np.degrees(th), cp, label=f"$r/a$ = {r_over_a:.2f}, $g$ = {g:.2f}")
    ax[0].set(xlim=(0, 360), ylim=(min(-3.2, cp.min() - .2), 1.2), xlabel=r"$\theta$ [deg]", ylabel=r"$C_p$ [-]")
    ax[0].legend(fontsize=8)
    x, y = np.meshgrid(np.linspace(-2, 2, 301), np.linspace(-1.5, 1.5, 226))
    r, t = np.hypot(x, y), np.arctan2(y, x)
    psi = U1*(r - A1**2/np.maximum(r, 1e-9))*np.sin(t) + G/(2*np.pi)*np.log(np.maximum(r, 1e-9)/A1)
    uu, vv = vel(x, y)
    cpf = np.where(r >= A1, 1 - (uu**2 + vv**2)/U1**2, np.nan)
    cs = ax[1].contourf(x, y, cpf, levels=np.linspace(-5, 1, 25), cmap="RdBu_r", extend="min")
    ax[1].contour(x, y, np.where(r >= A1, psi, np.nan), levels=np.linspace(-2, 2, 33), colors="k", linewidths=.5)
    ax[1].add_patch(plt.Circle((0, 0), A1, color="0.6"))
    ax[1].add_patch(plt.Circle((0, 0), rr, fill=False, ec="C0", lw=1.5))
    ax[1].set(aspect="equal", xlabel="x [m]", ylabel="y [m]", title=r"streamlines, $C_p$ field, sampling circle")
    fig.colorbar(cs, ax=ax[1], label=r"$C_p$ [-]")
    plt.tight_layout()
    print(f"r/a = {r_over_a:.2f}, g = {g:.2f}:  min Cp = {cp.min():.3f},  max |Cp| = {np.abs(cp).max():.3f}")
    if r_over_a == 1.0:
        print(f"surface loads: Cd = {cd:.2e} (exact 0),  Cl = {cl:.4f} (exact 4*pi*g = {4*np.pi*g:.4f})")

ui.panel(p1_explore, r_over_a=ui.slider(1.0, 20.0, 0.25, 1.0, "r/a"),
         g=ui.slider(0.0, 1.5, 0.05, 0.0, "circulation g = Γ/(4πaU)"));

# %% [markdown]
# ### 4. OpenFOAM case
#
# | Item | Choice |
# |---|---|
# | Solver | `potentialFoam -initialiseUBCs -writePhi -writep` (OpenFOAM ESI v2412) |
# | Domain | annulus $a \le r \le R$, $a = 0.5$ m, $R = 10$ m ($R/a = 20$), 1 cell deep, `empty` front/back |
# | Mesh | log-polar O-grid from `blockMesh` (4 blocks, arc edges): uniform in $\theta$, $r_k = a(R/a)^{k/n_r}$, $n_r = N_\theta/2$, so cells are near-square and orthogonal (max non-orthogonality about $10^{-6}$ deg) |
# | Meshes | $N_\theta$ = 64, 128, 256, 512 (2 048 to 131 072 cells), refinement ratio 2 |
# | Cylinder | `U`: `slip`; `Phi`: `zeroGradient` (no through-flow) |
# | Far-field | `U`: exact potential-flow velocity (`exprFixedValue`), so there is no $(a/R)^2$ truncation error; `Phi`: `zeroGradient` |
# | Initial `U` | zero inside, so the solver returns $\mathbf{u} = -\nabla\Phi_{OF}$ and $-\Phi_{OF}$ is the true potential |
# | Schemes | `Gauss linear corrected` Laplacian, linear interpolation; GAMG to $10^{-12}$ |
# | Time step | none (steady, single solve) |
#
# **How $C_p$ is measured.** On the wall, $\partial\Phi/\partial n = 0$, so the wall-adjacent cell value of $\Phi$ equals the wall value to $O(h^2)$. The surface speed is $u_\theta = (1/a)\,\partial\Phi/\partial\theta$ (central difference around the wall), and $C_p = 1 - u_\theta^2/U_\infty^2$. For comparison, two cruder options are also reported: the speed of the wall cell (sits at $r = a + h/2$, so first order) and the `-writep` pressure.
#
# The next cell re-runs the case only if OpenFOAM is found and `RUN_OPENFOAM = True` (setup cell); otherwise it loads the precomputed results from `results/p01/`.

# %%
env.maybe_run("p01")
conv1 = pd.read_csv(RES1 / "convergence.csv")
prof1 = {int(f.stem.split("N")[-1]): pd.read_csv(f) for f in sorted(RES1.glob("cp_N*.csv"))}
conv1[["N_theta", "cells", "h_over_a"]]

# %% [markdown]
# ### 5. Comparison with $C_p = 1 - 4\sin^2\theta$

# %%
th1 = np.linspace(0, 2*np.pi, 721)
Ns1 = sorted(prof1)
fig, ax = plt.subplots(1, 2, figsize=(12, 4))
ax[0].plot(np.degrees(th1), ref1.cp_surface(th1), "k", lw=1.5, label=r"exact")
for N, m in ((Ns1[0], "o"), (Ns1[-1], ".")):
    ax[0].plot(prof1[N].theta_deg, prof1[N].cp_phi, m, ms=3, label=f"potentialFoam, $N_\\theta$={N}")
d = prof1[Ns1[1]]
ax[0].plot(d.theta_deg, d.cp_p, "--", lw=1, label=f"potentialFoam -writep pressure, $N_\\theta$={Ns1[1]}")
ax[0].set(xlabel=r"$\theta$ [deg]", ylabel=r"$C_p$ [-]", xlim=(0, 360)); ax[0].legend(fontsize=8); ax[0].grid(alpha=.3)
for N in Ns1:
    ax[1].plot(prof1[N].theta_deg, prof1[N].cp_phi - prof1[N].cp_exact, label=f"$N_\\theta$={N}")
ax[1].set(xlabel=r"$\theta$ [deg]", ylabel=r"$C_p - C_{p,exact}$ [-]", xlim=(0, 360), title="error")
ax[1].legend(fontsize=8); ax[1].grid(alpha=.3)
plt.tight_layout(); plt.show()

tbl = conv1[["N_theta", "L2_cp_phi", "Linf_cp_phi", "L2_cp_u", "L2_cp_p", "L2_U"]].rename(columns={
    "N_theta": "N_theta [-]", "L2_cp_phi": "L2 Cp from Phi [-]", "Linf_cp_phi": "max Cp from Phi [-]",
    "L2_cp_u": "L2 Cp wall-cell U [-]", "L2_cp_p": "L2 Cp -writep [-]", "L2_U": "L2 |U-Uex| field [m/s]"})
ui.table(tbl, "{:.3e}", tbl.columns[1:])

# %% [markdown]
# On the finest mesh the surface $C_p$ matches to about $8\times10^{-6}$ ($L_2$) and $1.3\times10^{-5}$ (max), against a $C_p$ range of 4. The error is largest at the shoulders, where the velocity gradient along the wall is highest.
#
# The `-writep` pressure is not Bernoulli: `potentialFoam` solves a Poisson equation with a flow-direction filter to get an *approximate* pressure for initialising other solvers. Its minimum is about $-1.16$ instead of $-3$, and it does not converge to the exact $C_p$. Don't verify against it.

# %% [markdown]
# **Pick a mesh and a way of measuring $C_p$.** "from $\Phi$" is the method above; "wall-cell $U$"
# uses the speed of the cell next to the wall (it sits at $r = a + h/2$, so it is first order);
# "`-writep`" is the solver's approximate pressure. The right plot zooms in on the error.

# %%
P1_SRC = {"from Φ (Bernoulli)": "cp_phi", "wall-cell U": "cp_u", "-writep pressure": "cp_p"}

def p1_mesh(N=64, source="cp_phi", zoom_deg=0):
    d = prof1[N]
    e = d[source] - d.cp_exact
    fig, ax = plt.subplots(1, 2, figsize=(12, 3.8))
    th = np.linspace(0, 2*np.pi, 721)
    ax[0].plot(np.degrees(th), ref1.cp_surface(th), "k", lw=1.2, label="exact")
    ax[0].plot(d.theta_deg, d[source], ".", ms=4, label=f"potentialFoam, $N_\\theta$ = {N}")
    ax[0].set(xlim=(0, 360), xlabel=r"$\theta$ [deg]", ylabel=r"$C_p$ [-]"); ax[0].legend(fontsize=8)
    ax[1].plot(d.theta_deg, e, ".-", ms=3)
    lo, hi = (0, 360) if zoom_deg == 0 else (90 - zoom_deg, 90 + zoom_deg)
    ax[1].set(xlim=(lo, hi), xlabel=r"$\theta$ [deg]", ylabel=r"$C_p - C_{p,exact}$ [-]", title="error")
    plt.tight_layout()
    row = conv1.set_index("N_theta").loc[N]
    print(f"N_theta = {N}: L2 error = {row['L2_' + source]:.3e}, max error = {row['Linf_' + source]:.3e}, "
          f"Cd = {row['Cd_' + source]:.1e}")

ui.panel(p1_mesh, N=ui.choice(sorted(prof1), "mesh N_θ"),
         source=ui.choice(list(P1_SRC.items()), "C_p from"),
         zoom_deg=ui.slider(0, 60, 5, 0, "zoom ±deg around the shoulder (0 = all)", integer=True));

# %% [markdown]
# ### 6. Grid convergence

# %%
h = conv1.h_over_a.values
fig, ax = plt.subplots(figsize=(6, 4.5))
for col, sty, lab in [("L2_cp_phi", "o-", r"$C_p$ from $\Phi$, $L_2$"),
                      ("Linf_cp_phi", "s-", r"$C_p$ from $\Phi$, $L_\infty$"),
                      ("L2_cp_u", "^--", r"$C_p$ from wall-cell $U$, $L_2$"),
                      ("L2_U", "d-", r"field $|U-U_{ex}|$, $L_2$ [m/s]")]:
    ax.loglog(h, conv1[col], sty, label=lab)
for order, y0 in ((1, conv1.L2_cp_u[0]), (2, conv1.L2_cp_phi[0])):
    ax.loglog(h, y0*(h/h[0])**order, "k:", lw=.8)
    ax.annotate(f"slope {order}", (h[-1], y0*(h[-1]/h[0])**order), fontsize=8)
ax.set(xlabel=r"$h/a = 2\pi/N_\theta$ [-]", ylabel="error", title="Observed order"); ax.grid(True, which="both", alpha=.3); ax.legend(fontsize=8)
plt.show()

orders = conv1[["N_theta", "p_L2_cp_phi", "p_Linf_cp_phi", "p_L2_cp_u", "p_L2_U"]].rename(columns={
    "p_L2_cp_phi": "order L2 Cp(Phi)", "p_Linf_cp_phi": "order max Cp(Phi)",
    "p_L2_cp_u": "order L2 Cp(wall U)", "p_L2_U": "order L2 U field"})
ui.table(orders, "{:.3f}", orders.columns[1:])

# %% [markdown]
# Observed order $p = \log_2(e_{2h}/e_h)$. $C_p$ from the potential and the velocity field converge at second order ($p = 1.998$ to $2.000$ on the last pair), as expected for `Gauss linear corrected` on an orthogonal mesh. $C_p$ from the wall-cell speed converges at first order, because that speed is sampled at $r = a + h/2$ and $\partial u_\theta/\partial r = 2U_\infty\sin\theta/a \ne 0$ at the wall.

# %% [markdown]
# ### 7. Drag and lift: d'Alembert's paradox

# %%
loads = conv1[["N_theta", "Cd_cp_phi", "Cl_cp_phi", "Cd_cp_u", "Cd_cp_p", "Cd_exact_on_mesh"]].rename(columns={
    "Cd_cp_phi": "Cd from Cp(Phi) [-]", "Cl_cp_phi": "Cl from Cp(Phi) [-]",
    "Cd_cp_u": "Cd from Cp(wall U) [-]", "Cd_cp_p": "Cd from -writep [-]",
    "Cd_exact_on_mesh": "Cd of exact Cp on mesh [-]"})
ui.table(loads, "{:.2e}", loads.columns[1:])

# %% [markdown]
# $C_D$ and $C_L$ are about $10^{-12}$ on every mesh, which is round-off. That is d'Alembert's result: steady potential flow exerts no net force on the body.
#
# Be careful how much this proves. The $C_p$ from the wall-cell speed is off by up to 5% and the `-writep` pressure is badly wrong, yet both also give zero drag. The mesh and the solution are both symmetric fore-aft, so any symmetric pressure error cancels in the drag integral. The verification of the *flow* is the $C_p$ comparison and its second-order convergence; the zero drag is the physics that follows from it.

# %% [markdown]
# ### 8. Exercises
#
# **E1.** Show that $C_D = 0$ for *any* surface pressure with $C_p(\pi - \theta) = C_p(\theta)$. What symmetry does $C_L = 0$ need?
#
# <details><summary>Answer</summary>
#
# $C_D = -\tfrac12\int_0^{2\pi} C_p\cos\theta\,d\theta$. Substitute $\theta \to \pi-\theta$: $\cos$ changes sign and $C_p$ does not, so the integral equals minus itself and is zero. $C_L = -\tfrac12\int C_p\sin\theta\,d\theta$ vanishes if $C_p(-\theta) = C_p(\theta)$ (top-bottom symmetry), since $\sin$ is odd.
# </details>
#
# **E2.** Re-run the case with a *uniform* far-field velocity $(U_\infty, 0, 0)$ instead of the exact one, at $R/a = 20$ and $R/a = 40$. What happens to the error on fine meshes, and how does the floor scale with $R$?
#
# <details><summary>Answer</summary>
#
# The error stops decreasing at a floor set by the domain, not the mesh. The doublet's velocity at $R$ is about $U_\infty(a/R)^2$, so the floor scales like $(a/R)^2$: about $0.25\%$ in velocity (roughly $1\%$ in surface $C_p$) at $R/a = 20$, and four times smaller at $R/a = 40$. This is exactly what happened in this case before the far-field BC was fixed (see `error-log.md`).
# </details>
#
# **E3.** Add circulation: $\Phi \to \Phi - \dfrac{\Gamma}{2\pi}\theta$. Derive the new surface $C_p$ and show that $C_D$ is still 0 but $C_L = \Gamma/(a U_\infty)$ (Kutta-Joukowski, $L' = \rho U_\infty \Gamma$ per unit span with lift coefficient based on $D = 2a$).
#
# <details><summary>Answer</summary>
#
# On the wall $u_\theta = -2U_\infty\sin\theta - \Gamma/(2\pi a)$, so $C_p = 1 - \left(2\sin\theta + \dfrac{\Gamma}{2\pi a U_\infty}\right)^2$. The cross term $-\dfrac{2\Gamma}{\pi a U_\infty}\sin\theta$ is the only part that is odd in $\theta$; it is still even about $\theta \to \pi-\theta$, so $C_D = 0$. $C_L = -\tfrac12\int_0^{2\pi} C_p\sin\theta\,d\theta = \tfrac12\cdot\dfrac{2\Gamma}{\pi a U_\infty}\cdot\pi = \dfrac{\Gamma}{a U_\infty}$, i.e. $L' = \tfrac12\rho U_\infty^2(2a)\,C_L = \rho U_\infty\Gamma$.
# </details>

# %% [markdown]
# ### 9. Takeaways
#
# - **Matches:** surface $C_p$ from `potentialFoam` agrees with $1 - 4\sin^2\theta$ to $8\times10^{-6}$ ($L_2$) on the finest mesh, with observed order 2.00. Drag and lift are zero to round-off.
# - **Does not match:** the `-writep` pressure (an approximate, filtered field, not Bernoulli) and, at first order only, $C_p$ taken from the wall-cell velocity.
# - **Why:** the solver itself is second order, but the result is only as good as the boundary conditions and the post-processing. A truncated far-field or a sloppy wall evaluation can hide that.
