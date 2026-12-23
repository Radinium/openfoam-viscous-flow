# openfoam-viscous-flow

[![License: MIT](https://img.shields.io/badge/code-MIT-blue.svg)](LICENSE)
[![Docs: CC BY 4.0](https://img.shields.io/badge/notes-CC%20BY%204.0-lightgrey.svg)](LICENSE-docs)
![OpenFOAM v2412](https://img.shields.io/badge/OpenFOAM-ESI%20v2412-00599C)

Verifying OpenFOAM against textbook analytical solutions of viscous (and inviscid) flow, one problem at a time, with one automated pipeline. Each problem has an OpenFOAM case, a Python reference solution, a post-processing script, precomputed results and a section in one Jupyter notebook for students, `afd_problems.ipynb`.

**Open the notebook in your browser, sliders and all, no install:** [all problems (JupyterLite)](https://radinium.github.io/openfoam-viscous-flow/lab/index.html?path=afd_problems.ipynb) · [landing page](https://radinium.github.io/openfoam-viscous-flow/)

<p align="center">
  <img src="results/p01/cp_overlay.png" width="49%" alt="P1: OpenFOAM Cp on four grids against Cp = 1 - 4 sin^2(theta)"/>
  <img src="results/p01/convergence.png" width="49%" alt="P1: L2 error in Cp against grid size, observed order 2.00"/>
</p>

**OpenFOAM is optional.** The notebook runs from the precomputed data in `results/`. It re-runs a case only if OpenFOAM is found and you switch it on (`RUN_OPENFOAM = True` in its setup cell).

Pinned: **OpenFOAM ESI (OpenCFD) v2412**, Python packages in `requirements.txt`.

## Problems

| # | Problem | Solver | Reference | Status |
|---|---|---|---|---|
| P1 | Inviscid flow past a cylinder: $C_p$, d'Alembert ([notebook](https://radinium.github.io/openfoam-viscous-flow/lab/index.html?path=afd_problems.ipynb)) | `potentialFoam` | $C_p = 1 - 4\sin^2\theta$, $C_D = 0$ | done: $L_2(C_p) = 8.0\times10^{-6}$ on 512 cells around, order 2.00 |
| P2 | Material derivative, Eulerian vs Lagrangian ([notebook](https://radinium.github.io/openfoam-viscous-flow/lab/index.html?path=afd_problems.ipynb)) | none (browser only) | $\frac{D}{Dt} = \partial_t + \mathbf{u}\cdot\nabla$ | done: particle playground, finite-difference check |
| P3 | Kinematics: strain rate, vorticity, stresses, dissipation, stream function ([notebook](https://radinium.github.io/openfoam-viscous-flow/lab/index.html?path=afd_problems.ipynb)) | none (browser only) | $\nabla\mathbf{u} = S + \Omega$, $\Phi = 2\mu S_{ij}S_{ij}$, $\omega_z = -\nabla^2\psi$ | done: material-element tracker, finite-difference and material-line check |
| P4 | Continuity: missing velocity component, converging channel ([notebook](https://radinium.github.io/openfoam-viscous-flow/lab/index.html?path=afd_problems.ipynb)) | none (browser only) | $\nabla\cdot\mathbf{V} = 0$, $v = \frac{3Qh'}{4h}\eta(1-\eta^2)$ | done: element tracker, divergence, quadrature, flux and area check |
| P14 | Hiemenz plane stagnation-point flow ([page](https://radinium.github.io/openfoam-viscous-flow/p14_hiemenz.html)) | `simpleFoam` + `codedFixedValue` exact inflow/outflow | similarity ODE $f''' + ff'' - f'^2 + 1 = 0$, $f''(0) = 1.232588$, $\delta^* = 0.6479\sqrt{\nu/a}$ | done: $f'$ column error $1.5\times10^{-5}$ and wall shear $6\times10^{-5}$ on $160\times80$, order 2.0; $f''(0)$ from $\tau_w$ = 1.23251 |
| P16 | Heat transfer at a plane stagnation point ([page](https://radinium.github.io/openfoam-viscous-flow/p16_stagnation_heat.html)) | `simpleFoam` + `scalarTransport` (Pr 0.7, 1, 7) | $\theta'' + Pr\,f\theta' = 0$, $Nu_x = G(Pr)\,Re_x^{1/2}$, $G$ = 0.4959, 0.5705, 1.1784 | done: $G$ within $4\times10^{-5}$ on $160\times80$, order 2.04; $\theta$ $L_2$ error $1.1\times10^{-5}$, order 2.05 |
| P12 | Rotating concentric cylinders: viscometer, Taylor stability ([page](https://radinium.github.io/openfoam-viscous-flow/p12_couette_cylinders.html)) | `simpleFoam`; `pimpleFoam` (axisymmetric wedge) | $u_\theta = Ar + B/r$, $M = 4\pi\mu B$; linear stability $Re_c = 68.19$ ($r_1/r_2 = 0.5$) | done: $L_2(u_\theta) = 7.1\times10^{-5}$ m/s on 64 radial cells, order 2.02, torque to $1.4\times10^{-4}$; Taylor-vortex onset $Re_c = 68.23$ |
| P17 | Stokes' second problem: oscillating plate ([page](https://radinium.github.io/openfoam-viscous-flow/p17_stokes_second.html)) | `icoFoam` (1D slab, BDF2) | $u = U_0 e^{-ky}\cos(\omega t - ky)$, $k = \sqrt{\omega/2\nu}$; $\tau_w = \sqrt2\mu U_0 k\sin(\omega t - \pi/4)$ | done: $L_2(u) = 3.6\times10^{-6}$ m/s on 512 cells, order 1.99 in space+time; wall shear to $2.5\times10^{-5}$ of amplitude; start-up from rest vs exact transient |
| P5 | Film flow down an inclined plane (free surface) ([page](https://radinium.github.io/openfoam-viscous-flow/p05_inclined_film.html)) | `pimpleFoam` to steady state | $u = \frac{g\sin\beta}{\nu}(hy - y^2/2)$, $q = \frac{g\sin\beta\,h^3}{3\nu}$ | done: $L_\infty(u) = 1.5\times10^{-5}\,u_s$ on 128 cells, order 2.00; wall shear exact; start-up vs series |
| P18 | Asymptotic suction profile on a porous plate ([page](https://radinium.github.io/openfoam-viscous-flow/p18_asymptotic_suction.html)) | `simpleFoam` (1D cyclic slab) | $u/U = 1 - e^{-V_0 y/\nu}$, $\delta^* = \nu/V_0$, $H = 2$, $\tau_w = \rho U V_0$ | done: $L_2(u) = 1.4\times10^{-5}$ m/s on 256 cells, order 2.0; $\delta^*$, $\theta$ order 2; $\tau_w$ exact on every mesh (momentum conservation) |
| P19 | Flow between porous plates: injection, suction and $dp/dx$ ([page](https://radinium.github.io/openfoam-viscous-flow/p19_porous_channel.html)) | `pimpleFoam` to steady state | $V u' = K + \nu u''$, exponential + linear profile | done: $L_2(u) = 4.7\times10^{-5}\,u_0$ on 256 cells, order 2.00; wall shear to $6\times10^{-8}$ |
| P33 | Power-law fluid between plates: Poiseuille and Couette, $n$ = 0.5, 1, 1.5 ([page](https://radinium.github.io/openfoam-viscous-flow/p33_power_law.html)) | `pimpleFoam` + `powerLaw` to steady state | $u = \frac{n}{n+1}(K/k)^{1/n}[h^{(n+1)/n}-\|y\|^{(n+1)/n}]$; Couette linear | done: $L_2$ order 2.0 ($n$ = 1, 1.5), Couette exact to $10^{-13}$; $n = 0.5$ limited to 64 cells (lagged-viscosity time-step limit) |
| P20 | Prandtl scaling, boundary-layer equations and where they fail ([page](https://radinium.github.io/openfoam-viscous-flow/p20_boundary_layer_scaling.html)) | `simpleFoam` (laminar flat plate) | Blasius $C_f = 0.664/\sqrt{Re_x}$; $C_D = 1.328\,Re_L^{-1/2} + 2.66\,Re_L^{-7/8}$ | done: $C_D$ within 0.35% at $Re_L = 10^4$ (3 grids), BL marching solver, leading/trailing-edge and low-$Re$ failure shown |
| P24 | Plate drag from a given velocity profile ([interactive page](https://radinium.github.io/openfoam-viscous-flow/p24_plate_drag.html)) | reuses P20 `simpleFoam` flat plate | control volume $D = \rho U^2 b\,\theta(L)$; no-top-flux error $= 1 + H$ | done: CV identities checked, measured-profile demo, OpenFOAM box balance within about 1% of shear drag (pressure on the box is 31% at $Re_L = 10^4$), $\rho U_e^2\theta$ at TE 10% low |
| P23 | von Kármán momentum integral with assumed profiles ([interactive page](https://radinium.github.io/openfoam-viscous-flow/p23_momentum_integral.html)) | reuses P20 `simpleFoam` flat plate | $\tau_w/\rho = d(U_e^2\theta)/dx + U_e U_e'\delta^*$; linear/parabolic/cubic/sine/quartic profiles vs Blasius | done: closed forms checked, OpenFOAM $\theta$ within 2% of Blasius, momentum balance within 2.3% mid-plate, fails (49%) near the trailing edge |
| P25 | Pohlhausen profile, $\Lambda$, separation at $\Lambda = -12$ ([interactive page](https://radinium.github.io/openfoam-viscous-flow/p25_pohlhausen.html)) | none (browser only) | quartic profile + Holstein-Bohlen $U\,dZ/dx = F(K)$ | done: profile and $K(\Lambda)$ checks, Howarth separation 0.157 (Thwaites 0.123, exact 0.120) |
| P27 | Laminar free shear layer between two streams ([page](https://radinium.github.io/openfoam-viscous-flow/p27_shear_layer.html)) | `simpleFoam` | $f''' + \tfrac12 ff'' = 0$, $f'(\pm\infty) = 1, \lambda$ | done: profiles collapse in $\eta$; $\delta_\omega$ within 0.8 to 1.4% of $4.09\sqrt{\nu x/U_1}$; mesh error 2nd order, 100x smaller |
| P7 | PDE classification: elliptic, parabolic, hyperbolic ([interactive page](https://radinium.github.io/openfoam-viscous-flow/p07_pde_classification.html)) | none (browser only) | $B^2 - 4AC$; wavy wall $(1-M^2)\phi_{xx} + \phi_{yy} = 0$ | done: SOR and leapfrog vs exact (order 2.0), Hadamard blow-up, FTCS stability check |
| P15 | Stokes' first problem: suddenly moved plate ([page](https://radinium.github.io/openfoam-viscous-flow/p15_stokes_first.html)) | `icoFoam` | $u/U_w = \mathrm{erfc}\big(y/2\sqrt{\nu t}\big)$, $\tau_w = \mu U_w/\sqrt{\pi\nu t}$ | done: $L_2(u) = 8.5\times10^{-7}$ m/s on 400 cells, order 2.00 in space and time |
| P13 | Hagen-Poiseuille pipe flow: $Q \propto R^4$, $f = 64/Re$, start-up ([interactive page](https://radinium.github.io/openfoam-viscous-flow/p13_hagen_poiseuille.html)) | `pimpleFoam`, axisymmetric wedge | $u = u_{max}(1-r^2/R^2)$, Szymanski series | done: order 2.000, wall shear and $\Phi = GQ$ exact |
| P9 | Stokes flow past a sphere: drag $6\pi\mu aU$, pressure/friction split ([interactive page](https://radinium.github.io/openfoam-viscous-flow/p09_stokes_sphere.html)) | `simpleFoam`, axisymmetric wedge | Stokes (1851): $\psi$, $p$, $C_D = 24/Re$ | done: drag error 0.065% on $128^2$ cells, order 2 |
| P10 | Couette-Poiseuille flow, pressure parameter $P$ ([interactive page](https://radinium.github.io/openfoam-viscous-flow/p10_couette_poiseuille.html)) | `pimpleFoam` to steady state | $u/U_w = \eta + P\,\eta(1-\eta)$ | done: 7 values of $P$, order 2.000, $P=0$ exact, wall shear exact |
| P11 | Couette flow with viscous heating ([page](https://radinium.github.io/openfoam-viscous-flow/p11_couette_heating.html)) | `icoFoam` + `laplacianFoam` with a coded dissipation source | $\theta = \eta + \tfrac{Br}{2}\eta(1-\eta)$ | done: $L_2(T) = 7.6\times10^{-6}$ K on 256 uniform cells at $Br = 4$, order 2.00; wall heat flux exact |
| P8 | Vorticity transport and stream function: plane Poiseuille, developing channel ([page](https://radinium.github.io/openfoam-viscous-flow/p08_channel_vorticity.html)) | `simpleFoam` | $\omega_z = 12U_0y/D^2$, $\psi$, $dp/dx = -12\mu U_0/D^2$ | done: $u$, $\omega_z$, $\psi$, $dp/dx$ order 2.0 ($L_2(u) = 1.6\times10^{-4}\,U_0$ on 80 cells); entrance length 1.22 $D_h$ (Chen 1.21) |
| P6 | Dimensionless numbers and compressibility ([interactive page](https://radinium.github.io/openfoam-viscous-flow/p06_dimensionless_numbers.html)) | none (browser only) | $\frac{\Delta\rho}{\rho} \approx \frac{Ma^2}{2}$, $Br = Pr\,Ec$ | done: group calculator for 5 fluids, Pi-theorem rank check, isentropic series check |
| P28 | Reynolds averaging: Reynolds stress, closure, TKE ([interactive page](https://radinium.github.io/openfoam-viscous-flow/p28_reynolds_averaging.html)) | none (browser only) | $\overline{uv} = \bar u\bar v + \overline{u'v'}$, $\tau = \tau_w(1 - y/h)$ | done: synthetic-signal averaging checks, realizability, mixing-length channel (log law $B = 5.26$) |
| P21 | Blasius flat plate: $\delta^*$, $\theta$, $C_f$, $C_D$ ([page](https://radinium.github.io/openfoam-viscous-flow/p21_blasius.html)) | `simpleFoam` (laminar), slip section ahead of the plate | $2f''' + ff'' = 0$; $C_D = 1.328 Re_L^{-1/2}$ (+ trailing edge $2.660 Re_L^{-7/8}$) | done at $Re_L = 10^5$: profile to $7\times10^{-4}U_e$, $\delta^*$, $\theta$, $C_f$ within 0.2% (order 2.1); $C_D$ 2.5% above Blasius, 0.17% from Blasius + trailing edge |
| P39 | Shear pump and lubrication: plane slider bearing ([page](https://radinium.github.io/openfoam-viscous-flow/p39_slider_bearing.html)) | `simpleFoam` (laminar, $Re^* = 4\times10^{-5}$) | Reynolds equation: $p(x)$, $W$, $F$, $x_{cp}$; max load at $k = 2.19$ | done: load $-0.029\%$, drag $-0.003\%$ on 800x80, order 2.0 |
| P22 | Falkner-Skan wedge flows, $\beta = 0.5, 0, -0.1, -0.15$ ([page](https://radinium.github.io/openfoam-viscous-flow/p22_falkner_skan.html)) | `simpleFoam` (laminar), Falkner-Skan inlet + corner-flow top | $f''' + ff'' + \beta(1-f'^2) = 0$, $U_e = Kx^m$ | done: $C_f$ within 0.03-0.44% (mean, 200 cells along), profiles to $1.2\times10^{-3}U_e$; $\beta=-0.1$ grid study order 1.84 |
| P41 | Thermal boundary layer on an isothermal flat plate, Pohlhausen ([page](https://radinium.github.io/openfoam-viscous-flow/p41_thermal_bl.html)) | `simpleFoam` + 2 `scalarTransport` | $Nu_x/\sqrt{Re_x} = -\theta'(0)$: 0.2927 (Pr 0.7), 0.6459 (Pr 7) | done: $Nu$ within 0.03% (Pr 0.7) and 0.11% (Pr 7), order 1.86-1.98 |
| P32 | Non-circular duct: Poisson equation, equilateral triangle ([page](https://radinium.github.io/openfoam-viscous-flow/p32_triangle_duct.html)) | `laplacianFoam` (steady, source term) | $u = G d_1 d_2 d_3/(\mu h)$, $Q = \sqrt3 G a^4/320\mu$, $f Re = 160/3$ | done: $L_2(u) = 1.5\times10^{-5}\,u_{max}$ on 49k cells, order 2.02; $f Re = 53.331$; Gauss-linear gradient only 1st order at the irregular centre node |
| P35 | Laminar plane jet and far wake (similarity) ([interactive page](https://radinium.github.io/openfoam-viscous-flow/p35_jet_wake.html)) | `simpleFoam` | jet: $u_c \propto x^{-1/3}$, width $\propto x^{2/3}$, $\int u^2 dy$ fixed; wake: defect $\propto x^{-1/2}$ | done: jet exponents hmBc0.3331$ / /bin/bash.6670$ (exact hmBc1/3$, /3$), profiles within \times10^{-4}u_c$; wake hmBc0.506$ / /bin/bash.501$, 2% gap to linear theory that scales with the defect; mesh order 2.0-2.4 |
| P31 | Axial annular Couette flow: rod pulled through a tube ([page](https://radinium.github.io/openfoam-viscous-flow/p31_annular_couette.html)) | `pimpleFoam` (axisymmetric wedge) | $u = U\ln(r/R)/\ln k$, closed-tube $Q = 0$ variant | done: $L_2(u) = 1.6\times10^{-6}\,U$ on 256 cells, order 2.00; rod force 2nd order via face balance (wall gradient only 1st) |
| P37 | Belt drag-out: film carried up by a moving belt ([interactive page](https://radinium.github.io/openfoam-viscous-flow/p37_belt_dragout.html)) | `simpleFoam` + gravity fvOption | $u = V - \frac{g}{\nu}(hx - \frac{x^2}{2})$, $Q = Vh - \frac{gh^3}{3\nu}$, max at $h^* = \sqrt{\nu V/g}$ | done: max $|u - u_{ex}| = 7.6\times10^{-7}$ m/s on 128 cells, order 2.00; $Q(h)$ at 6 thicknesses; wall shear $= -\rho g h$ to round-off |
| P40 | Momentum integral with wall suction and blowing ([interactive page](https://radinium.github.io/openfoam-viscous-flow/p40_momentum_integral_transpiration.html)) | none (Keller-box BL solver in `ref/`) | $\frac{d\theta}{dx} = \frac{C_f}{2} + \frac{v_w}{U}$, asymptotic suction $C_f = 2V/U$ | done: closed form for 4 profiles vs exact; parabola $C_f$ $-9.9\%$ (suction), $+119\%$ (blowing), misses blow-off at $X \approx 0.69$ |
| P36 | Rotating disk (von Karman) ([interactive page](https://radinium.github.io/openfoam-viscous-flow/p36_rotating_disk.html)) | `simpleFoam`, axisymmetric wedge | $F'(0) = 0.5102$, $G'(0) = -0.6159$, $H(\infty) = -0.8845$ | done: swirl $L_2$ error $9\times10^{-6}\,\Omega R$ at $n_r=64$ (order 2.0; floor of a few $10^{-6}$ at 128); $F^\prime(0)$ 0.5102 after Richardson, $G^\prime(0)$ $-0.6159$, $H$ at top $-0.8840$; torque within 0.004% |
| P38 | Radial flow from a porous cylinder, with and without swirl ([interactive page](https://radinium.github.io/openfoam-viscous-flow/p38_porous_cylinder.html)) | `simpleFoam` | $v_r = Q/r$, $v_\theta = A/r + Br^{1+Re}$, $\omega_z = 0$ without swirl | done: velocities order 2.0 (3 configs, 4 meshes up to 65k cells); pressure order 1.9 in the interior; radial-flow vorticity $<10^{-9}$ s$^{-1}$; inner-wall shear 1.0-1.5% (fit, 1st order), 0.07% after Richardson |

## Quick start

```bash
# without Docker, notebook only (uses results/)
pip install -r requirements.txt
python tools/build_notebook.py      # assembles afd_problems.ipynb from notebook_src/
jupyter lab afd_problems.ipynb

# with Docker (OpenFOAM + Jupyter)
make docker
make lab                 # open http://localhost:8888, then afd_problems.ipynb

# with OpenFOAM v2412 sourced
make p01                 # run the grid study and post-process
make p01-post            # post-process existing runs only
make p19                 # P19 porous channel (same pattern for every problem)
make p15                 # P15 Stokes' first problem (same pattern for every problem)
make p11                 # P11 Couette heating (needs a non-root user: coded fvOption)
```

## Layout

```
Dockerfile          OpenFOAM v2412 + Jupyter
requirements.txt    pinned Python packages
Makefile            make all / make <problem>
error-log.md        mistakes, fixes, OpenFOAM pitfalls
notebook_src/       one source file per problem section -> afd_problems.ipynb (see CONTRIBUTING.md)
afd/                helpers shared by the sections (paths, optional OpenFOAM re-runs, widgets, numerics)
notebooks/          older per-problem notebooks, until their problem moves into notebook_src/
cases/<problem>/    OpenFOAM case: 0.orig, constant, system, Allrun, Allclean
ref/                Python reference solutions
post/               post-processing (ofio.py: dependency-free ASCII OpenFOAM reader)
results/<problem>/  precomputed CSVs, plots, summary.json
docs/               older stand-alone HTML pages, published next to the notebook until folded in
tools/              build_notebook.py, build_lite.sh (browser version), check_lite.py (drives every control headless);
                    export_html.py, check_html.py, miniplot.js (older stand-alone pages)
.github/workflows/  notebook.yml: build, run, check and publish to GitHub Pages
```

## Per-problem workflow

1. Equations, assumptions, BCs and the reference solution (`ref/`).
2. OpenFOAM case (`cases/`).
3. Post-processing: overlay on the reference, error norms (`post/`).
4. Grid study: 3+ meshes, observed order.
5. Notebook section (`notebook_src/pNN_*.py`): notes, reference, case, comparison, convergence, interactive plots, exercises. How to add one: [CONTRIBUTING.md](CONTRIBUTING.md).

## License

Code (cases, scripts, Makefile, Dockerfile) is under the [MIT License](LICENSE). Notes, notebooks text, figures and the pages in `docs/` are under [CC BY 4.0](LICENSE-docs).

## Disclaimer

This offering is not approved or endorsed by OpenCFD Limited, producer and distributor of the OpenFOAM software via www.openfoam.com, and owner of the OPENFOAM® and OpenCFD® trade marks.
