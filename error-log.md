# Error log

Mistakes, fixes and OpenFOAM pitfalls. Re-check old entries before each new case.

| Date | Problem | What went wrong | Fix | Lesson |
|---|---|---|---|---|
| 2026-12-19 | P1 | `exprFixedValue` with `expression` key: fatal "Entry 'valueExpr' not found" | key is `valueExpr` | v2412 BC keywords differ from the docs of other versions; check `foamInfo`/the source |
| 2026-12-19 | P1 | `$a`, `$Uinf` macros (from `#include`) inside a `#{ ... #}` expression segfaulted potentialFoam | write numbers in the expression | keep expression strings self-contained |
| 2026-12-19 | P1 | Default `potentialFoam` sets Phi = fixedValue wherever p is fixedValue, which overrode the far-field flux | supply `0/Phi` with zeroGradient on all walls (it is read if present) | always check the BCs a solver derives for you |
| 2026-12-19 | P1 | Cp error stuck at about 1.2% on every mesh (no convergence) | `potentialFoam -initialiseUBCs`: without it the far-field flux uses the `value` entry (uniform U), not the expression | if the error does not shrink with h, look for a modelling/BC error, not a mesh one |
| 2026-12-19 | P1 | Error floor about 1e-5 after that fix | `mag(pos())` includes z = 0.5 of the 2D slab face centres; use only x and y | in 2D, face centres are at mid-depth |
| 2026-12-19 | P1 | `potentialFoam -writep` gives min Cp about -1.16 instead of -3 and does not converge | it is a filtered, approximate Euler pressure meant for initialisation; get Cp from Bernoulli with the potential instead | read what a utility actually computes before verifying it |
| 2026-12-19 | P1 | Cp from the wall-cell velocity converges only at 1st order | that velocity sits at r = a + h/2 and d(u_theta)/dr is not 0 at the wall | evaluate wall quantities where the BC makes them accurate (here: Phi, zero normal gradient) |
| 2026-12-20 | P19 | `simpleFoam` on a 1D slab with one cell along a `cyclic` x converged only algebraically (U residual about 1e-3 after 300 iterations); SIMPLEC with U relaxation 1 crashed (FPE, divide by zero); plain SIMPLE without relaxation diverged | march `pimpleFoam` to the steady state with large implicit steps (dt = 5 s, U_x residual at round-off after about 120 steps) | for 1D fully developed flows, a few big Euler steps are cheaper and more robust than SIMPLE |
| 2026-12-20 | P19 | Making x `empty` (to avoid the 1-cell cyclic) silently dropped U_x from the solution | keep x `cyclic`; only a direction with motion can be `empty` if that velocity component is zero | OpenFOAM does not solve for components along empty directions |
| 2026-12-20 | P19 | `residualControl` on U never triggered: U_y = V is uniform, so its normalised residual stays O(0.1) | stop on endTime and check the U_x residual in the log | normalised residuals of a uniform field are meaningless |
| 2026-12-20 | P19 | Wall shear from a one-sided FD fit through the wall and two cells converged at 1st order (1.4% off on 256 cells) | use the solver's own wall flux nu u_P/(dy/2) (= `wallShearStress`): 6e-8, 2nd order | a conservative FV solution shifts near-wall cell values by O(dy^2); differencing them costs an order |
| 2026-12-20 | all | ipywidgets sliders are dead in the exported static HTML pages (no kernel) | interactive parts are plain-JS widgets (canvas plots) shown via `IPython.display.HTML`, so they work in Jupyter and in `docs/` | test every control of every page in headless Chrome before a PR |
