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
| 2026-12-20 | P15 | Fields written at t = 0.04, 0.14, 0.2, ... instead of every 0.05 s | `writeControl runTime` writes at the first step at or after each multiple of `writeInterval`; pick $\Delta t$ so it divides the interval exactly | check the time directories before comparing with an exact solution at a given $t$ |
| 2026-12-20 | P15 | (not a bug) $\tau_w$ from the wall-cell value, $\nu(U_w-u_1)/y_1$, converged at 2nd order, not the 1st order expected of a one-sided difference | at the wall $\partial_t u = 0$, so $\partial_{yy}u = 0$ and the first error term drops out | know why a result is more accurate than expected; it won't hold with a pressure gradient, since then $\mu\,\partial_{yy}u|_0 = dp/dx$ (e.g. P22 Falkner-Skan) |
