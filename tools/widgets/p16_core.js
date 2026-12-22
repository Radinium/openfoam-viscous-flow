  // Hiemenz f by RK4 from f''(0), then theta(eta; Pr) = 1 - int g / int_0^inf g, g = exp(-Pr int f)
  const FPP0 = 1.2325876568203682, BETA = 0.6479004743896875, h = 0.005, EMAX = 60, n = Math.round(EMAX / h);
  const E = new Float64Array(n + 1), F = new Float64Array(n + 1), FP = new Float64Array(n + 1);
  (function () {
    let y = [0, 0, FPP0];
    const rhs = s => [s[1], s[2], -s[0] * s[2] - 1 + s[1] * s[1]];
    const add = (a, b, c) => a.map((v, i) => v + c * b[i]);
    for (let k = 0; k <= n; k++) {
      const e = k * h; E[k] = e;
      if (e <= 8) { F[k] = y[0]; FP[k] = y[1];
        const k1 = rhs(y), k2 = rhs(add(y, k1, h / 2)), k3 = rhs(add(y, k2, h / 2)), k4 = rhs(add(y, k3, h));
        y = y.map((v, i) => v + h / 6 * (k1[i] + 2 * k2[i] + 2 * k3[i] + k4[i])); }
      else { F[k] = e - BETA; FP[k] = 1; }
    }
  })();
  function thetaTable(Pr) {
    const th = new Float64Array(n + 1); let If = 0, I = 0, gPrev = 1; th[0] = 0;
    for (let k = 1; k <= n; k++) { If += 0.5 * h * (F[k - 1] + F[k]); const g = Math.exp(-Pr * If); I += 0.5 * h * (gPrev + g); gPrev = g; th[k] = I; }
    for (let k = 0; k <= n; k++) th[k] = 1 - th[k] / I;
    return {th, G: 1 / I};
  }
  const at = (T, e) => { if (e >= EMAX) return T[n]; const k = Math.min(Math.floor(e / h), n - 1), t = e / h - k; return T[k] + t * (T[k + 1] - T[k]); };
