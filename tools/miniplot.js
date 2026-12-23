/* miniplot.js: tiny dependency-free canvas plotter for the docs pages (MIT).
   plot(canvas, {xlabel, ylabel, xlim, ylim, logx, logy, series:[{x, y, color, mode:'line'|'dots', label, dash, width}]}) */
(function (g) {
  "use strict";
  const COLORS = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b"];
  function nice(lo, hi, n) {
    const span = hi - lo || 1, raw = span / n, mag = Math.pow(10, Math.floor(Math.log10(raw)));
    const step = [1, 2, 2.5, 5, 10].map(m => m * mag).find(s => span / s <= n) || 10 * mag;
    const t = []; for (let v = Math.ceil(lo / step - 1e-9) * step; v <= hi + 1e-9 * span; v += step) t.push(+v.toPrecision(12));
    return t;
  }
  function fmt(v) {
    if (v === 0) return "0";
    const a = Math.abs(v);
    return (a >= 1e4 || a < 1e-3) ? v.toExponential(0).replace("e+", "e") : String(+v.toPrecision(4));
  }
  function plot(cv, o) {
    const dpr = g.devicePixelRatio || 1, W = cv.clientWidth || cv.width, H = cv.clientHeight || cv.height;
    cv.width = W * dpr; cv.height = H * dpr;
    const c = cv.getContext("2d"); c.setTransform(dpr, 0, 0, dpr, 0, 0); c.clearRect(0, 0, W, H);
    const L = 62, R = 12, T = 12, B = 44, pw = W - L - R, ph = H - T - B;
    const all = (k) => o.series.flatMap(s => Array.from(s[k]).filter(v => isFinite(v) && (!(k === "x" ? o.logx : o.logy) || v > 0)));
    let [x0, x1] = o.xlim || [Math.min(...all("x")), Math.max(...all("x"))];
    let [y0, y1] = o.ylim || [Math.min(...all("y")), Math.max(...all("y"))];
    const pad = (lo, hi, fixed, log) => {          // widen a flat range; 3% margin when autoscaled
      if (lo === hi) { const d = Math.abs(lo) * 0.1 || 1; return log ? [lo / 2, hi * 2] : [lo - d, hi + d]; }
      if (fixed || log) return [lo, hi];
      const m = 0.03 * (hi - lo); return [lo - m, hi + m];
    };
    [x0, x1] = pad(x0, x1, !!o.xlim, o.logx); [y0, y1] = pad(y0, y1, !!o.ylim, o.logy);
    const tx = o.logx ? Math.log10 : (v => v), ty = o.logy ? Math.log10 : (v => v);
    const X = v => L + (tx(v) - tx(x0)) / (tx(x1) - tx(x0)) * pw;
    const Y = v => T + ph - (ty(v) - ty(y0)) / (ty(y1) - ty(y0)) * ph;
    c.font = "12px system-ui, sans-serif"; c.strokeStyle = "#ddd"; c.fillStyle = "#333"; c.lineWidth = 1;
    const ticks = (lo, hi, log) => log ? (() => { const t = []; for (let e = Math.ceil(Math.log10(lo) - 1e-9); e <= Math.log10(hi) + 1e-9; e++) t.push(Math.pow(10, e)); return t; })() : nice(lo, hi, 6);
    c.textAlign = "center"; c.textBaseline = "top";
    for (const v of ticks(x0, x1, o.logx)) { const p = X(v); c.beginPath(); c.moveTo(p, T); c.lineTo(p, T + ph); c.stroke(); c.fillText(o.logx ? "1e" + Math.round(Math.log10(v)) : fmt(v), p, T + ph + 4); }
    c.textAlign = "right"; c.textBaseline = "middle";
    for (const v of ticks(y0, y1, o.logy)) { const p = Y(v); c.beginPath(); c.moveTo(L, p); c.lineTo(L + pw, p); c.stroke(); c.fillText(o.logy ? "1e" + Math.round(Math.log10(v)) : fmt(v), L - 4, p); }
    c.strokeStyle = "#333"; c.strokeRect(L, T, pw, ph);
    c.textAlign = "center"; c.textBaseline = "bottom"; c.fillText(o.xlabel || "", L + pw / 2, H - 2);
    c.save(); c.translate(12, T + ph / 2); c.rotate(-Math.PI / 2); c.textBaseline = "top"; c.fillText(o.ylabel || "", 0, -6); c.restore();
    c.save(); c.beginPath(); c.rect(L, T, pw, ph); c.clip();
    o.series.forEach((s, i) => {
      const col = s.color || COLORS[i % COLORS.length]; c.strokeStyle = col; c.fillStyle = col; c.lineWidth = s.width || 1.8;
      c.setLineDash(s.dash || []);
      if (s.mode === "dots") {
        for (let k = 0; k < s.x.length; k++) { if (!isFinite(s.y[k])) continue; c.beginPath(); c.arc(X(s.x[k]), Y(s.y[k]), s.r || 2.6, 0, 7); s.hollow ? c.stroke() : c.fill(); }
      } else {
        c.beginPath(); let pen = false;
        for (let k = 0; k < s.x.length; k++) {
          const ok = isFinite(s.y[k]) && (!o.logy || s.y[k] > 0);
          if (!ok) { pen = false; continue; }
          pen ? c.lineTo(X(s.x[k]), Y(s.y[k])) : c.moveTo(X(s.x[k]), Y(s.y[k])); pen = true;
        }
        c.stroke();
      }
    });
    c.restore(); c.setLineDash([]);
    const lab = o.series.filter(s => s.label);
    if (lab.length) {
      c.textAlign = "left"; c.textBaseline = "middle";
      const lw = Math.max(...lab.map(s => c.measureText(s.label).width)) + 34;
      const lx = o.legend === "left" ? L + 8 : L + pw - lw - 8, ly = T + 8;
      c.fillStyle = "rgba(255,255,255,.85)"; c.fillRect(lx, ly, lw, lab.length * 17 + 6);
      lab.forEach((s, j) => {
        const col = s.color || COLORS[o.series.indexOf(s) % COLORS.length], yy = ly + 12 + 17 * j;
        c.strokeStyle = col; c.fillStyle = col; c.setLineDash(s.dash || []);
        if (s.mode === "dots") { c.beginPath(); c.arc(lx + 14, yy, 3, 0, 7); s.hollow ? c.stroke() : c.fill(); }
        else { c.beginPath(); c.moveTo(lx + 4, yy); c.lineTo(lx + 24, yy); c.stroke(); }
        c.setLineDash([]); c.fillStyle = "#222"; c.fillText(s.label, lx + 30, yy);
      });
    }
  }
  /* erfc to ~1e-14: Taylor series of erf for |x| < 3, Lentz continued fraction beyond */
  function erfc(x) {
    if (x < 0) return 2 - erfc(-x);
    if (x < 3) {
      let term = x, sum = x, n = 0;
      while (Math.abs(term) > 1e-17 * Math.abs(sum)) { n++; term *= -x * x / n; sum += term / (2 * n + 1); }
      return 1 - 2 / Math.sqrt(Math.PI) * sum;
    }
    // erfc(x) = exp(-x^2)/sqrt(pi) * 1/(x + 1/2/(x + 1/(x + 3/2/(x + ...))))
    let f = x, C = x, Dd = 0;
    for (let k = 1; k < 200; k++) {
      const a = k / 2; Dd = x + a * Dd; Dd = 1 / Dd; C = x + a / C; const d = C * Dd; f *= d;
      if (Math.abs(d - 1) < 1e-16) break;
    }
    return Math.exp(-x * x) / Math.sqrt(Math.PI) / f;
  }
  function linspace(a, b, n) { return Array.from({ length: n }, (_, i) => a + (b - a) * i / (n - 1)); }
  g.miniplot = { plot, erfc, linspace };
})(window);
