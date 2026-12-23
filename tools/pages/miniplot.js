/* miniplot: tiny dependency-free canvas line plots for the problem pages.
   plot(canvas, {xlabel, ylabel, title, xlog, ylog, xlim:[a,b], ylim:[a,b],
                 series:[{x:[], y:[], color, mode:'line'|'dots'|'both', dash:[], width, label, r}],
                 hlines:[y...], legendPos:'tr'|'tl'|'br'|'bl'})
   Returns {toPx, fromPx} so callers can draw extra marks. */
(function (g) {
  "use strict";
  const COLORS = ["#1f6feb", "#cf222e", "#1a7f37", "#bc4c00", "#8250df", "#57606a", "#bf3989"];
  function niceStep(span, n) {
    const raw = span / n, p = Math.pow(10, Math.floor(Math.log10(raw))), f = raw / p;
    return (f < 1.5 ? 1 : f < 3 ? 2 : f < 7 ? 5 : 10) * p;
  }
  function fmt(v) {
    if (v === 0) return "0";
    const a = Math.abs(v);
    if (a >= 1e4 || a < 1e-3) { const e = Math.floor(Math.log10(a)); const m = v / Math.pow(10, e);
      return (Math.abs(m - Math.round(m)) < 1e-9 ? Math.round(m) : m.toFixed(1)) + "e" + e; }
    return String(+v.toPrecision(6));
  }
  function ticks(lo, hi, log) {
    const out = [];
    if (log) {
      for (let e = Math.floor(Math.log10(lo)); e <= Math.ceil(Math.log10(hi)); e++) {
        const v = Math.pow(10, e); if (v >= lo * 0.999 && v <= hi * 1.001) out.push(v);
      }
      if (out.length < 2) { for (const m of [2, 5]) for (let e = Math.floor(Math.log10(lo)); e <= Math.ceil(Math.log10(hi)); e++) {
        const v = m * Math.pow(10, e); if (v >= lo && v <= hi) out.push(v); } out.sort((a, b) => a - b); }
      return out;
    }
    const s = niceStep(hi - lo, 5);
    for (let v = Math.ceil(lo / s - 1e-9) * s; v <= hi + s * 1e-9; v += s) out.push(Math.abs(v) < s * 1e-9 ? 0 : v);
    return out;
  }
  function range(series, key, log, lim) {
    if (lim) return lim.slice();
    let lo = Infinity, hi = -Infinity;
    for (const s of series) for (const v of s[key]) {
      if (!isFinite(v) || (log && v <= 0)) continue; lo = Math.min(lo, v); hi = Math.max(hi, v);
    }
    if (!isFinite(lo)) { lo = log ? 1 : 0; hi = log ? 10 : 1; }
    if (lo === hi) { const d = Math.abs(lo) || 1; lo -= 0.1 * d; hi += 0.1 * d; }
    if (log) { const a = Math.log10(lo), b = Math.log10(hi), p = 0.05 * (b - a);
      return [Math.pow(10, a - p), Math.pow(10, b + p)]; }
    const p = 0.05 * (hi - lo); return [lo - p, hi + p];
  }
  function plot(cv, o) {
    const dpr = window.devicePixelRatio || 1;
    const W = cv.clientWidth || cv.width, H = Math.round(W * (o.aspect || 0.62));
    cv.width = W * dpr; cv.height = H * dpr; cv.style.height = H + "px";
    const c = cv.getContext("2d"); c.setTransform(dpr, 0, 0, dpr, 0, 0); c.clearRect(0, 0, W, H);
    const series = (o.series || []).filter(s => s && s.x && s.x.length);
    const xr = range(series, "x", o.xlog, o.xlim), yr = range(series, "y", o.ylog, o.ylim);
    const L = 62, R = 12, T = o.title ? 26 : 10, B = 42;
    const tx = v => o.xlog ? Math.log10(v) : v, ty = v => o.ylog ? Math.log10(v) : v;
    const X = v => L + (tx(v) - tx(xr[0])) / (tx(xr[1]) - tx(xr[0])) * (W - L - R);
    const Y = v => H - B - (ty(v) - ty(yr[0])) / (ty(yr[1]) - ty(yr[0])) * (H - T - B);
    c.font = "12px system-ui, sans-serif"; c.strokeStyle = "#d0d7de"; c.fillStyle = "#59636e"; c.lineWidth = 1;
    for (const v of ticks(xr[0], xr[1], o.xlog)) { const x = X(v); c.beginPath(); c.moveTo(x, T); c.lineTo(x, H - B); c.stroke();
      c.textAlign = "center"; c.fillText(fmt(v), x, H - B + 15); }
    for (const v of ticks(yr[0], yr[1], o.ylog)) { const y = Y(v); c.beginPath(); c.moveTo(L, y); c.lineTo(W - R, y); c.stroke();
      c.textAlign = "right"; c.fillText(fmt(v), L - 5, y + 4); }
    c.strokeStyle = "#8c959f"; c.strokeRect(L, T, W - L - R, H - T - B);
    c.fillStyle = "#1f2328"; c.textAlign = "center";
    if (o.xlabel) c.fillText(o.xlabel, (L + W - R) / 2, H - 8);
    if (o.title) { c.font = "600 13px system-ui, sans-serif"; c.fillText(o.title, (L + W - R) / 2, 17); c.font = "12px system-ui, sans-serif"; }
    if (o.ylabel) { c.save(); c.translate(13, (T + H - B) / 2); c.rotate(-Math.PI / 2); c.fillText(o.ylabel, 0, 0); c.restore(); }
    c.save(); c.beginPath(); c.rect(L, T, W - L - R, H - T - B); c.clip();
    for (const yv of (o.hlines || [])) { c.strokeStyle = "#8c959f"; c.setLineDash([3, 3]); c.beginPath(); c.moveTo(L, Y(yv)); c.lineTo(W - R, Y(yv)); c.stroke(); c.setLineDash([]); }
    series.forEach((s, i) => {
      const col = s.color || COLORS[i % COLORS.length], mode = s.mode || "line";
      c.strokeStyle = col; c.fillStyle = col; c.lineWidth = s.width || 1.8; c.setLineDash(s.dash || []);
      const ok = k => isFinite(s.x[k]) && isFinite(s.y[k]) && (!o.xlog || s.x[k] > 0) && (!o.ylog || s.y[k] > 0);
      if (mode !== "dots") { c.beginPath(); let pen = false;
        for (let k = 0; k < s.x.length; k++) { if (!ok(k)) { pen = false; continue; }
          const x = X(s.x[k]), y = Y(s.y[k]); pen ? c.lineTo(x, y) : c.moveTo(x, y); pen = true; }
        c.stroke(); }
      c.setLineDash([]);
      if (mode !== "line") { const r = s.r || 2.6;
        for (let k = 0; k < s.x.length; k++) if (ok(k)) { c.beginPath(); c.arc(X(s.x[k]), Y(s.y[k]), r, 0, 2 * Math.PI); c.fill(); } }
    });
    c.restore();
    const lab = series.filter(s => s.label);
    if (lab.length) {
      c.font = "11.5px system-ui, sans-serif";
      const w = Math.max(...lab.map(s => c.measureText(s.label).width)) + 34, h = 16 * lab.length + 6;
      const pos = o.legendPos || "tr";
      const lx = pos[1] === "r" ? W - R - w - 6 : L + 6, ly = pos[0] === "t" ? T + 6 : H - B - h - 6;
      c.fillStyle = "rgba(255,255,255,0.88)"; c.fillRect(lx, ly, w, h); c.strokeStyle = "#d0d7de"; c.strokeRect(lx, ly, w, h);
      lab.forEach((s, k) => {
        const col = s.color || COLORS[series.indexOf(s) % COLORS.length], yy = ly + 13 + 16 * k;
        c.strokeStyle = col; c.fillStyle = col; c.lineWidth = s.width || 1.8; c.setLineDash(s.dash || []);
        if ((s.mode || "line") !== "dots") { c.beginPath(); c.moveTo(lx + 5, yy - 4); c.lineTo(lx + 25, yy - 4); c.stroke(); }
        c.setLineDash([]);
        if ((s.mode || "line") !== "line") { c.beginPath(); c.arc(lx + 15, yy - 4, 2.8, 0, 2 * Math.PI); c.fill(); }
        c.fillStyle = "#1f2328"; c.textAlign = "left"; c.fillText(s.label, lx + 30, yy);
      });
    }
    return { X, Y, xr, yr, ctx: c, W, H };
  }
  function linspace(a, b, n) { const o = new Array(n); for (let i = 0; i < n; i++) o[i] = a + (b - a) * i / (n - 1); return o; }
  function bindRange(id, outId, fmtFn, cb) {
    const el = document.getElementById(id), out = document.getElementById(outId);
    const f = () => { if (out) out.textContent = fmtFn ? fmtFn(+el.value) : el.value; cb(); };
    el.addEventListener("input", f); return f;
  }
  g.MP = { plot, linspace, fmt, COLORS, bindRange };
})(window);
