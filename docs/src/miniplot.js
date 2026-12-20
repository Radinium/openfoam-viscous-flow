/* miniplot.js: tiny dependency-free canvas plotting for the problem pages.
   MP.plot(canvas, {series, xlabel, ylabel, title, logx, logy, xlim, ylim, legend})
   series item: {x:[], y:[], color, label, mode:'line'|'dots'|'both', dash:[], width, r}
   MP.field(canvas, {nx, ny, data (row-major, ny rows), extent:[x0,x1,y0,y1], vmin, vmax,
                     cmap:'div'|'seq', mask(x,y)->bool, overlay(ctx, X, Y)})
   MP.colors: palette. All drawing is redone on every call (cheap). */
(function () {
  const MP = {};
  MP.colors = ['#1f6feb', '#cf222e', '#1a7f37', '#bc4c00', '#8250df', '#0a7f8f', '#6e7781'];

  function setup(canvas) {
    const dpr = window.devicePixelRatio || 1;
    const w = canvas.clientWidth || canvas.width, h = canvas.clientHeight || canvas.height;
    if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
      canvas.width = Math.round(w * dpr); canvas.height = Math.round(h * dpr);
    }
    const ctx = canvas.getContext('2d');
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);
    return { ctx, w, h };
  }

  function niceStep(span, n) {
    const raw = span / Math.max(n, 1), p = Math.pow(10, Math.floor(Math.log10(raw)));
    const f = raw / p;
    return (f < 1.5 ? 1 : f < 3 ? 2 : f < 7 ? 5 : 10) * p;
  }
  function fmt(v, step) {
    if (v === 0) return '0';
    const a = Math.abs(v);
    if (a >= 1e4 || a < 1e-3) return v.toExponential(0).replace('e+', 'e');
    const d = Math.max(0, -Math.floor(Math.log10(step) + 1e-9));
    return v.toFixed(Math.min(d, 6));
  }
  function supTxt(e) {
    const m = { '-': '\u207b', '0': '\u2070', '1': '\u00b9', '2': '\u00b2', '3': '\u00b3', '4': '\u2074',
                '5': '\u2075', '6': '\u2076', '7': '\u2077', '8': '\u2078', '9': '\u2079' };
    return '10' + String(e).split('').map(c => m[c]).join('');
  }

  MP.plot = function (canvas, o) {
    const { ctx, w, h } = setup(canvas);
    const L = 62, R = 12, T = o.title ? 26 : 12, B = 44;
    const pw = w - L - R, ph = h - T - B;
    const tx = o.logx ? Math.log10 : (v => v), ty = o.logy ? Math.log10 : (v => v);
    let xs = [], ys = [];
    for (const s of o.series) for (let i = 0; i < s.x.length; i++) {
      const X = s.x[i], Y = s.y[i];
      if (!isFinite(X) || !isFinite(Y) || (o.logx && X <= 0) || (o.logy && Y <= 0)) continue;
      xs.push(tx(X)); ys.push(ty(Y));
    }
    let [x0, x1] = o.xlim ? o.xlim.map(tx) : [Math.min(...xs), Math.max(...xs)];
    let [y0, y1] = o.ylim ? o.ylim.map(ty) : [Math.min(...ys), Math.max(...ys)];
    if (!(x1 > x0)) { x0 -= 0.5; x1 += 0.5; }
    if (!(y1 > y0)) { const d = Math.abs(y0) * 0.1 || 0.5; y0 -= d; y1 += d; }
    if (!o.ylim) { const d = (y1 - y0) * 0.05; y0 -= d; y1 += d; }
    if (!o.xlim && o.padx) { const d = (x1 - x0) * 0.04; x0 -= d; x1 += d; }
    const X = v => L + (tx(v) - x0) / (x1 - x0) * pw;
    const Y = v => T + (1 - (ty(v) - y0) / (y1 - y0)) * ph;

    ctx.font = '12px system-ui, sans-serif'; ctx.fillStyle = '#59636e'; ctx.strokeStyle = '#eaeef2'; ctx.lineWidth = 1;
    // grid + ticks
    function ticks(a0, a1, log, n) {
      const out = [];
      if (log) {
        for (let e = Math.ceil(a0 - 1e-9); e <= Math.floor(a1 + 1e-9); e++) out.push({ v: e, lab: supTxt(e) });
        if (out.length < 2) { const s = niceStep(Math.pow(10, a1) - Math.pow(10, a0), n);
          out.length = 0; for (let v = Math.ceil(Math.pow(10, a0) / s) * s; v <= Math.pow(10, a1); v += s) out.push({ v: Math.log10(v), lab: fmt(v, s) }); }
      } else {
        const s = niceStep(a1 - a0, n);
        for (let v = Math.ceil(a0 / s - 1e-9) * s; v <= a1 + 1e-9 * s; v += s) out.push({ v, lab: fmt(Math.abs(v) < s * 1e-9 ? 0 : v, s) });
      }
      return out;
    }
    ctx.textAlign = 'center'; ctx.textBaseline = 'top';
    for (const t of ticks(x0, x1, o.logx, Math.max(3, pw / 80))) {
      const px = L + (t.v - x0) / (x1 - x0) * pw;
      ctx.beginPath(); ctx.moveTo(px, T); ctx.lineTo(px, T + ph); ctx.stroke();
      ctx.fillText(t.lab, px, T + ph + 4);
    }
    ctx.textAlign = 'right'; ctx.textBaseline = 'middle';
    for (const t of ticks(y0, y1, o.logy, Math.max(3, ph / 50))) {
      const py = T + (1 - (t.v - y0) / (y1 - y0)) * ph;
      ctx.beginPath(); ctx.moveTo(L, py); ctx.lineTo(L + pw, py); ctx.stroke();
      ctx.fillText(t.lab, L - 4, py);
    }
    ctx.strokeStyle = '#8c959f'; ctx.strokeRect(L, T, pw, ph);
    ctx.fillStyle = '#1f2328'; ctx.textAlign = 'center'; ctx.textBaseline = 'bottom';
    if (o.xlabel) ctx.fillText(o.xlabel, L + pw / 2, h - 4);
    if (o.title) { ctx.font = '600 13px system-ui, sans-serif'; ctx.textBaseline = 'top'; ctx.fillText(o.title, L + pw / 2, 4); ctx.font = '12px system-ui, sans-serif'; }
    if (o.ylabel) { ctx.save(); ctx.translate(13, T + ph / 2); ctx.rotate(-Math.PI / 2); ctx.textBaseline = 'middle'; ctx.fillText(o.ylabel, 0, 0); ctx.restore(); }

    // data
    ctx.save(); ctx.beginPath(); ctx.rect(L, T, pw, ph); ctx.clip();
    o.series.forEach((s, k) => {
      const c = s.color || MP.colors[k % MP.colors.length], mode = s.mode || 'line';
      ctx.strokeStyle = c; ctx.fillStyle = c; ctx.lineWidth = s.width || 1.8; ctx.setLineDash(s.dash || []);
      if (mode !== 'dots') {
        ctx.beginPath(); let pen = false;
        for (let i = 0; i < s.x.length; i++) {
          const ok = isFinite(s.x[i]) && isFinite(s.y[i]) && !(o.logx && s.x[i] <= 0) && !(o.logy && s.y[i] <= 0);
          if (!ok) { pen = false; continue; }
          const px = X(s.x[i]), py = Y(s.y[i]);
          if (pen) ctx.lineTo(px, py); else ctx.moveTo(px, py);
          pen = true;
        }
        ctx.stroke();
      }
      ctx.setLineDash([]);
      if (mode !== 'line') {
        const r = s.r || 3;
        for (let i = 0; i < s.x.length; i++) {
          if (!isFinite(s.x[i]) || !isFinite(s.y[i]) || (o.logx && s.x[i] <= 0) || (o.logy && s.y[i] <= 0)) continue;
          ctx.beginPath(); ctx.arc(X(s.x[i]), Y(s.y[i]), r, 0, 2 * Math.PI);
          if (s.hollow) { ctx.lineWidth = 1.3; ctx.stroke(); } else ctx.fill();
        }
      }
    });
    ctx.restore();

    // legend
    const lab = o.series.filter(s => s.label);
    if (lab.length && o.legend !== false) {
      ctx.font = '12px system-ui, sans-serif';
      const lw = Math.max(...lab.map(s => ctx.measureText(s.label).width)) + 34, lh = 17;
      const pos = o.legend || 'tr';
      const bx = pos.includes('l') ? L + 8 : L + pw - lw - 8;
      const by = pos.includes('b') ? T + ph - lab.length * lh - 10 : T + 8;
      ctx.fillStyle = 'rgba(255,255,255,0.88)'; ctx.strokeStyle = '#d0d7de';
      ctx.fillRect(bx, by, lw, lab.length * lh + 6); ctx.strokeRect(bx, by, lw, lab.length * lh + 6);
      lab.forEach((s, i) => {
        const k = o.series.indexOf(s), c = s.color || MP.colors[k % MP.colors.length], yy = by + 12 + i * lh;
        ctx.strokeStyle = c; ctx.fillStyle = c; ctx.lineWidth = s.width || 1.8;
        if ((s.mode || 'line') !== 'dots') { ctx.setLineDash(s.dash || []); ctx.beginPath(); ctx.moveTo(bx + 6, yy); ctx.lineTo(bx + 24, yy); ctx.stroke(); ctx.setLineDash([]); }
        if ((s.mode || 'line') !== 'line') { ctx.beginPath(); ctx.arc(bx + 15, yy, 3, 0, 2 * Math.PI); s.hollow ? ctx.stroke() : ctx.fill(); }
        ctx.fillStyle = '#1f2328'; ctx.textAlign = 'left'; ctx.textBaseline = 'middle'; ctx.fillText(s.label, bx + 30, yy);
      });
    }
    return { X, Y, L, T, pw, ph };
  };

  // diverging blue-white-red and sequential (viridis-like) colour maps
  function cmapDiv(t) {
    t = Math.min(1, Math.max(0, t));
    const a = [33, 102, 172], m = [247, 247, 247], b = [178, 24, 43];
    const [p, q, s] = t < 0.5 ? [a, m, t * 2] : [m, b, (t - 0.5) * 2];
    return p.map((v, i) => Math.round(v + (q[i] - v) * s));
  }
  const VIR = [[68, 1, 84], [59, 82, 139], [33, 145, 140], [94, 201, 98], [253, 231, 37]];
  function cmapSeq(t) {
    t = Math.min(1, Math.max(0, t)) * (VIR.length - 1);
    const i = Math.min(VIR.length - 2, Math.floor(t)), s = t - i;
    return VIR[i].map((v, k) => Math.round(v + (VIR[i + 1][k] - v) * s));
  }
  MP.cmap = { div: cmapDiv, seq: cmapSeq };

  MP.field = function (canvas, o) {
    const { ctx, w, h } = setup(canvas);
    const [x0, x1, y0, y1] = o.extent;
    const L = 46, R = 70, T = o.title ? 24 : 10, B = 36;
    let pw = w - L - R, ph = h - T - B;
    if (o.equal) { const s = Math.min(pw / (x1 - x0), ph / (y1 - y0)); pw = s * (x1 - x0); ph = s * (y1 - y0); }
    const X = x => L + (x - x0) / (x1 - x0) * pw, Y = y => T + (1 - (y - y0) / (y1 - y0)) * ph;
    const cm = o.cmap === 'seq' ? cmapSeq : cmapDiv;
    const dpr = window.devicePixelRatio || 1;
    const iw = Math.max(1, Math.round(pw * dpr)), ih = Math.max(1, Math.round(ph * dpr));
    const img = ctx.createImageData(iw, ih);
    for (let j = 0; j < ih; j++) {
      const yv = y1 - (j + 0.5) / ih * (y1 - y0);
      for (let i = 0; i < iw; i++) {
        const xv = x0 + (i + 0.5) / iw * (x1 - x0);
        const k = 4 * (j * iw + i);
        if (o.mask && o.mask(xv, yv)) { img.data[k] = img.data[k + 1] = img.data[k + 2] = 200; img.data[k + 3] = 255; continue; }
        const v = o.value(xv, yv);
        const c = cm((v - o.vmin) / (o.vmax - o.vmin));
        img.data[k] = c[0]; img.data[k + 1] = c[1]; img.data[k + 2] = c[2]; img.data[k + 3] = 255;
      }
    }
    ctx.putImageData(img, Math.round(L * dpr), Math.round(T * dpr));
    ctx.strokeStyle = '#8c959f'; ctx.strokeRect(L, T, pw, ph);
    ctx.font = '12px system-ui, sans-serif'; ctx.fillStyle = '#1f2328';
    if (o.title) { ctx.textAlign = 'center'; ctx.textBaseline = 'top'; ctx.font = '600 13px system-ui, sans-serif'; ctx.fillText(o.title, L + pw / 2, 4); ctx.font = '12px system-ui, sans-serif'; }
    ctx.textAlign = 'center'; ctx.textBaseline = 'top';
    if (o.xlabel) ctx.fillText(o.xlabel, L + pw / 2, T + ph + 18);
    ctx.fillStyle = '#59636e';
    const sx = niceStep(x1 - x0, 5), sy = niceStep(y1 - y0, 4);
    for (let v = Math.ceil(x0 / sx) * sx; v <= x1 + 1e-9; v += sx) ctx.fillText(fmt(v, sx), X(v), T + ph + 3);
    ctx.textAlign = 'right'; ctx.textBaseline = 'middle';
    for (let v = Math.ceil(y0 / sy) * sy; v <= y1 + 1e-9; v += sy) ctx.fillText(fmt(v, sy), L - 4, Y(v));
    if (o.ylabel) { ctx.save(); ctx.translate(11, T + ph / 2); ctx.rotate(-Math.PI / 2); ctx.textAlign = 'center'; ctx.fillStyle = '#1f2328'; ctx.fillText(o.ylabel, 0, 0); ctx.restore(); }
    // colour bar
    const cbx = L + pw + 12, cbw = 12;
    for (let j = 0; j < ph; j++) { const c = cm(1 - j / ph); ctx.fillStyle = `rgb(${c[0]},${c[1]},${c[2]})`; ctx.fillRect(cbx, T + j, cbw, 1.5); }
    ctx.strokeStyle = '#8c959f'; ctx.strokeRect(cbx, T, cbw, ph);
    ctx.fillStyle = '#59636e'; ctx.textAlign = 'left'; ctx.textBaseline = 'middle';
    const sv = (o.vmax - o.vmin);
    [0, 0.5, 1].forEach(f => ctx.fillText(fmt(o.vmin + f * sv, sv / 4), cbx + cbw + 3, T + (1 - f) * ph));
    if (o.overlay) { ctx.save(); ctx.beginPath(); ctx.rect(L, T, pw, ph); ctx.clip(); o.overlay(ctx, X, Y); ctx.restore(); }
    return { X, Y, L, T, pw, ph };
  };

  // contour lines of f on a grid (marching squares, straight segments)
  MP.contours = function (ctx, X, Y, f, ext, n, levels, style) {
    const [x0, x1, y0, y1] = ext, nx = n, ny = Math.round(n * (y1 - y0) / (x1 - x0)) || n;
    const gx = i => x0 + i / nx * (x1 - x0), gy = j => y0 + j / ny * (y1 - y0);
    const F = [];
    for (let j = 0; j <= ny; j++) { const r = []; for (let i = 0; i <= nx; i++) r.push(f(gx(i), gy(j))); F.push(r); }
    ctx.strokeStyle = (style && style.color) || '#1f2328'; ctx.lineWidth = (style && style.width) || 0.8;
    for (const lv of levels) {
      ctx.beginPath();
      for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) {
        const v = [F[j][i], F[j][i + 1], F[j + 1][i + 1], F[j + 1][i]];
        if (v.some(q => !isFinite(q))) continue;
        const p = [[gx(i), gy(j)], [gx(i + 1), gy(j)], [gx(i + 1), gy(j + 1)], [gx(i), gy(j + 1)]];
        const pts = [];
        for (let e = 0; e < 4; e++) {
          const a = v[e] - lv, b = v[(e + 1) % 4] - lv;
          if ((a < 0) !== (b < 0)) { const s = a / (a - b), A = p[e], Bp = p[(e + 1) % 4]; pts.push([A[0] + s * (Bp[0] - A[0]), A[1] + s * (Bp[1] - A[1])]); }
        }
        for (let k = 0; k + 1 < pts.length; k += 2) { ctx.moveTo(X(pts[k][0]), Y(pts[k][1])); ctx.lineTo(X(pts[k + 1][0]), Y(pts[k + 1][1])); }
      }
      ctx.stroke();
    }
  };

  // bind a range input to a label and a callback; returns the input
  MP.slider = function (id, onchange, fmtfn) {
    const el = document.getElementById(id), out = document.getElementById(id + '_val');
    const upd = () => { if (out) out.textContent = fmtfn ? fmtfn(+el.value) : el.value; onchange(+el.value); };
    el.addEventListener('input', upd);
    return { el, update: upd };
  };
  window.MP = MP;
})();
