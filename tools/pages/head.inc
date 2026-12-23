<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<script>
window.MathJax = {
  tex: { inlineMath: [['$', '$'], ['\\(', '\\)']], displayMath: [['$$', '$$']] },
  svg: { fontCache: 'global' }
};
</script>
<script async src="https://cdnjs.cloudflare.com/ajax/libs/mathjax/3.2.2/es5/tex-svg.min.js"></script>
<style>
  :root { --fg:#1f2328; --muted:#59636e; --line:#d0d7de; --bg:#ffffff; --soft:#f6f8fa;
          --blue:#1f6feb; --red:#cf222e; --orange:#bc4c00; --green:#1a7f37; }
  * { box-sizing: border-box; }
  body { margin:0; background:var(--bg); color:var(--fg);
         font: 16px/1.6 -apple-system, "Segoe UI", Roboto, Helvetica, Arial, sans-serif; }
  main { max-width: 960px; margin: 0 auto; padding: 32px 20px 80px; }
  h1 { font-size: 1.9rem; margin: 0 0 4px; }
  h2 { font-size: 1.35rem; margin: 40px 0 10px; padding-bottom: 4px; border-bottom: 1px solid var(--line); }
  h3 { font-size: 1.08rem; margin: 22px 0 6px; }
  .goal { color: var(--muted); margin: 0 0 18px; }
  .box { background: var(--soft); border: 1px solid var(--line); border-radius: 8px; padding: 12px 16px; margin: 14px 0; }
  .trap { border-left: 4px solid var(--orange); }
  table { border-collapse: collapse; width: 100%; margin: 12px 0; font-size: .93rem; }
  th, td { border: 1px solid var(--line); padding: 5px 9px; text-align: left; vertical-align: top; }
  th { background: var(--soft); }
  td.num { font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; text-align: right; }
  details { border: 1px solid var(--line); border-radius: 6px; padding: 6px 12px; margin: 8px 0; background: #fff; }
  details > summary { cursor: pointer; font-weight: 600; color: var(--muted); }
  .play { display: grid; grid-template-columns: 1fr 260px; gap: 14px; align-items: start; }
  .two { display: grid; grid-template-columns: 1fr 1fr; gap: 14px; }
  @media (max-width: 760px) { .play, .two { grid-template-columns: 1fr; } }
  canvas { width: 100%; border: 1px solid var(--line); border-radius: 8px; background: #fff; display: block; }
  .panel { font-size: .92rem; }
  .panel label { display: block; margin: 8px 0 2px; color: var(--muted); }
  .panel select, .panel input[type=range] { width: 100%; }
  .panel button, .btn { margin: 8px 6px 0 0; padding: 5px 10px; border: 1px solid var(--line); border-radius: 6px; background: var(--soft); cursor: pointer; font: inherit; }
  .readout { font-family: ui-monospace, Menlo, Consolas, monospace; font-size: .82rem; white-space: pre; background: var(--soft);
             border: 1px solid var(--line); border-radius: 6px; padding: 8px; margin-top: 10px; overflow-x: auto; }
  .ctl { display: flex; flex-wrap: wrap; gap: 14px; align-items: center; font-size: .92rem; margin: 6px 0; }
  .ctl label { color: var(--muted); }
  footer { margin-top: 50px; color: var(--muted); font-size: .85rem; }
</style>
