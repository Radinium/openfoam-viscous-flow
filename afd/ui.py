"""Interactive controls for the notebook (ipywidgets + matplotlib).

    ui.panel(draw, r=ui.slider(1, 20, 0.25, 1, "r/a"), mesh=ui.choice([64, 128], "mesh"))

draw(**values) makes one matplotlib figure (and may print). The panel redraws it whenever a
control changes. Sliders update on release (continuous_update=False) so the browser kernel
keeps up. Without ipywidgets (e.g. a plain script) the panel draws once with the defaults.
"""
import warnings

import matplotlib.pyplot as plt

try:
    import ipywidgets as W
    from IPython.display import display
except ImportError:                      # pragma: no cover
    W = None

_STYLE = {"description_width": "initial"}
_LAYOUT = {"width": "340px"}


def slider(lo, hi, step, value, label, fmt=None, integer=False):
    if W is None:
        return value
    cls = W.IntSlider if integer else W.FloatSlider
    kw = {} if integer else {"readout_format": fmt or ".2f"}
    return cls(min=lo, max=hi, step=step, value=value, description=label,
               continuous_update=False, style=_STYLE, layout=_LAYOUT, **kw)


def choice(options, label, value=None):
    """options: list of values or list of (label, value) pairs."""
    if W is None:
        o = options[0]
        return value if value is not None else (o[1] if isinstance(o, tuple) else o)
    kw = {} if value is None else {"value": value}
    return W.Dropdown(options=options, description=label, style=_STYLE, layout=_LAYOUT, **kw)


def toggle(value, label):
    if W is None:
        return value
    return W.Checkbox(value=value, description=label, style=_STYLE, indent=False)


def play(slider_widget, interval=350):
    """A play button that steps a slider (for animations). Returns the Play widget."""
    p = W.Play(min=slider_widget.min, max=slider_widget.max, step=slider_widget.step,
               value=slider_widget.value, interval=interval, description="play")
    W.jslink((p, "value"), (slider_widget, "value"))
    return p


def panel(draw, extra=(), columns=2, **controls):
    """Show controls above an output area and redraw draw(**values) on every change.

    extra: widgets shown with the controls but not passed to draw (e.g. a Play button).
    Returns the container widget (its .children[-1] is the Output).
    """
    if W is None:
        draw(**controls)
        return None
    vals = {k: (c if isinstance(c, W.ValueWidget) else W.fixed(c)) for k, c in controls.items()}
    shown = [c for c in vals.values() if not isinstance(c, W.fixed)] + list(extra)
    rows = [W.HBox(shown[i:i + columns]) for i in range(0, len(shown), columns)]
    out = W.interactive_output(_wrap(draw), vals)
    box = W.VBox(rows + [out])
    box.add_class("afd-panel")
    display(box)
    return box


def _wrap(draw):
    def f(**kw):
        with warnings.catch_warnings():         # Pyodide's matplotlib warns about float pixel sizes
            warnings.simplefilter("ignore", DeprecationWarning)
            draw(**kw)
            if plt.get_fignums():
                plt.show()
    return f


def table(df, fmt="{:.3e}", cols=None, index=False):
    """Format numeric columns as strings for display (works without jinja2, i.e. in the browser).

    Use this instead of df.style.format(...), which needs jinja2 (missing in JupyterLite).
    """
    import pandas as pd
    out = df.copy()
    for c in (cols if cols is not None else out.select_dtypes("number").columns):
        out[c] = [("-" if pd.isna(v) else fmt.format(v)) for v in out[c]]
    return out if index else out.reset_index(drop=True)
