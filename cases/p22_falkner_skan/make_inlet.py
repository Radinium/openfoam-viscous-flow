"""Write constant/boundaryData/inlet for the Falkner-Skan inlet profile (run on the host: needs scipy).

Usage: python cases/p22_falkner_skan/make_inlet.py beta [beta ...]
Writes cases/p22_falkner_skan/inlet/beta_<beta>/{points,0/U}; Allrun copies the right one.
Composite profile: u = u_inv(x0, y) f'(eta); v = v_inv(x0, y) + (v_FS + m K x0^(m-1) y),
i.e. the inviscid corner flow plus the boundary-layer part of the similarity v (which tends
to the displacement velocity far from the wall). Also writes 'displacement': the constants
c, e of the displacement velocity v_d = c x^e that Allrun adds to the top boundary.
"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "ref"))
import p22_falkner_skan as fs  # noqa: E402

X0, H, K, NU, DZ = 0.2, 0.05, 1.0, 1e-5, 0.01
HDR = "FoamFile\n{{\n    version 2.0;\n    format ascii;\n    class {cls};\n    object {obj};\n}}\n"


def write(beta):
    m = fs.m_of_beta(beta)
    y = H * (np.geomspace(1, 201, 400) - 1) / 200              # dense near the wall
    eta = y / fs.scale(X0, m, K, NU)
    fp = fs.profile(eta, beta)[1]
    ui, vi, _ = fs.inviscid(X0, y, m, K)
    _, vfs = fs.velocity(X0, y, m, K, NU)
    u, v = ui * fp, vi + vfs + m * K * X0 ** (m - 1) * y
    d = HERE / "inlet" / f"beta_{beta:+.3f}"
    (d / "0").mkdir(parents=True, exist_ok=True)
    pts = [(X0, yy, z) for z in (0.0, DZ) for yy in y]
    (d / "points").write_text(HDR.format(cls="vectorField", obj="points") + f"\n{len(pts)}\n(\n" +
                              "".join(f"({a:.10g} {b:.10g} {c:.10g})\n" for a, b, c in pts) + ")\n")
    vals = [(uu, vv) for _ in (0, 1) for uu, vv in zip(u, v)]
    (d / "0" / "U").write_text(HDR.format(cls="vectorField", obj="U") + f"\n{len(vals)}\n(\n" +
                               "".join(f"({a:.10g} {b:.10g} 0)\n" for a, b in vals) + ")\n")
    c = fs.constants(beta)["dstar"] * np.sqrt(NU * K * (m + 1) / 2)
    (d / "displacement").write_text(f"{c:.12g} {(m - 1) / 2:.12g}\n")
    print(f"beta = {beta:+.3f}  m = {m:+.6f}  ->  {d.relative_to(HERE)}")


if __name__ == "__main__":
    for b in sys.argv[1:] or ["0.5", "0", "-0.1", "-0.15"]:
        write(float(b))
