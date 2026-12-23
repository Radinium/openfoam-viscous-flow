"""Write the exact von Karman profile for the outer patch of the P36 case.

Output: cases/p36_rotating_disk/constant/boundaryData/outer/{points, 0/U}
read by timeVaryingMappedFixedValue. Points sit on two vertical lines at the
wedge edges (theta = +-2.5 deg); the patch face centres (theta = 0) lie halfway,
so linear interpolation returns the value at r = R cos(2.5 deg) exactly.
Uses the truncated-domain solution (F = G = 0 at the top, zeta = 12), which is
exactly what the case solves.
Also prints nu Omega Pi(Z) for the top-boundary pressure.
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ref"))
from p36_rotating_disk import case_profiles as profiles  # noqa: E402

R, Z, OMEGA, NU = 0.1, 0.12, 1.0, 1e-4       # must match the case
c, s = np.cos(np.radians(2.5)), np.sin(np.radians(2.5))
rf = R * c                                   # face-centre radius

z = Z * np.linspace(0, 1, 2001) ** 2         # clustered at the wall (linear-interp error < 1e-7)
F, G, H, Pi = profiles(z * np.sqrt(OMEGA / NU))
U = np.c_[rf * OMEGA * F, rf * OMEGA * G, np.sqrt(NU * OMEGA) * H]   # at theta = 0
pts = np.r_[np.c_[np.full_like(z, rf), np.full_like(z, -R * s), z],
            np.c_[np.full_like(z, rf), np.full_like(z, R * s), z]]
vals = np.r_[U, U]

out = ROOT / "cases/p36_rotating_disk/constant/boundaryData/outer"
(out / "0").mkdir(parents=True, exist_ok=True)
hdr = "// exact von Karman similarity profile, written by post/p36_boundary_data.py\n"
(out / "points").write_text(hdr + f"{len(pts)}\n(\n" +
                            "".join(f"({x:.12e} {y:.12e} {zz:.12e})\n" for x, y, zz in pts) + ")\n")
(out / "0" / "U").write_text(hdr + f"{len(vals)}\n(\n" +
                             "".join(f"({a:.12e} {b:.12e} {cc:.12e})\n" for a, b, cc in vals) + ")\n")
print("nu*Omega*Pi(Z) =", NU * OMEGA * profiles(Z * np.sqrt(OMEGA / NU))[3])
