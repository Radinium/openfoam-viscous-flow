"""Minimal readers for ASCII OpenFOAM meshes/fields (no extra dependencies)."""
import re
from pathlib import Path

import numpy as np

_HDR = re.compile(r"FoamFile\s*\{.*?\}", re.S)


def _strip(txt):
    txt = re.sub(r"/\*.*?\*/", "", txt, flags=re.S)
    txt = re.sub(r"//[^\n]*", "", txt)
    return _HDR.sub("", txt, count=1)


def _list_body(txt, start=0):
    """Return (n, body) of the first `N ( ... )` list after `start`."""
    m = re.compile(r"(\d+)\s*\(").search(txt, start)
    n, i, depth = int(m.group(1)), m.end(), 1
    j = i
    while depth:
        c = txt[j]
        depth += (c == "(") - (c == ")")
        j += 1
    return n, txt[i:j - 1], j


def _vectors(body):
    return np.array(re.findall(r"\(([^()]*)\)", body), dtype=object)


def read_points(mesh):
    n, body, _ = _list_body(_strip(Path(mesh, "points").read_text()))
    pts = np.array([list(map(float, s.split())) for s in _vectors(body)])
    assert len(pts) == n
    return pts


def read_faces(mesh):
    n, body, _ = _list_body(_strip(Path(mesh, "faces").read_text()))
    faces = [list(map(int, s.split())) for s in _vectors(body)]
    assert len(faces) == n
    return faces


def read_labels(path):
    n, body, _ = _list_body(_strip(Path(path).read_text()))
    lab = np.array(body.split(), dtype=int)
    assert len(lab) == n
    return lab


def read_boundary(mesh):
    txt = _strip(Path(mesh, "boundary").read_text())
    out = {}
    for name, blk in re.findall(r"(\w+)\s*\{([^{}]*)\}", txt):
        out[name] = dict(
            nFaces=int(re.search(r"nFaces\s+(\d+)", blk).group(1)),
            startFace=int(re.search(r"startFace\s+(\d+)", blk).group(1)),
        )
    return out


def read_internal(field_path):
    """Internal field of a vol field: (nCells,) scalars or (nCells, 3) vectors."""
    txt = _strip(Path(field_path).read_text())
    k = txt.index("internalField")
    seg = txt[k:k + 200]
    if "nonuniform" not in seg:
        raise ValueError(f"{field_path}: uniform internalField not supported")
    n, body, _ = _list_body(txt, k)
    if "(" in body:
        arr = np.array([list(map(float, s.split())) for s in _vectors(body)])
    else:
        arr = np.array(body.split(), dtype=float)
    assert len(arr) == n
    return arr


def patch_geometry(case, patch):
    """Face centres (nF,3), area vectors (nF,3) and owner cells of a patch."""
    mesh = Path(case, "constant", "polyMesh")
    pts, faces = read_points(mesh), read_faces(mesh)
    owner = read_labels(mesh / "owner")
    b = read_boundary(mesh)[patch]
    s, nF = b["startFace"], b["nFaces"]
    C, S = np.zeros((nF, 3)), np.zeros((nF, 3))
    for i, f in enumerate(faces[s:s + nF]):
        p = pts[f]
        c0 = p.mean(axis=0)
        # triangle-fan decomposition (exact for planar quads)
        a = np.zeros(3); ca = np.zeros(3); A = 0.0
        for j in range(len(p)):
            t = np.cross(p[j] - c0, p[(j + 1) % len(p)] - c0) / 2
            ta = np.linalg.norm(t)
            a += t; ca += ta * (p[j] + p[(j + 1) % len(p)] + c0) / 3; A += ta
        S[i], C[i] = a, ca / A
    return C, S, owner[s:s + nF]
