"""Station data for one straight, fifth-order BeamDyn blade and its AeroDyn nodes."""

from pathlib import Path

import numpy as np

from build_physics import ZONE, Turbine, inside, lines, pick_modes, scalar, structure


def blade_values(fst, archive):
    """Return SI values in Fortran index order (component, mode, station for shapes)."""
    fst = Path(fst).resolve(strict=True)
    t = Turbine(fst)
    if t.order != 5 or len(t.eta) != 49 or len(t.span) != 49:
        raise ValueError("expected a fifth-order blade with 49 material and geometry stations")
    m = structure(t, archive)
    b = m["blade"]
    if not np.allclose(b.s, t.span, atol=1e-10, rtol=0) or np.any(np.diff(b.s) <= 0):
        raise ValueError("principal angles must correspond to the material stations")

    def reference(path, label):
        return inside(scalar(lines(path), label)[1], path, fst.parent.parent)

    def number(rows, key):
        return float(scalar(rows, key)[1].group().replace("D", "E").replace("d", "e"))

    ed = lines(reference(fst, "EDFile"))
    tilt, cone = np.deg2rad([t.tilt, t.cone])
    height = number(ed, "TowerHt") + number(ed, "Twr2Shft")
    apex = number(ed, "OverHang") * np.array([np.cos(tilt), 0, np.sin(tilt)]) + [0, 0, height]
    ad = lines(reference(reference(fst, "AeroFile"), "ADBlFile(1)"))
    if number(ad, "NumBlNds") != 19:
        raise ValueError("expected 19 aerodynamic nodes")
    first = next(i for i, row in enumerate(ad) if row.split()[:1] == ["BlSpn"]) + 2
    rows = np.array([row.replace("D", "E").split()[:5] for row in ad[first:first + 19]], float)
    span, curve, sweep, _, twist = rows.T
    if len(span) != 19 or np.any(np.diff(span) <= 0) or span[0] != 0 or span[-1] > b.s[-1]:
        raise ValueError("invalid aerodynamic node spans")

    def interpolation(source, target):
        return np.stack([np.interp(target, source, col) for col in np.eye(len(source))], axis=1)

    outward = interpolation(span, b.s)
    nodal = pick_modes(b)[1].reshape(6, 6, 5)
    slopes = np.einsum("jk,kai->aij", b.slope, nodal[:, :2])
    turn, stretching = b.turn[:, :3, :3], t.section_stiffness.diagonal(axis1=1, axis2=2)[:, 2:5]
    rotary, bending = (turn @ x[:, 3:, 3:] @ turn.swapaxes(1, 2) for x in (t.section_mass, t.section_stiffness))
    # The tangent follows the bending rotations as (theta_y, -theta_x), so its change along the span
    # meets the bending stiffness of the root axes turned by a quarter.
    quarter = np.array([[0, 1], [-1, 0]])
    turning = np.einsum("ab,jk,kbi->aij", quarter, b.slope, nodal[:, 3:5])
    bending = quarter @ bending[:, :2, :2] @ quarter.T
    # The torsion block omits all six clamped root coordinates. `nodal` holds the shape functions of all
    # six nodes, and `fit` the nodal values of a quintic that is given at the stations.
    data = dict(
        hub=t.hub, tilt=tilt, cone=cone, gravity=t.gravity, apex=apex,
        spin=m["pair"][1, 0] - m["pair"][0, 1],
        s=b.s, weight=b.weight, mass=b.line_mass, principal=b.principal,
        rigidity=t.section_stiffness.diagonal(axis1=1, axis2=2)[:, 3:].T,
        zone=((t.eta >= ZONE[0]) & (t.eta <= ZONE[1])).astype(int),
        shape=m["shapes"].transpose(1, 2, 0), slope=slopes, rotation=m["rotations"].transpose(1, 2, 0),
        stiffness=b.stiffness[11::6, 11::6], dk=b.stiffness_slope[11::6, 11::6],
        nodal=b.shape, gradient=b.slope[:, 1:], fit=np.linalg.pinv(b.shape),
        offset=np.vstack((outward @ curve, outward @ sweep, np.zeros(len(b.s)))),
        span=span, twist=np.deg2rad(twist), inward=interpolation(b.s, span), outward=outward,
        rotary=rotary.transpose(1, 2, 0), stretch=stretching[:, 1:].sum(1) / stretching[:, 0],
        bending=bending.transpose(1, 2, 0), turning=turning,
    )
    if not all(np.isfinite(value).all() for value in data.values()):
        raise ValueError("nonfinite blade data")
    return data


def blade_lines(model):
    """Records of the arrays of make_blade in its order, up to 10 values each."""
    records = []
    for name in ("hub", "apex", "s", "weight", "mass", "principal",
                 "rigidity", "zone", "shape", "slope", "rotation", "stiffness", "dk", "nodal",
                 "gradient", "offset", "span", "twist", "inward", "outward", "fit", "rotary", "stretch",
                 "bending", "turning"):
        values = np.ravel(model[name], order="F")
        for start in range(0, len(values), 10):
            records.append(" ".join(f"{v:.17g}" for v in values[start:start + 10]))
    return records
