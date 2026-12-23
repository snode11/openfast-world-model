"""AeroDyn geometry and natural cubic polars for the three-blade world model."""

from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline

from build_physics import inside, lines, scalar
from material_case import TOKEN


def number(source, label):
    return float(scalar(source, label)[1].group().replace("D", "E").replace("d", "e"))


def polar(path, columns):
    source = lines(path)
    start, count = scalar(source, "NumAlf")
    rows = []
    for line in source[start + 1:]:
        fields = line.partition("!")[0].split()
        if fields:
            rows.append([float(fields[i - 1].replace("D", "E")) for i in columns])
        if len(rows) == int(count.group()):
            break
    if len(rows) != int(count.group()):
        raise ValueError(f"incomplete polar in {path}")
    table = np.array(rows)
    return CubicSpline(table[:, 0], table[:, 1:], bc_type="natural")


def aero_values(fst):
    """Read shared geometry (SI, radians, one-based foil IDs) and Cl, Cd, Cm in degrees."""
    fst = Path(fst).resolve(strict=True)
    root = fst.parent.parent
    source = lines(fst)
    ed = lines(inside(scalar(source, "EDFile")[1], fst, root))
    hub, tip = (number(ed, key) for key in ("HubRad", "TipRad"))
    ad_path = inside(scalar(source, "AeroFile")[1], fst, root)
    ad = lines(ad_path)
    default = scalar(ad, "AirDens")[1].group().strip("\"'").lower() == "default"
    rho = number(source if default else ad, "AirDens")
    if not np.isfinite([hub, tip, rho]).all() or not (0 < hub < tip and rho > 0):
        raise ValueError("invalid hub radius, tip radius or air density")

    blades = {inside(scalar(ad, f"ADBlFile({b})")[1], ad_path, root) for b in (1, 2, 3)}
    if len(blades) != 1 or number(ed, "NumBl") != 3:
        raise ValueError("expected three blades sharing one AeroDyn blade file")
    blade = lines(blades.pop())
    if number(blade, "NumBlNds") != 19:
        raise ValueError("expected 19 aerodynamic nodes")
    start = next(i for i, line in enumerate(blade) if line.split()[:1] == ["BlSpn"]) + 2
    rows = np.array([x.replace("D", "E").split()[:7] for x in blade[start:start + 19]], float)
    if rows.shape != (19, 7) or not np.isfinite(rows).all():
        raise ValueError("invalid aerodynamic node table")
    span, x, y, _, twist, chord, foil = rows.T
    radius = span + hub
    if radius[0] != hub or radius[-1] > tip or np.any(np.diff(radius) <= 0) or np.any(chord <= 0):
        raise ValueError("invalid blade radii or chords")

    count = int(number(ad, "NumAFfiles"))
    if np.any((foil < 1) | (foil > count) | (foil != np.floor(foil))):
        raise ValueError("invalid airfoil index")
    columns = [int(number(ad, "InCol_" + key)) for key in ("Alfa", "Cl", "Cd", "Cm")]
    if min(columns) < 1:
        raise ValueError("expected alpha, Cl, Cd and Cm columns")
    first = scalar(ad, "AFNames")[0]
    splines = [polar(inside(TOKEN.search(ad[first + i]), ad_path, root), columns) for i in range(count)]
    # Translate each polynomial to the left endpoint of every interval on the common grid.
    knots = np.unique(np.concatenate([s.x for s in splines]))
    coeff = np.stack([np.stack([s(knots[:-1], k) / scale for k, scale in enumerate((1, 1, 2, 6))], -1)
                      for s in splines])
    return dict(hub=hub, tip=tip, rho=rho, radius=radius, chord=chord, twist=np.deg2rad(twist),
                foil=foil.astype(int), offset=np.column_stack((x, y, np.zeros_like(x))),
                knots=knots, coeff=coeff)


def aero_lines(model):
    """Header, 19 node rows, knots, then one row per foil and interval in ascending power order."""
    def vector(row):
        return " ".join(f"{x:.17g}" for x in row)

    coeff, knots = model["coeff"], model["knots"]
    header = vector([model["hub"], model["tip"], model["rho"], len(coeff), len(knots)])
    nodes = zip(model["radius"], model["chord"], model["twist"], model["foil"], model["offset"])
    return ["aero " + header, *(vector([r, c, t, f, *p]) for r, c, t, f, p in nodes),
            vector(knots), *map(vector, coeff.reshape(-1, 12))]
