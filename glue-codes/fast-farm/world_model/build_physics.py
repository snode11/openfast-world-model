"""Generate the structural part of the physics world model from BeamDyn matrices and turbine inputs.

Stiffness, its derivative and mass come from BeamDyn's own finite-element matrices. Damping, the
stiffening by centrifugal force and blade weight, the inertia integrals and the rotor inertia
follow from the same mesh and the input files. None of them depends on the pitch angle, and
nothing is fitted to trajectories. Mode order: flap 1, edge 1, flap 2, flap 3, edge 2.
"""

import argparse
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from scipy.interpolate import BarycentricInterpolator
from scipy.linalg import eigh
from scipy.special import roots_jacobi

from material_case import inside, lines, scalar

HEADER = "FASTFARM_PHYSICS_4"
ZONE = (0.35, 0.55)
FLAP, EDGE = range(2)


class Turbine:
    """Values of the input files that enter the rotor and blade equations."""

    def __init__(self, fst):
        fst = Path(fst).resolve(strict=True)
        root = fst.parent.parent
        source = lines(fst)

        def referenced(owner, content, label):
            return inside(scalar(content, label)[1], owner, root)

        def number(content, label):
            return float(scalar(content, label)[1].group().replace("D", "E"))

        elastodyn = lines(referenced(fst, source, "EDFile"))
        servodyn = lines(referenced(fst, source, "ServoFile"))
        beam_path = referenced(fst, source, "BDBldFile(1)")
        beam = lines(beam_path)
        self.gravity = number(source, "Gravity")
        self.tip, self.hub = (number(elastodyn, x) for x in ("TipRad", "HubRad"))
        cones = [number(elastodyn, f"PreCone({b})") for b in (1, 2, 3)]
        if len(set(cones)) != 1:
            raise ValueError("the three blades must share one precone angle")
        self.cone, self.tilt = cones[0], number(elastodyn, "ShftTilt")
        self.azimuth, self.speed = (number(elastodyn, x) for x in ("Azimuth", "RotSpeed"))
        self.hub_inertia, self.generator_inertia = (number(elastodyn, x) for x in ("HubIner", "GenIner"))
        self.shaft_stiffness, self.shaft_damping = (number(elastodyn, x) for x in ("DTTorSpr", "DTTorDmp"))
        if self.generator_inertia <= 0 or self.shaft_stiffness <= 0 or self.shaft_damping < 0:
            raise ValueError("invalid GenIner, DTTorSpr or DTTorDmp")
        flag = scalar(elastodyn, "YawDOF")[1].group().lower()
        if flag not in ("true", "false", "t", "f"):
            raise ValueError("invalid YawDOF")
        self.yaw_free = flag in ("true", "t")
        self.yaw_inertia = number(elastodyn, "NacYIner")
        self.hub_mass = number(elastodyn, "HubMass")
        self.overhang = number(elastodyn, "OverHang")
        self.yaw_spring = number(servodyn, "YawSpr")
        self.yaw_damping = number(servodyn, "YawDamp")
        self.gear = number(elastodyn, "GBRatio")
        if number(elastodyn, "GBoxEff") != 100:
            raise ValueError("the power relation assumes a lossless gearbox")
        self.efficiency = number(servodyn, "GenEff") / 100
        self.order = int(number(beam, "order_elem"))
        count = int(number(beam, "kp_total"))
        first = next(i for i, x in enumerate(beam) if x.split()[:1] == ["kp_xr"]) + 2
        points = np.array([x.split()[:4] for x in beam[first : first + count]], float)
        if points[:, :2].any():
            raise ValueError("only a straight blade reference axis is supported")
        self.span, self.twist = points[:, 2], np.deg2rad(points[:, 3])
        self.length = self.span[-1]
        self.read_material(lines(inside(scalar(beam, "BldFile")[1], beam_path, root)))

    def read_material(self, source):
        count = int(scalar(source, "station_total")[1].group())
        row = next(i for i, x in enumerate(source) if x.split()[:1] == ["mu1"]) + 2
        self.damping = np.array(source[row].split()[:6], float)
        values = [np.array(x.split(), float) for x in source[row + 2 :] if x.strip()]
        self.eta = np.array([x[0] for x in values if len(x) == 1])
        table = np.array([x for x in values if len(x) == 6])
        if len(self.eta) != count or len(table) != 12 * count:
            raise ValueError("incomplete material table")
        table = table.reshape(count, 2, 6, 6)
        self.section_stiffness, self.section_mass = table[:, 0], table[:, 1]


def full_matrix(text, name):
    """Square matrix of a BeamDyn summary file, including the root node."""
    rows, source = [], iter(text.splitlines())
    next(x for x in source if x.startswith(name + ":"))
    for line in source:
        if not line.lstrip().startswith("- ["):
            break
        rows.append([float(x) for x in line.split("[", 1)[1].split("]", 1)[0].split(",")])
    return np.array(rows)


def fitted_twist(turbine, nodes, at):
    """Twist of the undeformed BeamDyn element: least squares with fixed ends, then nodal interpolation."""
    place = 2 * turbine.span / turbine.length - 1
    basis = BarycentricInterpolator(nodes, np.eye(len(nodes)))(place)
    left, right = basis.T @ basis, basis.T @ turbine.twist
    for i, end in ((0, 0), (-1, -1)):
        left[i], right[i] = 0, turbine.twist[end]
        left[i, i] = 1
    nodal = np.linalg.solve(left, right)
    # BeamDyn interpolates the Wiener-Milenkovic parameter 4 tan(angle / 4).
    return 4 * np.arctan(BarycentricInterpolator(nodes, 4 * np.tan(nodal / 4))(at) / 4)


class Blade:
    """BeamDyn element of one undeformed blade, in root axes x (flap), y (edge), z (to the tip)."""

    def __init__(self, turbine, archive):
        order = turbine.order
        with ZipFile(archive) as bundle:

            def read(case, name):
                return full_matrix(bundle.read(f"single/{order}/{case}.sum.yaml").decode(), name)

            self.stiffness, self.mass = read("healthy", "K_BD"), read("healthy", "M_BD")
            ends = [read(f"target-{x}", "K_BD") for x in ("plus", "minus")]
        self.stiffness_slope = (ends[0] - ends[1]) / 0.02
        self.nonlinearity = abs((ends[0] + ends[1]) / 2 - self.stiffness).max() / abs(self.stiffness).max()
        count = order + 1
        if self.stiffness.shape != (6 * count, 6 * count):
            raise ValueError("matrix size differs from the element order of the turbine inputs")
        self.nodes = np.r_[-1, roots_jacobi(order - 1, 1, 1)[0], 1]
        self.height = (self.nodes + 1) / 2 * turbine.length

        at = 2 * turbine.eta - 1
        shape = BarycentricInterpolator(self.nodes, np.eye(count))
        self.shape, self.slope = shape(at), shape.derivative(at) * 2 / turbine.length
        self.s = turbine.eta * turbine.length
        self.weight = np.zeros(len(self.s))
        self.weight[1:] += np.diff(self.s) / 2
        self.weight[:-1] += np.diff(self.s) / 2
        self.line_mass = turbine.section_mass[:, 0, 0]
        self.principal = fitted_twist(turbine, self.nodes, at)
        cos, sin, zero = np.cos(self.principal), np.sin(self.principal), 0 * self.principal
        turn = np.stack([cos, sin, zero, -sin, cos, zero, zero, zero, zero + 1], -1).reshape(-1, 3, 3)
        self.turn = np.zeros((len(self.s), 6, 6))
        self.turn[:, :3, :3] = self.turn[:, 3:, 3:] = turn

    def assemble(self, sections):
        """Element matrix of sectional matrices given in material axes, by BeamDyn's trapezoidal rule."""
        rooted = self.turn @ sections @ self.turn.swapaxes(1, 2)
        strain = np.zeros((len(self.s), 6, 6 * len(self.nodes)))
        for k in range(len(self.nodes)):
            for i in range(6):
                strain[:, i, 6 * k + i] = self.slope[:, k]
            # Shear strain u' + z cross rotation.
            strain[:, 0, 6 * k + 4] = -self.shape[:, k]
            strain[:, 1, 6 * k + 3] = self.shape[:, k]
        return np.einsum("j,jai,jab,jbk->ik", self.weight, strain, rooted, strain)

    def assemble_mass(self, sections):
        """Element mass matrix of sectional mass matrices given in material axes."""
        rooted = self.turn @ sections @ self.turn.swapaxes(1, 2)
        shape = np.einsum("jk,ab->jakb", self.shape, np.eye(6)).reshape(len(self.s), 6, -1)
        return np.einsum("j,jai,jab,jbk->ik", self.weight, shape, rooted, shape)

    def field(self, values):
        """Nodal vector of a translation given at the nodes (node, 3)."""
        out = np.zeros((len(self.nodes), 6))
        out[:, :3] = values
        return out.ravel()


def pick_modes(blade):
    """Mass-normalized flap 1, edge 1, flap 2, flap 3, edge 2, with positive tips on their respective axes."""
    values, vectors = eigh(blade.stiffness[6:, 6:], blade.mass[6:, 6:])
    shapes = np.vstack([np.zeros((6, vectors.shape[1])), vectors])
    flap, edge = [], []
    for k in range(vectors.shape[1]):
        nodal = shapes[:, k].reshape(-1, 6)
        share = [blade.field(np.eye(3)[a] * nodal[:, :3]) @ blade.mass @ shapes[:, k] for a in range(3)]
        if max(share[FLAP], share[EDGE]) > 0.5:
            (flap if share[FLAP] > share[EDGE] else edge).append(k)
        if len(flap) >= 3 and len(edge) >= 2:
            break
    else:
        raise ValueError(f"need three flap and two edge modes, found {len(flap)} flap and {len(edge)} edge")
    chosen = [flap[0], edge[0], flap[1], flap[2], edge[1]]
    axes = [FLAP, EDGE, FLAP, FLAP, EDGE]
    signs = [np.sign(shapes[-6 + a, k]) for a, k in zip(axes, chosen)]
    if 0 in signs:
        raise ValueError("a selected mode has zero tip displacement on its own axis")
    return values[chosen], shapes[:, chosen] * signs


def structure(turbine, archive, zone=ZONE):
    """All modal matrices, with the checks that tie them to the BeamDyn mesh."""
    blade = Blade(turbine, archive)
    squares, phi = pick_modes(blade)
    inside_zone = (turbine.eta >= zone[0]) & (turbine.eta <= zone[1])
    rebuilt = blade.assemble(turbine.section_stiffness)
    changed = turbine.section_stiffness * inside_zone[:, None, None]
    rebuilt_slope = blade.assemble(changed)
    mismatch = {}
    for name, ours, theirs in (
        ("stiffness", rebuilt, blade.stiffness),
        ("stiffness_slope", rebuilt_slope, blade.stiffness_slope),
        ("mass", blade.assemble_mass(turbine.section_mass), blade.mass),
    ):
        mismatch[name] = abs(ours - theirs).max() / abs(theirs).max()
        if mismatch[name] > 1e-6:
            raise ValueError(f"{name}: matrices and turbine inputs describe different blades")

    def project(matrix):
        value = phi.T @ matrix @ phi
        return (value + value.T) / 2

    # BeamDyn multiplies each sectional stiffness row by its own coefficient in material axes.
    scale = turbine.damping[:, None]
    result = dict(
        k0=project(blade.stiffness),
        kz=project(blade.stiffness_slope),
        c0=project(blade.assemble(scale * turbine.section_stiffness)),
        cz=project(blade.assemble(scale * changed)),
    )

    # Translational inertia only: rotary inertia of the slender sections is left out here.
    nodal = phi.reshape(len(blade.nodes), 6, -1)
    modes = nodal[:, :3]
    mass = blade.mass[0::6, 0::6]
    radius = turbine.hub + blade.height
    result["pair"] = np.einsum("aki,ab,blj->klij", modes, mass, modes)
    result["arm"] = np.einsum("a,ab,bki->ki", radius, mass, modes)
    result["part"] = np.einsum("ab,bki->ki", mass, modes)
    slopes = np.einsum("jk,kai->jai", blade.slope, modes)[:, :2]

    def stiffening(line_load):
        """Geometric stiffness of the span-wise force that line_load builds up from the tip."""
        step = (line_load[1:] + line_load[:-1]) / 2 * np.diff(blade.s)
        tension = np.r_[np.cumsum(step[::-1])[::-1], 0]
        return np.einsum("j,jai,jak->ik", blade.weight * tension, slopes, slopes)

    result["kt"] = stiffening(blade.line_mass * (turbine.hub + blade.s))
    result["kw"] = stiffening(blade.line_mass)

    cone = np.deg2rad(turbine.cone)
    axis = np.array([np.cos(cone), 0, np.sin(cone)])  # shaft direction in root axes at zero pitch
    rigid = np.cross(axis, radius[:, None] * np.array([0, 0, 1.0]))
    turning = np.hstack([rigid, np.tile(axis, (len(rigid), 1))]).ravel()
    blade_inertia = turning @ blade.mass @ turning
    result["rotor_inertia"] = 3 * blade_inertia + turbine.hub_inertia
    result["shapes"] = np.einsum("jk,kai->jai", blade.shape, modes)
    result["rotations"] = np.einsum("jk,kai->jai", blade.shape, nodal[:, 3:])
    result["frequency_hz"] = np.sqrt(squares) / (2 * np.pi)
    result["checks"] = dict(
        rebuilt_matrix_mismatch=mismatch,
        stiffness_nonlinearity_in_h=blade.nonlinearity,
        blade_mass_kg=float(blade.line_mass @ blade.weight),
        blade_inertia_about_shaft_kg_m2=blade_inertia,
    )
    result["blade"] = blade
    return result


def air_records(fst, archive, station):
    """Model file records of the blade element loads, the static torsion and the moment station."""
    from aero_data import aero_lines, aero_values
    from blade_data import blade_lines, blade_values

    records = [f"moment_station {station}", *aero_lines(aero_values(fst))]
    return [*records, "blade", *blade_lines(blade_values(fst, archive))]


def output_channels(shapes, stations, moment_station=None, yaw_outputs=False):
    """Channels: name, kind, blade, modal weights. Stations are one-based BeamDyn output nodes.

    The flapwise section moment of blade 1 (N m) exists only in models that compute their loads. MyL is
    formed like the BeamDyn channel of this name, MyPhys is the integral of the loads outboard of the station.
    """
    zero = np.zeros(shapes.shape[-1])
    rows = []
    for station in stations:
        for kind, tag in (("displacement", "TD{}r"), ("velocity", "V{}Rel")):
            for a, axis in ((FLAP, "x"), (EDGE, "y")):
                rows.append((f"B1N{station:03d}_{tag.format(axis)}", kind, 1, shapes[station - 1, a]))
    tip = len(shapes)
    for b in (2, 3):
        for a, axis in ((FLAP, "x"), (EDGE, "y")):
            rows.append((f"B{b}N{tip:03d}_TD{axis}r", "displacement", b, shapes[-1, a]))
    if moment_station is not None:
        rows.append((f"B1N{moment_station:03d}_MyL", "moment", 1, zero))
        rows.append((f"B1N{moment_station:03d}_MyPhys", "physical_moment", 1, zero))
    if yaw_outputs:
        rows += [("YawPzn", "yaw", 0, zero), ("YawVzn", "yaw_rate", 0, zero)]
    rows += [("ShaftTwist_rad", "twist", 0, zero), ("GenSpeed", "gen_speed", 0, zero)]
    rows += [("Azimuth", "azimuth", 0, zero), ("RotSpeed", "speed", 0, zero), ("GenPwr", "power", 0, zero)]
    return rows


def write_physics(path, model, channels, air=()):
    """Write a model file. `model` holds the scalars and matrices of the equations.

    With the records `air` the model computes its aerodynamic loads, otherwise the drivers give them.
    """

    def vector(values):
        return " ".join(f"{x:.17g}" for x in np.ravel(values))

    yaw = "yaw locked"
    if air and model["yaw_free"]:
        inertia, mass, arm, spring, damping, gain, start = values = [
            model[k] for k in ("yaw_inertia", "hub_mass", "overhang", "yaw_spring", "yaw_damping", "yaw_gain", "yaw_start")
        ]
        if not np.isfinite(values).all() or inertia <= 0 or min(mass, spring, damping) < 0:
            raise ValueError("invalid yaw parameters")
        yaw = "yaw free " + vector(values)
    text = [
        HEADER,
        "aerodynamics " + ("blade_element" if air else "given"),
        f"outputs {len(channels)}",
        "step_range " + vector([model["dt"], *model["stiffness_range"]]),
        f"substeps {model['substeps']}",
        "rotor " + vector([model[x] for x in ("gear", "efficiency", "rotor_inertia")]),
        "shaft " + vector([model[x] for x in ("generator_inertia", "shaft_stiffness", "shaft_damping")]),
        yaw,
        "attitude " + vector([model[x] for x in ("tilt", "cone", "gravity")]),
        "start " + vector([model["azimuth"], model["speed"]]),
    ]
    for name, scale, (kind, blade, weights) in ((c[0], 1.0, c[1:]) for c in channels):
        text.append(f"{name} {scale:.17g} {kind} {blade} {vector(weights)}")
    blocks = {name: model[name] for name in ("k0", "kz", "c0", "cz", "kt", "kw", "arm", "part")}
    for i, a in enumerate("xyz"):
        blocks |= {f"pair {a}{b}": model["pair"][i, j] for j, b in enumerate("xyz")}
    for name, rows in blocks.items():
        text += [name, *map(vector, rows)]
    text += air
    with Path(path).open("x") as stream:
        stream.write("\n".join(text) + "\n")


def model_values(turbine, matrices, dt=0.025, substeps=4, stiffness_range=(-0.02, 0.02),
                 *, lock_yaw=False, yaw_gain=1., yaw_start=3.):
    keys = ("gear", "efficiency", "tilt", "cone", "gravity", "azimuth", "speed")
    keys += ("generator_inertia", "shaft_stiffness", "shaft_damping")
    keys += ("yaw_inertia", "hub_mass", "overhang", "yaw_spring", "yaw_damping")
    return dict(matrices, dt=dt, substeps=substeps, stiffness_range=stiffness_range,
                yaw_free=turbine.yaw_free and not lock_yaw, yaw_gain=yaw_gain, yaw_start=yaw_start,
                **{k: getattr(turbine, k) for k in keys})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fst", type=Path, help="OpenFAST turbine input file")
    parser.add_argument("matrices", type=Path, help="zip holding single/<element order>/*.sum.yaml")
    parser.add_argument("output", type=Path, help="new model file")
    parser.add_argument("--dt", type=float, default=0.025, help="interval of the driver rows")
    parser.add_argument("--substeps", type=int, default=4, help="structural steps per interval")
    parser.add_argument("--stations", type=int, nargs="+", default=[25, 49], help="blade 1 output nodes")
    parser.add_argument(
        "--aerodynamics", choices=("given", "blade_element"), default="given",
        help="loads from the driver table, or computed from a wind section",
    )
    parser.add_argument("--moment-station", type=int, default=25, help="node of the moments with blade_element")
    parser.add_argument("--lock-yaw", action="store_true", help="lock blade_element yaw even when YawDOF is enabled")
    parser.add_argument("--yaw-gain", type=float, default=1.,
                        help="project controller gain in command rate = -gain * yaw (default 1/s)")
    parser.add_argument("--yaw-start", type=float, default=3.,
                        help="project controller time to enable the yaw command rate (default 3 s)")
    parser.add_argument("--yaw-outputs", action="store_true", help="include YawPzn (deg) and YawVzn (deg/s)")
    args = parser.parse_args()
    if not np.isfinite([args.yaw_gain, args.yaw_start]).all():
        parser.error("yaw controller parameters must be finite")
    turbine = Turbine(args.fst)
    matrices = structure(turbine, args.matrices)
    if args.dt <= 0 or args.substeps < 1:
        parser.error("dt and substeps must be positive")
    if not all(1 <= x <= len(turbine.eta) for x in args.stations) or len(set(args.stations)) != len(args.stations):
        parser.error("output nodes must be distinct BeamDyn stations")
    station, air = None, ()
    if args.aerodynamics == "blade_element":
        station = args.moment_station
        if not 1 <= station <= len(turbine.eta):
            parser.error("the moment station must be a BeamDyn station")
        air = air_records(args.fst, args.matrices, station)
    write_physics(
        args.output,
        model_values(turbine, matrices, args.dt, args.substeps, lock_yaw=args.lock_yaw,
                     yaw_gain=args.yaw_gain, yaw_start=args.yaw_start),
        output_channels(matrices["shapes"], args.stations, station, args.yaw_outputs),
        air,
    )
    shown = {k: matrices[k] for k in ("frequency_hz", "kz", "kt", "kw", "arm", "part", "rotor_inertia", "checks")}
    shown["damping_ratio"] = np.diag(matrices["c0"]) / (4 * np.pi * matrices["frequency_hz"])
    print(json.dumps(shown, indent=2, default=lambda x: np.asarray(x).tolist()))


if __name__ == "__main__":
    main()
