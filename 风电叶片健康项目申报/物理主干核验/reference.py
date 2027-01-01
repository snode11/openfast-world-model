"""Offline NREL 5 MW rotor, native observations and comparisons for the physics world model."""

from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np
from scipy.interpolate import BarycentricInterpolator, CubicSpline
from scipy.special import roots_jacobi

HERE = Path(__file__).resolve().parent
WM = HERE.parents[1] / "glue-codes" / "fast-farm" / "world_model"
sys.path[:0] = [str(WM), str(HERE.parent / "模态核验数据")]
from build_physics import ZONE, Blade, Turbine, pick_modes, structure  # noqa: E402
from nrel5mw_drivers import bracket  # noqa: E402
from 曲率指标复算 import constrained_matrix  # noqa: E402

EXAMPLE = WM / "examples" / "nrel5mw"
MATRICES = HERE.parent / "模态核验数据/停机模态复算.zip"
RHO, HUB, TIP = 1.225, 1.5, 63.0
RPM = np.pi / 30
FOILS = "Cylinder1 Cylinder2 DU40_A17 DU35_A17 DU30_A17 DU25_A17 DU21_A17 NACA64_A17"
LENGTH, GRAVITY, DT = 61.5, 9.80665, 0.025
STATION = 24  # zero-based index of B1N025
WINDOW = slice(2, 401)  # 0.05-10 s, where five-point differences exist
NODES = np.r_[-1, roots_jacobi(4, 1, 1)[0], 1]
TILT, PRECONE = np.deg2rad(5), np.deg2rad(2.5)
SPANS = {"0.05-10 s": WINDOW, "0.05-1 s": slice(2, 41), "1-10 s": slice(41, 401)}
EDGE = 10 * np.sqrt(np.finfo(np.float32).eps)  # BEMT_epsilon2 in single precision
OVERHANG = -5.0191  # ElastoDyn input
HUB_HEIGHT = 87.6 + 1.96256 - OVERHANG * np.sin(TILT)
FARM_STEP = 3.0  # DT_Low of the diagnostic runs (s)
GRID_DT, GRID_X0, GRID_DX = 0.1, -76.4, 4.8  # high-resolution grid of the diagnostic runs
AXES = np.eye(3)
SUBSTEPS = 4  # structural steps per output interval
LAST = 400  # last compared sample, 10 s
SPEED_TOLERANCE = 1e-7  # modal speed; about 3e-9 m/s at the tip
HOLD = 10  # iterations after which a node that reaches the lower inflow branch stays on it
PERTURBATIONS = {"base": 0.0, "plus1": 0.01, "minus1": -0.01, "plus2": 0.02, "minus2": -0.02}
SIGNALS = {
    "tip_flap": "B1N049_TDxr", "tip_edge": "B1N049_TDyr", "station_25_flap": "B1N025_TDxr",
    "station_25_edge": "B1N025_TDyr", "tip_flap_velocity": "B1N049_VxRel", "tip_edge_velocity": "B1N049_VyRel",
}
NMODE = 5
DRIVERS = ["PitchB1_deg", "PitchB2_deg", "PitchB3_deg", "GenTq_kNm", "AeroTqB1_kNm", "AeroTqB2_kNm", "AeroTqB3_kNm"]
DRIVERS += [f"AeroB{b}Mode{i}" for b in (1, 2, 3) for i in range(1, NMODE + 1)] + ["Azimuth_deg", "RotSpeed_rpm"]
HEALTHY_LIMIT, DERIVATIVE_LIMIT, START_LIMIT = 0.10, 0.20, 0.05


def rms(values):
    return float(np.sqrt(np.mean(np.square(values))))


def error(estimate, truth):
    return rms(estimate - truth) / rms(truth)


def native_table(path):
    lines = path.read_text(errors="replace").splitlines()
    head = next(i for i, line in enumerate(lines) if line.split()[:1] == ["Time"])
    rows = np.array([line.split() for line in lines[head + 2 :]], float)
    return dict(zip(lines[head].split(), rows.T))


def rotation(p):
    """Rotation matrices of Wiener-Milenkovic parameters."""
    square = (p**2).sum(-1)[..., None, None]
    p0 = 2 - square / 8
    x, y, z = np.moveaxis(p, -1, 0)
    zero = 0 * x
    skew = np.stack([zero, -z, y, z, zero, -x, -y, x, zero], -1).reshape(*x.shape, 3, 3)
    outer = p[..., :, None] * p[..., None, :]
    return ((p0**2 - square) * np.eye(3) + 2 * p0 * skew + 2 * outer) / (4 - p0) ** 2


def gravity(azimuth):
    """Gravity in blade 1 root axes; the shaft points down by the tilt and tips lean upwind."""
    shaft = np.array([np.cos(TILT), 0, -np.sin(TILT)])
    up = np.array([np.sin(TILT), 0, np.cos(TILT)])
    radial = np.cos(azimuth)[:, None] * up + np.sin(azimuth)[:, None] * np.cross(shaft, up)
    z = np.cos(PRECONE) * radial - np.sin(PRECONE) * shaft
    x = np.cos(PRECONE) * shaft + np.sin(PRECONE) * radial
    return -GRAVITY * np.stack([x[:, 2], np.cross(z, x)[:, 2], z[:, 2]], -1)


def section_angle(axes):
    """Rotation of a section about the blade axis as AeroDyn measures it (its y axis)."""
    return np.arctan2(-axes[..., 0, 1], axes[..., 1, 1])


def root_axes(azimuth):
    """Rows x, y, z of the blade 1 root axes in ground axes."""
    shaft = np.array([np.cos(TILT), 0, -np.sin(TILT)])
    up = np.array([np.sin(TILT), 0, np.cos(TILT)])
    radial = np.cos(azimuth)[:, None] * up + np.sin(azimuth)[:, None] * np.cross(shaft, up)
    z = np.cos(PRECONE) * radial - np.sin(PRECONE) * shaft
    x = np.cos(PRECONE) * shaft + np.sin(PRECONE) * radial
    return np.stack([x, np.cross(z, x), z], 1)


def sample_clock(time):
    """Times at which samples read the wind.

    The native inflow of a sample at the end of the first farm step still belongs to that step. The box
    clock jumps there only, so all other samples keep their time.
    """
    return np.where(abs(time - FARM_STEP) < 1e-6, time - 2e-6, time)


def box_wind(box, time, place, offset=True):
    """Wind vector at ground positions (time, point, 3), interpolated like the FAST.Farm turbine grid.

    The grid holds the frozen periodic TurbSim box every GRID_DT and GRID_DX; laterally it coincides
    with the box. In the native runs FAST.Farm v3.5.3 gives the turbine the wind of the second
    low-resolution step during the first one, so the inflow of 0-3 s is that of 3-6 s.
    """
    if box["ID"] != 8:
        raise ValueError("expected a periodic wind box")
    speed, count = box["u"], box["u"].shape[1]
    if offset:
        time = np.where(time < FARM_STEP - 1e-6, time + FARM_STEP, time)
    y, wy = bracket(box["y"], place[..., 1])
    z, wz = bracket(box["z"], place[..., 2])
    late = time[:, None] / GRID_DT
    n = np.floor(late + 1e-6)
    wn = late - n
    m, wm = np.divmod((place[..., 0] - GRID_X0) / GRID_DX, 1)
    out = 0.0
    for dn, bn in ((0, 1 - wn), (1, wn)):
        for dm, bm in ((0, 1 - wm), (1, wm)):
            shift = (GRID_X0 + (m + dm) * GRID_DX) / float(box["uRef"])
            when = (((n + dn) * GRID_DT - shift) / float(box["dt"])) % count
            it = when.astype(int) % count
            jt, ft = (it + 1) % count, when - np.floor(when)
            for dy, by in ((0, 1 - wy), (1, wy)):
                for dz, bz in ((0, 1 - wz), (1, wz)):
                    a, b = speed[:, it, y + dy, z + dz], speed[:, jt, y + dy, z + dz]
                    out = out + bn * bm * by * bz * ((1 - ft) * a + ft * b)
    return np.moveaxis(out, 0, -1)


def aero_rows(folder):
    """Geometry and airfoil records of the 19 AeroDyn nodes."""
    with (folder / "NRELOffshrBsline5MW_AeroDyn_blade.dat").open() as stream:
        rows = [line.split() for line in stream]
    return [x for x in rows if len(x) == 10 and x[0][0].isdigit()][:19]


class BladeElement:
    """Blade geometry and airfoil indices at the aerodynamic nodes."""

    def __init__(self, folder):
        rows = aero_rows(folder)
        span, twist, self.chord, foil = np.array([[float(x[i]) for i in (0, 4, 5, 6)] for x in rows]).T
        self.r, self.twist, self.foil = span + HUB, np.deg2rad(twist), foil.astype(int) - 1


class SkewedElement:
    """Vectorized AeroDyn-equivalent blade element: spline polars, no drag in induction, skewed wake."""

    def __init__(self, folder):
        self.bem = BladeElement(folder)
        self.polars = []
        for name in FOILS.split():
            rows = []
            for line in (folder / "Airfoils" / f"{name}.dat").open(errors="replace"):
                try:
                    row = [float(x) for x in line.split()[:4]]
                except ValueError:
                    continue
                if len(row) == 4 and abs(row[0]) <= 180:
                    rows.append(row)
            table = np.array(rows)
            self.polars.append(CubicSpline(table[:, 0], table[:, 1:], bc_type="natural"))
        self.span = self.bem.r - HUB

    def induction(self, i, phi, vx, vy, theta):
        r, sin, cos = self.bem.r[i], np.sin(phi), np.cos(phi)
        lift = self.polars[self.bem.foil[i]](np.rad2deg(phi - theta))[..., 0]
        tip = np.arccos(np.exp(-1.5 * (TIP - r) / (r * abs(sin))))
        hub = np.arccos(np.exp(-1.5 * (r - HUB) / (HUB * abs(sin))))
        loss = np.maximum(4 / np.pi**2 * tip * hub, 1e-4)
        solidity = 3 * self.bem.chord[i] / (2 * np.pi * r)
        side = np.copysign(1., vx)
        k = side * np.sign(phi) * solidity * lift * cos / (4 * loss * sin**2)
        swirl = side * solidity * lift / (4 * loss * cos)
        # With d = 5/3 - F, Buhl's g1 = g3 + d and g2 = g3 + d**2.
        # Rationalize (g1 - sqrt(g2)) / g3 to keep the residual continuous at g3 = 0.
        g2 = np.maximum(2 * loss * k - loss * (4 / 3 - loss), 1e-12)
        buhl = 1 - 1 / (5 / 3 - loss + np.sqrt(g2))
        with np.errstate(divide="ignore", invalid="ignore"):
            # The reverse propeller-brake region uses 1/(1-a) = 1+k even for trial points outside it.
            axial = np.where((k <= 2 / 3) | ((vx < 0) & (phi > 0)), k / (1 + k), buhl)
            residual = sin / (1 - axial) - vx * cos / vy * (1 - swirl)
        return residual, axial, swirl / (1 - swirl)

    def upper_residuals(self, i, vx, vy, theta):
        """Residuals at the near and far ends of the region with the sign of Vx."""
        side = np.copysign(1., vx)
        return tuple(self.induction(i, side * a, vx, vy, theta)[0] for a in (EDGE, np.pi / 2 - EDGE))

    def solve(self, i, vx, vy, theta, regular=None):
        """Search the momentum region first, then the brake region, reflected for negative Vx.

        A supplied `regular` fixes the branch for perturbations of a reference state.
        """
        if regular is None:
            first, last = self.upper_residuals(i, vx, vy, theta)
            regular = first * last < 0
        side = np.copysign(1., vx)
        low = side * np.where(regular, EDGE, -np.pi / 4)
        high = side * np.where(regular, np.pi / 2 - EDGE, -EDGE)

        def residual(phi):
            return self.induction(i, phi, vx, vy, theta)[0]

        first, last = residual(low), residual(high)
        if (first * last > 0).any() or not (np.isfinite(first) & np.isfinite(last)).all():
            raise ValueError(f"no inflow solution at blade node {i + 1}")
        for _ in range(40):  # Ridders' method
            middle = (low + high) / 2
            half = residual(middle)
            root = np.sqrt(half**2 - first * last)
            with np.errstate(divide="ignore", invalid="ignore"):
                phi = middle + (middle - low) * np.sign(first - last) * half / root
            phi = np.where(np.isfinite(phi), phi, middle)
            value = residual(phi)
            if (abs(value) < 1e-13).all():
                break
            left = half * value < 0
            a = np.where(left, middle, np.where(first * value < 0, low, phi))
            fa = np.where(left, half, np.where(first * value < 0, first, value))
            b = np.where(left | (first * value < 0), phi, high)
            fb = np.where(left | (first * value < 0), value, last)
            low, high, first, last = a, b, fa, fb
        value, axial, swirl = self.induction(i, phi, vx, vy, theta)
        if not (abs(value) <= 1e-10).all():  # a sign change across a pole is not a solution
            raise ValueError(f"inflow angle not converged at blade node {i + 1}")
        reverse = vx < 0
        if np.any(reverse):
            # The flow behind the disk must agree with the chosen momentum or brake state.
            if np.any(reverse & (regular != (axial < 1))):
                raise ValueError(f"no inflow solution at blade node {i + 1}")
            axial = np.where(reverse, np.clip(axial, -1, 1.5), axial)
            swirl = np.where(reverse, np.clip(swirl, -1, 1), swirl)
        return axial, swirl, regular


class NodeElement(SkewedElement):
    """Blade element loads at all nodes with AeroDyn's skewed wake.

    AeroDyn measures the skew angle and its direction from the relative flow averaged over the nodes
    of all blades, does not correct the tip node, whose induction is fixed, and bounds the induction
    factors and the skew correction.
    """

    def __init__(self, folder):
        super().__init__(folder)
        # All polar splines on the union of their breakpoints, where they keep the same polynomials.
        knots = np.unique(np.concatenate([x.x for x in self.polars]))
        width = np.diff(knots)
        parts = []
        for spline in self.polars:
            start = [spline(knots[:-1], order) for order in range(4)]
            parts.append(np.stack([start[0], start[1], start[2] / 2, start[3] / 6]))
        table = np.stack(parts, 2)  # (power, interval, foil, coefficient)
        self.inner = np.arange(1, 18)

        class Columns:
            """Polars of several nodes, picked by the foil number of every column."""

            def __getitem__(self, foils):
                def value(alpha):
                    at = np.clip(np.searchsorted(knots, alpha, "right") - 1, 0, len(width) - 1)
                    a, b, c, d = table[:, at, np.broadcast_to(foils, alpha.shape)]
                    x = (alpha - knots[at])[..., None]
                    return a + x * (b + x * (c + x * d))

                return value

        self.polars, self.foil = Columns(), self.bem.foil

    def solve(self, i, vx, vy, theta, allowed=None):
        """AeroDyn's choice of the inflow branch, except that nodes outside `allowed` take the lower one.

        The load jumps where the upper branch ends, so a time step across that point may have no
        solution that satisfies the choice. The lower branch exists on both sides.
        """
        first, last = self.upper_residuals(i, vx, vy, theta)
        upper = first * last < 0
        return super().solve(i, vx, vy, theta, upper if allowed is None else upper & allowed)

    def __call__(self, vx, vy, theta, skew, branch=None):
        """`skew` holds the skew angle and the cosine between blade and skew direction of every row."""
        load, used, i = np.zeros((3, *vx.shape)), np.ones(vx.shape, bool), self.inner
        axial, swirl = np.ones_like(vx), np.zeros_like(vx)
        axial[:, i], swirl[:, i], used[:, i] = self.solve(
            i, vx[:, i], vy[:, i], theta[:, i], None if branch is None else branch[:, i]
        )
        axial, swirl = np.clip(axial, -1, 1.5), np.clip(swirl, -1, 1)
        chi = (0.6 * axial + 1) * skew[0][:, None]
        chi = np.minimum(chi, np.pi / 2)
        lean = np.tan(chi / 2) * self.bem.r / self.bem.r[-1] * skew[1][:, None]
        lean[:, 0] = 0
        lean[:, -1] *= 0
        axial = axial * (1 + 15 * np.pi / 32 * lean)
        ux, uy = vx * (1 - axial), vy * (1 + swirl)
        phi, chord = np.arctan2(ux, uy), self.bem.chord
        cl, cd, cm = np.moveaxis(self.polars[self.foil](np.rad2deg(phi - theta)), -1, 0)
        pressure = 0.5 * 1.225 * (ux**2 + uy**2) * chord
        load[0] = pressure * (cl * np.cos(phi) + cd * np.sin(phi))
        load[1] = pressure * (cl * np.sin(phi) - cd * np.cos(phi))
        load[2] = pressure * chord * cm
        return load, used


class Endpoints(NodeElement):
    """Record the branch selected from the upper bracket residuals at each node."""

    def solve(self, i, vx, vy, theta, allowed=None):
        if np.any(vx == 0) or np.min(vy) <= 0:
            raise ValueError("nonzero axial and positive tangential inflow required for the offline bracket")
        first, last = self.upper_residuals(i, vx, vy, theta)
        upper = first * last < 0
        if allowed is not None:
            upper &= allowed
        self.used_sample = upper
        return SkewedElement.solve(self, i, vx, vy, theta, upper)


class Sections:
    def __init__(self, inputs):
        folder = inputs / "5MW_Baseline"
        rows = [x.split() for x in (folder / "B1_material.dat").read_text().splitlines()[10:]]
        self.eta = np.array([float(x[0]) for x in rows if len(x) == 1])
        matrices = np.array([x for x in rows if len(x) == 6], float).reshape(-1, 2, 6, 6)
        self.s, self.mass = self.eta * LENGTH, matrices[:, 1, 0, 0]
        self.ei_x, self.ei_y, self.gj = (matrices[:, 0, i, i] for i in (3, 4, 5))
        self.zone = (self.eta >= 0.35) & (self.eta <= 0.55)
        with ZipFile(MATRICES) as bundle:

            def matrix(case, name):
                text = bundle.read(f"single/5/{case}.sum.yaml").decode()
                return constrained_matrix(text.splitlines(), name)

            self.K = matrix("healthy", "K_BD")
            self.dK = (matrix("target-plus", "K_BD") - matrix("target-minus", "K_BD")) / 0.02


class Model:
    first_step_offset = True

    def __init__(self, archive, box):
        self.folder = archive / "baseline-inputs/5MW_Baseline"
        self.blade, self.element, self.box = Sections(archive / "baseline-inputs"), SkewedElement(self.folder), box
        b = self.blade
        self.weight = np.gradient(b.s)
        self.weight[[0, -1]] = (b.s[1] - b.s[0]) / 2, (b.s[-1] - b.s[-2]) / 2
        # The torsion block of the blade matrices is not coupled to the other coordinates.
        self.torsion_k, self.torsion_dk = b.K[5::6, 5::6], b.dK[5::6, 5::6]
        nodal = BarycentricInterpolator(NODES, np.eye(6))
        at = 2 * b.eta - 1
        self.shape = nodal(at)[:, 1:]
        self.slope = nodal.derivative(at)[:, 1:] * 2 / LENGTH

    def nodal_wind(self, state):
        """Ground wind vectors at the 19 deformed aerodynamic nodes."""
        axes, radii = root_axes(state.azimuth), self.element.bem.r
        apex = np.array([OVERHANG * np.cos(TILT), 0, HUB_HEIGHT])
        shift = np.stack(
            [[np.interp(self.element.span, self.blade.s, row) for row in state.motion[..., a]] for a in range(3)],
            -1,
        )
        offset = shift + radii[:, None] * np.array([0, 0, 1.0])
        place = apex + np.einsum("tba,tjb->tja", axes, offset)
        return box_wind(self.box, state.time, place, self.first_step_offset)


def skew(w):
    x, y, z = w
    return np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])


def shaft(turbine, pitch=0.0):
    cone = np.deg2rad(turbine.cone)
    return np.array([np.cos(pitch) * np.cos(cone), np.sin(pitch) * np.cos(cone), np.sin(cone)])


class Structure:
    """Equations of one blade in root axes, on the chosen shapes (node, 6, shape).

    The root axes turn with w = speed * shaft direction - pitch rate * z. The tensors do not depend
    on the pitch, which enters through the shaft direction in root axes.
    """

    def __init__(self, turbine, blade, shapes):
        self.blade, self.turbine = blade, turbine
        flat = shapes.reshape(-1, shapes.shape[-1])
        zone = (turbine.eta >= ZONE[0]) & (turbine.eta <= ZONE[1])
        changed = turbine.section_stiffness * zone[:, None, None]
        scale = turbine.damping[:, None]

        def project(matrix):
            return flat.T @ matrix @ flat

        self.mass = project(blade.mass)
        self.k, self.dk = project(blade.stiffness), project(blade.stiffness_slope)
        self.c = project(blade.assemble(scale * turbine.section_stiffness))
        self.dc = project(blade.assemble(scale * changed))
        lumped, move = blade.mass[0::6, 0::6], shapes[:, :3]
        radius = turbine.hub + blade.height
        self.pair = np.einsum("aki,ab,blj->klij", move, lumped, move)
        self.arm = np.einsum("a,ab,bki->ki", radius, lumped, move)
        self.part = np.einsum("ab,bki->ki", lumped, move)
        slopes = np.einsum("jk,kai->jai", blade.slope, shapes)[:, :2]

        def stiffening(line_load):
            step = (line_load[1:] + line_load[:-1]) / 2 * np.diff(blade.s)
            tension = np.r_[np.cumsum(step[::-1])[::-1], 0]
            return np.einsum("j,jai,jak->ik", blade.weight * tension, slopes, slopes)

        self.spin_tension = stiffening(blade.line_mass * (turbine.hub + blade.s))
        self.weight_tension = stiffening(blade.line_mass)
        self.slopes, self.shape = slopes, np.einsum("jk,kai->jai", blade.shape, move)
        self.turning = np.einsum("jk,kai->jai", blade.shape, shapes[:, 3:])

    def inertia(self, speed, speeding=0.0, pitch=0.0, pitching=0.0, twisting=0.0):
        """Stiffness, damping and load of the inertia forces for given rates."""
        a = shaft(self.turbine, pitch)
        w = speed * a - pitching * AXES[2]
        dw = speeding * a + speed * pitching * np.cross(AXES[2], a) - twisting * AXES[2]
        spin, change = skew(w), skew(dw)
        turn = change + spin @ spin
        stiffness = np.einsum("kl,klij->ij", turn, self.pair)
        stiffness = stiffness + speed**2 * (1 - a[2] ** 2) * self.spin_tension
        return stiffness, 2 * np.einsum("kl,klij->ij", spin, self.pair), -turn[:, 2] @ self.arm

    def coupling(self, pitch):
        """Vector e and matrix E of the angular momentum speed * (...) + dq . (e + E q), with s and Kc."""
        a = shaft(self.turbine, pitch)
        stiffness, damping, load = self.inertia(1.0, pitch=pitch)
        return np.cross(a, AXES[2]) @ self.arm, damping / 2, load, stiffness

    def generalized(self, force, moment):
        """Generalized loads of a distributed force and moment (time, station, 3)."""
        weight = self.blade.weight
        return np.einsum("j,tja,jai->ti", weight, force, self.shape) + np.einsum(
            "j,tja,jai->ti", weight, moment, self.turning
        )


def mode_shapes(blade, count):
    """First count mass-normalized shapes in the physics model's mode order."""
    chosen = pick_modes(blade)[1][:, :count]
    return chosen.reshape(len(blade.nodes), 6, -1)


def outer_integral(density, s):
    """Integral of a sectional density (row, station, 3) from every station to the tip."""
    step = (density[:, 1:] + density[:, :-1]) / 2 * np.diff(s)[:, None]
    out = np.zeros_like(density)
    out[:, :-1] = np.cumsum(step[:, ::-1], 1)[:, ::-1]
    return out


def rotation_matrices(turbine, beam):
    """Station data of the rotations: rotary inertia, bending stiffness and gain of torsional stiffness.

    The matrices are along the section axes without pre-twist. The gain is per unit of axial force.
    """
    turn, stiffness = beam.turn[:, :3, :3], turbine.section_stiffness
    rotary, bending = (turn @ x[:, 3:, 3:] @ turn.swapaxes(1, 2) for x in (turbine.section_mass, stiffness))
    return rotary, bending[:, :2, :2], (stiffness[:, 3, 3] + stiffness[:, 4, 4]) / stiffness[:, 2, 2]


def rotary_couple(rotary, axes, speed, change):
    """Couple per length (row, station, 3) of sections that turn at `speed` (row, 3) with its rate `change`."""
    inertia = axes @ rotary @ axes.swapaxes(-1, -2)
    spun, driven = (np.einsum("rjab,rb->rja", inertia, x) for x in (speed, change))
    return -driven - np.cross(speed[:, None], spun)


def turned_section(bent, angle, turn=None):
    """Section axes with the given section angle, and the turn that a bent section makes to get them.

    The section turns about its own tangent, which therefore stays. The turn, its spin, differs from the
    section angle by the turning of the y axis in bending. `turn` holds the pitch rotations (row, 3, 3)
    if the axes are along root axes that pitch; the section angle is that in axes that do not.
    """
    level = bent if turn is None else np.einsum("rba,rjbc,rcd->rjad", turn, bent, turn)
    cos, sin = np.cos(angle), np.sin(angle)
    x, y = (cos * level[..., 0, k] + sin * level[..., 1, k] for k in (0, 1))
    spin = np.arctan2(y, x)
    cos, sin, zero = np.cos(spin), np.sin(spin), 0 * spin
    about = np.stack([cos, -sin, zero, sin, cos, zero, zero, zero, zero + 1], -1).reshape(*spin.shape, 3, 3)
    return bent @ about, spin


class BeamElement:
    """Section moments as BeamDyn forms them, with the fifth-order element that spans the blade.

    The loads per length become forces and couples at the six nodes of the element. Their moments
    about each node are summed from the tip and interpolated to the stations with the shape functions.
    """

    def __init__(self, s, order=5):
        inner = np.polynomial.legendre.Legendre.basis(order).deriv().roots()
        self.nodes = (np.concatenate([[-1], np.sort(inner.real), [1]]) + 1) / 2 * s[-1]
        n = self.nodes
        self.shape = np.stack([
            np.prod([(s - n[j]) / (n[i] - n[j]) for j in range(order + 1) if j != i], 0) for i in range(order + 1)
        ])
        self.weight = np.zeros(len(s))
        self.weight[1:] += np.diff(s) / 2
        self.weight[:-1] += np.diff(s) / 2
        self.fit = np.linalg.pinv(self.shape.T)  # nodal values of a quintic given at the stations

    def moments(self, force, couple, place):
        """Moments (row, station, 3) of loads per length; all arguments have this shape."""
        f, m = (np.einsum("ij,j,rjc->ric", self.shape, self.weight, x) for x in (force, couple))
        r = np.einsum("ik,rkc->ric", self.fit, place)
        nodal = [(np.cross(r[:, i:] - r[:, [i]], f[:, i:]) + m[:, i:]).sum(1) for i in range(len(self.nodes))]
        return np.einsum("ij,irc->rjc", self.shape, np.array(nodal))


class Rotor:
    """Equations of the rotor, the shaft and three blades for many runs at once (run, blade, ...)."""

    def __init__(self, archive, wind, modes, bands):
        from openfast_toolbox.io import TurbSimFile

        if bands != "nodes":
            raise ValueError("wind must be sampled at the aerodynamic nodes")

        inputs = archive / "baseline-inputs"
        self.turbine = t = Turbine(inputs / "FarmInputs/FFTest_WT1.fst")
        beam = Blade(t, MATRICES)
        shapes = mode_shapes(beam, modes)
        self.model = m = Structure(t, beam, shapes)
        self.rotary, self.bending, self.stretch = rotation_matrices(t, beam)
        self.curving = np.einsum("jk,kai->jai", beam.slope, shapes[:, 3:5])  # derivative of the bending rotations
        self.static = Model(archive, TurbSimFile(str(wind)))  # wind box and static torsion data
        self.element = NodeElement(self.static.folder)
        self.sections = self.static.blade
        self.principal = beam.principal
        s, span = self.sections.s, self.element.span
        self.beam = BeamElement(s)
        self.outward = np.stack([np.interp(s, span, x) for x in np.eye(19)], 1)
        self.inward = np.stack([np.interp(span, s, x) for x in np.eye(49)], 1)
        self.axis = shaft(t)
        self.spin_k, self.spin_c, self.pull = m.inertia(1.0)
        self.lever, self.big = m.coupling(0.0)[:2]
        self.inertia = structure(t, MATRICES)["rotor_inertia"]
        self.generator = t.generator_inertia * t.gear**2
        self.offset = np.stack(
            [np.interp(s, span, x) for x in np.array(self.offsets(self.static.folder)).T], -1
        )

    @staticmethod
    def offsets(folder):
        """Aerodynamic center offsets of the 19 nodes."""
        return [[float(x[1]), float(x[2]), 0.0] for x in aero_rows(folder)]

    # Equations of motion. q and v have the shape (run, blade, mode).

    def gravity(self, psi):
        """Gravity along the root axes of every blade and its derivative in the azimuth."""
        angles = psi[:, None] + 2 * np.pi * np.arange(3) / 3

        def pull(angle):
            return -self.turbine.gravity * root_axes(angle.ravel())[:, :, 2].reshape(*angle.shape, 3)

        # The axial and radial parts turn with the azimuth, so a quarter turn gives the derivative.
        return pull(angles), (pull(angles + np.pi / 2) - pull(angles - np.pi / 2)) / 2

    def blade_matrices(self, h, omega, g):
        m, w = self.model, omega[:, None, None, None]
        change = np.zeros((len(omega), 3, 1, 1))
        change[:, 0, 0, 0] = h
        damping = m.c + change * m.dc + w * self.spin_c
        stiffness = m.k + change * m.dk + w**2 * self.spin_k + g[..., 2, None, None] * m.weight_tension
        return damping, stiffness

    def rotor_terms(self, omega, q, v, g, dg, torque):
        """Mass and load of the rotor equation, without the shaft torque and the modal accelerations."""
        m = self.model
        soft, kw = q @ self.spin_k, q @ m.weight_tension
        mass = self.inertia + (2 * q @ self.pull - (soft * q).sum(-1)).sum(1)
        load = torque.sum(1) - 2 * omega * (v @ self.pull - (soft * v).sum(-1)).sum(1)
        load += (dg * (q @ m.part.T)).sum((1, 2)) - (dg[..., 2] * (kw * q).sum(-1)).sum(1) / 2
        return mass, load

    def shortening(self, q, v, omega, pitch=0., pitch_rate=0.):
        """Cross inertia, blade force and shaft torque excluding the acceleration terms.

        v is q' in root axes. The rollout uses zero pitch; the other arguments allow evaluation
        at a pitching instant. The gradient and rate of sigma use the same trapezoids as kinematics.
        """
        m, blade = self.model, self.model.blade
        slope = np.einsum("sai,...i->...sa", m.slopes, q)
        velocity = np.einsum("sai,...i->...sa", m.slopes, v)

        def integral(x):
            step = (x[..., 1:] + x[..., :-1]) * (np.diff(blade.s) / 2)
            return np.concatenate([np.zeros_like(x[..., :1]), step.cumsum(-1)], -1)

        grad = integral(np.einsum("...sa,sai->...is", slope, m.slopes))
        sigma = integral((slope**2).sum(-1)) / 2
        rate = integral((slope * velocity).sum(-1))
        quadratic = integral((velocity**2).sum(-1))
        x, y = m.shape[:, 0], m.shape[:, 1]
        cos, sin = (fun(pitch)[..., None, None] * self.axis[0] for fun in (np.cos, np.sin))
        c = cos * y - sin * x
        dc = -np.asarray(pitch_rate)[..., None, None] * (sin * y + cos * x)
        mass = blade.weight * blade.line_mass

        def coefficient(phi):
            return (np.einsum("...s,...si->...i", mass * sigma, phi)
                    - np.einsum("...s,...is->...i", mass * (phi @ q[..., None])[..., 0], grad))

        cross = coefficient(c)
        turning = coefficient(dc)
        cq, cv = ((c @ u[..., None])[..., 0] for u in (q, v))
        force = 2 * (np.einsum("...s,...is->...i", mass * cv, grad)
                     - np.einsum("...s,...si->...i", mass * rate, c))
        torque = (mass * quadratic * cq).sum(-1) - (turning * v).sum(-1)
        return cross, omega[:, None, None] * (force - turning), torque.sum(1)

    def step(self, x, h, dt, middle, loads, guess):
        """Implicit midpoint of one structural step. `loads` maps a midpoint to forces and torques."""
        n, runs, half = len(self.model.k), len(h), dt / 2
        free = ~middle.prescribed
        t = self.turbine
        ks, cs = t.shaft_stiffness, t.shaft_damping
        back = cs + half * ks
        scale = 1 + back * half / self.generator
        brake = t.gear * middle.generator
        speed, accel, force, torque = guess
        size = 3 * n + 1
        for count in range(60):
            omega = np.where(free, x.omega + half * accel, middle.omega)
            psi = np.where(free, x.psi + half * omega, middle.psi)
            q = x.q + half * speed
            g, dg = self.gravity(psi)
            damping, stiffness = self.blade_matrices(h, omega, g)
            push = omega[:, None, None] ** 2 * self.pull + g @ self.model.part
            reach = self.lever + q @ self.big.T
            mass, load = self.rotor_terms(omega, q, speed, g, dg, torque)
            if middle.computed:
                cross, extra, reaction = self.shortening(q, speed, omega)
                reach += cross
                push += extra
                load += reaction
            # Shaft torque = held + back / scale * midpoint rotor speed.
            held = (ks * x.twist - back * (x.gen - half * brake / self.generator)) / scale
            left, right = np.zeros((runs, size, size)), np.zeros((runs, size))
            for b in range(3):
                at = slice(n * b, n * b + n)
                left[:, at, at] = np.eye(n) / half + damping[:, b] + half * stiffness[:, b]
                left[:, at, -1] = left[:, -1, at] = reach[:, b]
                left[:, -1, at] /= half
                right[:, at] = force[:, b] + push[:, b] + x.v[:, b] / half
                right[:, at] -= np.einsum("rij,rj->ri", stiffness[:, b], x.q[:, b])
            left[:, -1, -1] = mass + half * back / scale
            right[:, -1] = load - held - back / scale * x.omega + (reach * x.v).sum((1, 2)) / half
            left[~free, -1], right[~free, -1] = np.eye(size)[-1], middle.accel[~free]
            out = np.linalg.solve(left, right[..., None])[..., 0]
            new, faster = out[:, :-1].reshape(runs, 3, n), out[:, -1]
            moved = max(abs(new - speed).max(), abs(faster - accel).max())
            speed, accel = new, faster
            state = SimpleNamespace(
                time=middle.time, h=h, psi=psi, omega=omega, q=x.q + half * speed, v=speed,
                rate=(speed - x.v) / half, accel=accel, gravity=g,
            )
            force, torque, settled = loads(state, count)
            if moved < SPEED_TOLERANCE and settled:
                break
        else:
            raise ValueError(f"midpoint not converged at {middle.time[0]:.4f} s: {moved:.1e}")
        omega = np.where(free, x.omega + half * accel, middle.omega)
        twisting = (held + back / scale * omega - ks * x.twist) / back
        shaft_torque = held + back / scale * omega
        end = SimpleNamespace(
            q=x.q + dt * speed, v=2 * speed - x.v,
            omega=x.omega + dt * accel, psi=x.psi + dt * (x.omega + half * accel),
            twist=x.twist + dt * twisting, gen=x.gen + dt * (shaft_torque - brake) / self.generator,
        )
        return end, (speed, accel, force, torque), count + 1

    # Aerodynamic loads of the computed motion. Rows are the blades of all runs.

    def kinematics(self, state):
        """Position, velocity and acceleration of the 49 stations along the root axes, and the slopes."""
        m, n = self.model, len(self.model.k)
        q, v, rate = (x.reshape(-1, n) for x in (state.q, state.v, state.rate))
        move, moving, faster = (np.einsum("jai,ri->rja", m.shape, x) for x in (q, v, rate))
        a, b, c = (np.einsum("jai,ri->rja", m.slopes, x) for x in (q, v, rate))
        for out, density in (
            (move, (a**2).sum(-1) / 2), (moving, (a * b).sum(-1)), (faster, (b**2 + a * c).sum(-1)),
        ):
            out[:, 1:, 2] -= np.cumsum((density[:, 1:] + density[:, :-1]) / 2 * np.diff(self.sections.s), 1)
        place = move + (self.sections.s + self.turbine.hub)[:, None] * np.array([0, 0, 1.0])
        omega, accel = (np.repeat(x, 3)[:, None, None] for x in (state.omega, state.accel))
        around = np.cross(self.axis, place)
        velocity = moving + omega * around
        acceleration = faster + 2 * omega * np.cross(self.axis, moving) + accel * around
        acceleration += omega**2 * np.cross(self.axis, around)
        return move, place, velocity, acceleration, np.einsum("jai,ri->rja", m.turning, q)

    @staticmethod
    def bent_axes(turning):
        """Section axes (columns) after bending alone: the shortest turn of z onto the local tangent."""
        x, y = turning[..., 1], -turning[..., 0]
        z = np.sqrt(1 - x**2 - y**2)
        k = 1 / (1 + z)
        rows = [1 - k * x**2, -k * x * y, x, -k * x * y, 1 - k * y**2, y, -x, -y, z]
        return np.stack(rows, -1).reshape(*x.shape, 3, 3)

    def bending_forces(self, q, force, h, spin):
        """Modal forces of the axial air load and of the exact bending curvature, (row, mode).

        The spanwise component of the air loads outboard of a station is a tension on the slope there.
        An inextensible blade with the bending rotation a = (x, y) has the curvature a' + e, where
        e = g (a . a') a and g = 1 / (z + z^2) with z^2 = 1 - |a|^2. The linear stiffness contains the
        energy of a' alone, for sections that do not twist. The bending stiffness turns with the spin of
        the sections, which is fixed in the derivative of the energy.
        """
        m, w = self.model, self.model.blade.weight
        gain = np.where(self.sections.zone, 1 + h[:, None], 1.0)
        turned, change, slope = (np.einsum("jai,ri->rja", x, q) for x in (m.turning[:, :2], self.curving, m.slopes))
        z = np.sqrt(1 - (turned**2).sum(-1))
        g, both = 1 / (z + z**2), (turned * change).sum(-1)
        extra = (g * both)[..., None] * turned
        c, s = np.cos(spin), np.sin(spin)
        about = np.stack([c, -s, s, c], -1).reshape(*spin.shape, 2, 2)
        stiffness = about @ self.bending @ about.swapaxes(-1, -2)
        moment = gain[..., None] * np.einsum("rjab,rjb->rja", stiffness, change + extra)
        added = moment - gain[..., None] * np.einsum("jab,rjb->rja", self.bending, change)
        along = (moment * turned).sum(-1)
        on_change = added + (g * along)[..., None] * turned
        on_turned = (g * both)[..., None] * moment + (g * along)[..., None] * change
        on_turned += (g**2 * (1 + 2 * z) / z * along * both)[..., None] * turned
        tension = outer_integral(force, self.sections.s)[..., 2]
        out = np.einsum("j,rj,rja,jai->ri", w, tension, slope, m.slopes)
        out += np.einsum("j,rja,jai->ri", w, on_change, self.curving)
        return -out - np.einsum("j,rja,jai->ri", w, on_turned, m.turning[:, :2])

    def torsion(self, moments, axes, h, force):
        """Static section angle for given root-axis moments and axial forces at the stations.

        Axial force increases the torsional stiffness of each section.
        """
        b, rig = self.sections, self.static
        gain = np.where(b.zone, 1 + h[:, None], 1.0)
        local = np.einsum("rjba,rjb->rja", axes, moments)
        cos, sin = np.cos(self.principal), np.sin(self.principal)
        kx = (cos * local[..., 0] - sin * local[..., 1]) / (b.ei_x * gain)
        ky = (sin * local[..., 0] + cos * local[..., 1]) / (b.ei_y * gain)
        curvature = np.stack([cos * kx + sin * ky, -sin * kx + cos * ky, local[..., 2] / (b.gj * gain)], -1)
        steps = (curvature[:, :-1] + curvature[:, 1:]) / 2 * np.diff(b.s)[:, None]
        x, y, z = np.moveaxis(steps, -1, 0)
        zero = 0 * x
        skew = np.stack([zero, -z, y, z, zero, -x, -y, x, zero], -1).reshape(*x.shape, 3, 3)
        turns = np.eye(3) + skew + skew @ skew / 2
        frame, frames = np.broadcast_to(np.eye(3), (len(h), 3, 3)), []
        for j in range(turns.shape[1]):
            frame = frame @ turns[:, j]
            frames.append(frame)
        angle = np.zeros(local.shape[:2])
        angle[:, 1:] = section_angle(np.stack(frames, 1)) - np.cumsum(z, 1)
        drive = (local[..., 2] * rig.weight) @ rig.slope
        stiffness = rig.torsion_k + h[:, None, None] * rig.torsion_dk
        gained = rig.weight * self.stretch * (axes[..., 2] * force).sum(-1)
        stiffness = stiffness + np.einsum("rj,ja,jb->rab", gained, rig.slope, rig.slope)
        return np.linalg.solve(stiffness, drive[..., None])[..., 0] @ rig.shape.T + angle

    @staticmethod
    def skew(flow, frame):
        """Angle from the shaft to the mean relative flow; cosine from its in-plane part to every blade."""
        axis = np.array([np.cos(TILT), 0, -np.sin(TILT)])
        mean = np.einsum("rba,rnb->rna", frame, flow).mean(1).reshape(-1, 3, 3).mean(1).repeat(3, 0)
        along, radial = mean @ axis, frame[:, 2]
        flat = mean - along[:, None] * axis
        radial = radial - (radial @ axis)[:, None] * axis
        size = np.linalg.norm(flat, axis=1)
        return np.arctan2(size, along), (radial * flat).sum(1) / np.linalg.norm(radial, axis=1) / size

    def sample_wind(self, azimuth, time, move):
        """Ground-frame vectors at the computed azimuth and deformed positions."""
        sampling = SimpleNamespace(azimuth=azimuth, time=time, motion=move)
        return self.static.nodal_wind(sampling)

    def aerodynamics(self, state, angle, branch=None):
        """Loads for a given section angle, and the section angle that these loads produce.

        `modal` is the force in the blade equations, `air` its part that is the projection of the air loads.
        """
        runs, s = len(state.h), self.sections.s
        move, place, velocity, acceleration, turning = self.kinematics(state)
        azimuth = (state.psi[:, None] + 2 * np.pi * np.arange(3) / 3).ravel()
        frame, time = root_axes(azimuth), np.repeat(state.time, 3)
        axes, turned = turned_section(self.bent_axes(turning), angle)
        # AeroDyn's nodes are the aerodynamic centers. The velocity there leaves out the elastic rotation rates.
        center = np.einsum("rjab,jb->rja", axes, self.offset)
        velocity = velocity + np.repeat(state.omega, 3)[:, None, None] * np.cross(self.axis, center)
        wind = self.sample_wind(azimuth, time, move + center)
        flow = np.einsum("rab,rjb->rja", frame, wind) - np.einsum("nj,rja->rna", self.inward, velocity)
        slope = np.arctan2(axes[..., 0, 2], axes[..., 2, 2])
        tilt = slope @ self.inward.T
        vx = flow[..., 0] * np.cos(tilt) - flow[..., 2] * np.sin(tilt)
        theta = self.element.bem.twist - angle @ self.inward.T
        load, used = self.element(vx, flow[..., 1], theta, self.skew(flow, frame), branch)
        normal, tangential, pitching = load @ self.outward.T
        cos, sin = np.cos(slope), np.sin(slope)
        force = np.stack([normal * cos, -tangential, -normal * sin], -1)
        couple = np.cross(center, force) + pitching[..., None] * np.stack([sin, 0 * sin, cos], -1)
        h = np.zeros(3 * runs)
        h[::3] = state.h
        air = self.model.generalized(force, couple)
        modal = air + self.bending_forces(state.q.reshape(air.shape), force, h, turned)
        weight = self.model.blade.weight
        torque = ((np.cross(place, force) + couple) @ self.axis @ weight).reshape(runs, 3)
        # Moments at every station from the loads, weight and inertia outboard of it. The couple of the rotary
        # inertia belongs to the rotation of the root axes. It enters here only, because the modal masses and
        # the rotor inertia already contain the rotary inertia.
        total = force + self.sections.mass[:, None] * (state.gravity.reshape(-1, 1, 3) - acceleration)
        spin = (np.repeat(x, 3)[:, None] * self.axis for x in (state.omega, state.accel))
        couple = couple + rotary_couple(self.rotary, axes, *spin)
        outward = outer_integral(total, s)
        moments = outer_integral(np.cross(place, total) + couple, s) - np.cross(place, outward)
        return SimpleNamespace(
            modal=modal.reshape(runs, 3, -1), air=air.reshape(runs, 3, -1), torque=torque, moments=moments,
            axes=axes, used=used, vx=vx, angle=self.torsion(moments, axes, h, outward), density=(total, couple, place),
        )

    def coupled_loads(self, memory):
        """Loads for `step`, iterated together with the static torsion; `memory` keeps the last angle."""

        def loads(state, count):
            if count == 0:
                memory.branch = None
            out = self.aerodynamics(state, memory.angle, memory.branch)
            if count >= HOLD:
                upper = memory.used if memory.branch is None else memory.branch
                memory.branch = out.used & upper
                memory.held += np.count_nonzero(memory.branch != upper)
            change, memory.angle, memory.used = abs(out.angle - memory.angle).max(), out.angle, out.used
            return out.modal, out.torque, change < 1e-9

        return loads

    def start(self, h, psi, omega):
        """Static blades under weight and centrifugal force, without aerodynamic loads."""
        g = self.gravity(psi)[0]
        _, stiffness = self.blade_matrices(h, omega, g)
        push = omega[:, None, None] ** 2 * self.pull + g @ self.model.part
        q = np.linalg.solve(stiffness, push[..., None])[..., 0]
        return SimpleNamespace(q=q, v=0 * q, psi=psi, omega=omega, twist=0 * omega, gen=omega)

    def run(self, cases, given=None, substeps=SUBSTEPS, last=LAST):
        """States at the samples (time, run, ...). `cases` lists (native case, h, prescribed rotor).

        `given` holds modal loads (time, run, 3, mode) and torques (time, run, 3) that replace the
        blade element loads.
        """
        h = np.array([x[1] for x in cases])
        prescribed = np.array([x[2] for x in cases])
        azimuth, speed = (np.stack([getattr(x[0], k)[: last + 1] for x in cases], 1) for k in ("azimuth", "speed"))
        generator = np.stack([x[0].data["GenTq"][: last + 1] * 1e3 for x in cases], 1)
        x = self.start(h, np.full(len(h), np.deg2rad(self.turbine.azimuth)), np.full(len(h), self.turbine.speed * RPM))
        if abs(azimuth[0] - x.psi).max() > 1e-6 or abs(speed[0] - x.omega).max() > 1e-6:
            raise ValueError("the native runs do not start from the azimuth and speed of the input file")
        if any(x[0].data[f"BlPitch{b}"][: last + 1].any() for x in cases for b in (1, 2, 3)):
            raise ValueError("these equations assume zero pitch")
        # A free rotor must not read the native motion after the start.
        azimuth[1:, ~prescribed] = speed[1:, ~prescribed] = np.nan
        n = len(self.model.k)
        guess = (0 * x.v, 0 * h, np.zeros((len(h), 3, n)), np.zeros((len(h), 3)))
        memory = SimpleNamespace(angle=np.zeros((3 * len(h), 49)), branch=None, used=None, held=0)
        samples, counts, dt, past = [x], [], DT / substeps, []
        for i in range(last):
            for j in range(substeps):
                share = (j + 0.5) / substeps

                def at(values):
                    return (1 - share) * values[i] + share * values[i + 1]

                middle = SimpleNamespace(
                    computed=given is None, time=np.full(len(h), (i + share) * DT), prescribed=prescribed, psi=at(azimuth), omega=at(speed),
                    accel=(speed[i + 1] - speed[i]) / DT, generator=at(generator),
                )
                if given is None:
                    loads = self.coupled_loads(memory)
                else:
                    now = at(given[0]), at(given[1])
                    guess = (*guess[:2], *now)

                    def loads(state, count, now=now):
                        return *now, True

                x, guess, count = self.step(x, h, dt, middle, loads, guess)
                counts.append(count)
                # Start the next step from the quadratic extrapolation of the last three midpoints.
                past = [*past[-2:], (*guess, memory.angle)]
                if len(past) == 3:
                    *guess, memory.angle = (3 * c - 3 * b + a for a, b, c in zip(*past))
            x.psi, x.omega = (np.where(prescribed, a[i + 1], b) for a, b in ((azimuth, x.psi), (speed, x.omega)))
            samples.append(x)
        out = SimpleNamespace(**{k: np.stack([getattr(s, k) for s in samples]) for k in vars(x)})
        if not all(np.isfinite(x).all() for x in vars(out).values()):
            raise ValueError("the computed states are not finite")
        out.h, out.prescribed, out.generator, out.azimuth, out.speed = h, prescribed, generator, azimuth, speed
        out.iterations, out.held = np.mean(counts), memory.held
        return out

    def settle(self, states, runs):
        """Loads, accelerations and moments at the samples of the chosen runs, from the continuous equations.

        `station_25_moment` is formed as BeamDyn forms the native channel, `station_25_physical_moment`
        is the integral of the loads outboard of the station. `modal` is the projection of the air loads.
        """
        t, times = self.turbine, len(states.psi)

        def flat(x):
            return x[:, runs].reshape(times * len(runs), *x.shape[2:])

        q, v, psi, omega, twist, gen = (flat(getattr(states, k)) for k in ("q", "v", "psi", "omega", "twist", "gen"))
        h, prescribed = (np.tile(x[runs], times) for x in (states.h, states.prescribed))
        change = flat(np.gradient(states.speed, DT, axis=0, edge_order=2))
        g, dg = self.gravity(psi)
        damping, stiffness = self.blade_matrices(h, omega, g)
        own = omega[:, None, None] ** 2 * self.pull + g @ self.model.part
        own = own - np.einsum("rbij,rbj->rbi", damping, v) - np.einsum("rbij,rbj->rbi", stiffness, q)
        cross, extra, reaction = self.shortening(q, v, omega)
        reach = self.lever + q @ self.big.T + cross
        own += extra
        state = SimpleNamespace(
            time=sample_clock(np.repeat(DT * np.arange(times), len(runs))), h=h, psi=psi, omega=omega,
            q=q, v=v, rate=0 * q, accel=0 * omega, gravity=g,
        )
        brake = t.shaft_stiffness * twist + t.shaft_damping * (omega - gen)
        angle, branch, used = np.zeros((3 * len(h), 49)), None, None
        for count in range(60):
            out = self.aerodynamics(state, angle, branch)
            if count == HOLD:
                branch = out.used & used
            elif count > HOLD:
                branch &= out.used
            push = out.modal + own
            mass, load = self.rotor_terms(omega, q, v, g, dg, out.torque)
            accel = (load + reaction - brake - (reach * push).sum((1, 2))) / (mass - (reach**2).sum((1, 2)))
            state.accel = np.where(prescribed, change, accel)
            state.rate = push - state.accel[:, None, None] * reach
            moved, angle, used = abs(out.angle - angle).max(), out.angle, out.used
            if moved < 1e-9:
                break
        else:
            raise ValueError(f"sampled loads not converged: {moved:.1e} rad")
        first = slice(0, None, 3)  # blade 1
        axes, moments, twist = out.axes[first, STATION], out.moments[first], self.principal[STATION]
        nodal = self.beam.moments(*(x[first] for x in out.density))

        def runwise(x):
            return x.reshape(times, len(runs), *x.shape[1:])

        def flapwise(moments):
            x, y, _ = np.einsum("rba,rb->ar", axes, moments[:, STATION])
            return runwise(np.sin(twist) * x + np.cos(twist) * y)

        return dict(
            station_25_moment=flapwise(nodal), station_25_physical_moment=flapwise(moments),
            root_moment=runwise(moments[:, 0, 1]), modal=runwise(out.air[:, 0]), torque=runwise(out.torque),
            torsion=runwise(angle[first]), vx=runwise(out.vx[first]),
        )


class Diagnostic:
    def __init__(self, path):
        data = native_table(path)
        keep = data["Time"] <= 10.1 + 1e-9

        def beam(name):
            head, tail = name[:-1], name[-1]
            columns = [[data[f"B1N{j:03d}_{head}{a}{tail}"][keep] for j in range(1, 50)] for a in "xyz"]
            return np.array(columns).transpose(2, 1, 0)

        self.motion, self.velocity = beam("TDr"), beam("TVr")
        self.my = data["B1N025_MyL"][keep]


class Case:
    """Native rotor motion, blade motion and section moment of one diagnostic run."""

    def __init__(self, path, sections, folder, turbine):
        d, data = Diagnostic(path), native_table(path)
        keep = slice(0, len(d.my))
        self.data, self.d = data, d
        self.azimuth = np.unwrap(np.deg2rad(data["Azimuth"][keep]))
        self.speed = data["RotSpeed"][keep] * RPM
        self.radius, self.axis = (sections.s + turbine.hub)[:, None] * AXES[2], shaft(turbine)
        self.moving = d.velocity - self.speed[:, None, None] * np.cross(self.axis, self.radius + d.motion)


def seen(model, q, v):
    return dict(
        tip_flap=q @ model.shape[-1, 0], tip_edge=q @ model.shape[-1, 1],
        station_25_flap=q @ model.shape[STATION, 0], station_25_edge=q @ model.shape[STATION, 1],
        tip_flap_velocity=v @ model.shape[-1, 0], tip_edge_velocity=v @ model.shape[-1, 1],
    )


def native_seen(case):
    return dict(
        tip_flap=case.d.motion[:, -1, 0], tip_edge=case.d.motion[:, -1, 1],
        station_25_flap=case.d.motion[:, STATION, 0], station_25_edge=case.d.motion[:, STATION, 1],
        tip_flap_velocity=case.moving[:, -1, 0], tip_edge_velocity=case.moving[:, -1, 1],
    )


def half_difference(runs, percent):
    plus, minus = runs[f"plus{percent}"], runs[f"minus{percent}"]
    return {x: (plus[x] - minus[x]) / 2 for x in plus}


def compare(result, truth):
    """Healthy errors and errors of the perturbation half differences in every window."""
    out = {}
    for w, span in SPANS.items():
        base, true = result["base"], truth["base"]
        out[w] = dict(
            healthy={
                x: dict(
                    rmse=rms((base[x] - true[x])[span]), bias=float((base[x] - true[x])[span].mean()),
                    native_std=float(true[x][span].std()),
                    rmse_over_native_std=rms((base[x] - true[x])[span]) / true[x][span].std(),
                )
                for x in true
            },
            native_half_difference_rms_1pct={x: rms(v[span]) for x, v in half_difference(truth, 1).items()},
            half_difference_error={
                f"+-{p}%": {
                    x: error(v[span], half_difference(truth, p)[x][span]) for x, v in half_difference(result, p).items()
                }
                for p in (1, 2)
            },
        )
    return out


def window_errors(values, truth):
    """RMSE, mean difference and native standard deviation by window."""
    out = {}
    for w, span in SPANS.items():
        gap, std = (values - truth)[span], truth[span].std()
        out[w] = dict(rmse=rms(gap), bias=float(gap.mean()), rmse_over_native_std=rms(gap) / float(std))
    return out


def rotor_series(rotor, states, run):
    """Rotor and generator outputs of one run in the units of the native channels."""
    t, omega, gen = rotor.turbine, states.omega[:, run], states.gen[:, run]
    torque = t.shaft_stiffness * states.twist[:, run] + t.shaft_damping * (omega - gen)
    return dict(
        RotSpeed=omega / RPM, GenSpeed=gen * t.gear / RPM, LSShftMxa=torque / 1e3,
        GenPwr=t.efficiency * states.generator[:, run] * gen * t.gear / 1e3,
    )


def step_ratios(coarse, fine):
    """Change after halving the step over the error to the native run; the limit is 1/10."""
    a, b, c = coarse["series"], fine["series"], coarse["truth"]
    sets = {"healthy": (a["base"], b["base"], c["base"])}
    for p in (1, 2):
        sets[f"half difference +-{p}%"] = [half_difference(x, p) for x in (a, b, c)]
    sets["rotor"] = coarse["rotor"], fine["rotor"], coarse["native_rotor"]
    signal = {w: {} for w in SPANS}
    for w, span in SPANS.items():
        for p in (1, 2):
            x, y, z = (part["tip_flap"][span] for part in sets[f"half difference +-{p}%"])
            signal[w][f"+-{p}%"] = rms(x - y) / rms(z)
    out = {
        w: {
            name: {k: rms((x[k] - y[k])[span]) / rms((x[k] - z[k])[span]) for k in x}
            for name, (x, y, z) in sets.items()
        }
        for w, span in SPANS.items()
    }
    return out | dict(tip_flap_derivative_change_over_native_signal=signal)


class Backend:
    """Calls of the compiled command in one folder."""

    def path(self):
        return self.folder / f"file{next(self.count)}"

    def table(self, values, names):
        path = self.path()
        rows = np.column_stack((DT * np.arange(len(values)), values))
        np.savetxt(path, rows, fmt="%.17g", comments="", header="Time " + " ".join(names))
        return path

    def call(self, mode, h, drivers, *extra, substeps=SUBSTEPS):
        output = self.path()
        command = [self.executable, "--world-model", mode, self.models[substeps], h, drivers, output, *extra]
        subprocess.run([str(x) for x in command], check=True, capture_output=True, text=True)
        return output

    def series(self, *arguments, **options):
        return np.loadtxt(self.call(*arguments, **options), skiprows=1)[:, 1:]

    def signals(self, rows, first=0):
        return {k: rows[:, first + self.names.index(v)] for k, v in SIGNALS.items()}


def gate(result):
    """Thresholds of the response to given loads, for every window and perturbation size on its own."""
    rows = {}
    for window, entry in result.items():
        for name in ("tip_flap", "tip_edge"):
            rows[f"healthy {name}, {window}"] = entry["healthy"][name]["rmse_over_native_std"], HEALTHY_LIMIT
        for size, errors in entry["half_difference_error"].items():
            rows[f"tip_flap derivative {size}, {window}"] = errors["tip_flap"], DERIVATIVE_LIMIT
    return {k: dict(error=v, limit=limit, passed=bool(v <= limit)) for k, (v, limit) in rows.items()}


def start_checks(runs, truth):
    out = {}
    first = {k: {x: v[x][0] for x in ("tip_flap", "tip_edge")} for k, v in runs.items()}
    native = {k: {x: v[x][0] for x in ("tip_flap", "tip_edge")} for k, v in truth.items()}
    for x in ("tip_flap", "tip_edge"):
        ours, theirs = ((s["plus1"][x] - s["minus1"][x]) / 2 for s in (first, native))
        out[x] = dict(
            healthy_m=first["base"][x], native_m=native["base"][x],
            healthy_relative_error=abs(first["base"][x] / native["base"][x] - 1),
            half_difference_1pct_m=ours, native_half_difference_1pct_m=theirs,
            half_difference_absolute_error_m=abs(ours - theirs), half_difference_relative_error=abs(ours / theirs - 1),
        )
    limits = (out["tip_flap"]["healthy_relative_error"], out["tip_edge"]["healthy_relative_error"])
    out["healthy_and_flap_derivative_within_5pct"] = bool(
        max(*limits, out["tip_flap"]["half_difference_relative_error"]) <= START_LIMIT
    )
    out["edge_derivative_within_5pct"] = bool(out["tip_edge"]["half_difference_relative_error"] <= START_LIMIT)
    return out
