"""Check the dual-window moment gate with radial inflow, skewed-wake BEM and dynamic torsion.

Every row replaces one more native quantity by what the reduced model can compute.
Inputs and coefficients come from the turbine files; nothing is fitted. Bending motion
and acceleration still come from the native runs. Writes JSON to stdout.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
import copy
import json
from functools import lru_cache
from multiprocessing import get_context
from pathlib import Path
import sys

import numpy as np
from scipy.interpolate import BarycentricInterpolator, CubicSpline
from scipy.linalg import eigh

from moment_budget import PAIRS, PRECONE, SPANS, TILT, Diagnostic
from moment_checks import DT, LENGTH, MODE_SETS, NODES, STATION, Blade, error, rate
from physics_checks import EXAMPLE, FOILS, HUB, RHO, RPM, TIP, BladeElement, native_table

sys.path.insert(0, str(EXAMPLE.parents[1]))
from nrel5mw_drivers import bracket  # noqa: E402

GATE = 0.20
SKEW = 15 * np.pi / 32  # Pitt-Peters constant, AeroDyn default
EDGE = 10 * np.sqrt(np.finfo(np.float32).eps)  # BEMT_epsilon2 in single precision
OVERHANG = -5.0191  # ElastoDyn input
HUB_HEIGHT = 87.6 + 1.96256 - OVERHANG * np.sin(TILT)
FARM_STEP = 3.0  # DT_Low of the diagnostic runs (s)
GRID_DT, GRID_X0, GRID_DX = 0.1, -76.4, 4.8  # high-resolution grid of the diagnostic runs
SAMPLES = np.array([0.35, 0.55, 0.75, 0.9])  # radii used by the existing driver tables


def section_angle(axes):
    """Rotation of a section about the blade axis as AeroDyn measures it (its y axis)."""
    return np.arctan2(-axes[..., 0, 1], axes[..., 1, 1])


class SkewedElement:
    """Vectorized AeroDyn-equivalent blade element: spline polars, no drag in induction, skewed wake."""

    skewed_wake = tip_node = True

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

    def __call__(self, vx, vy, theta, azimuth, branch=None):
        """Normal, tangential and pitching load per length at the 19 nodes (time, node), and the branch."""
        load, used = np.zeros((3, *vx.shape)), np.ones(vx.shape, bool)
        # AeroDyn fixes full axial induction at the root and tip nodes; the root node carries no load.
        for i in range(1, 19 if self.tip_node else 18):
            x, y, t = vx[:, i], vy[:, i], theta[:, i]
            axial, swirl = np.ones_like(x), np.zeros_like(x)
            if i < 18:
                axial, swirl, used[:, i] = self.solve(i, x, y, t, None if branch is None else branch[:, i])
            chi = (0.6 * axial + 1) * TILT
            axial = axial * (1 + self.skewed_wake * SKEW * np.tan(chi / 2) * self.bem.r[i] / TIP * np.cos(azimuth))
            ux, uy = x * (1 - axial), y * (1 + swirl)
            phi, chord = np.arctan2(ux, uy), self.bem.chord[i]
            cl, cd, cm = self.polars[self.bem.foil[i]](np.rad2deg(phi - t)).T
            pressure = 0.5 * RHO * (ux**2 + uy**2) * chord
            load[0, :, i] = pressure * (cl * np.cos(phi) + cd * np.sin(phi))
            load[1, :, i] = pressure * (cl * np.sin(phi) - cd * np.cos(phi))
            load[2, :, i] = pressure * chord * cm
        return load, used


def root_axes(azimuth):
    """Rows x, y, z of the blade 1 root axes in ground axes."""
    shaft = np.array([np.cos(TILT), 0, -np.sin(TILT)])
    up = np.array([np.sin(TILT), 0, np.cos(TILT)])
    radial = np.cos(azimuth)[:, None] * up + np.sin(azimuth)[:, None] * np.cross(shaft, up)
    z = np.cos(PRECONE) * radial - np.sin(PRECONE) * shaft
    x = np.cos(PRECONE) * shaft + np.sin(PRECONE) * radial
    return np.stack([x, np.cross(z, x), z], 1)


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


class Model:
    first_step_offset = section_y_axis = True

    def __init__(self, archive, box):
        self.folder = archive / "baseline-inputs/5MW_Baseline"
        self.blade, self.element, self.box = Blade(archive / "baseline-inputs"), SkewedElement(self.folder), box
        b = self.blade
        rows = [x.split() for x in (self.folder / "B1_material.dat").read_text().splitlines()]
        self.damping = float(rows[next(i for i, x in enumerate(rows) if x[:1] == ["mu1"]) + 2][5])
        self.weight = np.gradient(b.s)
        self.weight[[0, -1]] = (b.s[1] - b.s[0]) / 2, (b.s[-1] - b.s[-2]) / 2
        # The torsion block of the blade matrices is not coupled to the other coordinates.
        self.torsion_k, self.torsion_dk = b.K[5::6, 5::6], b.dK[5::6, 5::6]
        self.torsion_m = b.M[5::6, 5::6]
        self.torsion_hz = np.sqrt(eigh(self.torsion_k, self.torsion_m)[0]) / (2 * np.pi)
        nodal = BarycentricInterpolator(NODES, np.eye(6))
        at = 2 * b.eta - 1
        self.shape = nodal(at)[:, 1:]
        self.slope = nodal.derivative(at)[:, 1:] * 2 / LENGTH

    def moments(self, state):
        return np.stack([state.balance(i) for i in range(48)] + [0 * state.gravity], 1)

    def torsion_drive(self, state, h):
        """Torque on the five torsion coordinates and the rotation caused by bending curvature alone."""
        b = self.blade
        gain = np.where(b.zone, 1 + h, 1.0)
        local = np.einsum("tjba,tjb->tja", state.axes, self.moments(state))
        cos, sin = np.cos(b.twist), np.sin(b.twist)
        kx = (cos * local[..., 0] - sin * local[..., 1]) / (b.ei_x * gain)
        ky = (sin * local[..., 0] + cos * local[..., 1]) / (b.ei_y * gain)
        curvature = np.stack([cos * kx + sin * ky, -sin * kx + cos * ky, local[..., 2] / (b.gj * gain)], -1)
        frame = np.broadcast_to(np.eye(3), (len(local), 3, 3))
        angle, plain = np.zeros(local.shape[:2]), np.zeros(local.shape[:2])
        for j in range(48):
            step = (curvature[:, j] + curvature[:, j + 1]) / 2 * (b.s[j + 1] - b.s[j])
            x, y, z = step.T
            zero = 0 * x
            skew = np.stack([zero, -z, y, z, zero, -x, -y, x, zero], -1).reshape(-1, 3, 3)
            frame = frame @ (np.eye(3) + skew + skew @ skew / 2)
            angle[:, j + 1] = section_angle(frame)
            plain[:, j + 1] = plain[:, j] + z
        return (local[..., 2] * self.weight) @ self.slope, angle - plain

    def torsion(self, state, h, count):
        """Elastic rotation about the blade axis: full static solution with `count` dynamic modes."""
        drive, bending = self.torsion_drive(state, h)
        stiffness = self.torsion_k + h * self.torsion_dk
        angle = np.linalg.solve(stiffness, drive.T).T
        square, modes = eigh(stiffness, self.torsion_m)
        # Inertia acts on the total rotation, which the native run starts from zero.
        prescribed = np.linalg.lstsq(self.shape, bending.T, rcond=None)[0].T @ self.torsion_m
        force = (drive - rate(prescribed, 2)) @ modes
        n = 10
        dt, fine = DT / n, np.arange((len(drive) - 1) * n + 1) / n
        for m in range(count):
            k = square[m]
            c, load = self.damping * k, np.interp(fine, np.arange(len(drive)), force[:, m])
            load = (load[1:] + load[:-1]) / 2
            q, p, out = -prescribed[0] @ modes[:, m], 0.0, [-prescribed[0] @ modes[:, m]]
            scale = 1 + dt / 2 * c + dt**2 / 4 * k
            for step, value in enumerate(load, 1):
                half = (p + dt / 2 * (value - k * q)) / scale
                q, p = q + dt * half, 2 * half - p
                if step % n == 0:
                    out.append(q)
            angle += np.outer(np.array(out) - drive @ modes[:, m] / k, modes[:, m])
        return angle @ self.shape.T + bending

    def apply_aero(self, state, wind, branch=None):
        """Replace the loads of a state by the element model in the given nodal wind (time, node)."""
        b, span = self.blade, self.element.span
        axes = root_axes(state.azimuth)
        flow = np.einsum("tab,tjb->tja", axes, wind)

        def at_nodes(values):
            return np.stack([np.interp(span, b.s, row) for row in values])

        slope = at_nodes(np.arctan2(state.axes[..., 0, 2], state.axes[..., 2, 2]))
        relative = flow - np.stack([at_nodes(state.velocity[..., a]) for a in range(3)], -1)
        vx = relative[..., 0] * np.cos(slope) - relative[..., 2] * np.sin(slope)
        turned = state.torsion
        if not self.section_y_axis:
            turned = np.arctan2(state.axes[..., 1, 0], state.axes[..., 0, 0])
        theta = self.element.bem.twist - at_nodes(turned)
        state.inflow = vx
        load, used = self.element(vx, relative[..., 1], theta, state.azimuth, branch)
        state.normal, state.tangential, state.pitching = (
            np.stack([np.interp(b.s, span, row) for row in x]) for x in load
        )
        return used

    def nodal_wind(self, state, bands):
        """Ground wind vector at the 19 nodes, exact or interpolated from radial bands."""
        axes, radii = root_axes(state.azimuth), self.element.bem.r
        apex = np.array([OVERHANG * np.cos(TILT), 0, HUB_HEIGHT])
        if bands == "nodes":
            shift = np.stack(
                [[np.interp(self.element.span, self.blade.s, row) for row in state.motion[..., a]] for a in range(3)],
                -1,
            )
            offset = shift + radii[:, None] * np.array([0, 0, 1.0])
            place = apex + np.einsum("tba,tjb->tja", axes, offset)
            return box_wind(self.box, state.time, place, self.first_step_offset)
        place = apex + 63 * SAMPLES[:, None] * axes[:, None, 2]
        points = box_wind(self.box, state.time, place, self.first_step_offset)
        count = {"average": 1, "two bands": 2, "four points": 4}[bands]
        centers = 63 * SAMPLES.reshape(count, -1).mean(1)
        values = points.reshape(len(points), count, -1, 3).mean(2)
        return np.stack([[np.interp(radii, centers, x) for x in row.T] for row in values]).swapaxes(1, 2)

    def reduce(self, base, change, sign, chosen):
        """Native healthy state plus the chosen modal part of a native half difference."""
        b, omega = self.blade, base.omega[:, None]
        new = copy.copy(base)
        moved, moving, accelerating, turning, speeding = change
        motion = b.project(moved.transpose(2, 0, 1), chosen)[1][:2]
        r = b.s + HUB
        centripetal = accelerating.transpose(2, 0, 1)[:2].copy()
        centripetal[1] += omega**2 * moved[..., 1] + speeding[:, None] * r
        relative = moving.transpose(2, 0, 1)[:2].copy()
        relative[1] += turning[:, None] * r
        velocity = b.project(relative, chosen)[1][:2]
        acceleration = b.project(centripetal, chosen)[1][:2]
        slopes = np.gradient(motion, b.s, axis=2)
        old = np.gradient(base.motion[..., :2], b.s, axis=1)
        shrink = -(slopes[0] * old[..., 0] + slopes[1] * old[..., 1])
        sink = np.zeros_like(shrink)
        sink[:, 1:] = np.cumsum((shrink[:, 1:] + shrink[:, :-1]) / 2 * np.diff(b.s), 1)
        new.motion = base.motion + sign * np.stack([*motion, sink], -1)
        new.velocity = base.velocity + sign * np.stack(
            [velocity[0], velocity[1] - turning[:, None] * r, omega * motion[1]], -1
        )
        new.acceleration = base.acceleration + sign * np.stack(
            [
                acceleration[0],
                acceleration[1] - omega**2 * motion[1] - speeding[:, None] * r,
                -(omega**2) * sink - 2 * omega * turning[:, None] * r + 2 * omega * velocity[1],
            ],
            -1,
        )
        turn = sign * np.stack([-slopes[1], slopes[0], 0 * shrink], -1)
        new.axes = base.axes + np.cross(turn[..., None, :], base.axes.swapaxes(-1, -2)).swapaxes(-1, -2)
        return new

    @staticmethod
    def set_torsion(state, angle):
        """Turn the section axes about the blade axis to the given angle."""
        delta = angle - section_angle(state.axes)
        cos, sin = np.cos(delta), np.sin(delta)
        x, y = state.axes[..., 0, :], state.axes[..., 1, :]
        axes = state.axes.copy()
        axes[..., 0, :] = cos[..., None] * x - sin[..., None] * y
        axes[..., 1, :] = sin[..., None] * x + cos[..., None] * y
        state.axes, state.torsion = axes, angle

    def evaluate(self, state, h, bands=None, torsion=None, healthy=None):
        """State after replacing aerodynamics and, if requested, torsion, and the inflow branch.

        `healthy` holds the torsion and branch of the healthy state.
        """
        state = copy.copy(state)
        if bands is None:
            return (state, None) if healthy is None else state
        wind, branch = self.nodal_wind(state, bands), None
        if healthy:
            branch = healthy[1]
            if torsion is not None:
                self.set_torsion(state, healthy[0])
        used = self.apply_aero(state, wind, branch)
        if torsion is not None:
            for count in range(80):
                angle = self.torsion(state, h, torsion)
                moved = abs(angle - state.torsion).max()
                self.set_torsion(state, angle)
                if count == 10 and branch is None:
                    # A few start-up samples alternate between branches; keep them on the lower one.
                    branch = used & self.apply_aero(copy.copy(state), wind)
                used = self.apply_aero(state, wind, branch)
                if moved < 1e-10:
                    break
            else:
                raise ValueError(f"torsion iteration still moves by {moved:.1e} rad")
        return (state, used) if healthy is None else state


ROWS = {
    # name: (modal motion, wind sampling, dynamic torsion modes); None keeps the native quantity
    "native loads and motion": (False, None, None),
    "+ element model, wind at every node": (False, "nodes", None),
    "+ torsion, one dynamic mode": (False, "nodes", 1),
    "+ flap 1-3, edge 1": (True, "nodes", 1),
    "reduced, four wind points": (True, "four points", 1),
    "reduced, two wind bands": (True, "two bands", 1),
    "reduced, blade-average wind": (True, "average", 1),
    "reduced, two wind bands, quasi-static torsion": (True, "two bands", 0),
}
GATED = "reduced, two wind bands"
# The gated row again with one correction left out.
WITHOUT = {
    "skewed wake": ("element", "skewed_wake"),
    "tip node load": ("element", "tip_node"),
    "first farm step offset": (None, "first_step_offset"),
    "pitch from the section y axis": (None, "section_y_axis"),
}
ROWS.update({f"{GATED}, without {x}": ROWS[GATED] for x in WITHOUT})
FIELDS = ("motion", "velocity", "acceleration", "axes", "force", "moment", "normal", "tangential")
FIELDS += ("pitching", "torsion", "omega", "azimuth")


def load(model, diagnostics, name):
    path = diagnostics / name / "FarmInputs/Case.T1.out"
    state, data = Diagnostic(path, model.blade, model.folder), native_table(path)
    keep = slice(0, len(state.my))
    state.time, state.azimuth = data["Time"][keep], np.deg2rad(data["Azimuth"][keep])
    state.omega = data["RotSpeed"][keep] * RPM
    state.torsion = section_angle(state.axes)
    state.native_inflow = np.column_stack([data[f"AB1N{j:03d}Vx"][keep] for j in range(1, 20)])
    return state


@lru_cache(1)
def prepare(archive, diagnostics, wind):
    from openfast_toolbox.io import TurbSimFile

    model = Model(archive, TurbSimFile(str(wind)))
    return model, load(model, diagnostics, "base")


def select(model, name):
    """Switch the corrections of a row and return its settings."""
    for x, (owner, switch) in WITHOUT.items():
        setattr(model.element if owner else model, switch, not name.endswith(f"without {x}"))
    return ROWS[name]


def healthy_row(paths, name):
    model, base = prepare(*paths)
    _, bands, count = select(model, name)
    state, branch = model.evaluate(base, 0, bands, count)
    return state.torsion, branch


def evaluate_pair(paths, label, healthy, step):
    """Relative errors of the moment and torsion sensitivities of one pair, by row and window."""
    model, base = prepare(*paths)
    prefix, percent = PAIRS[label]
    plus, minus = (load(model, paths[1], f"{prefix}{sign}{percent}") for sign in ("plus", "minus"))
    h, truth, native = percent / 100, (plus.my - minus.my) / 2, (plus.torsion - minus.torsion) / 2
    half = {x: (getattr(plus, x) - getattr(minus, x)) / 2 for x in FIELDS}

    def native_step(sign):
        state = copy.copy(base)
        for x in FIELDS:
            setattr(state, x, getattr(base, x) + sign * step * half[x])
        return state

    change = [half[x] for x in ("motion", "velocity", "acceleration", "omega")]
    change.append(rate(change[3][:, None], 1)[:, 0])
    chosen = MODE_SETS["flap 1-3, edge 1"]
    full = [native_step(sign) for sign in (1, -1)]
    modal = [model.reduce(base, change, sign * step, chosen) for sign in (1, -1)]
    entry = {}
    for name, start in healthy.items():
        reduced, bands, count = select(model, name)
        ends = [
            model.evaluate(x, sign * h * step, bands, count, start)
            for x, sign in zip(modal if reduced else full, (1, -1))
        ]
        a, b = (x.local(x.balance(STATION)) for x in ends)
        entry[name] = {k: error(((a - b) / 2 / step)[w], truth[w]) for k, w in SPANS.items()}
        if count is not None:
            w = SPANS["1-10 s"]
            slope = (ends[0].torsion - ends[1].torsion) / 2 / step
            entry[name]["torsion, 1-10 s"] = error(slope[w, STATION:], native[w, STATION:])
    return entry


def healthy_errors(paths):
    model, base = prepare(*paths)
    state, window = copy.copy(base), SPANS["0.05-10 s"]
    inflow = {}
    for shifted in (False, True):
        model.first_step_offset = shifted
        model.apply_aero(state, model.nodal_wind(base, "nodes"))
        gap, early = state.inflow - base.native_inflow, base.time < FARM_STEP - 1e-6
        rms = {"0-3 s": np.sqrt((gap[early] ** 2).mean()), "3-10 s": np.sqrt((gap[~early] ** 2).mean())}
        inflow["wind 3 s ahead in 0-3 s" if shifted else "wind at the actual time"] = rms
    return dict(
        inflow_rms_difference_mps=inflow,
        normal_force_error=error(state.normal[window], base.normal[window]),
        torsion_error=error(model.torsion(base, 0, 1)[window, STATION:], base.torsion[window, STATION:]),
        torsion_modes_hz=model.torsion_hz,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("native_pairs", type=Path)
    parser.add_argument("diagnostics", type=Path, help="output of native_diagnostics.py or independent_inflow.py")
    parser.add_argument("wind", type=Path, help="TurbSim box of the runs")
    parser.add_argument("--step", type=float, default=0.01, help="tangent step over the native half difference")
    parser.add_argument("--one-step", action="store_true", help="the runs have no half-step cases, as for held-out seeds")
    args = parser.parse_args()
    labels = [x for x, (prefix, _) in PAIRS.items() if not (args.one_step and prefix)]
    agreement = json.loads((args.diagnostics / "agreement.json").read_text())
    if any(x["largest_relative_difference"] for x in agreement.values()):
        raise ValueError("diagnostic runs differ from the archived trajectories")
    paths = args.native_pairs, args.diagnostics, args.wind
    with ProcessPoolExecutor(6, mp_context=get_context("spawn")) as pool:
        first = pool.submit(healthy_errors, paths)
        starts = {name: pool.submit(healthy_row, paths, name) for name in ROWS}
        starts = {name: job.result() for name, job in starts.items()}
        jobs = {
            (label, name): pool.submit(evaluate_pair, paths, label, {name: starts[name]}, args.step)
            for label in labels
            for name in ROWS
        }
        pairs = {x: {name: jobs[x, name].result()[name] for name in ROWS} for x in labels}
        healthy = first.result()
    final = {k: [p[GATED][k] for p in pairs.values()] for k in ("0.05-10 s", "1-10 s")}
    result = dict(
        healthy=healthy,
        sensitivity_error=pairs,
        gate=dict(row=GATED, limit=GATE, errors=final, passed={k: max(v) <= GATE for k, v in final.items()}),
    )
    print(json.dumps(result, indent=2, ensure_ascii=False, default=lambda x: np.asarray(x).tolist()))


if __name__ == "__main__":
    main()
