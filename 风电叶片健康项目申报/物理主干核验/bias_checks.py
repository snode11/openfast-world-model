"""Sources of the errors of the static torsion and the tip deflection, under native loads and motion.

Uses blade 1 of the healthy runs of multispeed_native.py over 20-120 s and of the development seeds 91
and 137 over 1-10 s. The static torsion and the modal flap equations receive the native loads. Four
terms, which BeamDyn has and the model includes when it computes its own loads, are added one at a
time to the equations without them, the rows "model". The terms follow from the sectional matrices of
the turbine inputs, nothing is fitted:

- rotary inertia: the couple -(J a + w x J w) of the turning sections, with the native rates of the
  sections; one row uses those of the root axes, as the model does;
- extension-twist: the torsional stiffness (C44 + C55) N / C33 of a section under the axial force N;
- axial aerodynamic load: the work of the spanwise component of the air loads in the bent blade;
- curvature: the exact bending curvature of an inextensible blade in place of the linear one, with the
  bending stiffness turned with the section.

Two relations of the twisted section are compared as well, for the native section angle. The bending
stiffness turns with the section, as in the model, or stays along the axes of the untwisted section. The
section turns about the tangent of the bent blade, as in the model, or about the root axis, which moves
its tangent. The static torsion is solved for both, with the native motion and with the static deflection
of the modal equations.

The modal equations of the model leave out the work of the rotary couple, which is the row "without
rotary inertia" of the flap. For reference, the geometrically exact fifth-order element of BeamDyn is solved for the same loads.
Writes JSON to stdout.
"""

import os

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[name] = "1"  # one process per run instead

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from multiprocessing import get_context
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from autonomous_checks import SAMPLE_SHIFT, NodeElement, Rotor, turned_section
from moment_budget import gravity, rotation
from moment_checks import DT
from multispeed_checks import FST, TORSION_STATION, beam, native_nodes, pitch_turn, read_native
from multispeed_native import CONDITIONS, FARM
from physics_checks import native_table
from refined_moment import box_wind, section_angle
from structure_checks import MATRICES
from build_physics import Blade, Turbine, pick_modes

LATE, EARLY = slice(800, 4801), slice(40, 401)  # 20-120 s, 1-10 s
SPARSE = {"20-120 s": 40, "1-10 s": 5}  # sample step of the equations that are solved iteratively
AXES, UP, STEP = np.eye(3), np.array([0, 0, 1.0]), 1e-30
TORSION_TERMS = {"model": "", "rotary inertia": "r", "extension-twist": "e", "both": "re",
                 "both, rates of the root axes": "Re"}
EDGE_TERMS = {"fixed stiffness": "ac", "turned stiffness": "act"}
FLAP_TERMS = {"model": "", "axial aerodynamic load": "a", "curvature": "ct", "both": "act"}


def cross_matrix(v):
    x, y, z = np.moveaxis(v, -1, 0)
    zero = 0 * x
    return np.stack([zero, -z, y, z, zero, -x, -y, x, zero], -1).reshape(*x.shape, 3, 3)


def outboard(density, s):
    """Integral of a density (time, station, component) from every station to the tip."""
    step = (density[:, 1:] + density[:, :-1]) / 2 * np.diff(s)[:, None]
    out = np.zeros_like(density)
    out[:, :-1] = np.cumsum(step[:, ::-1], 1)[:, ::-1]
    return out


def conservative_map(s, nodes):
    """Station loads that do the same work as the piecewise linear nodal loads on every piecewise linear motion.

    The model interpolates the nodal loads at the stations instead.
    """
    ends = np.unique(np.r_[s, nodes])
    half = np.diff(ends) / 2
    at = (((ends[1:] + ends[:-1]) / 2)[:, None] + half[:, None] * np.array([-1, 1]) / 3**0.5).ravel()
    ours, theirs = (np.stack([np.interp(at, x, row) for row in np.eye(len(x))], 1) for x in (s, nodes))
    weighted = ours.T * np.repeat(half, 2)
    return np.linalg.solve(weighted @ ours, weighted @ theirs)


class Loads:
    """Native motion and loads per length of blade 1 at the stations, in root axes that turn with the pitch."""

    def __init__(self, turbine, folder, data, conservative=False):
        self.blade = blade = Blade(turbine, MATRICES)
        self.s, self.weight = blade.s, blade.weight
        self.stiffness = turbine.section_stiffness.diagonal(axis1=1, axis2=2)
        self.material, element = blade.turn[:, :3, :3], NodeElement(folder)
        outward = np.stack([np.interp(self.s, element.span, x) for x in np.eye(19)], 1)
        self.turn, self.axes, self.move = pitch_turn(data), rotation(beam(data, "RD")), beam(data, "TD")
        self.angle, self.place = section_angle(self.axes), self.move + self.s[:, None] * UP

        level = np.einsum("tba,tjbc,tcd->tjad", self.turn, self.axes, self.turn)
        slope = np.arctan2(level[..., 0, 2], level[..., 2, 2])
        spread = conservative_map(self.s, element.span) if conservative else outward
        normal, tangential, pitching = (
            np.column_stack([data[f"AB1N{k:03d}{x}"] for k in range(1, 20)]) @ spread.T for x in ("Fx", "Fy", "Mm")
        )
        cos, sin = np.cos(slope), np.sin(slope)
        self.aero = np.einsum("tab,tjb->tja", self.turn, np.stack([normal * cos, -tangential, -normal * sin], -1))
        self.couple = np.einsum("tab,tjb->tja", self.turn, pitching[..., None] * np.stack([sin, 0 * sin, cos], -1))
        self.couple += np.cross(np.einsum("tjab,jb->tja", self.axes, outward @ Rotor.offsets(folder)), self.aero)

        weight = np.einsum("tab,tb->ta", self.turn, gravity(np.deg2rad(data["Azimuth"])))
        self.body = turbine.section_mass[:, 0, 0, None] * (weight[:, None] - beam(data, "TA"))
        turned = self.axes @ self.material
        inertia = np.einsum("tjab,jbc,tjdc->tjad", turned, turbine.section_mass[:, 3:, 3:], turned)
        speed, rate = (np.deg2rad(beam(data, x)) for x in ("RV", "RA"))

        def couple(speed, rate):
            momentum = np.einsum("tjab,tjb->tja", inertia, speed)
            return -np.einsum("tjab,tjb->tja", inertia, rate) - np.cross(speed, momentum)

        # Turn of the native sections about their tangents, and the angle in axes that do not pitch.
        self.level_angle = section_angle(level)
        self.spin = turned_section(self.bent(self.axes[..., 2]), self.level_angle, self.turn)[1]
        self.rotary = couple(speed, rate)
        self.rotary_of_root = couple(*(np.broadcast_to(x[:, :1], x.shape) for x in (speed, rate)))

    @staticmethod
    def bent(tangent):
        """Axes of sections that only bend to the given tangents."""
        return Rotor.bent_axes(np.stack([-tangent[..., 1], tangent[..., 0]], -1))

    def twisted(self, tangent, about_root):
        """Section axes with the given tangents and the native section angle."""
        bent = self.bent(tangent)
        if not about_root:
            return turned_section(bent, self.level_angle, self.turn)[0]
        change = self.level_angle - section_angle(np.einsum("tba,tjbc,tcd->tjad", self.turn, bent, self.turn))
        c, s, zero = np.cos(change), np.sin(change), 0 * change
        return np.stack([c, -s, zero, s, c, zero, zero, zero, zero + 1], -1).reshape(*c.shape, 3, 3) @ bent

    def static_torsion(self, terms, place=None, axes=None):
        """Section angle of the static torsion for the native loads, with the chosen terms.

        The loads act at `place` on sections with `axes`, the native ones by default.
        """
        blade, n = self.blade, len(self.move)
        place, axes = self.place if place is None else place, self.axes if axes is None else axes
        total = self.aero + self.body
        couple = self.couple + ("r" in terms) * self.rotary + ("R" in terms) * self.rotary_of_root
        force = outboard(total, self.s)
        moment = outboard(np.cross(place, total) + couple, self.s) - np.cross(place, force)
        moment, force = (np.einsum("tjba,tjb->tja", axes, x) for x in (moment, force))
        curvature = np.einsum("jba,tjb->tja", self.material, moment) / self.stiffness[:, 3:]
        curvature = np.einsum("jab,tjb->tja", self.material, curvature)
        steps = (curvature[:, 1:] + curvature[:, :-1]) / 2 * np.diff(self.s)[:, None]
        turns = AXES + cross_matrix(steps) + cross_matrix(steps) @ cross_matrix(steps) / 2
        frame, bent = np.broadcast_to(AXES, (n, 3, 3)), np.zeros((n, len(self.s)))
        for j in range(len(self.s) - 1):
            frame = frame @ turns[:, j]
            bent[:, j + 1] = section_angle(frame)
        bent[:, 1:] -= np.cumsum(steps[..., 2], 1)
        slope = blade.slope[:, 1:]
        stiffness = np.broadcast_to(blade.stiffness[11::6, 11::6], (n, slope.shape[1], slope.shape[1]))
        if "e" in terms:
            added = force[..., 2] * (self.stiffness[:, 3] + self.stiffness[:, 4]) / self.stiffness[:, 2]
            stiffness = stiffness + np.einsum("j,tj,ja,jb->tab", self.weight, added, slope, slope)
        drive = np.einsum("j,tj,ja->ta", self.weight, moment[..., 2], slope)
        return np.linalg.solve(stiffness, drive[..., None])[..., 0] @ blade.shape[:, 1:].T + bent


class FlapEquations:
    """Static equations of the reduced blade under the native loads, from their energy.

    With no terms: linear stiffness and the tension of weight and inertia forces.
    """

    def __init__(self, loads, modes=True, rotary=True):
        self.loads, blade = loads, loads.blade
        shapes = pick_modes(blade)[1][6:] if modes else np.eye(len(blade.stiffness) - 6)
        nodal = shapes.reshape(-1, 6, shapes.shape[1])
        self.shape = np.einsum("jk,kai->jai", blade.shape[:, 1:], nodal)
        self.slope = np.einsum("jk,kai->jai", blade.slope[:, 1:], nodal)
        self.stiffness = shapes.T @ blade.stiffness[6:, 6:] @ shapes
        self.bending = np.einsum("jab,jb,jcb->jac", loads.material, loads.stiffness[:, 3:], loads.material)[:, :2, :2]
        c, s = np.cos(loads.spin), np.sin(loads.spin)
        about = np.stack([c, -s, s, c], -1).reshape(*c.shape, 2, 2)
        self.turned = about @ self.bending @ about.swapaxes(-1, -2)
        self.force, self.couple = loads.aero + loads.body, loads.couple + rotary * loads.rotary
        self.tension = {k: outboard(x, loads.s)[..., 2] for k, x in (("body", loads.body), ("aero", loads.aero))}

    def energy(self, q, terms):
        w, move, slope = self.loads.weight, *(np.einsum("jai,ti->tja", x, q) for x in (self.shape, self.slope))
        tension = self.tension["body"] + ("a" in terms) * self.tension["aero"]
        out = np.einsum("ti,ij,tj->t", q, self.stiffness, q) / 2
        out = out + np.einsum("j,tj,tja->t", w, tension, slope[..., :2] ** 2) / 2
        out = out - np.einsum("j,tja,tja->t", w, self.force, move[..., :3])
        out = out - np.einsum("j,tja,tja->t", w, self.couple, move[..., 3:])
        if "c" in terms:
            tangent, change = (np.stack([x[..., 4], -x[..., 3]], -1) for x in (move, slope))
            along = np.sqrt(1 - (tangent**2).sum(-1))
            extra = (tangent * change).sum(-1) * (1 / along - 1 / (1 + along))
            curved = change + tangent * extra[..., None]
            linear, exact = (np.stack([-x[..., 1], x[..., 0]], -1) for x in (change, curved))
            section = self.turned if "t" in terms else self.bending[None]
            for sign, x, bending in ((1, exact, section), (-1, linear, self.bending[None])):
                out = out + sign * np.einsum("j,tja,tja->t", w, x, (bending @ x[..., None])[..., 0]) / 2
        return out

    def solve(self, terms):
        """Coordinates. Gradient by the complex step, Newton's method with its central differences."""
        q, unit = np.zeros((len(self.force), self.stiffness.shape[0])), np.eye(self.stiffness.shape[0])

        def gradient(q):
            return np.stack([self.energy(q + 1j * STEP * x, terms).imag / STEP for x in unit], -1)

        for _ in range(12):
            jacobian = np.stack([(gradient(q + 1e-4 * x) - gradient(q - 1e-4 * x)) / 2e-4 for x in unit], -1)
            change = np.linalg.solve(jacobian, -gradient(q)[..., None])[..., 0]
            q = q + change
            if abs(change).max() < 1e-9:
                return q
        raise ValueError("flap equations not converged")

    def tip(self, terms):
        """Tip flap."""
        return self.solve(terms) @ self.shape[-1, 0]

    def deflected(self, q):
        """Positions and tangents of the stations, with the shortening of the bent blade."""
        move, slope = (np.einsum("jai,ti->tja", x, q) for x in (self.shape, self.slope))
        s, lost = self.loads.s, (slope[..., :2] ** 2).sum(-1) / 2
        place = move[..., :3] + s[:, None] * UP
        place[:, 1:, 2] -= np.cumsum((lost[:, 1:] + lost[:, :-1]) / 2 * np.diff(s), 1)
        x, y = move[..., 4], -move[..., 3]
        return place, np.stack([x, y, np.sqrt(1 - x**2 - y**2)], -1)


class ExactElement:
    """BeamDyn's static element: Wiener-Milenkovic rotations, trapezoidal rule at the stations."""

    def __init__(self, loads):
        self.loads, self.blade = loads, loads.blade

    def section(self, q):
        nodal = np.concatenate([np.zeros((len(q), 1, 6)), q.reshape(len(q), -1, 6)], 1)
        move, slope = (np.einsum("jk,tka->tja", x, nodal) for x in (self.blade.shape, self.blade.slope))
        c, stiffness = move[..., 3:], self.loads.stiffness
        square = (c**2).sum(-1)[..., None, None] / 16
        turning = (c[..., None] * c[..., None, :] / 4 + cross_matrix(c)) / (2 * (1 + square) ** 2)
        turning = turning + (1 - square) / (1 + square) ** 2 * AXES
        axes = rotation(c)
        material, tangent = axes @ self.loads.material, UP + slope[..., :3]
        strain = np.einsum("tjba,tjb->tja", material, tangent - axes[..., 2])
        curvature = np.einsum("tjba,tjbc,tjc->tja", material, turning, slope[..., 3:])
        force, moment = strain * stiffness[:, :3], curvature * stiffness[:, 3:]
        coupling = stiffness[:, 3] + stiffness[:, 4]
        moment[..., 2] += coupling * strain[..., 2] * curvature[..., 2]
        force[..., 2] += coupling * curvature[..., 2] ** 2 / 2
        force, moment = (np.einsum("tjab,tjb->tja", material, x) for x in (force, moment))
        return move, axes, tangent, force, moment

    def solve(self, force, couple):
        """Displacements and section axes at the stations."""
        shape, slope, w = self.blade.shape, self.blade.slope, self.loads.weight
        n, size = len(force), 6 * (shape.shape[1] - 1)

        def residual(q):
            repeat = len(q) // n
            _, _, tangent, f, m = self.section(q)
            inner = np.concatenate([f, m], -1)
            outer = np.concatenate([-force.repeat(repeat, 0), np.cross(f, tangent) - couple.repeat(repeat, 0)], -1)
            out = np.einsum("jk,j,tja->tka", slope, w, inner) + np.einsum("jk,j,tja->tka", shape, w, outer)
            return out[:, 1:].reshape(len(q), size)

        q, step = np.zeros((n, size)), 1e-6 * np.eye(size)
        for _ in range(20):
            sides = [residual((q[:, None] + sign * step).reshape(-1, size)) for sign in (1, -1)]
            jacobian = ((sides[0] - sides[1]) / 2e-6).reshape(n, size, size).swapaxes(1, 2)
            change = np.linalg.solve(jacobian, -residual(q)[..., None])[..., 0]
            q = q + change
            if abs(change).max() < 1e-9:
                return self.section(q)[:2]
        raise ValueError("element not converged")


def summary(gap, scale=1.0):
    return dict(mean=float(gap.mean() * scale), std=float(gap.std() * scale))


def root_mean_square(gap, scale=1.0):
    return float(np.sqrt((gap**2).mean()) * scale)


def twist_checks(loads, reduced, full, exact):
    """Tip edge and static torsion for the two relations of the twisted section.

    `exact` is the tip edge of the exact element under the same loads. The static torsion takes both
    corrections of TORSION_TERMS. A ratio divides the RMS error with the model's relation by the other one.
    """
    native = loads.move[:, -1, 1]
    edge, torsion, solved = {}, {}, {}
    for shapes, equations in (("five modes", reduced), ("all element shapes", full)):
        for name, terms in EDGE_TERMS.items():
            solved[shapes, name] = q = equations.solve(terms)
            tip = q @ equations.shape[-1, 1]
            edge[f"{shapes}, {name}"] = summary(tip - native, 1e3) | dict(
                rms_to_exact_element=root_mean_square(tip - exact, 1e3))
    edge["exact element"] = summary(exact - native, 1e3)
    motions = {"native motion": (loads.place, loads.axes[..., 2])}
    motions |= {f"five modes, {name}": reduced.deflected(solved["five modes", name]) for name in EDGE_TERMS}
    for motion, (place, tangent) in motions.items():
        for axis in ("root axis", "tangent"):
            axes = loads.twisted(tangent, axis == "root axis")
            gap = (loads.static_torsion("re", place, axes) - loads.angle)[:, TORSION_STATION]
            torsion[f"{motion}, about the {axis}"] = summary(gap, 180 / np.pi) | dict(rms=root_mean_square(gap, 180 / np.pi))
    old, new = (edge[f"all element shapes, {x}"]["rms_to_exact_element"] for x in EDGE_TERMS)
    before, after = (torsion[f"five modes, {x}"]["rms"] for x in (
        "fixed stiffness, about the root axis", "turned stiffness, about the tangent"))
    rebuilt = loads.twisted(loads.axes[..., 2], False)
    return dict(
        tip_edge_error_mm=edge, static_torsion_error_deg_at_54_m=torsion,
        section_angle_minus_spin_deg_at_54_m=float(np.rad2deg((loads.level_angle - loads.spin)[:, TORSION_STATION].mean())),
        rebuilt_native_axes_largest_error=float(abs(rebuilt - loads.axes).max()),
        rms_ratios={"tip edge of all element shapes": new / old, "static torsion": after / before},
    )


def load_errors(folder, box, data, blade, angles):
    """Mean torque and root moment of blade 1 from the native inflow and a given section angle, in percent."""
    element = NodeElement(folder)
    azimuth, frame, place = native_nodes(data, blade, element, np.array(Rotor.offsets(folder)))[:3]
    time = np.repeat(DT * np.arange(LATE.start, LATE.stop) - SAMPLE_SHIFT, 3)
    wind = np.einsum("rab,rjb->rja", frame, box_wind(box, time, place))
    skew = [x[::3] for x in Rotor.skew(SimpleNamespace(element=element), wind, frame, azimuth)]

    def nodal(name):
        return np.column_stack([data[f"AB1N{k:03d}{name}"] for k in range(1, 20)])

    r, out = element.bem.r, {}
    inward = np.stack([np.interp(element.span, blade.s, x) for x in np.eye(len(blade.s))], 1)
    for name, gap in angles.items():
        ours = element(nodal("Vx"), nodal("Vy"), np.deg2rad(nodal("Theta")) - gap @ inward.T, skew)[0]
        moment, torque = (
            100 * (np.trapz(a * r, r, axis=1).mean() / np.trapz(nodal(b) * r, r, axis=1).mean() - 1)
            for a, b in zip(ours, ("Fx", "Fy"))
        )
        out[name] = dict(root_moment_mean_error_percent=moment, torque_mean_error_percent=torque)
    return out


def run_checks(folder, window, box=None):
    """Errors of torsion and tip flap of one healthy run, model minus native."""
    path = folder / FARM.with_name("Case.T1.out")
    data = read_native(path) if window == "20-120 s" else native_table(path)
    span = LATE if window == "20-120 s" else EARLY
    data = {k: v[span] for k, v in data.items()}
    turbine, inputs = Turbine(folder / FST), folder / "5MW_Baseline"
    loads = Loads(turbine, inputs, data)
    gaps = {k: loads.static_torsion(v) - loads.angle for k, v in TORSION_TERMS.items()}
    at = {"54.2 m": TORSION_STATION, "tip": -1}
    out = dict(
        window=window,
        native_torsion_deg={k: float(np.rad2deg(loads.angle[:, j].mean())) for k, j in at.items()},
        static_minus_native_torsion_deg={
            k: {x: summary(gap[:, j], 180 / np.pi) for x, j in at.items()} for k, gap in gaps.items()
        },
    )
    if box is not None:
        same = {"native": 0 * loads.angle}
        out["loads_from_native_inflow_and_static_torsion"] = load_errors(inputs, box, data, loads.blade, same | gaps)

    sparse = {k: v[:: SPARSE[window]] for k, v in data.items()}
    loads, moved = (Loads(turbine, inputs, sparse, x) for x in (False, True))
    native, reduced, element = loads.move[:, -1, 0], FlapEquations(loads), ExactElement(loads)
    flap = {f"five modes, {k}": reduced.tip(v) for k, v in FLAP_TERMS.items()}
    flap["five modes, both, conservative load transfer"] = FlapEquations(moved).tip("act")
    flap["five modes, both, without rotary inertia"] = FlapEquations(loads, rotary=False).tip("act")
    full = FlapEquations(loads, modes=False)
    flap["all element shapes, both"] = full.tip("act")
    body, couple = loads.body, loads.couple + loads.rotary
    in_plane = loads.aero * np.array([1, 1, 0])
    cases = {
        "exact element": (loads.aero + body, couple),
        "exact element without axial aerodynamic load": (in_plane + body, couple),
        "exact element, conservative load transfer": (moved.aero + body, moved.couple + moved.rotary),
    }
    turned = {}
    for name, case in cases.items():
        move, axes = element.solve(*case)
        flap[name] = move[:, -1, 0]
        if name == "exact element":
            twisted = twist_checks(loads, reduced, full, move[:, -1, 1])
        turned[name] = summary((section_angle(axes) - loads.angle)[:, TORSION_STATION], 180 / np.pi)
    return out | dict(
        native_mean_tip_flap_m=float(native.mean()), samples=len(native),
        tip_flap_error_mm={k: summary(x - native, 1e3) for k, x in flap.items()},
        exact_element_torsion_error_deg_at_54_m=turned, twisted_section=twisted,
    )


def condition_checks(root, speed):
    from openfast_toolbox.io import TurbSimFile

    if speed is None:
        return None
    box = TurbSimFile(str(root / f"multispeed/wind/seed{CONDITIONS[speed].seed}.bts"))
    return run_checks(root / f"multispeed/u{speed}", "20-120 s", box)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("native", type=Path, help="folder with multispeed/, s91/ and s137/")
    root = parser.parse_args().native
    with ProcessPoolExecutor(5, mp_context=get_context("spawn")) as pool:
        jobs = {f"{u} m/s": pool.submit(condition_checks, root, u) for u in CONDITIONS}
        jobs |= {f"8 m/s, seed {s}": pool.submit(run_checks, root / f"s{s}/base", "1-10 s") for s in (91, 137)}
        result = {k: job.result() for k, job in jobs.items()}
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
