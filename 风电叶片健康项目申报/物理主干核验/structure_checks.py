"""Quantify the rotor and blade terms of the physics backbone against native runs.

Covers the rotor inertia, the native initial state, the inertia forces of a rotor with varying
speed and pitch, and the reaction of blade motion on the rotor. Structural matrices come from
build_physics.py; native loads are prescribed and nothing is fitted. Writes JSON to stdout.
"""

import argparse
import json
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np
from scipy.integrate import solve_ivp
from scipy.linalg import eigh

from moment_budget import SPANS, Diagnostic, gravity
from moment_checks import DT, STATION, error, rate, rms
from moment_checks import Blade as Sections
from physics_checks import EXAMPLE, GEAR, HUB, RPM, native_table
from refined_moment import SkewedElement

sys.path.insert(0, str(EXAMPLE.parents[1]))
from build_physics import ZONE, Blade, Turbine, pick_modes  # noqa: E402

MATRICES = Path(__file__).resolve().parent.parent / "模态核验数据/停机模态复算.zip"
AXES = np.eye(3)
SUBSTEPS = 4  # structural steps per output interval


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


def make(turbine, blade, count):
    if count is None:
        nodal = np.vstack([np.zeros((6, blade.mass.shape[0] - 6)), np.eye(blade.mass.shape[0] - 6)])
    elif count in (4, 5):
        nodal = pick_modes(blade)[1][:, :count]
    else:
        raise ValueError("mode count must be 4, 5 or None")
    return Structure(turbine, blade, nodal.reshape(len(blade.nodes), 6, -1))


def turned_gravity(azimuth, pitch):
    g = gravity(azimuth)
    cos, sin = np.cos(pitch), np.sin(pitch)
    return np.stack([cos * g[:, 0] - sin * g[:, 1], sin * g[:, 0] + cos * g[:, 1], g[:, 2]], -1)


ALL = ("euler", "weight at rest", "weight")


def simulate(model, load, speed, azimuth, h=0.0, parts=ALL, start="native", count=SUBSTEPS, held=()):
    """Implicit midpoint response at zero pitch to prescribed loads; `parts` lists the optional terms.

    "weight at rest" and "weight" are the span-wise blade weight in the initial state and in motion.
    The load varies linearly between samples, except in the intervals `held` at their end value.
    """
    n, steps = load.shape[1], len(speed)
    k, c = model.k + h * model.dk, model.c + h * model.dc

    def terms(share, i, still=False):
        def at(x):
            return (1 - share) * x[i] + share * x[i + 1]

        change = (speed[i + 1] - speed[i]) / DT if "euler" in parts and not still else 0.0
        extra, gyro, pull = model.inertia(at(speed), change)
        pull_g = gravity(np.array([at(azimuth)]))[0]
        if ("weight at rest" if still else "weight") in parts:
            extra = extra + pull_g[2] * model.weight_tension
        return k + extra, c + gyro, pull + pull_g @ model.part, load[i + 1] if i in held else at(load)

    stiff, _, own, aero = terms(0.0, 0, still=True)
    q = np.linalg.solve(stiff, own + (aero if start == "loaded" else 0 * aero))
    v, dt = np.zeros(n), DT / count
    place, moving = [q], [v]
    for i in range(steps - 1):
        for j in range(count):
            stiff, damp, own, aero = terms((j + 0.5) / count, i)
            left = model.mass + dt / 2 * damp + dt**2 / 4 * stiff
            half = np.linalg.solve(left, model.mass @ v + dt / 2 * (own + aero - stiff @ q))
            q, v = q + dt * half, 2 * half - v
        place.append(q)
        moving.append(v)
    return np.array(place), np.array(moving)


class Case:
    """Native rotor motion, nodal loads and blade motion of one diagnostic run."""

    def __init__(self, path, sections, folder, turbine):
        d, data = Diagnostic(path, sections, folder), native_table(path)
        keep = slice(0, len(d.my))
        self.data, self.d = data, d
        self.azimuth = np.unwrap(np.deg2rad(data["Azimuth"][keep]))
        self.speed = data["RotSpeed"][keep] * RPM
        slope = np.arctan2(d.axes[..., 0, 2], d.axes[..., 2, 2])
        cos, sin = np.cos(slope), np.sin(slope)
        self.force = np.stack([d.normal * cos, -d.tangential, -d.normal * sin], -1)
        center = np.einsum("tjab,jb->tja", d.axes, d.offset)
        self.moment = np.cross(center, self.force) + d.pitching[..., None] * np.stack([sin, 0 * sin, cos], -1)
        self.radius, self.axis = (sections.s + turbine.hub)[:, None] * AXES[2], shaft(turbine)
        self.moving = d.velocity - self.speed[:, None, None] * np.cross(self.axis, self.radius + d.motion)


def inertia_checks(turbine, blade, fitted):
    rigid = np.zeros((len(blade.nodes), 6))
    a = shaft(turbine)
    rigid[:, :3] = np.cross(a, (turbine.hub + blade.height)[:, None] * AXES[2])
    rigid[:, 3:] = a
    single = rigid.ravel() @ blade.mass @ rigid.ravel()
    generator = turbine.generator_inertia * turbine.gear**2
    total = 3 * single + turbine.hub_inertia + generator
    return dict(
        blade=single, hub=turbine.hub_inertia, generator_on_low_speed_shaft=generator, total=total,
        fitted_rigid_shaft=fitted, total_over_fitted_minus_1=total / fitted - 1,
    )


def momentum_checks(data, turbine, sections, inertia):
    """Angular momentum about the shaft from known inertias and native motion, against the native impulse."""
    s, omega = sections.s, data["RotSpeed"] * RPM
    azimuth = np.unwrap(np.deg2rad(data["Azimuth"]))
    weight = np.gradient(s)
    weight[[0, -1]] = (s[1] - s[0]) / 2, (s[-1] - s[-2]) / 2
    mass = sections.mass * weight
    a, radius = shaft(turbine), (s + turbine.hub)[:, None] * AXES[2]
    rigid = mass @ (np.cross(a, radius) ** 2).sum(-1)
    elastic, pull = np.zeros(len(omega)), np.zeros(len(omega))

    def columns(name, blade=1):
        return np.stack([np.stack([data[f"B{blade}N{j:03d}_{name}{x}r"] for j in range(1, 50)], -1) for x in "xyz"], -1)

    for b in range(3):
        u = columns("TD", b + 1)
        moving = rate(u.transpose(2, 0, 1), 1).transpose(1, 2, 0)
        spun = np.cross(a, radius + u)
        own = omega * ((spun**2).sum(-1) @ mass - rigid) + (spun * moving).sum(-1) @ mass
        elastic += own
        pull += np.einsum("tja,ta,j->t", spun, gravity(azimuth + 2 * np.pi * b / 3), mass)
        if b == 0:
            native = (spun * columns("TV")).sum(-1) @ mass - omega * rigid
            check = error(own[42:-2], native[42:-2])
    net = data["RtAeroPwr"] / omega - GEAR * data["GenTq"] * 1e3
    fast = inertia["generator_on_low_speed_shaft"]
    slow = inertia["total"] - fast
    generator = data["GenSpeed"] * RPM / GEAR
    late, end = data["Time"] >= 1, len(omega) - 2

    def close(momentum, torque):
        impulse = np.r_[0, np.cumsum((torque[1:] + torque[:-1]) / 2 * DT)]
        design = np.column_stack([impulse, np.ones(len(impulse))])[late][:-2]
        c = np.linalg.lstsq(design, momentum[late][:-2] / inertia["total"], rcond=None)[0]
        gap = (momentum - momentum[0] - impulse)[:end] / inertia["total"]
        return dict(
            regressed_inertia_kg_m2=1 / c[0],
            speed_rmse_rpm=rms(gap) / RPM,
            azimuth_error_at_end_deg=float(np.rad2deg(np.trapz(gap, dx=DT))),
        )

    both = slow * omega + fast * generator
    return dict(
        seconds=float(data["Time"][end - 1]),
        blade_1_momentum_from_displacement_error=check,
        blade_motion_momentum_std_rpm=elastic[late].std() / inertia["total"] / RPM,
        rotor_speed_std_rpm=omega[late].std() / RPM,
        generator_minus_rotor_speed_std_rpm=(generator - omega)[late].std() / RPM,
        closure={
            "rigid rotor": close(inertia["total"] * omega, net),
            "+ blade motion": close(inertia["total"] * omega + elastic, net),
            "+ blade motion and weight": close(inertia["total"] * omega + elastic, net + pull),
            "+ blade motion, weight and drivetrain twist": close(both + elastic, net + pull),
        },
    )


def conservation_checks(model, inertia):
    """Free rotor with three deflected blades: drift of the total momentum and energy over 10 s."""
    parts = [model.coupling(np.deg2rad(x)) for x in (0, 8, 15)]
    n = len(model.k)

    def split(y):
        return y[0], y[1 : 1 + 3 * n].reshape(3, n), y[1 + 3 * n :].reshape(3, n)

    def slope(_, y, reaction):
        w, q, v = split(y)
        lever = np.array([e + big @ x for (e, big, _, _), x in zip(parts, q)])
        pull = np.array([
            w**2 * (s - soft @ x) - 2 * w * big @ p - model.k @ x for (_, big, s, soft), x, p in zip(parts, q, v)
        ])
        if reaction:
            total = inertia + sum(2 * s @ x - x @ soft @ x for (_, _, s, soft), x in zip(parts, q))
            change = 2 * w * sum(s @ p - p @ soft @ x for (_, _, s, soft), x, p in zip(parts, q, v))
            dw = -(change + (pull * lever).sum()) / (total - (lever**2).sum())
        else:
            dw = 0.0
        return np.r_[dw, v.ravel(), (pull - dw * lever).ravel()]

    def totals(y):
        w, q, v = split(y)
        momentum, energy = inertia * w, inertia * w**2 / 2
        for (e, big, s, soft), x, p in zip(parts, q, v):
            grown, swept = 2 * s @ x - x @ soft @ x, p @ (e + big @ x)
            momentum += grown * w + swept
            energy += grown * w**2 / 2 + w * swept + p @ p / 2 + x @ model.k @ x / 2
        return np.array([momentum, energy])

    q0 = np.zeros((3, n))
    q0[0, :2] = 100, 30
    start = np.r_[9 * RPM, q0.ravel(), np.zeros(3 * n)]
    out = {}
    for name, reaction in (("coupled", True), ("rotor speed held constant", False)):
        sol = solve_ivp(slope, (0, 10), start, args=(reaction,), method="DOP853", rtol=1e-11, atol=1e-9, max_step=0.02)
        history = np.array([totals(y) for y in sol.y.T])
        moved = abs(history - history[0]).max(0)
        out[name] = dict(momentum_drift=moved[0] / history[0, 0], energy_drift=moved[1] / history[0, 1])
    return out


def start_checks(models, cases):
    """Static state with and without the first aerodynamic loads, against the native output at 0 s."""
    out = {}
    for name, model in models.items():
        entry = {}
        for start in ("native", "loaded"):
            tips = {}
            for label, (case, h) in cases.items():
                load = model.generalized(case.force[:2], case.moment[:2])
                q = simulate(model, load, case.speed[:2], case.azimuth[:2], h, start=start)[0][0]
                tips[label] = model.shape[-1, :2] @ q
            entry["without_aerodynamic_load" if start == "native" else "with_first_aerodynamic_load"] = dict(
                healthy_tip_xy_m=tips["base"], half_difference_1pct_tip_xy_m=(tips["plus1"] - tips["minus1"]) / 2
            )
        out[name] = entry
    native = {k: c.d.motion[0, -1, :2] for k, (c, _) in cases.items()}
    out["native"] = dict(
        healthy_tip_xy_m=native["base"], half_difference_1pct_tip_xy_m=(native["plus1"] - native["minus1"]) / 2
    )
    return out


FULL = "+ blade weight along the span"
VARIANTS = {
    "loaded start": dict(parts=(), start="loaded"),
    "native start": dict(parts=()),
    "+ rotor acceleration": dict(parts=("euler",)),
    FULL: dict(),
    "blade weight along the span only at rest": dict(parts=("euler", "weight at rest")),
    "blade weight along the span only in motion": dict(parts=("euler", "weight")),
}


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


def response_checks(models, cases):
    """Response to native loads and rotor motion: healthy state and perturbation half differences.

    Each perturbed run uses its own native loads and rotor motion, so its half difference is the
    response to the stiffness change and to the change of these inputs together.
    """
    truth = {k: native_seen(c) for k, (c, _) in cases.items()}
    out = {}
    for name, model in models.items():
        loads = {k: model.generalized(c.force, c.moment) for k, (c, _) in cases.items()}
        rows = VARIANTS if name == "four modes" else {FULL: VARIANTS[FULL]}
        out[name] = {
            row: compare(
                {
                    k: seen(model, *simulate(model, loads[k], c.speed, c.azimuth, h, **options))
                    for k, (c, h) in cases.items()
                },
                truth,
            )
            for row, options in rows.items()
        }
        if name == "four modes":
            healthy = cases["base"][0]
            fixed = {
                k: seen(model, *simulate(model, loads["base"], healthy.speed, healthy.azimuth, h))
                for k, (_, h) in cases.items()
            }
            out[name]["healthy loads and rotor motion for every stiffness"] = compare(fixed, truth)
    return out


def step_checks(model, cases):
    """Change of the solution when the structural step is halved, over the error to the native run."""
    truth = {k: native_seen(c) for k, (c, _) in cases.items()}
    loads = {k: model.generalized(c.force, c.moment) for k, (c, _) in cases.items()}
    counts = (1, 2, 4, 8, 16)
    runs = {
        n: {k: seen(model, *simulate(model, loads[k], c.speed, c.azimuth, h, count=n)) for k, (c, h) in cases.items()}
        for n in counts
    }
    out = {}
    for n in counts[:-1]:
        entry = {}
        for w, span in SPANS.items():
            sets = {"healthy": (runs[n]["base"], runs[2 * n]["base"], truth["base"])}
            for p in (1, 2):
                sets[f"half difference +-{p}%"] = [half_difference(x, p) for x in (runs[n], runs[2 * n], truth)]
            entry[w] = {
                name: {x: rms((a[x] - b[x])[span]) / rms((a[x] - c[x])[span]) for x in a}
                for name, (a, b, c) in sets.items()
            }
        out[f"{DT / n * 1e3:g} ms"] = entry
    return out


def by_direction(estimate, truth):
    names = ("flapwise", "edgewise", "axial")
    return {k: error(estimate[..., a], truth[..., a]) for a, k in enumerate(names)}


def kinematics_checks(case):
    """Native absolute velocity and acceleration rebuilt from the displacement relative to the root axes."""
    d, omega, a = case.d, case.speed, case.axis
    u = d.motion.transpose(2, 0, 1)
    first, second = (rate(u, k).transpose(1, 2, 0) for k in (1, 2))
    place, w = case.radius + d.motion, omega[:, None, None]
    speeding = rate(omega[None, :, None], 1)[0][..., None]
    window, outer = SPANS["1-10 s"], slice(24, 49)
    parts = dict(
        relative=second, coriolis=2 * w * np.cross(a, first), rotor_acceleration=speeding * np.cross(a, place),
        centripetal=w**2 * np.cross(a, np.cross(a, place)),
    )
    total, native = sum(parts.values())[window, outer], d.acceleration[window, outer]
    return dict(
        velocity_error=by_direction((first + w * np.cross(a, place))[window, outer], d.velocity[window, outer]),
        acceleration_error={"all terms": by_direction(total, native)}
        | {f"without {k}": by_direction(total - v[window, outer], native) for k, v in parts.items()},
        acceleration_rms_mps2={k: rms(native[..., i]) for i, k in enumerate(("flapwise", "edgewise", "axial"))},
    )


def modal_acceleration_checks(model, case):
    """Absolute acceleration from the modal equation, with and without the axial shortening."""
    load = model.generalized(case.force, case.moment)
    q, v = simulate(model, load, case.speed, case.azimuth)
    speeding, pull = np.gradient(case.speed, DT), gravity(case.azimuth)
    qdd = np.zeros_like(q)
    for i in range(len(q)):
        extra, gyro, own = model.inertia(case.speed[i], speeding[i])
        stiff = model.k + extra + pull[i, 2] * model.weight_tension
        qdd[i] = own + load[i] + pull[i] @ model.part - stiff @ q[i] - (model.c + gyro) @ v[i]
    moves = [np.einsum("jai,ti->tja", model.shape, x) for x in (q, v, qdd)]
    tilts = [np.einsum("jai,ti->tja", model.slopes, x) for x in (q, v, qdd)]

    def along(density):
        step = (density[:, 1:] + density[:, :-1]) / 2 * np.diff(model.blade.s)
        return -np.pad(np.cumsum(step, 1), ((0, 0), (1, 0)))

    x, dx, ddx = tilts
    sink = [along((x**2).sum(-1) / 2), along((x * dx).sum(-1)), along((dx**2 + x * ddx).sum(-1))]
    a, w = case.axis, case.speed[:, None, None]
    window, outer = SPANS["1-10 s"], slice(24, 49)
    native, out = case.d.acceleration[window, outer], {}
    for name, used in (("no axial shortening", 0), ("axial shortening", 1), ("axial shortening and its rates", 3)):
        u, du, ddu = (m + (sink[k][..., None] * AXES[2] if k < used else 0) for k, m in enumerate(moves))
        place = case.radius + u
        total = ddu + 2 * w * np.cross(a, du) + speeding[:, None, None] * np.cross(a, place)
        total = total + w**2 * np.cross(a, np.cross(a, place))
        out[name] = by_direction(total[window, outer], native)
    return out


def pitched_runs(model, sections, element, names):
    """Blade 1 with sector wind, blade-element loads and its own velocity, along native pitch histories.

    Every history is run without pitch in the inertia terms, with the pitch angle, and with its rates.
    """
    drivers, native = [], []
    with ZipFile(EXAMPLE / "reference-data.zip") as bundle:
        for name in names:
            with bundle.open(f"train/{name}/healthy/drivers.tsv") as stream:
                drivers.append(np.loadtxt(stream, skiprows=1))
            with bundle.open(f"train/{name}/healthy/native.out") as stream:
                native.append(native_columns(stream))
    kinds, count = ("fixed", "angle", "angle and rates"), len(drivers[0])
    wind, pitch, torque = (np.repeat([d[:, k] for d in drivers], 3, 0) for k in (1, 4, 7))
    pitch = np.deg2rad(pitch)
    power = np.repeat([d["GenPwr"] for d in native], 3, 0)
    omega = power / (0.944 * GEAR * torque)
    azimuth = np.cumsum(np.pad((omega[:, 1:] + omega[:, :-1]) / 2 * DT, ((0, 0), (1, 0))), 1)
    felt = pitch * np.tile([0, 1, 1], len(names))[:, None]
    rates = np.gradient(pitch, DT, axis=1) * np.tile([0, 0, 1], len(names))[:, None]
    twists = np.gradient(rates, DT, axis=1)
    span, s = element.span, sections.s
    nodal = np.stack([np.stack([np.interp(span, s, model.shape[:, a, i]) for i in range(4)], -1) for a in range(2)])

    def middle(x, i):
        return (x[:, i] + x[:, i + 1]) / 2

    n = len(omega)
    q, v = np.zeros((n, 4)), np.zeros((n, 4))
    for j in range(n):
        extra, _, own = model.inertia(omega[j, 0], pitch=felt[j, 0])
        pull = turned_gravity(azimuth[j, :1], pitch[j, :1])[0]
        q[j] = np.linalg.solve(model.k + extra + pull[2] * model.weight_tension, own + pull @ model.part)
    past, tips = v, [q @ model.shape[-1, :2].T]
    for i in range(count - 1):
        beta, speed, turn = middle(pitch, i), middle(omega, i), middle(azimuth, i)
        cos, sin = np.cos(beta)[:, None], np.sin(beta)[:, None]
        # AeroDyn velocities and loads are in coned axes without pitch; the shapes are in root axes.
        x, y = np.einsum("ajk,tk->atj", nodal, 1.5 * v - 0.5 * past)
        flow = middle(wind, i)[:, None] - (cos * x + sin * y)
        tangential = speed[:, None] * element.bem.r - (-sin * x + cos * y)
        loads, _ = element(flow, tangential, element.bem.twist + beta[:, None], turn)
        fx, fy = (np.stack([np.interp(s, span, row) for row in load]) for load in (loads[0], -loads[1]))
        force = np.stack([cos * fx - sin * fy, sin * fx + cos * fy, 0 * fx], -1)
        aero = model.generalized(force, 0 * force)
        past, new_q, new_v = v, q.copy(), v.copy()
        for j in range(n):
            change = (omega[j, i + 1] - omega[j, i]) / DT
            extra, gyro, own = model.inertia(
                speed[j], change, middle(felt, i)[j], middle(rates, i)[j], middle(twists, i)[j]
            )
            pull = turned_gravity(turn[j : j + 1], beta[j : j + 1])[0]
            stiff = model.k + extra + pull[2] * model.weight_tension
            left = model.mass + DT / 2 * (model.c + gyro) + DT**2 / 4 * stiff
            total = own + pull @ model.part + aero[j] - stiff @ q[j]
            half = np.linalg.solve(left, model.mass @ v[j] + DT / 2 * total)
            new_q[j], new_v[j] = q[j] + DT * half, 2 * half - v[j]
        q, v = new_q, new_v
        tips.append(q @ model.shape[-1, :2].T)
    tips, late = np.array(tips).transpose(1, 0, 2), slice(round(4 / DT), None)
    out = {}
    for k, name in enumerate(names):
        run = dict(zip(kinds, tips[3 * k : 3 * k + 3]))
        true = np.column_stack([native[k]["B1N049_TDxr"], native[k]["B1N049_TDyr"]])
        out[name] = dict(
            largest_pitch_deg=np.rad2deg(pitch[3 * k].max()),
            largest_pitch_rate_deg_s=np.rad2deg(abs(np.gradient(pitch[3 * k], DT)).max()),
            native_tip_xy_std_m=true[late].std(0),
            largest_tip_xy_change_m={
                "pitch angle": abs(run["angle"] - run["fixed"]).max(0),
                "pitch rates": abs(run["angle and rates"] - run["angle"]).max(0),
            },
            tip_xy_rmse_to_native_after_4_s_m={
                x: np.sqrt(((run[x] - true)[late] ** 2).mean(0)) for x in kinds
            },
        )
    return out


def native_columns(stream):
    names = stream.readline().decode().split()
    stream.readline()
    return dict(zip(names, np.loadtxt(stream).T))


def pitch_checks(model, sections, element):
    """Rotation terms at other pitch angles, tip changes per pitch offset, and pitched histories."""
    fast, slow, angles = 12.1 * RPM, 9 * RPM, {}
    for degrees in (0, 5, 10, 15):
        stiffness, _, pull = model.inertia(fast, pitch=np.deg2rad(degrees))
        angles[f"{degrees} deg"] = dict(
            frequency_hz=np.sqrt(eigh(model.k + stiffness, eigvals_only=True)) / (2 * np.pi),
            static_tip_xy_m=model.shape[-1, :2] @ np.linalg.solve(model.k + stiffness, pull),
        )

    def steady(offset):
        wind, spin = np.full((1, 19), 8.0), slow * element.bem.r[None]
        loads, _ = element(wind, spin, element.bem.twist[None] + offset, np.array([np.pi / 2]))
        fx, fy = (np.interp(sections.s, element.span, x[0]) for x in (loads[0], -loads[1]))
        cos, sin = np.cos(offset), np.sin(offset)
        force = np.stack([cos * fx - sin * fy, sin * fx + cos * fy, 0 * fx], -1)[None]
        return model.generalized(force, 0 * force)[0]

    stiffness, _, pull = model.inertia(slow)
    tip = model.shape[-1, :2] @ np.linalg.inv(model.k + stiffness)
    loaded = np.linalg.solve(model.k + stiffness, pull + steady(0.0))
    step, offset = 1e-4, np.deg2rad(0.05)
    ends = [model.inertia(slow, pitch=x) for x in (step, -step)]
    slope = (ends[0][2] - ends[1][2] - (ends[0][0] - ends[1][0]) @ loaded) / (2 * step)
    around = np.linspace(0, 2 * np.pi, 361)[:-1]
    g = [turned_gravity(around, np.full(360, x)) @ model.part for x in (step, -step)]
    return {
        "at 12.1 rpm": angles,
        "steady tip xy change at 8 m/s, 9 rpm (m)": {
            "pitch +0.05 deg, inertia terms": tip @ slope * offset,
            "pitch +0.05 deg, weight, largest over a turn": abs((g[0] - g[1]) / (2 * step) @ tip.T * offset).max(0),
            "pitch +0.05 deg, aerodynamic load": tip @ (steady(step) - steady(-step)) / (2 * step) * offset,
            "stiffness +1%": -tip @ (model.dk * 0.01) @ loaded,
        },
        "histories": pitched_runs(model, sections, element, ("u12", "pitch")),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("native_pairs", type=Path)
    parser.add_argument("diagnostics", type=Path, help="output of native_diagnostics.py")
    args = parser.parse_args()
    agreement = json.loads((args.diagnostics / "agreement.json").read_text())
    if any(x["largest_relative_difference"] for x in agreement.values()):
        raise ValueError("diagnostic runs differ from the archived trajectories")
    inputs = args.native_pairs / "baseline-inputs"
    turbine, sections = Turbine(inputs / "FarmInputs/FFTest_WT1.fst"), Sections(inputs)
    if turbine.hub != HUB or not np.allclose(turbine.eta * turbine.length, sections.s):
        raise ValueError("the two readers disagree about the blade stations")
    blade = Blade(turbine, MATRICES)
    models = {
        "four modes": make(turbine, blade, 4),
        "five modes": make(turbine, blade, 5),
        "all element coordinates": make(turbine, blade, None),
    }
    cases = {
        name: (Case(args.diagnostics / name / "FarmInputs/Case.T1.out", sections, inputs / "5MW_Baseline", turbine), h)
        for name, h in (("base", 0.0), ("plus1", 0.01), ("minus1", -0.01), ("plus2", 0.02), ("minus2", -0.02))
    }
    fitted = json.loads((Path(__file__).parent / "results.json").read_text())["rotor"]["inertia_kg_m2"]
    inertia = inertia_checks(turbine, blade, fitted)
    four, five = models["four modes"], models["five modes"]
    e, big, s, soft = four.coupling(0.0)
    spin = four.inertia(9 * RPM)[0][0, 0]

    def turned_shape_outside_modes(model):
        """Mass-weighted part of each shape turned about z that lies outside the modal span."""
        return np.sqrt(1 - ((model.pair[1, 0] - model.pair[0, 1]) ** 2).sum(0))

    result = dict(
        inertia_kg_m2=inertia,
        flap_1_stiffness_at_9_rpm_per_s2=dict(
            structure=four.k[0, 0], rotation=spin, stiffness_1pct=four.dk[0, 0] / 100,
            weight_blade_up=gravity(np.zeros(1))[0, 2] * four.weight_tension[0, 0],
            weight_blade_down=gravity(np.full(1, np.pi))[0, 2] * four.weight_tension[0, 0],
        ),
        coupling_at_zero_pitch=dict(
            e=e, s=s, kc=soft, weight_tension=four.weight_tension,
            turned_shape_outside_modes=turned_shape_outside_modes(four),
            turned_shape_outside_modes_five_modes=turned_shape_outside_modes(five),
            inertial_coupling_ratio=dict(
                all_modes=3 * e @ e / inertia["total"], edge_1=3 * e[1] ** 2 / inertia["total"]
            ),
        ),
        conservation_in_vacuum=conservation_checks(four, inertia["total"]),
        rotor_momentum=momentum_checks(cases["base"][0].data, turbine, sections, inertia),
        initial_state=start_checks(models, cases),
        kinematics_from_native_displacement=kinematics_checks(cases["base"][0]),
        acceleration_from_modal_equation=modal_acceleration_checks(four, cases["base"][0]),
        response_to_native_loads=response_checks(models, cases),
        step_halving_change_over_native_error=step_checks(four, cases),
        step_halving_change_over_native_error_five_modes=step_checks(five, cases),
        pitch=pitch_checks(four, sections, SkewedElement(inputs / "5MW_Baseline")),
    )
    print(json.dumps(result, indent=2, ensure_ascii=False, default=lambda x: np.asarray(x).tolist()))


if __name__ == "__main__":
    main()
