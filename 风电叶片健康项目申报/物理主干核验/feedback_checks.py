"""Diagnose the healthy flapwise error of the response to given loads: missing aerodynamic feedback,
load sampling, projection and timing.

Native loads already contain the aerodynamic effect of the native blade motion. The feedback rows
therefore add only the load change caused by the difference between the computed and the native
motion, so the correction vanishes when both agree:

- "given loads": the native loads as they are;
- "+ constant damping": the change of relative blade velocity times one matrix, the slope of the
  blade element loads in steady 8 m/s wind at 9 rpm, the same for every seed and run;
- "+ blade element increment": blade element loads at the native inflow shifted by the difference in
  blade motion, minus those at the native inflow, with the native torsion.

Nothing is fitted. The native trajectory enters the correction, so these rows do not show that the
model reaches the native motion under its own aerodynamic loads. Writes JSON to stdout.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline

from moment_budget import SPANS, gravity
from moment_checks import DT, error, rms
from moment_checks import Blade as Sections
from physics_checks import RPM
from refined_moment import SkewedElement
from structure_checks import MATRICES, SUBSTEPS, Blade, Case, Turbine, compare, make, native_seen, seen, simulate

RUNS = {"base": 0.0, "plus1": 0.01, "minus1": -0.01, "plus2": 0.02, "minus2": -0.02}
WIND, SPEED = 8.0, 9 * RPM  # operating point of the constant damping matrix
JUMP = round(3 / DT)  # the native inflow jumps just after this sample
LATE = SPANS["1-10 s"]


class Rig:
    """Model, blade element loads and the maps between the 19 aerodynamic nodes and the 49 stations."""

    def __init__(self, archive):
        inputs = archive / "baseline-inputs"
        self.folder = inputs / "5MW_Baseline"
        self.turbine, self.sections = Turbine(inputs / "FarmInputs/FFTest_WT1.fst"), Sections(inputs)
        blade = Blade(self.turbine, MATRICES)
        self.four, self.full = (make(self.turbine, blade, x) for x in (False, True))
        self.element, s = SkewedElement(self.folder), self.sections.s
        self.outward = np.stack([np.interp(s, self.element.span, x) for x in np.eye(19)], 1)
        self.inward = np.stack([np.interp(self.element.span, s, x) for x in np.eye(49)], 1)
        self.damping = self.constant_damping()

    def case(self, folder, name):
        case = Case(folder / name / "FarmInputs/Case.T1.out", self.sections, self.folder, self.turbine)
        nodes = [f"AB1N{j:03d}" for j in range(1, 20)]
        case.vx, case.vy, case.theta, case.fx, case.fy = (
            np.column_stack([case.data[n + x][: len(case.speed)] for n in nodes])
            for x in ("Vx", "Vy", "Theta", "Fx", "Fy")
        )
        case.theta = np.deg2rad(case.theta)
        case.slope = np.arctan2(case.d.axes[..., 0, 2], case.d.axes[..., 2, 2])
        case.center = np.einsum("tjab,jb->tja", case.d.axes, case.d.offset)
        return case

    def generalized(self, load, slope, center):
        """Generalized loads of nodal normal and tangential loads, on the path the native loads take."""
        normal, tangential = (x @ self.outward.T for x in load)
        force = np.stack([normal * np.cos(slope), -tangential, -normal * np.sin(slope)], -1)
        return self.four.generalized(force, np.cross(center, force))

    def constant_damping(self):
        """Generalized load per modal velocity in steady wind on the undeflected rotor (sign reversed)."""
        r, n = self.element.bem.r, self.four.k.shape[0]
        tilt, cone = np.deg2rad(5), np.deg2rad(self.turbine.cone)
        vx = np.full((1, 19), WIND * np.cos(tilt) * np.cos(cone))
        vy, theta = SPEED * np.cos(cone) * r[None], self.element.bem.twist[None]
        side, zero = np.array([np.pi / 2]), np.zeros((1, 49))
        out = np.zeros((n, n))
        for j in range(n):
            move = self.inward @ self.four.shape[..., j]
            size = 0.1 / abs(move).max()  # largest velocity change 0.1 m/s
            ends = [
                self.element(vx - x * size * move[:, 0], vy - x * size * move[:, 1], theta, side)[0][:2]
                for x in (1, -1)
            ]
            out[:, j] = -self.generalized((ends[0] - ends[1]) / 2 / size, zero, np.zeros((1, 49, 3)))[0]
        return out


class Track:
    """One run on the middles of the structural substeps, with the step matrices of the model."""

    def __init__(self, rig, case, h):
        self.rig, self.case, model = rig, case, rig.four
        n = len(case.speed)
        self.share = (np.arange(SUBSTEPS) + 0.5) / SUBSTEPS
        self.times = np.arange(n) * DT
        self.middle = (self.times[:-1, None] + self.share * DT).ravel()
        speed, azimuth = self.at(case.speed), self.at(case.azimuth)
        change = np.repeat(np.diff(case.speed) / DT, SUBSTEPS)
        pull = gravity(azimuth)
        rates = [model.inertia(w, dw) for w, dw in zip(speed, change)]
        extra, gyro, own = (np.array(x) for x in zip(*rates))
        self.stiff = model.k + h * model.dk + extra + pull[:, 2, None, None] * model.weight_tension
        self.damp = model.c + h * model.dc + gyro
        self.own = own + pull @ model.part
        self.speed = speed
        still, _, rest = model.inertia(case.speed[0])
        g = gravity(case.azimuth[:1])[0]
        self.start = np.linalg.solve(
            model.k + h * model.dk + still + g[2] * model.weight_tension, rest + g @ model.part
        )
        self.load = self.at(model.generalized(case.force, case.moment))

    def at(self, x):
        """Linear interpolation, as the driver table is read."""
        s = self.share.reshape(-1, *[1] * (x.ndim - 1))
        return ((1 - s) * x[:-1, None] + s * x[1:, None]).reshape(-1, *x.shape[1:])

    def smooth(self, x):
        return CubicSpline(self.times, x)(self.middle)

    def respond(self, load, damping=0.0):
        """States at the samples and in the middle of every substep."""
        dt, model = DT / SUBSTEPS, self.rig.four
        damp = self.damp + damping
        left = np.linalg.inv(model.mass + dt / 2 * damp + dt**2 / 4 * self.stiff)
        push = self.own + load
        q, v = self.start, np.zeros(len(self.start))
        ends, middles = [(q, v)], []
        for i in range(len(push)):
            half = left[i] @ (model.mass @ v + dt / 2 * (push[i] - self.stiff[i] @ q))
            middles.append((q + dt / 2 * half, half))
            q, v = q + dt * half, 2 * half - v
            if (i + 1) % SUBSTEPS == 0:
                ends.append((q, v))
        return [np.array(x) for x in zip(*ends)], [np.array(x) for x in zip(*middles)]


def native_modal(rig, case):
    """Least-squares modal displacement and velocity of the native motion."""
    model = rig.four
    weight = model.blade.weight * model.blade.line_mass
    gram = np.einsum("j,jai,jak->ik", weight, model.shape, model.shape)
    return [
        np.linalg.solve(gram, np.einsum("j,jai,tja->it", weight, model.shape, x)).T
        for x in (case.d.motion, case.moving)
    ]


def with_damping(rig, track):
    """The constant matrix acts on the computed minus the native modal velocity."""
    native = track.smooth(native_modal(rig, track.case)[1])
    return track.respond(track.load + native @ rig.damping.T, rig.damping)[0]


def blade_motion(model, q, v):
    """Displacement and velocity at the stations, with the axial shortening."""
    move, moving = (np.einsum("jai,ti->tja", model.shape, x) for x in (q, v))
    tilt, tilting = (np.einsum("jai,ti->tja", model.slopes, x) for x in (q, v))
    for out, density in ((move, (tilt**2).sum(-1) / 2), (moving, (tilt * tilting).sum(-1))):
        step = (density[:, 1:] + density[:, :-1]) / 2 * np.diff(model.blade.s)
        out[:, 1:, 2] -= np.cumsum(step, 1)
    return move, moving


def with_element(rig, track):
    """Blade element increment, iterated over the whole run with the constant matrix as preconditioner."""
    case, model, element = track.case, rig.four, rig.element
    vx, vy, theta, azimuth, slope, center = (
        track.at(x) for x in (case.vx, case.vy, case.theta, case.azimuth, case.slope, case.center)
    )
    tilt = slope @ rig.inward.T
    motion, moving = track.smooth(case.d.motion), track.smooth(case.moving)
    reference = element(vx, vy, theta, azimuth)[0]
    q, v = (track.smooth(x) for x in native_modal(rig, case))
    used = branch = None
    for count in range(60):
        move, faster = blade_motion(model, q, v)
        lag = faster - moving + track.speed[:, None, None] * np.cross(case.axis, move - motion)
        lag = np.einsum("nj,tja->tna", rig.inward, lag)
        x = vx - lag[..., 0] * np.cos(tilt) + lag[..., 2] * np.sin(tilt)
        load, now = element(x, vy - lag[..., 1], theta, azimuth, branch)
        if count == 10:  # start-up samples may alternate between inflow branches; keep the lower one
            branch = now & used
            load, now = element(x, vy - lag[..., 1], theta, azimuth, branch)
        used = now
        extra = rig.generalized((load - reference)[:2], slope, center)
        ends, (q, new) = track.respond(track.load + extra + v @ rig.damping.T, rig.damping)
        change, v = abs(new - v).max(), new
        if change < 1e-9:
            return ends
    raise ValueError(f"the blade element increment still changes the velocity by {change:.1e}")


def summary(rig, runs, truth):
    """Healthy tip error and the error of the half differences, by window."""
    full, out = compare({k: seen(rig.four, *x) for k, x in runs.items()}, truth), {}
    for w, entry in full.items():
        if w == "0.05-1 s":
            continue
        healthy = {
            x: dict(
                rmse_m=v["rmse"], mean_m=v["bias"], oscillation_m=float(np.sqrt(v["rmse"] ** 2 - v["bias"] ** 2)),
                rmse_over_native_std=v["rmse_over_native_std"],
            )
            for x, v in entry["healthy"].items()
            if x in ("tip_flap", "tip_edge")
        }
        slopes = {p: {x: e[x] for x in ("tip_flap", "tip_edge")} for p, e in entry["half_difference_error"].items()}
        out[w] = dict(healthy=healthy, half_difference_error=slopes)
    return out


def vibration(rig, error_m):
    """First flapwise vibration at 9 rpm, and the share of the healthy error it explains."""
    model, n = rig.four, len(rig.four.k)
    extra, gyro, _ = model.inertia(SPEED)

    lower = np.hstack([-model.k - extra, -model.c - gyro])
    roots = np.linalg.eigvals(np.vstack([np.eye(n, 2 * n, n), lower]))
    root = min(roots[roots.imag > 0], key=abs)
    time, explained = np.arange(len(error_m)) * DT, {}
    for first in (1, 3, 6):
        part = (time > first + DT / 2) & (time < 10 + DT / 2)
        phase = root.imag * time[part]
        basis = np.column_stack([np.ones(part.sum()), np.cos(phase), np.sin(phase)])
        rest = error_m[part] - basis @ np.linalg.lstsq(basis, error_m[part], rcond=None)[0]
        explained[f"{first}-10 s"] = 1 - rest.var() / error_m[part].var()
    return dict(
        frequency_hz=root.imag / 2 / np.pi, structural_damping_ratio=-root.real / abs(root),
        explained_variance_of_tip_error=explained,
    )


def defects(rig, track, ends):
    """Velocity error the model adds in every output interval, and what it grows into.

    The error obeys the linear blade equation, so the contributions of the intervals add up. They are
    replayed without aerodynamic damping and with the constant matrix.
    """
    model, tip = rig.four, rig.four.shape[-1, 0]
    n, dt = len(tip), DT / SUBSTEPS
    gap = np.hstack(ends) - np.hstack(native_modal(rig, track.case))

    def transitions(damping):
        damp = track.damp + damping
        left = np.linalg.inv(model.mass + dt / 2 * damp + dt**2 / 4 * track.stiff)
        out = np.tile(np.eye(2 * n), (len(gap) - 1, 1, 1))
        for i in range(len(damp)):
            from_q, from_v = -dt / 2 * left[i] @ track.stiff[i], left[i] @ model.mass
            step = np.block([[np.eye(n) + dt * from_q, dt * from_v], [2 * from_q, 2 * from_v - np.eye(n)]])
            out[i // SUBSTEPS] = step @ out[i // SUBSTEPS]
        return out

    free, damped = transitions(0.0), transitions(rig.damping)
    added = gap[1:] - np.einsum("tij,tj->ti", free, gap[:-1])
    index = np.arange(len(added))
    groups = {
        "all": index >= 0, "before 0.5 s": index < 20, "0.5-3 s": (index >= 20) & (index < JUMP),
        "interval of the inflow jump": index == JUMP, "after the jump": index > JUMP,
    }

    def replay(chosen, maps):
        x, out = gap[0] * chosen[0], []
        for i in index:
            out.append(x[:n] @ tip)
            x = maps[i] @ x + chosen[i] * added[i]
        late = np.array([*out, x[:n] @ tip])[LATE]
        return dict(mean_m=late.mean(), oscillation_m=late.std())

    push = added[:, n] * tip[0]
    return dict(
        first_flap_tip_velocity_added_per_interval_rms_mps=rms(push[np.r_[40:JUMP, JUMP + 1 : 400]]),
        first_flap_tip_velocity_added_in_the_jump_interval_mps=push[JUMP],
        tip_error_1_10s={
            name: {"no aerodynamic damping": replay(x, free), "constant damping": replay(x, damped)}
            for name, x in groups.items()
        },
    )


def load_checks(rig, track, truth):
    """Healthy tip flap error in 1-10 s after changing how the native loads are read."""
    case, model = track.case, rig.four
    samples = model.generalized(case.force, case.moment)
    native = track.smooth(native_modal(rig, case)[1]) @ rig.damping.T

    def shifted(delay):
        return np.stack([np.interp(track.middle - delay, track.times, x) for x in samples.T], 1)

    held = track.load.copy()
    held[JUMP * SUBSTEPS : (JUMP + 1) * SUBSTEPS] = samples[JUMP + 1]
    # The same loads integrated on the 19 aerodynamic nodes instead of the 49 stations.
    force = np.stack([case.fx * np.cos(case.slope @ rig.inward.T), -case.fy], -1)
    shape = np.einsum("nj,jai->nai", rig.inward, model.shape)[:, :2]
    coarse = np.trapz(np.einsum("tna,nai->tni", force, shape), rig.element.span, axis=1)
    loads = {
        "as recorded": track.load,
        "sudden jump after 3 s": held,
        "integrated on the aerodynamic nodes": track.at(coarse),
    }
    loads |= {f"delayed by {x * 1e3:g} ms": shifted(x) for x in (-2.5e-3, -1.25e-3, 1.25e-3, 2.5e-3)}

    def ratio(ends):
        tip = ends[0] @ model.shape[-1, 0]
        return rms((tip - truth)[LATE]) / truth[LATE].std()

    out = {
        name: {
            "given loads": ratio(track.respond(x)[0]),
            "+ constant damping": ratio(track.respond(x + native, rig.damping)[0]),
        }
        for name, x in loads.items()
    }
    for count in (8, 16):
        name = f"structural step {DT / count * 1e3:g} ms"
        out[name] = {"given loads": ratio(simulate(model, samples, case.speed, case.azimuth, count=count))}
    return out


def root_checks(rig, case):
    """Native root flapwise moment against the blade loads, integrated in two ways, in 1-10 s.

    Independent of the stiffness and of the modes. Gravity and inertia use the 49 stations in both.
    """
    d, s, span = case.d, rig.sections.s, rig.element.span
    place = d.motion + s[:, None] * np.array([0, 0, 1.0])
    body = rig.sections.mass[:, None] * (d.gravity[:, None] - d.acceleration)
    tilt = case.slope @ rig.inward.T
    nodal = np.stack([case.fx * np.cos(tilt), -case.fy, -case.fx * np.sin(tilt)], -1)
    arms = np.einsum("nj,tja->tna", rig.inward, place)
    rest = np.trapz(np.cross(place, body), s, axis=1)[:, 1]
    native, out = case.data["B1RootMyr"][: len(rest)], {}
    for name, moment in (
        ("49 stations, as used", np.trapz(np.cross(place, case.force), s, axis=1)),
        ("19 aerodynamic nodes", np.trapz(np.cross(arms, nodal), span, axis=1)),
    ):
        gap = (moment[:, 1] + rest - native)[LATE]
        out[name] = dict(mean_gap_over_native_mean=gap.mean() / native[LATE].mean(), gap_std_nm=gap.std())
    return out


def check_seed(archive, folder):
    rig = Rig(archive)
    cases = {name: rig.case(folder, name) for name in RUNS}
    tracks = {name: Track(rig, case, RUNS[name]) for name, case in cases.items()}
    truth = {name: native_seen(case) for name, case in cases.items()}
    rows = {
        "given loads": {k: x.respond(x.load)[0] for k, x in tracks.items()},
        "+ constant damping": {k: with_damping(rig, x) for k, x in tracks.items()},
        "+ blade element increment": {k: with_element(rig, x) for k, x in tracks.items()},
    }
    base, given = cases["base"], rows["given loads"]["base"]
    offline = simulate(rig.four, rig.four.generalized(base.force, base.moment), base.speed, base.azimuth)
    load = rig.element(base.vx, base.vy, base.theta, base.azimuth)[0]
    miss = given[0] @ rig.four.shape[-1, 0] - truth["base"]["tip_flap"]
    return dict(
        largest_difference_from_structure_checks=max(abs(a - b).max() for a, b in zip(given, offline)),
        blade_element_load_error_at_native_inflow_1_10s=dict(
            normal=error(load[0][LATE], base.fx[LATE]), tangential=error(load[1][LATE], base.fy[LATE])
        ),
        response={name: summary(rig, x, truth) for name, x in rows.items()},
        first_flap_vibration=vibration(rig, miss),
        root_flapwise_moment_1_10s=root_checks(rig, base),
        load_reading_1_10s=load_checks(rig, tracks["base"], truth["base"]["tip_flap"]),
        model_defects=defects(rig, tracks["base"], given),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("native_pairs", type=Path)
    parser.add_argument("diagnostics", type=Path, nargs="+", help="folders of native_diagnostics.py, one per seed")
    args = parser.parse_args()
    rig = Rig(args.native_pairs)
    with ProcessPoolExecutor(3) as pool:
        jobs = {x.name: pool.submit(check_seed, args.native_pairs, x) for x in args.diagnostics}
        seeds = {name: job.result() for name, job in jobs.items()}
    result = dict(
        constant_damping=dict(
            wind_mps=WIND, rotor_speed_rpm=SPEED / RPM, matrix_per_s=rig.damping,
            first_flap_damping_ratio=rig.damping[0, 0] / 2 / np.sqrt(rig.four.k[0, 0]),
        ),
        seeds=seeds,
    )
    print(json.dumps(result, indent=2, ensure_ascii=False, default=lambda x: np.asarray(x).tolist()))


if __name__ == "__main__":
    main()
