"""Check the compiled physics world model that computes its own aerodynamic loads, for one native seed.

The command `FAST.Farm --world-model` reads the wind section cut from the TurbSim box, the pitch and
the generator torque. The rotor either turns freely or follows the native azimuth and speed. Native
motion, moments and shaft torque serve for comparison only. Covers the thresholds of the response,
agreement with the offline rotor of autonomous_checks.py, step halving, derivatives, restart, starts
at constant pitch and, on request, the weight response over 600 s of steady wind. Only the rollouts
for largest_difference_from_offline_rotor lock nacelle yaw to match the offline rotor. All other
checks follow ElastoDyn's YawDOF. Nothing is fitted. Writes JSON to stdout.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import itertools
import json
from pathlib import Path
import subprocess
import tempfile
from unittest import mock

import numpy as np

from autonomous_checks import LAST, Rotor, rotor_series, step_ratios, window_errors
from fortran_checks import DERIVATIVE_LIMIT, DRIVERS, PERTURBATIONS, START_LIMIT, Backend, gate, start_checks
from moment_budget import SPANS
from moment_checks import DT, STATION, error, rms
from physics_checks import RPM
from structure_checks import MATRICES, SUBSTEPS, Case, compare, half_difference, native_seen, seen
from build_physics import air_records, model_values, output_channels, structure, write_physics
from nrel5mw_drivers import cut_wind_section, write_wind_section

N, X_RANGE = LAST + 1, (-14.0, 5.0)  # samples of 0-10 s; streamwise range of the blades in m
FREE, PRESCRIBED = "free rotor", "native rotor motion"
COLUMNS = {FREE: DRIVERS[:4], PRESCRIBED: DRIVERS[:4] + DRIVERS[-2:]}
MOMENT, PHYSICAL, TWIST = "station_25_moment", "station_25_physical_moment", "ShaftTwist_rad"
MOMENTS = {MOMENT: f"B1N{STATION + 1:03d}_MyL", PHYSICAL: f"B1N{STATION + 1:03d}_MyPhys"}
ROTOR = ("RotSpeed", "GenSpeed", "GenPwr")
STEADY_WIND, STEADY_RPM = 8.0, 9.0
PITCHES, PITCH_TORQUE, PITCH_RPM = (-6, -5, -4, -3, -2.5, -2, -1, 1, 2, 4), 20.0, 12.0  # deg, kNm, rpm


class CoupledBackend(Backend):
    """Calls of the compiled command with computed loads and one wind section."""

    def __init__(self, executable, folder, turbine, matrices, fst, wind, *, lock_yaw=False, air=None):
        self.executable, self.folder = executable.resolve(strict=True), Path(folder)
        self.count, self.models, self.wind = itertools.count(), {}, wind
        self.channels = output_channels(matrices["shapes"], [STATION + 1, 49], STATION + 1)
        self.names = [x[0] for x in self.channels]
        sizes = dict(azimuth=360, speed=10, gen_speed=1000, power=1000, twist=0.01, moment=1e5, physical_moment=1e5)
        self.scale = np.array([sizes.get(x[1], 1.0) for x in self.channels])
        if air is None:
            air = air_records(fst, MATRICES, STATION + 1)
        for n in (SUBSTEPS, 2 * SUBSTEPS, 4 * SUBSTEPS):
            self.models[n] = self.folder / f"model-{n}.wm"
            model = model_values(turbine, matrices, DT, n, lock_yaw=lock_yaw)
            write_physics(self.models[n], model, self.channels, air)

    def call(self, *arguments, **options):
        return super().call(*arguments, "--wind", self.wind, **options)

    def signals(self, rows, first=0):
        """Outputs with a native channel."""
        return super().signals(rows, first) | {MOMENT: rows[:, first + self.names.index(MOMENTS[MOMENT])]}

    def rotor(self, rows, turbine):
        """Rotor outputs, with the shaft torque in the units of the native channel."""
        out = {k: rows[:, self.names.index(k)] for k in ROTOR}
        slip = (out["RotSpeed"] - out["GenSpeed"] / turbine.gear) * RPM
        twist = rows[:, self.names.index(TWIST)]
        return out | dict(LSShftMxa=(turbine.shaft_stiffness * twist + turbine.shaft_damping * slip) / 1e3)


def driver_rows(case, kind):
    data = case.data
    rows = [data[f"BlPitch{b}"][:N] for b in (1, 2, 3)] + [data["GenTq"][:N]]
    if kind == PRESCRIBED:
        rows += [np.rad2deg(case.azimuth[:N]), case.speed[:N] / RPM]
    return np.column_stack(rows)


def limited(error):
    return dict(error=error, limit=DERIVATIVE_LIMIT, passed=bool(error <= DERIVATIVE_LIMIT))


def tangent_gate(errors):
    """Limit of the derivative errors of tip flap and section moment, for every window on its own."""
    return {f"{x}, {w}": limited(v[x]) for w, v in errors.items() for x in ("tip_flap", MOMENT)}


def moment_gate(response):
    return {
        f"{MOMENT} derivative {p}, {w}": limited(v[MOMENT])
        for w, entry in response.items() for p, v in entry["half_difference_error"].items()
    }


def moment_start(runs, truth):
    """Section moment of the first sample: healthy value and its response to +-1% stiffness."""
    ours, native = ({k: float(v[MOMENT][0]) for k, v in x.items()} for x in (runs, truth))
    a, b = ((x["plus1"] - x["minus1"]) / 2 for x in (ours, native))
    out = dict(
        healthy_nm=ours["base"], native_nm=native["base"],
        healthy_relative_error=abs(ours["base"] / native["base"] - 1),
        half_difference_1pct_nm=a, native_half_difference_1pct_nm=b, half_difference_relative_error=abs(a / b - 1),
    )
    return out | {
        f"{x}_within_5pct": bool(out[f"{x}_relative_error"] <= START_LIMIT) for x in ("healthy", "half_difference")
    }


def interval_rate(values, dt, axis=0, edge_order=2):
    """Speed change of the interval before each sample, as in the compiled model; the first sample takes the next."""
    change = np.diff(values, axis=axis) / dt
    return np.concatenate([change[:1], change])


def offline_rotor(archive, wind, cases):
    """Samples of the offline five-mode rotor for the same runs."""
    rotor = Rotor(archive, wind, 5, "nodes")
    order = list(itertools.product((FREE, PRESCRIBED), PERTURBATIONS))
    states = rotor.run([(cases[k], PERTURBATIONS[k], x == PRESCRIBED) for x, k in order])
    with mock.patch.object(np, "gradient", interval_rate):
        settled = rotor.settle(states, list(range(len(order))))
    return {
        (x, k): (
            seen(rotor.model, states.q[:, i, 0], states.v[:, i, 0]) | {m: settled[m][:, i] for m in MOMENTS},
            rotor_series(rotor, states, i),
        )
        for i, (x, k) in enumerate(order)
    }


def offline_differences(runs, rotors, reference, kind):
    out = {}
    for k in PERTURBATIONS:
        signals, rotor = reference[kind, k]
        for ours, theirs in ((runs[k], signals), (rotors[k], rotor)):
            for x in theirs:
                out[x] = max(out.get(x, 0.0), abs(ours[x] - theirs[x]).max())
    return out


def signal_change(coarse, fine, truth, percent):
    """Change of the half differences after halving the step over the native half difference."""
    a, b, c = (half_difference(x, percent) for x in (coarse, fine, truth))
    return {w: {x: rms((a[x] - b[x])[span]) / rms(c[x][span]) for x in c} for w, span in SPANS.items()}


def step_checks(runs, rotors, truth, native_rotor):
    """Step halving of the free rotor; the limit of the ratios is 1/10."""
    sets = {
        n: dict(series=runs[n], rotor=rotors[n]["base"], truth=truth, native_rotor=native_rotor) for n in runs
    }
    out = {}
    for n in (SUBSTEPS, 2 * SUBSTEPS):
        ratios = step_ratios(sets[n], sets[2 * n])
        ratios.pop("tip_flap_derivative_change_over_native_signal")
        out[f"{n} to {2 * n} steps per sample"] = dict(
            change_over_native_error=ratios,
            ratios_not_below_10pct={
                f"{w}, {name}, {x}": v
                for w, entry in ratios.items() for name, values in entry.items() for x, v in values.items() if v >= 0.10
            },
            derivative_change_over_native_signal={
                f"+-{p}%": signal_change(runs[n], runs[2 * n], truth, p) for p in (1, 2)
            },
        )
    return out


def tangent_checks(backend, pool, table, kind, steps=(1e-2, 1e-3, 1e-4, 1e-5, 1e-6)):
    """Stiffness tangent of the healthy run against central differences at fixed drivers."""
    zero = backend.table(np.zeros((N, len(COLUMNS[kind]))), COLUMNS[kind])
    slope = pool.submit(backend.series, "tangent", 0.0, table, 1.0, zero)
    ends = {(e, s): pool.submit(backend.series, "rollout", s * e, table) for e in steps for s in (1, -1)}
    ny, out = len(backend.names), {}
    slope = backend.signals(slope.result(), ny)
    for e in steps:
        plus, minus = (backend.signals(ends[e, s].result()[:, :ny]) for s in (1, -1))
        difference = {x: (plus[x] - minus[x]) / (2 * e) for x in plus}
        out[f"{e:g}"] = {
            w: {x: error(slope[x][span], difference[x][span]) for x in slope} for w, span in SPANS.items()
        }
    return dict(relative_difference_from_central_difference=out), slope


def native_derivative(backend, table, kind, rows, truth, slope):
    """Tangent against the native +-1% half difference, without and with the native change of the drivers."""
    change = (rows["plus1"] - rows["minus1"]) / 2
    total = backend.series("tangent", 0.0, table, 0.01, backend.table(change, COLUMNS[kind]))
    native = half_difference(truth, 1)
    estimates = {
        "stiffness at the healthy drivers": {x: 0.01 * v for x, v in slope.items()},
        "stiffness and native change of the drivers": backend.signals(total, len(backend.names)),
    }
    return {
        name: {w: {x: error(v[x][span], native[x][span]) for x in native} for w, span in SPANS.items()}
        for name, v in estimates.items()
    }


def driver_derivative_checks(backend, pool, table, kind, rows, steps=(1e-3, 1e-4, 1e-5, 1e-6, 1e-7)):
    """Tangent of random driver changes, adjoint for random cotangents, and restart, away from h = 0.

    A central difference that crosses an edge of the wind grid, of a load table or of an inflow branch
    keeps an error until the step is small enough.
    """
    rng, ny, h = np.random.default_rng(5), len(backend.names), 0.007
    names, out = COLUMNS[kind], {}
    direction = rng.normal(size=rows.shape) * np.array([0.3, 0.3, 0.3, 1, 2, 0.2])[: len(names)]
    along = backend.table(direction, names)
    slope = pool.submit(backend.series, "tangent", h, table, 0, along)
    ends = {
        (e, s): pool.submit(backend.series, "rollout", h, backend.table(rows + s * e * direction, names))
        for e in steps for s in (1, -1)
    }
    seeds = [rng.normal(size=(N, ny)) / backend.scale for _ in range(2)]
    both = pool.submit(backend.series, "tangent", h, table, 0.27, along)
    pulled = [pool.submit(backend.call, "adjoint", h, table, backend.table(x, backend.names)) for x in seeds]
    whole = pool.submit(backend.series, "rollout", h, table)
    slope = slope.result()[:, ny:] / backend.scale
    out["random_drivers_largest_scaled_error"] = {
        f"{e:g}": {
            w: abs(slope - (ends[e, 1].result() - ends[e, -1].result())[:, :ny] / (2 * e) / backend.scale)[span].max()
            for w, span in SPANS.items()
        }
        for e in steps
    }
    out["random_drivers_largest_scaled_value"] = abs(slope).max()
    out["adjoint_inner_product_relative_error"] = []
    for seed, path in zip(seeds, pulled):
        lines = path.result().read_text().splitlines()
        gh, gu = float(lines[1].split()[1]), np.loadtxt(lines[4 : 4 + N])[:, 1:]
        forward = np.sum(both.result()[:, ny:] * seed)
        out["adjoint_inner_product_relative_error"].append(abs((0.27 * gh + np.sum(direction * gu)) / forward - 1))
    whole, out["restart_largest_scaled_difference"] = whole.result()[:, :ny], {}
    for cut in (20, 120, 200):  # 0.5 s, the end of the first low-resolution step at 3 s, 5 s
        saved = backend.call("state", h, backend.table(rows[: cut + 1], names))
        # A restarted run keeps the simulation time, which selects the wind.
        late = backend.path()
        time = DT * np.arange(cut, N)
        header = "Time " + " ".join(names)
        np.savetxt(late, np.column_stack((time, rows[cut:])), fmt="%.17g", comments="", header=header)
        again = backend.series("rollout", h, late, saved)[:, :ny]
        gap = abs(again - whole[cut:]) / backend.scale
        # The first row takes the rotor acceleration of the next interval, a continued run that of the last one.
        out["restart_largest_scaled_difference"][f"{cut * DT:g} s"] = dict(
            first_row={x: v for x, v in zip(backend.names, gap[0]) if v > 0}, later=gap[1:].max()
        )
    return out


def pitch_checks(backend, pool):
    """Healthy rotor started at constant pitch: whether 10 s finish, or the message of the program."""
    turning = np.column_stack((6 * PITCH_RPM * DT * np.arange(N), np.full(N, PITCH_RPM)))

    def run(kind, pitch):
        rows = np.column_stack((np.full((N, 3), float(pitch)), np.full(N, PITCH_TORQUE)))
        rows = np.hstack((rows, turning)) if kind == PRESCRIBED else rows
        try:
            y = backend.series("rollout", 0.0, backend.table(rows, COLUMNS[kind]))
        except subprocess.CalledProcessError as stop:
            lines = (stop.stderr + stop.stdout).splitlines()
            return dict(finished=False, message=[x for x in lines if x.startswith("FAST.Farm world model:")])
        y = y[:, : len(backend.names)]
        return dict(
            finished=True, finite=bool(np.isfinite(y).all()),
            largest_tip_flap_m=abs(backend.signals(y)["tip_flap"]).max(),
            rotor_speed_at_10_s_rpm=y[-1, backend.names.index("RotSpeed")],
        )

    jobs = {name: {p: pool.submit(run, x, p) for p in PITCHES} for x, name in (
        (FREE, "free rotor"), (PRESCRIBED, f"prescribed {PITCH_RPM:g} rpm"))}
    return dict(generator_torque_knm=PITCH_TORQUE) | {
        name: {f"{p:g} deg": job.result() for p, job in entry.items()} for name, entry in jobs.items()
    }


def steady_wind_checks(backend):
    """Weight response over 600 s of uniform steady wind at a given rotor speed."""
    grid = dict(y=np.array([-70.0, 70.0]), z=np.array([20.0, 160.0]))
    u = np.zeros((3, 4, 2, 2))
    u[0] = STEADY_WIND
    wind, duration = backend.path(), 600.0
    write_wind_section(wind, cut_wind_section(dict(ID=8, dt=10.0, uRef=STEADY_WIND, u=u, **grid), duration, X_RANGE))
    time, degrees = DT * np.arange(round(duration / DT) + 1), 6 * STEADY_RPM
    steady = np.zeros((len(time), 6))
    steady[:, 4], steady[:, 5] = degrees * time, STEADY_RPM
    table = backend.table(steady, COLUMNS[PRESCRIBED])
    rows = backend.signals(np.loadtxt(Backend.call(backend, "rollout", 0.0, table, "--wind", wind), skiprows=1)[:, 1:])
    turn, out = np.exp(-1j * np.deg2rad(degrees * time)), dict(wind_mps=STEADY_WIND, rotor_speed_rpm=STEADY_RPM)
    for x in ("tip_flap", "tip_edge", MOMENT):
        size = [2 * abs(np.mean((rows[x] * turn)[(time >= a) & (time < b)])) for a, b in ((100, 140), (560, 600))]
        out[x] = dict(amplitude_100_140_s=size[0], amplitude_560_600_s=size[1], change=size[1] / size[0] - 1)
    return out | dict(tip_edge_within_1pct=bool(abs(out["tip_edge"]["change"]) <= 0.01))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("executable", type=Path, help="FAST.Farm with the physics world model")
    parser.add_argument("native_pairs", type=Path)
    parser.add_argument("diagnostics", type=Path, help="runs of one seed with the outputs of native_diagnostics.py")
    parser.add_argument("wind_bts", type=Path, help="TurbSim box of these runs")
    parser.add_argument("--steady-wind", action="store_true", help="add 600 s of steady wind")
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    agreement = json.loads((args.diagnostics / "agreement.json").read_text())
    if any(x["largest_relative_difference"] for x in agreement.values()):
        raise ValueError("diagnostic runs differ from the reference trajectories")
    from openfast_toolbox.io import TurbSimFile

    np.random.seed(0)  # as in fortran_checks.py
    fst = args.native_pairs / "baseline-inputs/FarmInputs/FFTest_WT1.fst"
    rotor = Rotor(args.native_pairs, args.wind_bts, 5, "nodes")
    turbine, matrices = rotor.turbine, structure(rotor.turbine, MATRICES)
    cases = {
        k: Case(args.diagnostics / k / "FarmInputs/Case.T1.out", rotor.sections, rotor.static.folder, turbine)
        for k in PERTURBATIONS
    }
    truth = {k: {x: v[:N] for x, v in (native_seen(c) | {MOMENT: c.d.my}).items()} for k, c in cases.items()}
    native_rotor = {k: cases["base"].data[k][:N] for k in (*ROTOR, "LSShftMxa")}
    result = {}
    with tempfile.TemporaryDirectory(prefix="physics-coupled-") as folder, ThreadPoolExecutor(args.workers) as pool:
        wind = Path(folder) / "wind"
        write_wind_section(wind, cut_wind_section(TurbSimFile(str(args.wind_bts)), LAST * DT, X_RANGE))
        # Share the interpolated section data so only the yaw record differs between the two models.
        air = air_records(fst, MATRICES, STATION + 1)
        backend = CoupledBackend(args.executable, folder, turbine, matrices, fst, wind, air=air)
        locked_dir = Path(folder) / "locked"
        locked_dir.mkdir()
        locked = CoupledBackend(args.executable, locked_dir, turbine, matrices, fst, wind, lock_yaw=True, air=air)
        rows = {(x, k): driver_rows(c, x) for x in COLUMNS for k, c in cases.items()}
        tables = {(x, k): backend.table(v, COLUMNS[x]) for (x, k), v in rows.items()}
        counts = {FREE: (4 * SUBSTEPS, 2 * SUBSTEPS, SUBSTEPS), PRESCRIBED: (SUBSTEPS,)}
        steady = pool.submit(steady_wind_checks, backend) if args.steady_wind else None
        jobs = {
            (x, n, k): pool.submit(backend.series, "rollout", h, tables[x, k], substeps=n)
            for x in counts for n in counts[x] for k, h in PERTURBATIONS.items()
        }
        locked_jobs = {
            (x, k): pool.submit(locked.series, "rollout", h, tables[x, k])
            for x in counts for k, h in PERTURBATIONS.items()
        }
        reference = offline_rotor(args.native_pairs, args.wind_bts, cases)
        for kind in counts:
            raw = {n: {k: jobs[kind, n, k].result() for k in PERTURBATIONS} for n in counts[kind]}
            runs = {n: {k: backend.signals(y) for k, y in v.items()} for n, v in raw.items()}
            rotors = {n: {k: backend.rotor(y, turbine) for k, y in v.items()} for n, v in raw.items()}
            ours, own = runs[SUBSTEPS], rotors[SUBSTEPS]
            locked_raw = {k: locked_jobs[kind, k].result() for k in PERTURBATIONS}
            place = locked.names.index(MOMENTS[PHYSICAL])
            locked_runs = {k: locked.signals(y) | {PHYSICAL: y[:, place]} for k, y in locked_raw.items()}
            locked_rotors = {k: locked.rotor(y, turbine) for k, y in locked_raw.items()}
            response = compare(ours, truth)
            drift = raw[SUBSTEPS]["base"][:, backend.names.index("Azimuth")]
            drift = np.rad2deg(np.unwrap(np.deg2rad(drift))) - np.rad2deg(cases["base"].azimuth[:N])
            entry = dict(
                thresholds=gate(response) | moment_gate(response),
                initial_state=start_checks(ours, truth) | {MOMENT: moment_start(ours, truth)},
                response=response,
                rotor_errors={k: window_errors(own["base"][k], native_rotor[k]) for k in native_rotor} | dict(
                    azimuth_error_at_10_s_deg=float(drift[-1]), largest_azimuth_error_deg=float(abs(drift).max())
                ),
                largest_difference_from_offline_rotor=offline_differences(locked_runs, locked_rotors, reference, kind),
            )
            if kind == FREE:
                entry["step_halving"] = step_checks(runs, rotors, truth, native_rotor)
            entry["tangent"], slope = tangent_checks(backend, pool, tables[kind, "base"], kind)
            entry["tangent_error_against_native_half_difference_1pct"] = native_derivative(
                backend, tables[kind, "base"], kind, {k: rows[kind, k] for k in cases}, truth, slope
            )
            entry["tangent_thresholds"] = tangent_gate(
                entry["tangent_error_against_native_half_difference_1pct"]["stiffness at the healthy drivers"]
            )
            entry["derivatives_and_restart"] = driver_derivative_checks(
                backend, pool, tables[kind, "base"], kind, rows[kind, "base"]
            )
            result[kind] = entry
        result["constant_pitch_from_rest"] = pitch_checks(backend, pool)
        if steady:
            result["steady_wind_600_s"] = steady.result()
    print(json.dumps(result, indent=1, ensure_ascii=False, default=lambda x: np.asarray(x).tolist()))


if __name__ == "__main__":
    main()
