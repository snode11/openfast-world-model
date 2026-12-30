"""Model runs behind identifiability_checks.py: response derivatives around the healthy runs of multispeed_native.py.

Runs only the physics model `FAST.Farm --world-model`, no native simulation. For every wind speed and the
span 20-120 s it stores the derivatives of the blade signals with respect to stiffness, pitch, inflow and the
initial state. Azimuth and speed of the rotor are the native ones. The rotor speed that the model predicts from
the torque balance comes from a second set with a free rotor. Stiffness, pitch, torque and initial states use
the tangent of the program. The inflow has no tangent and uses one-sided differences of the wind section.

Also stored: the response to the part of the turbulence that a low-order inflow leaves out, for six wind
realisations made from the same box, and the change of blade 1 in the native runs with other stiffness.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import itertools
from multiprocessing import get_context
from pathlib import Path
import subprocess
import tempfile
import time

import numpy as np

from autonomous_checks import LAST, Rotor
from coupled_checks import COLUMNS, FREE, PRESCRIBED, CoupledBackend, driver_rows
from coupled_checks import X_RANGE as PAIR_RANGE
from fortran_checks import PERTURBATIONS
from moment_checks import DT, STATION
from multispeed_checks import FST, X_RANGE, native_grid, read_native, unwrapped
from multispeed_native import CONDITIONS, DURATION, FARM
from physics_checks import TIP
from refined_moment import HUB_HEIGHT
from structure_checks import MATRICES, SUBSTEPS, Case, native_seen
from aero_data import aero_lines, aero_values
from blade_data import blade_lines, blade_values
from build_physics import Turbine, model_values, output_channels, pick_modes, structure, write_physics
from nrel5mw_drivers import cut_wind_section, write_wind_section

START = 800  # first sample, 20 s
STEPS = 2  # structural steps per interval of the derivative runs; the checks repeat some with SUBSTEPS
KNOT = 4.0  # s, spacing of the unknown values of the inflow
LEAD = round(8 / DT)  # samples between the restart of a run and the knot that it moves
WIND_STEP, STIFFNESS_STEP, PITCH_STEP = 0.02, 2e-3, 5e-3  # m/s, relative, deg
ZONES = {"target": (0.35, 0.55), "inner": (0.15, 0.35), "outer": (0.55, 0.75), "blade 1": (0.0, 1.0)}
LOSSES = (-0.01, -0.05)  # finite stiffness changes of the target segment
SHIFTS = (0, 100, 200)  # s, starts in the periodic box of 300 s
SHEARS = ("U", "SZ", "SY")  # mean wind, vertical and lateral shear as the speed difference over one blade length
BLADE = [f"B{b}N049_TD{a}r" for b in (1, 2, 3) for a in "xy"] + ["B1N025_TDxr", "B1N025_TDyr", "B1N025_MyL"]
ROTOR_STATES, YAW_STATES, BLADE_STATES = 4, 3, 10  # rotor and shaft, yaw and command, then 5 + 5 values per blade
HEAD_STATES = ROTOR_STATES + YAW_STATES
STATES = HEAD_STATES + 3 * BLADE_STATES
PAIR_SIGNALS = ("tip_flap", "station_25_flap", "tip_edge", "station_25_edge")


class Models:
    """Model files that differ from the turbine inputs in the stiffness direction or in one property."""

    def __init__(self, folder, fst):
        self.folder, self.turbine = folder, Turbine(fst)
        self.matrices = structure(self.turbine, MATRICES)
        self.channels = output_channels(self.matrices["shapes"], [STATION + 1, 49], STATION + 1)
        self.names = [x[0] for x in self.channels]
        self.modes = pick_modes(self.matrices["blade"])[1]
        self.aero, self.blade = aero_values(fst), blade_values(fst, MATRICES)
        self.zone = {k: self.write(f"zone-{i}", zone=v) for i, (k, v) in enumerate(ZONES.items())}
        self.base = self.zone["target"]
        self.fine = self.write("fine", substeps=SUBSTEPS)
        self.uniform = {s: self.write(f"uniform{s}", factor=1 + s * STIFFNESS_STEP) for s in (1, -1)}

    def write(self, name, zone=ZONES["target"], factor=1.0, substeps=STEPS):
        """`zone` is the part of blade 1 that h stiffens, `factor` multiplies the stiffness of all blades."""
        matrices, blade, t = dict(self.matrices), dict(self.blade), self.turbine
        if zone != ZONES["target"]:
            inside = (t.eta >= zone[0] - 1e-9) & (t.eta <= zone[1] + 1e-9)
            changed = t.section_stiffness * inside[:, None, None]
            full = matrices["blade"].assemble(changed)
            damping = matrices["blade"].assemble(t.damping[:, None] * changed)
            for key, value in (("kz", full), ("cz", damping)):
                value = self.modes.T @ value @ self.modes
                matrices[key] = (value + value.T) / 2
            blade |= dict(zone=inside.astype(int), dk=full[11::6, 11::6])
        matrices |= {k: factor * matrices[k] for k in ("k0", "c0")}
        blade |= {k: factor * blade[k] for k in ("stiffness", "rigidity", "bending")}
        air = [f"moment_station {STATION + 1}", *aero_lines(self.aero), "blade", *blade_lines(blade)]
        path = self.folder / f"{name}.wm"
        write_physics(path, model_values(t, matrices, DT, substeps, (-0.1, 0.1)), self.channels, air)
        return path


class Bench:
    """Calls of the program for one wind speed and one treatment of the rotor.

    The drivers come from the healthy native run, or from the run of the same speed in the folder `native`.
    The model always describes the healthy turbine.
    """

    def __init__(self, executable, runs, folder, speed, kind, shift=0, mirror=False, native=None):
        from openfast_toolbox.io import TurbSimFile

        self.executable, self.folder, self.count = executable, Path(folder), itertools.count()
        case, condition = runs / f"u{speed}", CONDITIONS[speed]
        self.data = read_native((native or runs) / f"u{speed}" / FARM.with_name("Case.T1.out"))
        box = dict(TurbSimFile(str(runs / f"wind/seed{condition.seed}.bts")))
        box["u"] = np.roll(box["u"], -round(shift / float(box["dt"])), axis=1)
        if mirror:
            if not np.allclose(box["y"], -box["y"][::-1]):
                raise ValueError("the box is not symmetric in y")
            box["u"] = box["u"][:, :, ::-1] * np.array([1, -1, 1])[:, None, None, None]
        self.models = Models(self.folder, case / FST)
        self.section = cut_wind_section(box, DURATION, X_RANGE, **native_grid(case))
        rows = [self.data[f"BlPitch{b}"] for b in (1, 2, 3)] + [self.data["GenTq"]]
        if kind == PRESCRIBED:
            rows += [unwrapped(self.data["Azimuth"]), self.data["RotSpeed"]]
        self.rows, self.columns = np.column_stack(rows), COLUMNS[kind]
        self.wind = self.section_file(self.section.values)
        text = self.wind.read_text().splitlines()
        self.head, self.body = text[: -len(self.section.values)], text[-len(self.section.values) :]
        self.begin = self.start()
        self.late, self.zero = self.table(self.rows[START:], START), self.table(0 * self.rows[START:], START)

    def path(self):
        return self.folder / f"file{next(self.count)}"

    def section_file(self, values):
        path = self.path()
        write_wind_section(path, self.section._replace(values=values))
        return path

    def moved_section(self, shape):
        """Section with WIND_STEP times `shape` added; only the rows that change are formatted again."""
        path, body = self.path(), list(self.body)
        for i in np.flatnonzero(abs(shape).max((1, 2, 3))):
            body[i] = " ".join(f"{v:.17g}" for v in (self.section.values[i] + WIND_STEP * shape[i]).ravel())
        path.write_text("\n".join(self.head + body) + "\n")
        return path

    def table(self, rows, first=0):
        path = self.path()
        time = DT * np.arange(first, first + len(rows))
        header = "Time " + " ".join(self.columns)
        np.savetxt(path, np.column_stack((time, rows)), fmt="%.17g", comments="", header=header)
        return path

    def call(self, mode, h, drivers, *extra, model=None, wind=None):
        path = self.path()
        command = [self.executable, "--world-model", mode, model or self.models.base, h, drivers, path, *extra]
        command += ["--wind", wind or self.wind]
        subprocess.run([str(x) for x in command], check=True, capture_output=True, text=True)
        return path

    def series(self, *arguments, **options):
        """All outputs; a tangent run appends their derivatives."""
        path = self.call(*arguments, **options)
        rows = np.loadtxt(path, skiprows=1)[:, 1:]
        path.unlink()
        return rows

    def start(self, h=0.0, **options):
        """State at 20 s."""
        return self.call("state", h, self.table(self.rows[: START + 1]), **options)

    def rollout(self, h=0.0, drivers=None, state=None, **options):
        rows = self.series("rollout", h, drivers or self.late, state or self.begin, **options)
        return rows[:, : len(self.models.names)]

    def tangent(self, dh=0.0, direction=None, state=None, **options):
        extra = [self.begin] + ([state] if state else [])
        rows = self.series("tangent", 0.0, self.late, dh, direction or self.zero, *extra, **options)
        return rows[:, len(self.models.names) :]

    def driver_direction(self, columns):
        rows = 0 * self.rows[START:]
        rows[:, columns] = 1
        return self.table(rows, START)

    def state_direction(self, entries):
        values = np.zeros(STATES)
        values[entries] = 1
        path, parts = self.path(), [values[:HEAD_STATES], *values[HEAD_STATES:].reshape(-1, 5)]
        header = self.begin.read_text().splitlines()[0]
        path.write_text("\n".join([header, *(" ".join(f"{v:.17g}" for v in x) for x in parts)]) + "\n")
        return path


def plane(section):
    """Uniform wind and the two shears on the grid of the section."""
    y, z = np.meshgrid(section.y, section.z - HUB_HEIGHT, indexing="ij")
    return y, z, {"U": 1 + 0 * y, "SZ": z / TIP, "SY": y / TIP}


def row_time(section):
    return (section.first + np.arange(len(section.values))) * section.step


def hat(time, knot):
    return np.clip(1 - abs(time - knot) / KNOT, 0, None)


def inflow_shape(section, name, knot=None):
    """Change of the section per unit of one inflow value; without a knot it is constant in time."""
    values = np.zeros_like(section.values)
    gain = np.ones(len(values)) if knot is None else hat(row_time(section), knot)
    forms = plane(section)[2]
    values[..., {"V": 1, "W": 2}.get(name, 0)] = gain[:, None, None] * forms.get(name, forms["U"])
    return values


def low_order(section):
    """Inflow with mean wind and shears fitted over the rotor disc on the knots, and constant cross wind."""
    y, z, forms = plane(section)
    disc, basis = np.hypot(y, z) <= TIP + 1, np.stack([forms[k] for k in SHEARS], -1)
    time, values = row_time(section), section.values
    fitted = np.linalg.lstsq(basis[disc], values[..., 0][:, disc].T, rcond=None)[0].T
    knots = np.arange(np.floor(time[0] / KNOT) * KNOT, time[-1] + KNOT, KNOT)
    hats = np.stack([hat(time, x) for x in knots], 1)
    smooth = hats @ np.linalg.lstsq(hats, fitted, rcond=None)[0]
    out = np.zeros_like(values)
    out[..., 0] = np.einsum("tk,yzk->tyz", smooth, basis)
    for c in (1, 2):
        out[..., c] = values[..., c][:, disc].mean()
    return out


def inflow_jobs(bench, pool, base, pick):
    """Derivatives with respect to the inflow. Each knot restarts from the healthy state 8 s before it."""
    # The rotor meets a row of the section up to 4 s after its time, hence the knots beyond 120 s.
    knots = np.arange(START * DT, DURATION + KNOT + KNOT / 2, KNOT)
    first = [max(START, START + round((k - START * DT) / DT) - LEAD) for k in knots]
    states, last = {START: bench.begin}, START
    for sample in sorted(set(first) - {START}):
        table = bench.table(bench.rows[last : sample + 1], last)
        states[sample], last = bench.call("state", 0.0, table, states[last]), sample
    tables = {k: bench.table(bench.rows[k:], k) for k in states}

    def job(name, knot, sample):
        wind = bench.moved_section(inflow_shape(bench.section, name, knot))
        rows = bench.rollout(drivers=tables[sample], state=states[sample], wind=wind)
        wind.unlink()
        out = np.zeros_like(base)
        out[sample - START :] = (rows - base[sample - START :]) / WIND_STEP
        if sample > START:
            out[sample - START] = 0  # a restarted run takes another rotor acceleration for its first row
        return pick(out)

    jobs = {name: pool.submit(job, name, None, START) for name in ("V", "W")}
    return jobs | {f"{k}@{t:g}": pool.submit(job, k, t, s) for k in SHEARS for t, s in zip(knots, first)}


def blade_runs(executable, runs, output, speed, workers):
    """Blade signals at the native azimuth and rotor speed."""
    with tempfile.TemporaryDirectory(prefix="identifiability-") as folder, ThreadPoolExecutor(workers) as pool:
        bench = Bench(executable, runs, folder, speed, PRESCRIBED)
        models, at = bench.models, [bench.models.names.index(x) for x in BLADE]

        def pick(rows):
            return rows[:, at]

        base = bench.rollout()
        jobs = inflow_jobs(bench, pool, base, pick)
        # Yaw couples the blades, so each blade's pitch and initial states have their own tangent runs.
        for b in (1, 2, 3):
            direction = bench.driver_direction([b - 1])
            jobs[f"pitch blade {b}"] = pool.submit(lambda x=direction: pick(bench.tangent(direction=x)))
            for i in range(BLADE_STATES):
                moved = bench.state_direction([HEAD_STATES + i + BLADE_STATES * (b - 1)])
                jobs[f"state {i} blade {b}"] = pool.submit(lambda x=moved: pick(bench.tangent(state=x)))
        for i in range(YAW_STATES):
            moved = bench.state_direction([ROTOR_STATES + i])
            jobs[f"yaw state {i}"] = pool.submit(lambda x=moved: pick(bench.tangent(state=x)))
        for name, model in models.zone.items():
            jobs[f"stiffness {name}"] = pool.submit(lambda x=model: pick(bench.tangent(dh=1.0, model=x)))
        ends = {s: pool.submit(bench.rollout, model=m) for s, m in models.uniform.items()}
        losses = {h: pool.submit(bench.rollout, h) for h in LOSSES}
        smooth = bench.section_file(low_order(bench.section))
        low = pool.submit(lambda: bench.rollout(state=bench.start(wind=smooth), wind=smooth))

        # Checks: more steps per interval, a central difference of the pitch, a constant change of the wind.
        begin = pool.submit(bench.start, model=models.fine)
        fine = {
            "stiffness target": pool.submit(lambda: bench_fine(bench, begin.result(), dh=1.0)),
            "pitch": pool.submit(
                lambda: bench_fine(bench, begin.result(), direction=bench.driver_direction([0, 1, 2]))
            ),
        }
        turned = {}
        for s in (1, -1):
            rows = bench.rows[START:].copy()
            rows[:, :3] += s * PITCH_STEP
            turned[s] = pool.submit(bench.rollout, drivers=bench.table(rows, START))
        steady = {
            s: pool.submit(bench.rollout, wind=bench.section_file(bench.section.values + s * WIND_STEP * shape))
            for shape in [inflow_shape(bench.section, "U")] for s in (1, -1)
        }

        columns = {k: job.result() for k, job in jobs.items()}
        columns["uniform stiffness"] = pick(ends[1].result() - ends[-1].result()) / (2 * STIFFNESS_STEP)
        result = dict(
            base=pick(base), low=pick(low.result()),
            native=np.column_stack([bench.data[x][START:] for x in BLADE]),
        )
        result |= {f"loss {-100 * h:g}%": pick(job.result() - base) for h, job in losses.items()}
        result |= {f"fine {k}": pick(job.result()) for k, job in fine.items()}
        result["difference pitch"] = pick(turned[1].result() - turned[-1].result()) / (2 * PITCH_STEP)
        result["difference U"] = pick(steady[1].result() - steady[-1].result()) / (2 * WIND_STEP)
    np.savez(output / f"blades_u{speed}.npz", **result, **{f"d {k}": v for k, v in columns.items()})


def bench_fine(bench, begin, dh=0.0, direction=None):
    """Tangent with SUBSTEPS steps per interval from its own state at 20 s."""
    arguments = ("tangent", 0.0, bench.late, dh, direction or bench.zero, begin)
    return bench.series(*arguments, model=bench.models.fine)[:, len(bench.models.names) :]


def rotor_runs(executable, runs, output, speed, workers):
    """Rotor speed that follows from the torque balance."""
    with tempfile.TemporaryDirectory(prefix="identifiability-") as folder, ThreadPoolExecutor(workers) as pool:
        bench = Bench(executable, runs, folder, speed, FREE)
        models, at = bench.models, bench.models.names.index("RotSpeed")

        def pick(rows):
            return rows[:, at]

        base = bench.rollout()
        jobs = inflow_jobs(bench, pool, base, pick)
        for j, name in enumerate(["pitch blade 1", "pitch blade 2", "pitch blade 3", "torque"]):
            direction = bench.driver_direction([j])
            jobs[name] = pool.submit(lambda x=direction: pick(bench.tangent(direction=x)))
        for i in range(ROTOR_STATES):
            jobs[f"rotor state {i}"] = pool.submit(lambda x=bench.state_direction([i]): pick(bench.tangent(state=x)))
        for i in range(YAW_STATES):
            moved = bench.state_direction([ROTOR_STATES + i])
            jobs[f"yaw state {i}"] = pool.submit(lambda x=moved: pick(bench.tangent(state=x)))
        for name, model in models.zone.items():
            jobs[f"stiffness {name}"] = pool.submit(lambda x=model: pick(bench.tangent(dh=1.0, model=x)))
        ends = {s: pool.submit(bench.rollout, model=m) for s, m in models.uniform.items()}
        low = pool.submit(bench.rollout, wind=bench.section_file(low_order(bench.section)))
        columns = {k: job.result() for k, job in jobs.items()}
        columns["uniform stiffness"] = pick(ends[1].result() - ends[-1].result()) / (2 * STIFFNESS_STEP)
        result = dict(base=pick(base), low=pick(low.result()), native=bench.data["RotSpeed"][START:])
        result["mean torque"] = bench.data["GenTq"][START:].mean()
    np.savez(output / f"rotor_u{speed}.npz", **result, **{f"d {k}": v for k, v in columns.items()})


def turbulence_runs(executable, runs, output, speed, workers):
    """Blade response to the turbulence that low_order() leaves out, for the shifted and mirrored boxes."""

    def residual(shift, mirror):
        with tempfile.TemporaryDirectory(prefix="identifiability-") as folder:
            bench = Bench(executable, runs, folder, speed, PRESCRIBED, shift, mirror)
            low = bench.section_file(low_order(bench.section))
            rows = bench.rollout() - bench.rollout(state=bench.start(wind=low), wind=low)
            return rows[:, [bench.models.names.index(x) for x in BLADE]]

    with ThreadPoolExecutor(workers) as pool:
        jobs = [pool.submit(residual, s, m) for m in (False, True) for s in SHIFTS]
        np.savez(output / f"turbulence_u{speed}.npz", residual=np.stack([x.result() for x in jobs]))


def pair_runs(executable, native, output, folder, wind):
    """Change of blade 1 per 1 % stiffness in native runs, without the part due to the changed drivers."""
    from openfast_toolbox.io import TurbSimFile

    np.random.seed(0)  # as in coupled_checks.py
    fst = native / "baseline-inputs/FarmInputs/FFTest_WT1.fst"
    rotor = Rotor(native, wind, 5, "nodes")
    cases = {
        k: Case(folder / k / "FarmInputs/Case.T1.out", rotor.sections, rotor.static.folder, rotor.turbine)
        for k in PERTURBATIONS
    }
    truth, count = {k: native_seen(c) for k, c in cases.items()}, LAST + 1
    with tempfile.TemporaryDirectory(prefix="identifiability-") as place:
        section = Path(place) / "wind"
        write_wind_section(section, cut_wind_section(TurbSimFile(str(wind)), LAST * DT, PAIR_RANGE))
        matrices = structure(rotor.turbine, MATRICES)
        backend = CoupledBackend(executable, place, rotor.turbine, matrices, fst, section)
        rows = {k: driver_rows(c, PRESCRIBED) for k, c in cases.items()}
        table, names = backend.table(rows["base"], COLUMNS[PRESCRIBED]), COLUMNS[PRESCRIBED]

        def tangent(dh, direction):
            values = backend.series("tangent", 0.0, table, dh, backend.table(direction, names))
            signals = backend.signals(values, len(backend.names))
            return np.column_stack([signals[x] for x in PAIR_SIGNALS])

        result = dict(model=tangent(0.01, 0 * rows["base"]))
        for p in (1, 2):
            change = [(truth[f"plus{p}"][x] - truth[f"minus{p}"][x])[:count] / (2 * p) for x in PAIR_SIGNALS]
            drivers = (rows[f"plus{p}"] - rows[f"minus{p}"]) / (2 * p)
            result[f"native {p}%"] = np.column_stack(change) - tangent(0.0, drivers)
    np.savez(output / f"pair_{wind.stem}.npz", **result)


def timed(name, function, *arguments):
    begin = time.time()
    function(*arguments)
    return f"{name}: {time.time() - begin:.0f} s"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("executable", type=Path, help="FAST.Farm with the physics world model")
    parser.add_argument("native_pairs", type=Path, help="folder with baseline-inputs")
    parser.add_argument("runs", type=Path, help="output folder of multispeed_native.py")
    parser.add_argument("output", type=Path, help="new folder for the derivatives")
    parser.add_argument("pairs", nargs="*", metavar="FOLDER=BOX", help="native runs of one seed and their wind box")
    parser.add_argument("--speeds", type=int, nargs="+", default=list(CONDITIONS), choices=list(CONDITIONS))
    parser.add_argument("--workers", type=int, default=16, help="programs that run at the same time")
    args = parser.parse_args()
    executable = args.executable.resolve(strict=True)
    args.output.mkdir(parents=True)
    share = max(1, args.workers // len(args.speeds))
    jobs = [
        (f"{f.__name__}, {u} m/s", f, executable, args.runs, args.output, u, share)
        for f in (blade_runs, rotor_runs, turbulence_runs) for u in args.speeds
    ]
    for pair in args.pairs:
        folder, wind = map(Path, pair.split("="))
        jobs.append((f"pair_runs, {wind.stem}", pair_runs, executable, args.native_pairs, args.output, folder, wind))
    with ProcessPoolExecutor(len(args.speeds), mp_context=get_context("spawn")) as pool:
        for job in [pool.submit(timed, *x) for x in jobs]:
            print(job.result(), flush=True)


if __name__ == "__main__":
    main()
