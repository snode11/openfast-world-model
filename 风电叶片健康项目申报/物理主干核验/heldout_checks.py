"""Compare the physics world model with the five closed-loop runs of heldout_native.py.

Each stiffness uses its own native pitch and generator torque. With prescribed rotor motion it
also uses its own azimuth and rotor speed. Report healthy errors and relative L2 errors of the
+-1% half differences. Only complete windows are scored. Nothing is fitted. Writes JSON to stdout.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import json
from multiprocessing import get_context
from pathlib import Path
import re
import subprocess
import tempfile

import numpy as np

from coupled_checks import COLUMNS, FREE, MOMENT, MOMENTS, PRESCRIBED, ROTOR, CoupledBackend
from fortran_checks import SIGNALS as DISPLACEMENTS
from heldout_native import CASES, SPEEDS, materials
from identifiability_native import numbers
from moment_checks import DT, error
from multispeed_checks import FST, SIGNALS, SPANS, X_RANGE, native_grid, read_native, rotor_errors, split_error, unwrapped
from multispeed_native import CONDITIONS, DURATION, FARM
from structure_checks import MATRICES, SUBSTEPS, half_difference
from build_physics import Turbine, lines, scalar, structure
from nrel5mw_drivers import cut_wind_section, write_wind_section

CHANNELS = {k: DISPLACEMENTS[k] for k in ("tip_flap", "tip_edge")} | {MOMENT: MOMENTS[MOMENT]}
PITCH = ("BlPitch1", "BlPitch2", "BlPitch3")
TURN = (*ROTOR, "Azimuth")


def read_case(folder, speed, wind, material):
    """Read one complete native run and check its blade, wind box and initial conditions."""
    actual = (folder / "5MW_Baseline/B1_material.dat").read_text()
    if not np.allclose(numbers(actual), numbers(material), rtol=1e-12, atol=0):
        raise ValueError(f"{folder}: unexpected blade material")
    inflow = folder / FARM.with_name("InflowWind.dat")
    box = scalar(lines(inflow), "FileName_BTS")[1].group().strip('"')
    if not (inflow.parent / box).samefile(wind):
        raise ValueError(f"{folder}: expected {wind}")
    data = read_native(folder / FARM.with_name("Case.T1.out"))
    condition = CONDITIONS[speed]
    initial = [data[k][0] for k in ("RotSpeed", *PITCH)]
    if not np.allclose(initial, [condition.rotor_speed] + [condition.pitch] * 3, atol=1e-5):
        raise ValueError(f"{folder}: unexpected initial rotor speed or pitch")
    return {k: data[k].copy() for k in (*PITCH, "GenTq", *TURN, *CHANNELS.values())}


def model(executable, place, base, wind):
    """One healthy model and wind section for all three stiffness values."""
    from openfast_toolbox.io import TurbSimFile

    np.random.seed(0)  # interpolation weights as in multispeed_checks.py
    box = TurbSimFile(str(wind))
    section = place / "section"
    write_wind_section(section, cut_wind_section(box, DURATION, X_RANGE, **native_grid(base)))
    turbine = Turbine(base / FST)
    return CoupledBackend(executable, place, turbine, structure(turbine, MATRICES), base / FST, section)


def rollout(backend, data, kind, steps, h):
    """Return model signals up to the last complete interval and any solver stop."""
    drivers = [data[k] for k in (*PITCH, "GenTq")]
    if kind == PRESCRIBED:
        drivers += [unwrapped(data["Azimuth"]), data["RotSpeed"]]
    rows = np.column_stack(drivers)

    def solve(values):
        table = backend.table(values, COLUMNS[kind])
        y = backend.series("rollout", h, table, substeps=steps)
        if len(y) != len(values) or not np.isfinite(y).all():
            raise ValueError("incomplete or non-finite model output")
        return y

    stop = None
    try:
        y = solve(rows)
    except subprocess.CalledProcessError as exc:
        text = "\n".join(x for x in (exc.stderr, exc.stdout) if x).strip() or str(exc)
        message = " ".join(x for x in text.splitlines() if x.startswith("FAST.Farm world model:")) or text
        found = re.search(r"time\s+([\d.]+) s", message)
        when = float(found[1]) if found else None
        stop = dict(time_s=when, message=message)
        count = int(np.ceil(when / DT - 1e-6)) if when is not None else 0
        if count < 2:
            return {}, stop
        y = solve(rows[:count])
    signals = backend.signals(y)
    return {k: signals[k] for k in SIGNALS} | {k: y[:, backend.names.index(k)] for k in TURN}, stop


def healthy_errors(ours, native, data):
    """Blade errors in complete windows and rotor errors over the available trajectory."""
    n = len(ours["Azimuth"])
    response = {
        w: {k: split_error(ours[k], native[k], span) for k in SIGNALS}
        for w, span in SPANS.items() if span.stop <= n
    }
    rotor = rotor_errors(ours, ours["Azimuth"], data)
    del rotor["first_time_beyond_5_deg_s"]
    return dict(response=response, rotor=rotor)


def derivative_errors(ours, native, spans=SPANS):
    """Relative L2 errors of the half differences on the common time range."""
    n = min(len(ours[name]["tip_flap"]) for name in ("plus1", "minus1"))
    pair = {name: {k: ours[name][k][:n] for k in SIGNALS} for name in ("plus1", "minus1")}
    estimate, truth = half_difference(pair, 1), half_difference(native, 1)
    return {
        w: {k: error(estimate[k][span], truth[k][span]) for k in SIGNALS}
        for w, span in spans.items() if span.stop <= n
    }


def rollouts(backend, data, workers):
    """Run one speed's cases concurrently and collect them in submission order."""
    with ThreadPoolExecutor(workers) as pool:
        jobs = {
            (kind, steps, name): pool.submit(rollout, backend, run, kind, steps, CASES[name])
            for kind in (FREE, PRESCRIBED) for steps in (SUBSTEPS, 2 * SUBSTEPS)
            for name, run in data.items()
        }
        return {key: job.result() for key, job in jobs.items()}


def condition_checks(executable, blades, runs, speed, seed, keep, workers):
    folder = runs / f"u{speed}"
    wind = runs / f"wind/seed{seed}.bts"
    data = {name: read_case(folder / name, speed, wind, blades[name]) for name in CASES}
    native = {name: {k: run[channel] for k, channel in CHANNELS.items()} for name, run in data.items()}
    saved = {}
    if keep:
        for name, run in data.items():
            saved.update({f"native {name}, {k}": v for k, v in native[name].items()})
            saved.update({f"native {name}, {k}": run[k] for k in TURN})
    result = dict(seed=seed)
    with tempfile.TemporaryDirectory(prefix="physics-heldout-") as place:
        backend = model(executable, Path(place), folder / "base", wind)
        done = rollouts(backend, data, workers)
        for kind in (FREE, PRESCRIBED):
            result[kind] = {}
            for steps in (SUBSTEPS, 2 * SUBSTEPS):
                ours, stopped = {}, {}
                for name in CASES:
                    ours[name], stop = done[kind, steps, name]
                    if stop:
                        stopped[name] = stop
                    if keep:
                        saved.update({f"{kind}, {steps}, {name}, {k}": v for k, v in ours[name].items()})
                entry = dict(stopped=stopped)
                if ours["base"]:
                    entry.update(healthy_errors(ours["base"], native["base"], data["base"]))
                if ours["plus1"] and ours["minus1"]:
                    entry["half_difference_error"] = derivative_errors(ours, native)
                result[kind][f"{steps} steps per interval"] = entry
    if keep:
        keep.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(keep / f"u{speed}.npz", **saved)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("executable", type=Path, help="FAST.Farm with the physics world model")
    parser.add_argument("native_pairs", type=Path, help="extracted native-pairs archive")
    parser.add_argument("runs", type=Path, help="output folder of heldout_native.py")
    parser.add_argument("--series", type=Path, help="folder for the compared time series")
    parser.add_argument("--workers", type=int, default=15, help="maximum number of concurrent model programs")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    executable = args.executable.resolve(strict=True)
    blades = materials(args.native_pairs)
    record = json.loads((args.runs / "runs.json").read_text())
    processes = min(args.workers, len(SPEEDS))
    threads, extra = divmod(args.workers, processes)
    with ProcessPoolExecutor(processes, mp_context=get_context("spawn")) as pool:
        jobs = {
            u: pool.submit(
                condition_checks, executable, blades, args.runs, u, record[str(u)]["seed"], args.series,
                threads + (i < extra),
            )
            for i, u in enumerate(SPEEDS)
        }
        result = {f"{u} m/s": job.result() for u, job in jobs.items()}
    print(json.dumps(dict(conditions=result), indent=1, allow_nan=False))


if __name__ == "__main__":
    main()
