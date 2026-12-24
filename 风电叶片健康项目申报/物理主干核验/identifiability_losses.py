"""Readings of the fit for native runs with a 5 % softer target segment, against the healthy runs.

Reads the runs of identifiability_native.py and multispeed_native.py and the derivatives of
identifiability_runs.py. The model follows the pitch, torque, azimuth and speed of each native run.

Two comparisons over 20-120 s:
- The response of blade 1 to the loss. The part due to the changed drivers is taken from the healthy model
  and removed from the native difference. The model response starts at 0 s, like the native one.
- The reading of the fit for the complete native run, with the unknowns and weights of identifiability_checks.py.

Criterion for "5 % can be separated", fixed before any result of the damaged runs was read: with flap, edge
and rotor speed and an unknown common camera calibration, the reading of the damaged run is below all five
healthy readings at every wind speed, and differs from the healthy reading of the same speed by more than
the limit.
One diagnostic, chosen after the errors were known, repeats the comparison of the responses below SLOW and
gives the share of the faster part in the weighted response.
Nothing is fitted to choose a model. Writes JSON to stdout.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import json
from multiprocessing import get_context
from pathlib import Path
import tempfile

import numpy as np

from coupled_checks import FREE, PRESCRIBED
from identifiability_checks import MAIN, PARAMETERS, SETS, TARGET, Window, calibration
from identifiability_native import LOSS
from identifiability_runs import BLADE, START, Bench, low_order
from moment_checks import DT, rms
from multispeed_checks import unwrapped
from multispeed_native import CONDITIONS

WHOLE = "stiffness blade 1"
SLOW = 0.5  # Hz, above the rotor frequency and below the first flap and edge modes


def model_runs(executable, runs, native, speed, workers):
    """Signals of the native damaged run and of the model with its drivers, 20-120 s."""
    with tempfile.TemporaryDirectory(prefix="identifiability-") as folder, ThreadPoolExecutor(workers) as pool:
        places = [Path(folder) / x for x in ("blades", "rotor", "healthy")]
        for place in places:
            place.mkdir()
        blades, rotor = (
            Bench(executable, runs, place, speed, kind, native=native)
            for place, kind in zip(places, (PRESCRIBED, FREE))
        )
        healthy = Bench(executable, runs, places[2], speed, PRESCRIBED)
        at, turn = [blades.models.names.index(x) for x in BLADE], rotor.models.names.index("RotSpeed")
        smooth = blades.section_file(low_order(blades.section))
        jobs = dict(
            base=pool.submit(blades.rollout),
            low=pool.submit(lambda: blades.rollout(state=blades.start(wind=smooth), wind=smooth)),
            loss=pool.submit(lambda: blades.rollout(-LOSS, state=blades.start(-LOSS))),
        )
        speeds = pool.submit(rotor.rollout, wind=smooth)
        result = {k: job.result()[:, at] for k, job in jobs.items()}
        result["low"] = np.column_stack([result["low"], speeds.result()[:, turn]])
        result["native"] = np.column_stack([blades.data[x][START:] for x in (*BLADE, "RotSpeed")])
        gaps = {x: rms((blades.data[x] - healthy.data[x])[START:]) for x in ("BlPitch1", "GenTq", "RotSpeed")}
        angle = (unwrapped(blades.data["Azimuth"]) - unwrapped(healthy.data["Azimuth"]))[START:]
        result["drivers"] = dict(
            rms_pitch_deg=gaps["BlPitch1"], rms_torque_knm=gaps["GenTq"], rms_rotor_speed_rpm=gaps["RotSpeed"],
            largest_azimuth_deg=float(abs(angle).max()),
        )
    return result


def slow(x):
    """Part of the columns below SLOW."""
    spectrum = np.fft.rfft(x, axis=0)
    spectrum[np.fft.rfftfreq(len(x), DT) > SLOW] = 0
    return np.fft.irfft(spectrum, len(x), axis=0)


def response(folder, speed, runs):
    """Response of blade 1 to the loss at equal drivers, model against native."""
    healthy = np.load(folder / f"blades_u{speed}.npz")
    native = runs["native"][:, :-1] - healthy["native"] - (runs["base"] - healthy["base"])
    model = runs["loss"] - runs["base"]
    parts = slow(native), slow(model)
    channels = {
        x: dict(
            native_rms=rms(native[:, i]), model_rms=rms(model[:, i]),
            relative_error=rms((model - native)[:, i]) / rms(native[:, i]),
            correlation=float(np.corrcoef(model[:, i], native[:, i])[0, 1]),
            slow_part=dict(
                native_rms=rms(parts[0][:, i]), relative_error=rms((parts[1] - parts[0])[:, i]) / rms(parts[0][:, i])
            ),
        )
        for i, x in enumerate(BLADE) if x.startswith("B1")
    }
    reading, fast = {}, {}
    for name in ("flap", "edge", MAIN):
        window = Window(folder, speed, SETS[name], rotor=False)
        at = [BLADE.index(x) for x in SETS[name] if x.startswith("B1")]
        keep = np.isin(BLADE, [BLADE[i] for i in at])  # the segment belongs to blade 1
        ours, theirs, rest = (
            window.whiten(np.column_stack([(x * keep)[:, [BLADE.index(c) for c in SETS[name]]], 0 * x[:, 0]]))
            for x in (model, native, model - parts[1])
        )
        fast[name] = float(100 * (rest @ rest) / (ours @ ours))
        reading[name] = float(-100 * LOSS * (ours @ theirs) / (ours @ ours))
    return dict(
        blade_1=channels, native_response_read_with_the_model_response_percent=reading,
        fast_share_of_the_weighted_square_percent=fast,
    )


def readings(folder, speed, runs):
    """Healthy and damaged native run read by the same fit."""
    out = {}
    for rotor in (True, False):
        for name in ("flap", "edge", MAIN):
            window = Window(folder, speed, SETS[name], rotor)
            prior = calibration(window, "") if name == MAIN else {}
            fit = window.fit(window.unknowns(more=prior), prior)
            whole = window.fit(window.unknowns(without=[TARGET], more=(*prior, WHOLE)), prior)
            at = [*(BLADE.index(x) for x in SETS[name]), -1]
            signals = dict(
                healthy=window.native - window.base + window.unresolved, damaged=(runs["native"] - runs["low"])[:, at]
            )
            entry = {p: dict(limit=fit.limit(p)) | {k: fit.read(x, p) for k, x in signals.items()} for p in PARAMETERS}
            entry["stiffness of the whole blade 1 %"] = dict(limit=whole.limit(WHOLE)) | {
                k: whole.read(x, WHOLE) for k, x in signals.items()
            }
            out[name + (", rotor speed" if rotor else "")] = entry
    return out


def evaluate(executable, runs, native, folder, speed, workers):
    done = model_runs(executable, runs, native, speed, workers)
    return dict(
        change_of_the_drivers=done["drivers"], response=response(folder, speed, done),
        readings=readings(folder, speed, done),
    )


def separated(conditions, label):
    values = [x["readings"][label]["target stiffness %"] for x in conditions.values()]
    return dict(
        below_all_healthy=[x["damaged"] < min(y["healthy"] for y in values) for x in values],
        change_exceeds_the_limit=[x["healthy"] - x["damaged"] > x["limit"] for x in values],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("executable", type=Path, help="FAST.Farm with the physics world model")
    parser.add_argument("runs", type=Path, help="output folder of multispeed_native.py")
    parser.add_argument("native", type=Path, help="output folder of identifiability_native.py")
    parser.add_argument("folder", type=Path, help="output folder of identifiability_runs.py")
    parser.add_argument("--workers", type=int, default=3, help="programs that run at the same time per wind speed")
    args = parser.parse_args()
    executable = args.executable.resolve(strict=True)
    with ProcessPoolExecutor(len(CONDITIONS), mp_context=get_context("spawn")) as pool:
        jobs = {
            f"{u} m/s": pool.submit(evaluate, executable, args.runs, args.native, args.folder, u, args.workers)
            for u in CONDITIONS
        }
        conditions = {k: job.result() for k, job in jobs.items()}
    labels = next(iter(conditions.values()))["readings"]
    result = dict(
        stiffness_change_percent=-100 * LOSS, conditions=conditions,
        separated={x: separated(conditions, x) for x in labels},
        separated_by_the_criterion=all(sum(separated(conditions, MAIN + ", rotor speed").values(), [])),
    )
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
