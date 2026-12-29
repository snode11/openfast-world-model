"""Pitch coupling diagnostic at 8 m/s, prescribed native rotor motion, 20–120 s.

Only blade pitch derivatives are evaluated. All other fit inputs, including any free-rotor speed
derivatives and the split blade state directions, come from the supplied derivative archive.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import tempfile

import numpy as np

from identifiability_checks import MAIN, SETS, Window
from identifiability_runs import BLADE, PRESCRIBED, START, Bench
from moment_checks import DT

SPEED = 8
BLADES = (1, 2, 3)
REPORT = ("target stiffness %", "pitch of blade 1 against the others deg")


def directions(executable, runs, output):
    """Keep every channel for the three unit directions and their simultaneous excitation."""
    with tempfile.TemporaryDirectory(dir=output) as folder, ThreadPoolExecutor(4) as pool:
        bench = Bench(executable, runs, folder, SPEED, PRESCRIBED)
        tables = [bench.driver_direction(indices) for indices in ([0], [1], [2], [0, 1, 2])]
        jobs = [pool.submit(bench.tangent, direction=table) for table in tables]
        rows = np.stack([job.result() for job in jobs])
        names = bench.models.names
        if rows.shape != (len(tables), len(bench.rows) - START, len(names)) or not np.isfinite(rows).all():
            raise ValueError("incomplete or nonfinite tangent outputs")
        np.savez(output / "pitch_u8.npz", names=names, time=DT * np.arange(START, len(bench.rows)),
                 single=rows[:-1], simultaneous=rows[-1])
        return rows[:, :, [names.index(x) for x in BLADE]]


def response_ratios(single, split, together):
    """Ratios of Euclidean norms on equal-length tip records, without mixing units."""
    norm = np.linalg.norm
    out = {}
    for axes in ("x", "y", "xy"):
        groups = [[BLADE.index(f"B{b}N049_TD{a}r") for a in axes] for b in BLADES]
        tips = sum(groups, [])
        out[axes] = dict(
            superposition_relative_error=float(norm((single.sum(0) - together)[:, tips]) / norm(together[:, tips])),
            by_input={},
        )
        for b, exact, approx, own in zip(BLADES, single, split, groups):
            scale = norm(exact[:, own])
            other = [i for i in tips if i not in own]
            out[axes]["by_input"][b] = dict(
                by_output_over_own={j: float(norm(exact[:, g]) / scale) for j, g in zip(BLADES, groups) if j != b},
                combined_cross_over_own=float(norm(exact[:, other]) / scale),
                own_split_error_over_own=float(norm((approx - exact)[:, own]) / scale),
                split_error_over_full=float(norm((approx - exact)[:, tips]) / norm(exact[:, tips])),
            )
    return out


def fit_limits(folder, rotor, pitch=None):
    """Use a fresh window to avoid reusing whitened columns from a different pitch matrix."""
    window = Window(folder, SPEED, SETS[MAIN], rotor=rotor)
    if pitch is not None:
        at = [BLADE.index(x) for x in window.channels]
        for b, column in zip(BLADES, pitch):
            window.d[f"pitch blade {b}"][:, :-1] = column[:, at]
        window.d["pitch"] = sum(window.d[f"pitch blade {b}"] for b in BLADES)
    fit = window.fit(window.unknowns())
    return {name: fit.limit(name) for name in REPORT}


def comparison(folder, rotor, single, split):
    saved = fit_limits(folder, rotor)
    masked = fit_limits(folder, rotor, split)
    full = fit_limits(folder, rotor, single)
    return {p: dict(saved=saved[p], current_split=masked[p], current_single=full[p],
                    split_minus_saved=masked[p] - saved[p], single_minus_saved=full[p] - saved[p],
                    single_minus_split=full[p] - masked[p],
                    single_vs_split_percent=100 * (full[p] - masked[p]) / masked[p]) for p in REPORT}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("executable", type=Path)
    parser.add_argument("runs", type=Path, help="existing multispeed_native.py outputs")
    parser.add_argument("folder", type=Path, help="existing identifiability_runs.py outputs")
    parser.add_argument("output", type=Path, help="new directory for the tangent records")
    args = parser.parse_args()
    args.output.mkdir()
    np.random.seed(0)  # interpolation weights as in multispeed_checks.py
    rows = directions(args.executable.resolve(strict=True), args.runs, args.output)
    single, simultaneous = rows[:-1], rows[-1]
    blade = np.array([int(x[1]) for x in BLADE])
    split = np.stack([np.where(blade == b, simultaneous, 0) for b in BLADES])
    result = dict(tip_ratios=response_ratios(single, split, simultaneous),
                  limits={MAIN + (", rotor speed" if rotor else ""): comparison(args.folder, rotor, single, split)
                          for rotor in (False, True)})
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
