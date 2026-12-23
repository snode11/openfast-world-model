"""Step refinement of the stiffness tangent and of finite stiffness differences.

Runs the compiled free rotor with its own aerodynamic loads at the healthy drivers of seeds 73, 91 and
137, with 4 to 32 steps per sample. For tip flap and the section moment it compares the tangent with
the half differences of +-1% and +-2% stiffness. A node that changes its inflow solution at another
step makes a half difference differ from the tangent. All values are divided by the native half
difference of the same stiffness change. Nothing is fitted. Writes JSON to stdout.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import tempfile

import numpy as np

from autonomous_checks import Rotor
from coupled_checks import COLUMNS, FREE, LAST, MOMENT, N, X_RANGE, CoupledBackend, driver_rows
from fortran_checks import PERTURBATIONS
from moment_budget import SPANS
from moment_checks import DT, STATION, rms
from structure_checks import MATRICES, Case, half_difference, native_seen
from build_physics import air_records, model_values, structure, write_physics
from nrel5mw_drivers import cut_wind_section, write_wind_section

SEEDS = {"73": ("diagnostics", "ts_u8_ti8_s73.bts"), "91": ("s91", "ts_u8_ti8_s91.bts"), "137": ("s137", "seed137.bts")}
STEPS, PERCENTS, SHOWN = (4, 8, 16, 32), (1, 2), ("tip_flap", MOMENT)
CHANGES = {k: h for k, h in PERTURBATIONS.items() if h}


def start_runs(backend, pool, table):
    """Tangent and perturbed runs of one seed, the finest steps first."""
    ny = len(backend.names)
    still = backend.table(np.zeros((N, len(COLUMNS[FREE]))), COLUMNS[FREE])
    jobs = {}
    for n in reversed(STEPS):
        jobs[n, "tangent"] = pool.submit(backend.series, "tangent", 0.0, table, 1.0, still, substeps=n)
        jobs |= {(n, k): pool.submit(backend.series, "rollout", h, table, substeps=n) for k, h in CHANGES.items()}

    def collect():
        rows = {key: job.result() for key, job in jobs.items()}
        return {(n, k): backend.signals(y, ny if k == "tangent" else 0) for (n, k), y in rows.items()}

    return collect


def summary(runs, truth):
    slope = {n: runs[n, "tangent"] for n in STEPS}
    half = {(p, n): half_difference({k: runs[n, k] for k in CHANGES}, p) for p in PERCENTS for n in STEPS}
    native = {p: half_difference(truth, p) for p in PERCENTS}
    pairs, out = list(zip(STEPS, STEPS[1:])), {}
    for window, span in SPANS.items():
        for x in SHOWN:

            def size(values, p):
                return rms(values[span]) / rms(native[p][x][span])

            entry = dict(
                step_change={"tangent": {f"{a} to {b}": size(0.01 * (slope[a][x] - slope[b][x]), 1) for a, b in pairs}},
                difference_from_tangent={},
                error_against_native={"tangent": {n: size(0.01 * slope[n][x] - native[1][x], 1) for n in STEPS}},
            )
            for p in PERCENTS:
                name = f"+-{p}%"
                entry["step_change"][name] = {f"{a} to {b}": size(half[p, a][x] - half[p, b][x], p) for a, b in pairs}
                entry["difference_from_tangent"][name] = {
                    n: size(half[p, n][x] - 0.01 * p * slope[n][x], p) for n in STEPS
                }
                entry["error_against_native"][name] = {n: size(half[p, n][x] - native[p][x], p) for n in STEPS}
            out.setdefault(window, {})[x] = entry
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("executable", type=Path, help="FAST.Farm with the physics world model")
    parser.add_argument("native_pairs", type=Path)
    parser.add_argument("--workers", type=int, default=15)
    args = parser.parse_args()
    from openfast_toolbox.io import TurbSimFile

    np.random.seed(0)  # as in fortran_checks.py
    archive = args.native_pairs
    boxes = {s: archive / folder / "base/FarmInputs" / name for s, (folder, name) in SEEDS.items()}
    fst = archive / "baseline-inputs/FarmInputs/FFTest_WT1.fst"
    rotor = Rotor(archive, boxes["73"], 5, "nodes")
    turbine, matrices, air = rotor.turbine, structure(rotor.turbine, MATRICES), air_records(fst, MATRICES, STATION + 1)
    started = {}
    with tempfile.TemporaryDirectory(prefix="physics-tangent-") as folder, ThreadPoolExecutor(args.workers) as pool:
        for seed, box in boxes.items():
            own = Path(folder) / seed
            own.mkdir()
            write_wind_section(own / "wind", cut_wind_section(TurbSimFile(str(box)), LAST * DT, X_RANGE))
            backend = CoupledBackend(args.executable, own, turbine, matrices, fst, own / "wind")
            for n in set(STEPS) - set(backend.models):
                backend.models[n] = own / f"model-{n}.wm"
                write_physics(backend.models[n], model_values(turbine, matrices, DT, n), backend.channels, air)
            cases = {
                k: Case(archive / SEEDS[seed][0] / k / "FarmInputs/Case.T1.out", rotor.sections, rotor.static.folder,
                        turbine)
                for k in PERTURBATIONS
            }
            truth = {k: {x: v[:N] for x, v in (native_seen(c) | {MOMENT: c.d.my}).items()} for k, c in cases.items()}
            table = backend.table(driver_rows(cases["base"], FREE), COLUMNS[FREE])
            started[seed] = start_runs(backend, pool, table), truth
        result = {seed: summary(collect(), truth) for seed, (collect, truth) in started.items()}
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
