"""Compare radial wind resolution in the free-rotor calculation on the three development seeds.

All cases use the computed azimuth, disk-mean skew and four substeps. Integer counts denote
equal-width bands on the undeformed blade. The named controls use the samplers of
autonomous_checks.py. Only the two response windows enter the decision. Writes JSON to stdout.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from multiprocessing import get_context
import os
from pathlib import Path

import numpy as np

from autonomous_checks import FREE, LAST, check
from fortran_checks import DERIVATIVE_LIMIT, HEALTHY_LIMIT, PERTURBATIONS, gate
from moment_budget import SPANS
from moment_checks import DT
from physics_checks import BladeElement
from refined_moment import SAMPLES
from structure_checks import SUBSTEPS


SEEDS = {73: "diagnostics", 91: "s91", 137: "s137"}
COUNTS = range(1, 7)
CONTROLS = ("two bands", "four points", "undeformed nodes", "nodes")
WINDOWS = ("0.05-10 s", "1-10 s")


def inputs(root, seed):
    """Require the reference comparisons and the same wind box for all five stiffnesses."""
    folder = root / SEEDS[seed]
    agreement = json.loads((folder / "agreement.json").read_text())
    required = set(PERTURBATIONS) if seed == 73 else {"base", "plus1", "minus1"}
    if not required.issubset(agreement) or any(x["largest_relative_difference"] != 0 for x in agreement.values()):
        raise ValueError(f"seed {seed}: missing or failed native agreement")
    boxes = set()
    for case in PERTURBATIONS:
        farm = folder / case / "FarmInputs"
        lines = (farm / "InflowWind.dat").read_text().splitlines()
        (wind,) = (line.split()[0].strip('"') for line in lines if "FileName_BTS" in line)
        boxes.add((farm / wind).resolve(strict=True))
    if len(boxes) != 1:
        raise ValueError(f"seed {seed}: different wind boxes across stiffnesses")
    return folder, boxes.pop()


def evaluate(root, paths, modes, bands, azimuth_count):
    np.random.seed(0)  # fixed ordering for barycentric interpolation
    return summarize(check(root, *paths, modes, bands, SUBSTEPS, (FREE,), False, azimuth_count=azimuth_count))


def summarize(run):
    """Gate decision, response errors and inflow error of a free-rotor run."""
    entry = run[FREE]
    response, rotor = entry["response"], entry["rotor_errors"]
    criteria = gate({w: response[w] for w in WINDOWS})
    failed = [name for name, row in criteria.items() if not row["passed"]]
    windows = {}
    for w in SPANS:
        part = response[w]
        windows[w] = dict(
            healthy={k: part["healthy"][k] for k in ("tip_flap", "tip_edge")},
            half_difference_error=part["half_difference_error"],
            station_25_moment_half_difference_error={
                p: values[w] for p, values in entry["station_25_moment"]["half_difference_error"].items()
            },
            shaft_torque_rmse_over_native_std=rotor["LSShftMxa"][w]["rmse_over_native_std"],
            power_rmse_kW=rotor["GenPwr"][w]["rmse"],
        )
    return dict(
        passed=not failed, failed_thresholds=failed, windows=windows,
        nodal_inflow_rmse_mps_1_10s=entry["aerodynamic_loads_1_10s"]["nodal_inflow_rmse_mps"],
        node_steps_held_on_the_lower_inflow_branch=run["node_steps_held_on_the_lower_inflow_branch"],
    )


def sweep(root, paths, variants, azimuth_count):
    """Response for each mode count, radial sampling option and seed."""
    workers = max(1, min(15, (os.cpu_count() or 1) - 2))
    with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as pool:
        jobs = {
            (m, name, seed): pool.submit(evaluate, root, paths[seed], m, name, azimuth_count)
            for name in variants for m in (4, 5) for seed in SEEDS
        }
        return {
            m: {name: {seed: jobs[m, name, seed].result() for seed in SEEDS} for name in variants}
            for m in (4, 5)
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("native_pairs", type=Path, help="extracted archive containing diagnostics, s91 and s137")
    parser.add_argument(
        "--azimuth-grid", type=int, choices=(24, 48, 96), default=0,
        help="interpolate between fixed azimuths at the same wind-box time (default: sample directly)",
    )
    parser.add_argument("--bands", type=int, choices=COUNTS, help="check just this band count without controls")
    args = parser.parse_args()
    root = args.native_pairs
    if SUBSTEPS != 4:
        raise ValueError("radial comparison requires four internal steps per sample")
    paths = {seed: inputs(root, seed) for seed in SEEDS}
    radii = BladeElement(root / "baseline-inputs/5MW_Baseline").r
    counts = (args.bands,) if args.bands else COUNTS
    settings = dict(
        rotor=FREE, substeps=SUBSTEPS, sample_interval_s=DT, last_sample=LAST,
        gate_windows=WINDOWS, healthy_tip_flap_and_edge_limit=HEALTHY_LIMIT,
        tip_flap_derivative_limit=DERIVATIVE_LIMIT, stiffness=PERTURBATIONS,
        wind_boxes={seed: wind.name for seed, (_, wind) in paths.items()},
        undeformed_radii_m=radii,
        band_edges_m={n: np.linspace(radii[0], radii[-1], n + 1) for n in counts},
    )
    variants = list(counts)
    if not args.bands:
        settings["four_point_control_radii_over_R"] = SAMPLES
        variants.extend(CONTROLS)
    if args.azimuth_grid:
        settings["azimuth_grid_size"] = args.azimuth_grid
        variants = [n for n in variants if n != "nodes"]  # deformed positions depend on blade motion
    results = sweep(root, paths, variants, args.azimuth_grid)
    passing = {
        m: [n for n in counts if all(row["passed"] for row in runs[n].values())]
        for m, runs in results.items()
    }
    report = dict(settings=settings, passing_counts_by_modes=passing)
    if not args.bands:
        common = set(passing[4]) & set(passing[5])
        report["minimum_common_count"] = min(common, default=None)
    report["results_by_modes"] = results
    print(json.dumps(report, indent=1, allow_nan=False, default=lambda x: x.tolist()))


if __name__ == "__main__":
    main()
