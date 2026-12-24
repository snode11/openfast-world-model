"""Run one held-out wind seed with the outputs of native_diagnostics.py, healthy and at +-1%, +-2%.

For seeds 91 and 137 the healthy and +-1% runs are compared with the native trajectories of the
reference package, which has no +-2% runs. Other seeds have no reference: agreement.json then holds
null differences, and the summary file next to the wind box must name the seed. Every run must be
complete and finite. The checks of the world model read agreement.json.
Needs mpi4py and the FAST.Farm v3.5.3 executable that produced the package.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from multiprocessing import get_context
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from native_diagnostics import EXCHANGES, compare, prepare, replace_once, run
from physics_checks import EXAMPLE, native_table

CASES = ["base", "plus1", "minus1", "plus2", "minus2"]
REFERENCE = {"base": "healthy", "plus1": "plus1", "minus1": "minus1"}
REFERENCE_SEEDS = 91, 137
DURATION = 3.0 * EXCHANGES  # s


def simulate(executable, archive, wind, output, name):
    folder = output / name
    prepare(archive, wind, folder, name)
    replace_once(folder / "FarmInputs/InflowWind.dat", '"ts_u8_ti8_s73.bts"', f'"{wind.name}"')
    run(executable, folder / "FarmInputs/Case.fstf")


def reference(seed, case):
    with ZipFile(EXAMPLE / "reference-data.zip") as bundle, bundle.open(f"test/s{seed}/{case}/native.out") as stream:
        names = stream.readline().decode().split()
        stream.readline()
        return dict(zip(names, np.loadtxt(stream).T))


def box_seed(wind):
    """First random seed in the TurbSim summary next to the wind box."""
    lines = wind.with_suffix(".sum").read_text(errors="replace").splitlines()
    return int(next(x for x in lines if x.endswith("Random seed #1")).split()[0])


def complete_table(path):
    table = native_table(path)
    if abs(table["Time"][-1] - DURATION) > 1e-6 or not all(np.isfinite(x).all() for x in table.values()):
        raise ValueError(f"{path}: incomplete or not finite")
    return table


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("executable", type=Path, help="FAST.Farm v3.5.3 linked with MPI support")
    parser.add_argument("native_pairs", type=Path, help="extracted native-pairs archive")
    parser.add_argument("seed", type=int, help="91, 137 or a seed outside the reference package")
    parser.add_argument("wind", type=Path, help="TurbSim box of the seed")
    parser.add_argument("output", type=Path, help="new directory for the runs")
    args = parser.parse_args()
    with ZipFile(EXAMPLE / "reference-data.zip") as bundle:
        boxes = json.loads(bundle.read("sources.json"))["wind_sha256"]
    if args.seed in REFERENCE_SEEDS:
        same_wind = hashlib.sha256(args.wind.read_bytes()).hexdigest() == boxes[f"s{args.seed}"]
        print(f"wind box identical to the package: {same_wind}")
    elif f"s{args.seed}" in boxes:
        parser.error(f"seed {args.seed} is training data of the reference package")
    elif box_seed(args.wind) != args.seed:
        parser.error(f"{args.wind.name} was generated with seed {box_seed(args.wind)}, not {args.seed}")
    args.output.mkdir(parents=True)
    output = args.output.resolve()
    with ProcessPoolExecutor(len(CASES), mp_context=get_context("spawn")) as pool:
        jobs = [pool.submit(simulate, args.executable, args.native_pairs, args.wind, output, x) for x in CASES]
        for job in jobs:
            job.result()
    tables = {name: complete_table(output / name / "FarmInputs/Case.T1.out") for name in CASES}
    if args.seed in REFERENCE_SEEDS:
        agreement = {name: compare(tables[name], reference(args.seed, case)) for name, case in REFERENCE.items()}
    else:
        agreement = {name: dict(channels=0, largest_relative_difference=None, channel=None) for name in CASES}
    (output / "agreement.json").write_text(json.dumps(agreement, indent=2) + "\n")
    print(json.dumps(agreement, indent=2))


if __name__ == "__main__":
    main()
