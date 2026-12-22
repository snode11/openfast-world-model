"""Run one held-out wind seed with the outputs of native_diagnostics.py, healthy and at +-1%, +-2%.

The healthy and +-1% runs are compared with the native trajectories of the reference package.
The differences go to agreement.json, which refined_moment.py checks. The package has no +-2% runs.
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

from native_diagnostics import compare, prepare, replace_once, run
from physics_checks import EXAMPLE, native_table

CASES = ["base", "plus1", "minus1", "plus2", "minus2"]
REFERENCE = {"base": "healthy", "plus1": "plus1", "minus1": "minus1"}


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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("executable", type=Path, help="FAST.Farm v3.5.3 linked with MPI support")
    parser.add_argument("native_pairs", type=Path, help="extracted native-pairs archive")
    parser.add_argument("seed", type=int, choices=(91, 137))
    parser.add_argument("wind", type=Path, help="TurbSim box of the seed")
    parser.add_argument("output", type=Path, help="new directory for the runs")
    args = parser.parse_args()
    with ZipFile(EXAMPLE / "reference-data.zip") as bundle:
        expected = json.loads(bundle.read("sources.json"))["wind_sha256"][f"s{args.seed}"]
    same_wind = hashlib.sha256(args.wind.read_bytes()).hexdigest() == expected
    print(f"wind box identical to the package: {same_wind}")
    args.output.mkdir(parents=True)
    output = args.output.resolve()
    with ProcessPoolExecutor(len(CASES), mp_context=get_context("spawn")) as pool:
        jobs = [pool.submit(simulate, args.executable, args.native_pairs, args.wind, output, x) for x in CASES]
        for job in jobs:
            job.result()
    agreement = {
        name: compare(native_table(output / name / "FarmInputs/Case.T1.out"), reference(args.seed, case))
        for name, case in REFERENCE.items()
    }
    (output / "agreement.json").write_text(json.dumps(agreement, indent=2) + "\n")
    print(json.dumps(agreement, indent=2))


if __name__ == "__main__":
    main()
