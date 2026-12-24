"""Native closed-loop runs of 120 s with a softer target segment, in the wind boxes of multispeed_native.py.

The stiffness matrices of blade 1 between 35 % and 55 % of the span are multiplied by one factor. BeamDyn
damping is proportional to stiffness and changes with it, the mass does not change. Everything else equals the
healthy runs, so the difference between the two is the response to the loss, including that of the controller.
Needs mpi4py and the FAST.Farm v3.5.3 executable of the environment.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from multiprocessing import get_context
from pathlib import Path
import tempfile

import numpy as np

from multispeed_native import CONDITIONS, DURATION, simulate

ZONE = 0.35, 0.55
LOSS = 0.05
MATERIAL = "runs/base/B1_material.dat"
HEADER, STATIONS, BLOCK = 10, 49, 15  # lines before the first station, stations, lines of one station


def softened(text, factor):
    """BeamDyn blade file with the stiffness of the target segment multiplied by `factor`."""
    lines = text.splitlines()
    for i in range(STATIONS):
        first = HEADER + BLOCK * i
        if not ZONE[0] - 1e-9 <= float(lines[first]) <= ZONE[1] + 1e-9:
            continue
        for j in range(first + 1, first + 7):
            lines[j] = " ".join(f"{factor * float(x):.13E}" for x in lines[j].split())
    return "\n".join(lines) + "\n"


def numbers(text):
    return np.array([float(x) for line in text.splitlines()[HEADER:] for x in line.split()])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("executable", type=Path, help="FAST.Farm v3.5.3 linked with MPI support")
    parser.add_argument("native_pairs", type=Path, help="extracted native-pairs archive")
    parser.add_argument("runs", type=Path, help="output folder of multispeed_native.py")
    parser.add_argument("output", type=Path, help="new directory for the runs")
    args = parser.parse_args()
    healthy = (args.native_pairs / MATERIAL).read_text()
    for percent in (1, 2):  # the archived cases define the segment and the change
        archived = (args.native_pairs / f"runs/minus{percent}/B1_material.dat").read_text()
        if not np.allclose(numbers(softened(healthy, 1 - percent / 100)), numbers(archived), rtol=1e-12, atol=0):
            raise ValueError(f"the softened blade differs from the archived case minus{percent}")
    args.output.mkdir(parents=True)
    output = args.output.resolve()
    with tempfile.TemporaryDirectory(prefix="identifiability-") as folder:
        inputs = Path(folder)
        (inputs / MATERIAL).parent.mkdir(parents=True)
        (inputs / MATERIAL).write_text(softened(healthy, 1 - LOSS))
        (inputs / "baseline-inputs").symlink_to((args.native_pairs / "baseline-inputs").resolve())
        with ProcessPoolExecutor(len(CONDITIONS), mp_context=get_context("spawn")) as pool:
            jobs = {
                u: pool.submit(
                    simulate, args.executable, inputs, args.runs.resolve() / f"wind/seed{c.seed}.bts",
                    output / f"u{u}", c, DURATION,
                )
                for u, c in CONDITIONS.items()
            }
            wall = {u: job.result() for u, job in jobs.items()}
    record = dict(stiffness_change=-LOSS, zone=ZONE, wall_time_s=wall)
    (output / "runs.json").write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()
