"""Run 120 s of native closed-loop operation at five wind speeds, healthy and at +-1% stiffness.

Each speed uses one TurbSim box and the same initial rotor speed and pitch for all three cases.
The controller computes pitch and torque separately in each run. Needs mpi4py and FAST.Farm v3.5.3.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import json
from multiprocessing import get_context
from pathlib import Path
import re
import tempfile
from zipfile import ZipFile

import numpy as np

from identifiability_native import MATERIAL, numbers, softened
from multispeed_native import CONDITIONS, DURATION, simulate, wind_box
from reference import EXAMPLE
from generate_heldout import hub_wind

SPEEDS = (5, 8, 11, 14, 18)
CASES = {"base": 0.0, "plus1": 0.01, "minus1": -0.01}
# The judged sets, each of which may only be reproduced as a whole.
ACCEPTED = ((5005, 5008, 5011, 5014, 5018), (6005, 6008, 6011, 6014, 6018))


def used_seeds():
    seeds = {73, 91, 137, 301, 302, 303, 401, 402, 403, *(s for group in ACCEPTED for s in group)}
    seeds.update((184721037, 760391053, 958237421, 1548630719))  # empirical model
    seeds.update(c.seed for c in CONDITIONS.values())
    with ZipFile(EXAMPLE / "reference-data.zip") as bundle:
        for path in bundle.namelist():
            match = re.match(r"(?:train|test)/s(-?\d+)/", path)
            if match:
                seeds.add(int(match[1]))
    return seeds


def materials(archive):
    """Check the station coordinates, stiffness and mass against the native pairs."""
    healthy = (archive / MATERIAL).read_text()
    result = {"base": healthy}
    for name in ("plus1", "minus1"):
        changed = softened(healthy, 1 + CASES[name])
        archived = (archive / "runs" / name / "B1_material.dat").read_text()
        if not np.allclose(numbers(changed), numbers(archived), rtol=1e-12, atol=0):
            raise ValueError(f"the blade differs from the archived case {name}")
        result[name] = changed
    return result


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("executable", type=Path, help="FAST.Farm v3.5.3 linked with MPI support")
    parser.add_argument("turbsim", type=Path)
    parser.add_argument("native_pairs", type=Path, help="extracted native-pairs archive")
    parser.add_argument("output", type=Path, help="new directory for the wind boxes and runs")
    parser.add_argument("--seeds", type=int, nargs=len(SPEEDS), required=True, help="one seed each for 5 8 11 14 18 m/s")
    parser.add_argument("--jobs", type=int, default=5, help="maximum number of concurrent solvers")
    args = parser.parse_args()
    if any(not -(2**31) <= s < 2**31 for s in args.seeds):
        parser.error("TurbSim RandSeed1 must be a signed 32-bit integer")
    if len(set(args.seeds)) != len(SPEEDS):
        parser.error("the five seeds must be distinct")
    used = used_seeds().intersection(args.seeds)
    if used and tuple(args.seeds) not in ACCEPTED:
        parser.error(f"seeds already used: {sorted(used)}")
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    if args.output.exists():
        parser.error(f"{args.output} already exists")
    return args


def main():
    args = parse_args()
    from openfast_toolbox.io import TurbSimFile

    executable, turbsim = (x.resolve(strict=True) for x in (args.executable, args.turbsim))
    archive = args.native_pairs.resolve()
    blades = materials(archive)
    conditions = {u: CONDITIONS[u]._replace(seed=s) for u, s in zip(SPEEDS, args.seeds)}
    args.output.mkdir(parents=True)
    output = args.output.resolve()
    (output / "wind").mkdir()
    with ThreadPoolExecutor(args.jobs) as pool:
        jobs = {u: pool.submit(wind_box, turbsim, output / "wind", u, c.seed) for u, c in conditions.items()}
        boxes = {u: job.result() for u, job in jobs.items()}
    record = {
        u: dict(**c._asdict(), wind_at_90m=hub_wind(TurbSimFile(str(boxes[u]))), wall_time_s={})
        for u, c in conditions.items()
    }
    with tempfile.TemporaryDirectory(prefix="heldout-") as place:
        # simulate reads runs/base in each input directory.
        inputs = {"base": archive}
        for name in ("plus1", "minus1"):
            folder = inputs[name] = Path(place) / name
            (folder / MATERIAL).parent.mkdir(parents=True)
            (folder / MATERIAL).write_text(blades[name])
            (folder / "baseline-inputs").symlink_to(archive / "baseline-inputs")
        with ProcessPoolExecutor(args.jobs, mp_context=get_context("spawn")) as pool:
            jobs = {
                (u, name): pool.submit(simulate, executable, inputs[name], boxes[u], output / f"u{u}" / name, c, DURATION)
                for name in CASES for u, c in conditions.items()
            }
            for (u, name), job in jobs.items():
                record[u]["wall_time_s"][name] = job.result()
    report = json.dumps(record, indent=2, allow_nan=False)
    (output / "runs.json").write_text(report + "\n")
    print(report)


if __name__ == "__main__":
    main()
