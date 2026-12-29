"""Rebuild tip_edge.npz from the six native runs. Needs the full native outputs and openfast_toolbox.

The native folder holds {A,B}/{base,plus1,minus1}, A at air density 1.225 kg/m3 and B at 1.225e-6.
Every model run follows the pitch, torque, azimuth and rotor speed of its own native run.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys
import tempfile
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import structure_checks  # noqa: F401  puts the world model scripts on the path
from heldout_checks import CHANNELS, PRESCRIBED, model, read_native, rollout

STIFFNESS = dict(base=0.0, plus1=0.01, minus1=-0.01)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fast", type=Path, help="FAST.Farm with the world model")
    parser.add_argument("native", type=Path, help="folder of the native runs")
    parser.add_argument("wind", type=Path, help="wind box of seed 5018")
    parser.add_argument("output", type=Path, help="npz file to write")
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    native = {(g, c): read_native(args.native / g / c / "FarmInputs/Case.T1.out") for g in "AB" for c in STIFFNESS}
    tip = {f"{g}_native_{c}": x[CHANNELS["tip_edge"]] for (g, c), x in native.items()}
    with tempfile.TemporaryDirectory() as folder, ThreadPoolExecutor(args.workers) as pool:
        jobs = {}
        for g in "AB":
            place = Path(folder) / g
            place.mkdir()
            backend = model(args.fast.resolve(), place, args.native / g / "base", args.wind.resolve())
            for steps in (4, 8, 16):
                for c, h in STIFFNESS.items():
                    jobs[f"{g}_{steps}_{c}"] = pool.submit(rollout, backend, native[g, c], PRESCRIBED, steps, h)
        for name, job in jobs.items():
            values, failure = job.result()[:2]
            if failure is not None:
                raise RuntimeError(f"{name}: {failure}")
            tip[name] = values["tip_edge"]
    np.savez_compressed(args.output, **tip)


if __name__ == "__main__":
    main()
