"""Nodes whose inflow solution changes with the stiffness of the healthy free rotor.

Runs the offline rotor of autonomous_checks.py at the healthy drivers of seeds 73, 91 and 137 with
relative stiffness changes of 1e-4, 1e-3 and 1e-2 in both directions, and lists every step in which a
node of any blade is on another solution than at the healthy stiffness. Writes JSON to stdout.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import numpy as np

from autonomous_checks import Rotor
from moment_checks import DT
from structure_checks import SUBSTEPS, Case
from tangent_checks import SEEDS

CHANGES = (1e-4, -1e-4, 1e-3, -1e-3, 1e-2, -1e-2)


class Traced(Rotor):
    """Records the solution of every node in the converged steps."""

    def coupled_loads(self, memory):
        self.memory = memory
        return super().coupled_loads(memory)

    def step(self, *arguments):
        out = super().step(*arguments)
        self.upper.append(self.memory.used.copy())
        return out


def stiffness_changes(archive, seed, last):
    folder, wind = SEEDS[seed]
    inputs = archive / folder / "base/FarmInputs"
    rotor = Traced(archive, inputs / wind, 5, "nodes")
    case = Case(inputs / "Case.T1.out", rotor.sections, rotor.static.folder, rotor.turbine)
    rotor.upper = []
    rotor.run([(case, h, False) for h in (0.0, *CHANGES)], last=last)
    upper, out = np.array(rotor.upper), {}
    for i, h in enumerate(CHANGES, 1):
        moved = np.argwhere(upper[:, 3 * i : 3 * i + 3] != upper[:, :3])
        out[f"{h:g}"] = [
            dict(time_s=(step + 0.5) * DT / SUBSTEPS, blade=int(b + 1), node=int(n + 1)) for step, b, n in moved
        ]
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("native_pairs", type=Path)
    parser.add_argument("--last", type=int, default=60, help="last sample, every 0.025 s")
    args = parser.parse_args()
    with ThreadPoolExecutor(len(SEEDS)) as pool:
        runs = {seed: pool.submit(stiffness_changes, args.native_pairs, seed, args.last) for seed in SEEDS}
        result = {"until_s": args.last * DT, "seeds": {seed: run.result() for seed, run in runs.items()}}
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
