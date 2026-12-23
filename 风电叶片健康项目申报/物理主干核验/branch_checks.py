"""Effect of the two inflow solutions of a node on the stiffness response and on the converged step.

Uses the offline rotor of autonomous_checks.py. For seed 91 it lists the nodes whose solution
changes with the stiffness of the healthy free rotor. For seed 137 at +2% stiffness and native rotor
motion it compares the tip with the compiled model, as computed and with one node of one step kept on
the lower solution, which gives a second converged step. Writes JSON to stdout.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import tempfile

import numpy as np

from autonomous_checks import Rotor
from coupled_checks import COLUMNS, LAST, PRESCRIBED, X_RANGE, CoupledBackend, driver_rows
from fortran_checks import PERTURBATIONS
from moment_checks import DT
from structure_checks import MATRICES, SUBSTEPS, Case
from build_physics import structure
from nrel5mw_drivers import cut_wind_section, write_wind_section

CHANGES = (1e-4, -1e-4, 1e-3, -1e-3, 1e-2, -1e-2)
BLADE, NODE, STEP = 1, 17, 32  # the node and step (0.203 s) with two converged solutions


class Traced(Rotor):
    """Records the solution of every node in the converged steps; `lower` keeps (step, row, node) low."""

    lower = None

    def coupled_loads(self, memory):
        self.memory, self.count = memory, self.count + 1
        return super().coupled_loads(memory)

    def step(self, *arguments):
        out = super().step(*arguments)
        self.upper.append(self.memory.used.copy())
        return out

    def aerodynamics(self, state, angle, branch=None):
        if self.lower and self.count == self.lower[0]:
            branch = np.ones((3 * len(state.h), len(self.element.span)), bool) if branch is None else branch.copy()
            branch[self.lower[1:]] = False
        return super().aerodynamics(state, angle, branch)

    def trace(self, cases, last):
        self.count, self.upper = -1, []
        states = self.run(cases, last=last)
        return states.q[:, :, 0] @ self.model.shape[-1, 0], np.array(self.upper)


def rotor_and_case(archive, seed, wind, run):
    rotor = Traced(archive, wind, 5, "nodes")
    folder = archive / seed / run / "FarmInputs/Case.T1.out"
    return rotor, Case(folder, rotor.sections, rotor.static.folder, rotor.turbine)


def stiffness_changes(archive, last):
    rotor, case = rotor_and_case(archive, "s91", archive / "s91/base/FarmInputs/ts_u8_ti8_s91.bts", "base")
    _, upper = rotor.trace([(case, h, False) for h in (0.0, *CHANGES)], last)
    out = {}
    for i, h in enumerate(CHANGES, 1):
        moved = np.argwhere(upper[:, 3 * i : 3 * i + 3] != upper[:, :3])
        out[f"{h:g}"] = [
            dict(time_s=(step + 0.5) * DT / SUBSTEPS, blade=int(b + 1), node=int(n + 1)) for step, b, n in moved
        ]
    return out


def two_solutions(executable, archive, last):
    box = archive / "s137/base/FarmInputs/seed137.bts"
    rotor, case = rotor_and_case(archive, "s137", box, "plus2")
    change = PERTURBATIONS["plus2"]
    from openfast_toolbox.io import TurbSimFile

    with tempfile.TemporaryDirectory(prefix="physics-branch-") as folder:
        wind = Path(folder) / "wind"
        write_wind_section(wind, cut_wind_section(TurbSimFile(str(box)), LAST * DT, X_RANGE))
        fst = archive / "baseline-inputs/FarmInputs/FFTest_WT1.fst"
        backend = CoupledBackend(executable, folder, rotor.turbine, structure(rotor.turbine, MATRICES), fst, wind)
        table = backend.table(driver_rows(case, PRESCRIBED), COLUMNS[PRESCRIBED])
        compiled = backend.signals(backend.series("rollout", change, table))["tip_flap"][: last + 1]
    out = dict(blade=BLADE, node=NODE, time_s=(STEP + 0.5) * DT / SUBSTEPS)
    for name, lower in (("as computed", None), ("node kept on the lower solution", (STEP, BLADE - 1, NODE - 1))):
        rotor.lower = lower
        tip, _ = rotor.trace([(case, change, True)], last)
        out[f"largest tip flap difference from the compiled model, {name}, m"] = abs(tip[:, 0] - compiled).max()
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("executable", type=Path, help="FAST.Farm with the physics world model")
    parser.add_argument("native_pairs", type=Path)
    parser.add_argument("--last", type=int, default=60, help="last sample, every 0.025 s")
    args = parser.parse_args()
    with ThreadPoolExecutor(2) as pool:
        jumps = pool.submit(stiffness_changes, args.native_pairs, args.last)
        solutions = pool.submit(two_solutions, args.executable, args.native_pairs, args.last)
        result = {
            "until_s": args.last * DT,
            "seed 91, free rotor, nodes that change solution with the stiffness change h": jumps.result(),
            "seed 137, native rotor motion, h = 0.02": solutions.result(),
        }
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
