"""Native closed-loop healthy runs of 120 s at five mean wind speeds, one new wind seed each.

These are calibration and development data, not an independent acceptance. The seeds, the initial
rotor speed and pitch and the run length are fixed here; multispeed_checks.py fixes the windows and
the measures. Each run differs from the baseline inputs in the wind box, the initial rotor speed and
pitch, the run length and the output lists. The turbine controller computes pitch and torque.
Needs mpi4py, TurbSim and the FAST.Farm v3.5.3 executable of the environment.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import json
from multiprocessing import get_context
import os
from pathlib import Path
import time
from typing import NamedTuple
from zipfile import ZipFile

from native_diagnostics import AERO, prepare, replace_once, run
from physics_checks import EXAMPLE
from generate_heldout import hub_wind, run_solver, set_field

FARM_STEP = 3  # DT_Low (s)
DURATION = 120  # s
FARM = Path("FarmInputs/Case.fstf")
ELASTODYN = "FarmInputs/NRELOffshrBsline5MW_Onshore_ElastoDyn_8mps.dat"
INFLOW = "VUndxi VUndyi VUndzi".split()  # wind at the nodes of blade 1 in ground axes


class Condition(NamedTuple):
    seed: int  # RandSeed1 of TurbSim
    rotor_speed: float  # initial rotor speed (rpm)
    pitch: float  # initial pitch of the three blades (deg)


# Mean wind speed at 90 m (m/s). The initial values are close to the steady state of the controller;
# those at 8 m/s are the values of the baseline inputs.
CONDITIONS = {
    5: Condition(4005, 7.5, 0.0),
    8: Condition(4008, 9.0, 0.0),
    11: Condition(4011, 11.9, 0.0),
    14: Condition(4014, 12.1, 8.6),
    18: Condition(4018, 12.1, 14.8),
}


def wind_box(turbsim, folder, speed, seed):
    """TurbSim box from the archived template; only the seed and the mean wind speed change."""
    path = folder / f"seed{seed}.inp"
    with ZipFile(EXAMPLE / "reference-data.zip") as bundle:
        path.write_bytes(bundle.read("fixed/case/FarmInputs/seed137.inp"))
    set_field(path, "RandSeed1", str(seed))
    set_field(path, "URef", str(float(speed)))
    run_solver(turbsim, path, {**os.environ, "OMP_NUM_THREADS": "1"}, "Processing complete.")
    return path.with_suffix(".bts")


def simulate(executable, archive, wind, folder, condition, duration):
    """Run one case and return its wall time (s)."""
    prepare(archive, wind, folder, "base")
    replace_once(folder / "FarmInputs/InflowWind.dat", '"ts_u8_ti8_s73.bts"', f'"{wind.name}"')
    replace_once(folder / "5MW_Baseline/AD.dat", f'"{AERO[-1]}"\n', "".join(f'"{x}"\n' for x in (AERO[-1], *INFLOW)))
    set_field(folder / FARM, "TMax", str(duration))
    set_field(folder / ELASTODYN, "RotSpeed", str(condition.rotor_speed))
    for b in (1, 2, 3):
        set_field(folder / ELASTODYN, f"BlPitch({b})", str(condition.pitch))
    os.environ["OMP_NUM_THREADS"] = "1"
    start = time.perf_counter()
    run(executable, folder / FARM, duration // FARM_STEP)
    return time.perf_counter() - start


def main():
    from openfast_toolbox.io import TurbSimFile

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("executable", type=Path, help="FAST.Farm v3.5.3 linked with MPI support")
    parser.add_argument("turbsim", type=Path)
    parser.add_argument("native_pairs", type=Path, help="extracted native-pairs archive")
    parser.add_argument("output", type=Path, help="new directory for the wind boxes and the runs")
    args = parser.parse_args()
    (args.output / "wind").mkdir(parents=True)
    output = args.output.resolve()
    with ThreadPoolExecutor(len(CONDITIONS)) as pool:
        boxes = {u: pool.submit(wind_box, args.turbsim, output / "wind", u, c.seed) for u, c in CONDITIONS.items()}
        boxes = {u: job.result() for u, job in boxes.items()}
    with ProcessPoolExecutor(len(CONDITIONS), mp_context=get_context("spawn")) as pool:
        jobs = {
            u: pool.submit(simulate, args.executable, args.native_pairs, boxes[u], output / f"u{u}", c, DURATION)
            for u, c in CONDITIONS.items()
        }
        wall = {u: job.result() for u, job in jobs.items()}
    record = {
        u: dict(**c._asdict(), wind_at_90m=hub_wind(TurbSimFile(str(boxes[u]))), wall_time_s=wall[u])
        for u, c in CONDITIONS.items()
    }
    (output / "runs.json").write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()
