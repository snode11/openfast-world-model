"""Rerun the archived seed 73 cases with spanwise aerodynamic, motion and torsion outputs.

Only output lists differ from the archived inputs. Every channel shared with the archived
trajectory is compared, and the largest differences are written to agreement.json.
Needs mpi4py and the FAST.Farm v3.5.3 executable that produced the archive.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import json
from multiprocessing import get_context
import os
from pathlib import Path
import shutil
import time

import numpy as np

from physics_checks import native_table

# The half-step cases take longest, so they start first.
CASES = [f"{step}{sign}{percent}" for step in ("refined_", "") for percent in (1, 2) for sign in ("plus", "minus")]
CASES.append("base")
WORKERS = 6
BEAM = "RDxr RDyr RDzr TVxr TVyr TVzr TAxr TAyr TAzr RVxr RVyr RVzr RAxr RAyr RAzr".split()
BEAM += "DFxr DFyr DFzr DMxr DMyr DMzr Fxr Fyr Fzr Mxr Myr Mzr".split()
AERO = "Fx Fy Mm Fn Ft Alpha Vx Vy AxInd TnInd Phi Theta".split()
EXCHANGES = 4  # 12 s of 3 s farm steps
COM, YAW, PITCH, TORQUE, MEASURES = range(5)  # message tags of SC_DLL.F90


def replace_once(path, old, new):
    text = path.read_text()
    if text.count(old) != 1:
        raise ValueError(f"{path.name}: expected one {old!r}")
    path.write_text(text.replace(old, new))


def prepare(archive, wind, folder, name):
    shutil.copytree(archive / "baseline-inputs", folder)
    shutil.copy(archive / "runs" / name / "B1_material.dat", folder / "5MW_Baseline/B1_material.dat")
    # Half-step cases carry their own solver and controller step settings.
    for pattern in ("*.fst", "*ServoDyn*.dat"):
        for path in (archive / "runs" / name).glob(pattern):
            shutil.copy(path, folder / "FarmInputs" / path.name)
    (folder / "FarmInputs" / wind.name).symlink_to(wind.resolve())
    lines = "\n".join(f'"{x}"' for x in BEAM)
    replace_once(folder / "5MW_Baseline/B1_geometry.dat", '"MyL"\n', f'"MyL"\n{lines}\n')
    path = folder / "5MW_Baseline/AD.dat"
    text = path.read_text()
    head, tail = text.split("====== Outputs for all blade stations", 1)
    rows = tail.splitlines()
    rows[1] = rows[1].replace("0 ", "1 ", 1)
    if rows[4] != "END":
        raise ValueError("AD.dat: expected an empty nodal output list")
    rows[4:4] = [f'"{x}"' for x in AERO]
    path.write_text(head + "====== Outputs for all blade stations" + "\n".join(rows) + "\n")


def run(executable, case, exchanges=EXCHANGES):
    """Advance FAST.Farm through its super-controller link, holding a zero yaw command."""
    # Spawned jobs on one machine must reach each other through the loopback interface.
    os.environ.update(OMPI_MCA_btl="self,tcp", OMPI_MCA_btl_tcp_if_include="lo0")
    from mpi4py import MPI

    link = MPI.COMM_SELF.Spawn(str(executable), args=[str(case)], maxprocs=1)
    count = np.zeros(1, dtype=int)
    link.Recv(count, source=0, tag=COM)
    link.Send(np.array([exchanges], dtype=float), dest=0, tag=COM)
    for _ in range(exchanges):
        for tag, active in ((YAW, 1.0), (PITCH, 0.0), (TORQUE, 0.0)):
            link.Send(np.array([active, 0.0]), dest=0, tag=tag)
        while not link.Iprobe(source=0, tag=MEASURES):
            time.sleep(0.01)  # a blocking receive would occupy a core
        link.Recv(np.zeros(int(count[0])), source=0, tag=MEASURES)
        link.Barrier()
    link.Disconnect()


def compare(new, old):
    """Largest absolute difference relative to the archived channel's largest magnitude."""
    result = {}
    for name, values in old.items():
        scale = np.abs(values).max()
        gap = np.abs(new[name] - values).max()
        result[name] = float(gap / scale) if scale else float(gap)
    worst = max(result, key=result.get)
    return dict(channels=len(result), largest_relative_difference=result[worst], channel=worst)


def diagnose(executable, archive, wind, output, name):
    folder = output / name
    prepare(archive, wind, folder, name)
    run(executable, folder / "FarmInputs/Case.fstf")
    new = native_table(folder / "FarmInputs/Case.T1.out")
    return compare(new, native_table(archive / "runs" / name / "Case.T1.out"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("executable", type=Path, help="FAST.Farm v3.5.3 linked with MPI support")
    parser.add_argument("native_pairs", type=Path, help="extracted native-pairs archive")
    parser.add_argument("wind", type=Path, help="ts_u8_ti8_s73.bts")
    parser.add_argument("output", type=Path, help="new directory for the runs")
    args = parser.parse_args()
    args.output.mkdir(parents=True)
    job = partial(diagnose, args.executable, args.native_pairs, args.wind, args.output.resolve())
    with ProcessPoolExecutor(WORKERS, mp_context=get_context("spawn")) as pool:
        agreement = dict(zip(CASES, pool.map(job, CASES)))
    (args.output / "agreement.json").write_text(json.dumps(agreement, indent=2) + "\n")
    print(json.dumps(agreement, indent=2))


if __name__ == "__main__":
    main()
