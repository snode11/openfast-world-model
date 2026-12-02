"""Generate closed-loop NREL 5 MW native references with the archived controller inputs."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import importlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from zipfile import ZipFile

import numpy as np

from calibrate import native_channels
from material_case import lines, prepare, replace, scalar
from nrel5mw_drivers import (
    CONTROLS,
    INPUTS,
    SPEED_SQUARED,
    integrated_azimuth,
    rotor_driver_rows,
    sector_winds,
    write_drivers,
)


FARM = Path("FarmInputs/Case.fstf")
CASES = {"healthy": 0.0, "plus1": 0.01, "minus1": -0.01, "plus1_5": 0.015}
CALIBRATION_CASES = {"healthy": 0.0, "minus2": -0.02, "plus2": 0.02}
ROTOR = [{"name": "RotSpeed", "unit": "(rpm)"}, {"name": "Azimuth", "unit": "(deg)"}]
EXAMPLE = Path(__file__).resolve().parent / "examples/nrel5mw/reference-data.zip"


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def set_field(path, name, value):
    data = lines(path)
    replace(data, scalar(data, name), value)
    path.write_bytes("".join(data).encode("latin-1"))


def write_native(path, values, outputs):
    """Write the reference package's two header rows and ES17.9E3 channel precision."""
    with path.open("x") as stream:
        stream.write("Time " + " ".join(o["name"] for o in outputs) + "\n")
        stream.write("(s) " + " ".join(o["unit"] for o in outputs) + "\n")
        for row in values:
            fields = (
                np.format_float_scientific(
                    v, precision=9, unique=False, exp_digits=3
                ).upper()
                for v in row[1:]
            )
            stream.write(f"{row[0]:.4f} " + " ".join(fields) + "\n")


def hub_wind(box):
    """Longitudinal statistics at the turbine hub over the full wind-box record."""
    (y,) = np.flatnonzero(np.isclose(box["y"], 0.0))
    (z,) = np.flatnonzero(np.isclose(box["z"], 90.0))
    speed = box["u"][0, :, y, z].astype(float)
    mean, sigma = float(speed.mean()), float(speed.std())
    return {
        "samples": len(speed),
        "mean_mps": mean,
        "std_mps": sigma,
        "ti": sigma / mean,
    }


def run_solver(binary, case, env, completion):
    proc = subprocess.run(
        [binary, case.name],
        cwd=case.parent,
        env=env,
        text=True,
        errors="replace",
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    if proc.returncode or completion not in proc.stdout:
        raise RuntimeError(f"{case}\n{proc.stdout[-4000:]}")


def run_closed_loop(binary, farm, env):
    """Drive the supercontroller at four 3 s boundaries and wait for native output to close."""
    worker = (
        "import sys\n"
        "from scripts.experiments.compare_fastfarm_physics import run_case\n"
        "run_case(sys.argv[1], 12, 1, sys.argv[2], 140., 8., 0.)"
    )
    log = farm.with_suffix(".solver.log")
    with log.open("wb") as stream:
        proc = subprocess.run(
            [
                "mpiexec",
                "--timeout",
                "200",
                "-n",
                "1",
                sys.executable,
                "-B",
                "-c",
                worker,
                str(farm.resolve()),
                str(binary),
            ],
            cwd=farm.parent,
            env=env,
            stdout=stream,
            stderr=subprocess.STDOUT,
        )
    messages = log.read_text(errors="replace")
    if proc.returncode or "FAST.Farm terminated normally." not in messages:
        raise RuntimeError(f"{farm}\n{messages[-4000:]}")


def generate_seed(
    seed,
    base,
    binary,
    turbsim,
    scratch,
    output,
    spec,
    template,
    env,
    wind_boxes=None,
    wind_speed=None,
    rotor_diagnostics=False,
    calibration_pairs=False,
    rpm_drivers=False,
):
    from openfast_toolbox.io import TurbSimFile

    rotor_diagnostics = rotor_diagnostics or calibration_pairs or rpm_drivers
    work = scratch / f"s{seed}"
    work.mkdir()
    source = work / "source"
    shutil.copytree(base, source)
    farm_inputs = source / FARM.parent
    wind_input = farm_inputs / f"seed{seed}.inp"
    wind_input.write_bytes(template)
    set_field(wind_input, "RandSeed1", str(seed))
    if wind_speed is not None:
        set_field(wind_input, "URef", str(wind_speed))
    wind = wind_input.with_suffix(".bts")
    set_field(farm_inputs / "InflowWind.dat", "FileName_BTS", f'"{wind.name}"')
    if wind_boxes is None:
        run_solver(turbsim, wind_input, env, "Processing complete.")
    else:
        if (wind_boxes / wind_input.name).read_bytes() != wind_input.read_bytes():
            raise ValueError(f"s{seed}: cached TurbSim input differs from the template")
        shutil.copyfile(wind_boxes / wind.name, wind)
    shutil.copyfile(wind_input, output / "wind" / wind_input.name)
    times = np.arange(481) * 0.025
    box = TurbSimFile(str(wind))
    flow = sector_winds(box, times)
    hub = hub_wind(box)
    if not rotor_diagnostics:
        del box
    outputs = spec["outputs"]
    record = {
        "wind_sha256": sha(wind),
        "wind_input_sha256": sha(wind_input),
        "wind_at_90m": hub,
        "cases": {},
    }
    if wind_speed is not None or rotor_diagnostics:
        record["target_wind_at_90m_mps"] = float(
            scalar(lines(wind_input), "URef")[1].group()
        )
    split = "train" if calibration_pairs else "test"
    for tag, h in (CALIBRATION_CASES if calibration_pairs else CASES).items():
        with tempfile.TemporaryDirectory(dir=work) as run:
            dest = Path(run) / "case"
            prepare(source, FARM, dest, 1, 1, 0.35, 0.55, h)
            farm = dest / FARM
            run_closed_loop(binary, farm, env)
            raw = farm.with_name("Case.T1.out")
            channels = [*outputs, *CONTROLS]
            if rotor_diagnostics:
                channels.extend(ROTOR)
            values = native_channels(raw, channels)
            np.testing.assert_allclose(values[:, 0], times, rtol=0, atol=1e-8)
            result = output / split / f"s{seed}" / tag
            result.mkdir(parents=True)
            actuator_start = 1 + len(outputs)
            write_native(result / "native.out", values[:, :actuator_start], outputs)
            controls = values[:, actuator_start : actuator_start + len(CONTROLS)]
            np.savetxt(
                result / "drivers.tsv",
                np.column_stack((times, flow, controls)),
                fmt="%.14g",
                header="Time " + " ".join(INPUTS),
                comments="",
            )
            record["cases"][tag] = {
                "h": h,
                "raw_sha256": sha(raw),
                "native_sha256": sha(result / "native.out"),
                "drivers_sha256": sha(result / "drivers.tsv"),
            }
            if rotor_diagnostics:
                rotor = values[:, -len(ROTOR) :]
                actual_flow = sector_winds(box, times, rotor_azimuth=rotor[:, 1])
                path = output / "rotor" / f"s{seed}" / f"{tag}.tsv"
                path.parent.mkdir(parents=True, exist_ok=True)
                np.savetxt(
                    path,
                    np.column_stack((times, rotor, actual_flow)),
                    fmt="%.14g",
                    header="Time RotSpeed_rpm Azimuth_deg " + " ".join(INPUTS[:3]),
                    comments="",
                )
                record["cases"][tag]["rotor_sha256"] = sha(path)
                if rpm_drivers:
                    speed = rotor[:, 0]
                    angle = integrated_azimuth(times, speed, rotor[0, 1])
                    winds = sector_winds(box, times, rotor_azimuth=angle)
                    path = path.with_name(f"{tag}-rpm-drivers.tsv")
                    rows = rotor_driver_rows(
                        np.column_stack((times, controls)), winds, speed
                    )
                    write_drivers(path, rows, [*INPUTS, SPEED_SQUARED["name"]])
                    record["cases"][tag]["rpm_drivers_sha256"] = sha(path)
    return record


def calibration_spec(template, seeds):
    """Describe the healthy and symmetric native runs and their synchronized rotor tables."""
    cases, pairs = [], []
    for seed in seeds:
        group = f"s{seed}"
        for tag, h in CALIBRATION_CASES.items():
            path = f"train/{group}/{tag}"
            cases.append(
                dict(
                    id=f"{group}/{tag}",
                    group=group,
                    stiffness=h,
                    drivers=f"{path}/drivers.tsv",
                    native=f"{path}/native.out",
                    rotor=f"rotor/{group}/{tag}.tsv",
                )
            )
        pairs.append([f"{group}/minus2", f"{group}/plus2"])
    return {**template, "cases": cases, "pairs": pairs}


def generate(
    base,
    binary,
    turbsim,
    destination,
    seeds,
    jobs,
    wind_boxes=None,
    *,
    wind_speeds=None,
    rotor_diagnostics=False,
    calibration_pairs=False,
    rpm_drivers=False,
):
    if shutil.which("mpiexec") is None:
        raise ValueError("the closed-loop controller requires Open MPI mpiexec")
    try:
        importlib.import_module("scripts.experiments.compare_fastfarm_physics")
    except ImportError as exc:
        raise ValueError(
            "add the wind farm RL project and its wfcrl-env directory to PYTHONPATH"
        ) from exc
    if len(set(seeds)) != len(seeds) or any(not -(2**31) <= s < 2**31 for s in seeds):
        raise ValueError("choose distinct signed 32-bit TurbSim seeds")
    if wind_speeds is None:
        wind_speeds = [None] * len(seeds)
    elif len(wind_speeds) != len(seeds) or any(
        not np.isfinite(speed) or speed <= 0 for speed in wind_speeds
    ):
        raise ValueError("supply one positive finite 90 m wind speed per seed")
    if destination.exists() or not destination.parent.is_dir():
        raise ValueError("supply a new destination under an existing directory")
    farm = lines(base / FARM)
    servo = lines(base / "FarmInputs/NRELOffshrBsline5MW_Onshore_ServoDyn_WT1.dat")
    if (
        scalar(farm, "UseSC")[1].group().lower() != "true"
        or float(scalar(farm, "DT_Low")[1].group()) != 3.0
        or any(scalar(servo, k)[1].group() != "5" for k in ("PCMode", "VSContrl"))
    ):
        raise ValueError(
            "supply the closed-loop baseline-inputs with its controller libraries"
        )
    with ZipFile(EXAMPLE) as bundle:
        spec = json.loads(bundle.read("calibration.json"))
        template = bundle.read("fixed/case/FarmInputs/seed137.inp")
    env = {
        **os.environ,
        "OMP_NUM_THREADS": "1",
        "VECLIB_MAXIMUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
    }
    if sys.platform == "darwin":
        env.setdefault("OMPI_MCA_btl", "self,tcp")
        if not any(
            k in env
            for k in ("OMPI_MCA_btl_tcp_if_include", "OMPI_MCA_btl_tcp_if_exclude")
        ):
            env["OMPI_MCA_btl_tcp_if_include"] = "lo0"
    with (
        tempfile.TemporaryDirectory(prefix="fastfarm-closed-loop-") as tmp,
        tempfile.TemporaryDirectory(dir=destination.parent) as stage,
    ):
        data = Path(stage) / "data"
        (data / "wind").mkdir(parents=True)
        with ThreadPoolExecutor(max_workers=jobs) as pool:
            tasks = {
                s: pool.submit(
                    generate_seed,
                    s,
                    base,
                    binary,
                    turbsim,
                    Path(tmp),
                    data,
                    spec,
                    template,
                    env,
                    wind_boxes,
                    speed,
                    rotor_diagnostics,
                    calibration_pairs,
                    rpm_drivers,
                )
                for s, speed in zip(seeds, wind_speeds)
            }
            records = {s: task.result() for s, task in tasks.items()}
        manifest = {
            "native_solver_sha256": sha(binary),
            "turbsim_sha256": sha(turbsim),
            "reference_zip_sha256": sha(EXAMPLE),
            "closed_loop_inputs_sha256": {
                p.relative_to(base).as_posix(): sha(p)
                for p in sorted(base.rglob("*"))
                if p.is_file()
            },
            "seeds": records,
        }
        (data / "sources.json").write_text(json.dumps(manifest, indent=2) + "\n")
        if calibration_pairs:
            (data / "calibration.json").write_text(
                json.dumps(calibration_spec(spec, seeds), indent=2) + "\n"
            )
        destination.mkdir()
        try:
            os.replace(data, destination)
        except BaseException:
            destination.rmdir()
            raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "case", type=Path, help="extracted closed-loop baseline-inputs tree"
    )
    parser.add_argument("native_fastfarm", type=Path)
    parser.add_argument("turbsim", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--seeds", nargs="+", type=int, default=[184721037, 760391053])
    parser.add_argument("--jobs", type=int, choices=range(1, 5), default=2)
    parser.add_argument(
        "--wind-speeds",
        nargs="+",
        type=float,
        metavar="MPS",
        help="90 m mean wind speed for each seed in order (default: archived template)",
    )
    parser.add_argument(
        "--rotor-diagnostics",
        action="store_true",
        help="also extract rotor speed, azimuth and sector winds sampled at native azimuth",
    )
    parser.add_argument(
        "--calibration-pairs",
        action="store_true",
        help="produce train/ healthy and ±2%% pairs, rotor diagnostics and calibration.json",
    )
    parser.add_argument(
        "--rpm-drivers",
        action="store_true",
        help="also write rotor diagnostics and eight-input drivers using integrated rpm and the initial angle",
    )
    parser.add_argument(
        "--wind-boxes",
        type=Path,
        help="reuse seed<N>.bts and its matching seed<N>.inp from this directory",
    )
    args = parser.parse_args()
    generate(
        args.case.resolve(strict=True),
        args.native_fastfarm.resolve(strict=True),
        args.turbsim.resolve(strict=True),
        args.destination.resolve(),
        args.seeds,
        args.jobs,
        args.wind_boxes,
        wind_speeds=args.wind_speeds,
        rotor_diagnostics=args.rotor_diagnostics,
        calibration_pairs=args.calibration_pairs,
        rpm_drivers=args.rpm_drivers,
    )
