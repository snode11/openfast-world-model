"""Compare two stiffness inversions against the same fresh, fixed-control native FAST.Farm case."""

import argparse
import io
import json
import os
from pathlib import Path
import subprocess
import tempfile
from time import perf_counter
from zipfile import ZipFile

import numpy as np
from openfast_toolbox.io import TurbSimFile

from calibrate import native_channels
from initialize import read_heads
from material_case import prepare
from nrel5mw_drivers import CONTROLS, INPUTS, sector_winds

TARGETS = [
    {"name": "B1N049_TDxr", "unit": "(m)"},
    {"name": "B1N025_MyL", "unit": "(N-m)"},
]
FARM = Path("FarmInputs/Case.fstf")


def run_native(executable, input_root, destination, h, env):
    prepare(input_root, FARM, destination, 1, 1, 0.35, 0.55, h)
    farm = destination / FARM
    result = subprocess.run(
        [str(executable), farm.name],
        cwd=farm.parent,
        env=env,
        text=True,
        errors="replace",
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    if result.returncode or "FAST.Farm terminated normally." not in result.stdout:
        raise RuntimeError(result.stdout[-4000:])
    trajectory = native_channels(farm.with_name("Case.T1.out"), [*TARGETS, *CONTROLS])
    np.testing.assert_allclose(
        trajectory[:, 0], np.arange(401) * 0.025, atol=1.0e-8, rtol=0
    )
    np.testing.assert_allclose(trajectory[:, 3:6], 0, atol=1.0e-8, rtol=0)
    np.testing.assert_allclose(trajectory[:, 6], 19.5, atol=1.0e-5, rtol=0)
    return trajectory[:, 1:3]


def write_table(path, names, times, values):
    np.savetxt(
        path,
        np.column_stack((times, values)),
        fmt="%.16g",
        header="Time " + " ".join(names),
        comments="",
    )


def benchmark(fastfarm, turbsim, target_stiffness=0.015):
    if not -0.02 <= target_stiffness <= 0.02 or target_stiffness == 0:
        raise ValueError(
            "choose a nonzero stiffness change in the example range [-0.02, 0.02]"
        )
    example = Path(__file__).resolve().parent / "examples" / "nrel5mw"
    model = example / "blade1.wm"
    names = [item["name"] for item in TARGETS]
    _, _, labels, scales, _ = read_heads(model)
    scales = scales[[labels.index(name) for name in names]]
    env = {
        **os.environ,
        "OMP_NUM_THREADS": "1",
        "VECLIB_MAXIMUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
    }
    times = np.arange(401) * 0.025
    with tempfile.TemporaryDirectory(prefix="fastfarm-native-benchmark-") as td:
        folder = Path(td)
        with ZipFile(example / "reference-data.zip") as bundle:
            for name in bundle.namelist():
                if name.startswith("fixed/case/"):
                    bundle.extract(name, folder)
            archived = np.loadtxt(
                io.BytesIO(bundle.read("fixed/drivers.tsv")), skiprows=1
            )
        case = folder / "fixed" / "case"
        wind_dir = case / "FarmInputs"
        subprocess.run(
            [str(turbsim), "seed137.inp"],
            cwd=wind_dir,
            env=env,
            stdout=subprocess.DEVNULL,
            check=True,
        )
        wind = wind_dir / "seed137.bts"
        healthy = run_native(fastfarm, case, folder / "healthy", 0, env)
        measured = run_native(
            fastfarm, case, folder / "measured", target_stiffness, env
        )
        delta = measured - healthy
        observed = folder / "observed.tsv"
        write_table(observed, names, times, delta)
        initial_residual = np.linalg.norm(delta / scales)
        if not np.isfinite(initial_residual) or initial_residual <= 0:
            raise ValueError("no material response in native observations")

        start = perf_counter()
        flow = sector_winds(TurbSimFile(str(wind)), times)
        controls = np.tile([0.0, 0.0, 0.0, 19.5], (len(times), 1))
        drivers = folder / "known.tsv"
        write_table(drivers, INPUTS, times, np.column_stack((flow, controls)))
        estimate = folder / "estimate.tsv"
        subprocess.run(
            [
                str(fastfarm),
                "--world-model",
                "infer-delta",
                str(model),
                "0",
                str(drivers),
                str(estimate),
                str(observed),
            ],
            env=env,
            check=True,
        )
        h_model = float(np.loadtxt(estimate, skiprows=1)[0])
        online = perf_counter() - start

        start = perf_counter()
        model_check = run_native(fastfarm, case, folder / "model-check", h_model, env)
        model_ratio = (
            np.linalg.norm((model_check - measured) / scales) / initial_residual
        )
        confirmation = perf_counter() - start

        start = perf_counter()
        plus = run_native(fastfarm, case, folder / "plus", 0.01, env)
        minus = run_native(fastfarm, case, folder / "minus", -0.01, env)
        grad = (plus - minus) / 0.02
        h_direct = np.clip(
            np.sum(grad * delta / scales**2) / np.sum((grad / scales) ** 2), -0.02, 0.02
        )
        direct_check = run_native(
            fastfarm, case, folder / "direct-check", h_direct, env
        )
        direct_ratio = (
            np.linalg.norm((direct_check - measured) / scales) / initial_residual
        )
        direct = perf_counter() - start
    return {
        "seed": 137,
        "true_stiffness_change": target_stiffness,
        "max_wind_difference_from_example_mps": float(
            np.max(np.abs(flow - archived[:, 1:4]))
        ),
        "world_model_estimate": h_model,
        "direct_estimate": float(h_direct),
        "world_model_native_residual_ratio": float(model_ratio),
        "direct_native_residual_ratio": float(direct_ratio),
        "residual_limit": 0.10,
        "both_meet_limit": bool(max(model_ratio, direct_ratio) <= 0.10),
        "world_model_online_s": online,
        "world_model_native_confirmation_s": confirmation,
        "world_model_total_s": online + confirmation,
        "direct_native_total_s": direct,
        "online_speed_ratio": direct / online,
        "validated_speed_ratio": direct / (online + confirmation),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fastfarm", type=Path)
    parser.add_argument("turbsim", type=Path)
    parser.add_argument(
        "--target-stiffness",
        type=float,
        default=0.015,
        help="native fractional change, e.g. -0.015 for softening",
    )
    options = parser.parse_args()
    result = benchmark(
        options.fastfarm.resolve(strict=True),
        options.turbsim.resolve(strict=True),
        options.target_stiffness,
    )
    print(json.dumps(result, indent=2, allow_nan=False))
    if not result["both_meet_limit"]:
        raise SystemExit("native confirmation exceeded the common residual limit")
