"""Compare a model with closed-loop NREL 5 MW references over the 0–10 s startup."""

import argparse
import json
from pathlib import Path
import subprocess
import tempfile
from zipfile import ZipFile

import numpy as np

from calibrate import native_channels
from initialize import read_heads


TARGETS = ["B1N049_TDxr", "B1N025_MyL"]
EXAMPLE = Path(__file__).resolve().parent / "examples/nrel5mw/reference-data.zip"


def evaluate(
    binary,
    model,
    seed_dir,
    spec,
    trace_path=None,
    target="plus1_5",
    *,
    nrmse_scales=None,
    include_series=False,
):
    h = {"plus1_5": 0.015, "plus1": 0.01}[target]
    _, _, labels, scales, _ = read_heads(model)
    if nrmse_scales is not None:
        reference = np.asarray(nrmse_scales, dtype=float)
        if (
            reference.shape != scales.shape
            or not np.isfinite(reference).all()
            or np.any(reference <= 0)
        ):
            raise ValueError(
                "one positive finite NRMSE scale is required for each output"
            )
        scales = reference
    if labels != [o["name"] for o in spec["outputs"]]:
        raise ValueError("model outputs differ from the NREL reference")
    ix = [labels.index(name) for name in TARGETS]
    inputs = [item["name"] for item in spec["inputs"]]
    time = np.arange(401) * 0.025

    def window(data):
        rows = data[: len(time)]
        np.testing.assert_allclose(rows[:, 0], time, rtol=0, atol=1e-9)
        if not np.isfinite(rows).all():
            raise ValueError("nonfinite reference data")
        return rows[:, 1:]

    truth, control = {}, {}
    for tag in dict.fromkeys(("healthy", "minus1", "plus1", target)):
        path = seed_dir / tag
        truth[tag] = window(native_channels(path / "native.out", spec["outputs"]))
        with (path / "drivers.tsv").open() as stream:
            if stream.readline().split() != ["Time", *inputs]:
                raise ValueError(f"{path}: unexpected drive columns")
            control[tag] = window(np.loadtxt(stream, ndmin=2))
    du = (control["plus1"] - control["minus1"]) / 0.02
    native_j = (truth["plus1"] - truth["minus1"])[:, ix] / 0.02

    with tempfile.TemporaryDirectory(prefix="fastfarm-stiffness-evaluation-") as tmp:
        folder = Path(tmp)

        def table(name, columns, values):
            path = folder / name
            np.savetxt(
                path,
                np.column_stack((time, values)),
                fmt="%.16g",
                header="Time " + " ".join(columns),
                comments="",
            )
            return path

        def run(mode, h, driver, name, *extra):
            path = folder / name
            process = subprocess.run(
                [
                    binary,
                    "--world-model",
                    mode,
                    model,
                    str(h),
                    driver,
                    path,
                    *map(str, extra),
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
            )
            if process.returncode:
                if (
                    mode in ("infer", "infer-delta")
                    and "stiffness inversion did not converge" in process.stdout
                ):
                    return None
                raise RuntimeError(f"{mode} failed for {seed_dir}: {process.stdout}")
            return np.loadtxt(path, skiprows=1, ndmin=2)

        driver = table("measured-driver", inputs, control[target])
        base = table("healthy-driver", inputs, control["healthy"])
        direction = table("input-direction", inputs, du)
        pred = run("rollout", h, driver, "prediction")[:, 1 : 1 + len(labels)]
        jac = run("tangent", 0, base, "closed-loop", 1, direction)[
            :, 1 + len(labels) :
        ][:, ix]
        nrmse = np.sqrt(np.mean((pred - truth[target]) ** 2, axis=0)) / scales
        ref_norm = np.linalg.norm(native_j, axis=0)
        if np.any(ref_norm == 0):
            raise ValueError(
                "relative gradient error requires a nonzero native reference"
            )
        errors = np.linalg.norm(jac - native_j, axis=0) / ref_norm
        result = {
            "true_h": h,
            "nrmse": nrmse[ix].tolist(),
            "gradient_relative_l2": errors.tolist(),
            "max_nrmse_all_outputs": float(nrmse.max()),
        }
        if include_series:
            result["series"] = {
                "time_s": time,
                "native_target": truth[target][:, ix],
                "native_minus1": truth["minus1"][:, ix],
                "native_plus1": truth["plus1"][:, ix],
                "prediction": pred[:, ix],
                "tangent": jac,
            }
        for mode, data in (
            ("infer", truth[target]),
            ("infer-delta", truth[target] - truth["healthy"]),
        ):
            obs = table(mode + "-obs", TARGETS, data[:, ix])
            estimate = run(mode, 0, driver, mode, obs)
            if estimate is None:
                result[mode] = {
                    "status": "did_not_converge",
                    "h": None,
                    "at_bound": None,
                }
            else:
                result[mode] = {
                    "h": float(estimate[0, 0]),
                    "at_bound": bool(estimate[0, -1]),
                }

        if trace_path is not None:
            fixed = run("rollout", 0, base, "fixed-input")[:, 1 + len(labels) + ix[1]]
            err = jac[:, 1] - native_j[:, 1]
            e2 = err**2
            share = e2 / e2.sum() if e2.sum() else np.zeros_like(e2)
            relative = e2 / ref_norm[1] ** 2
            columns = [
                "Time",
                "J_native",
                "J_model",
                "J_fixed_input",
                "J_input_feedback",
                "error",
                "error_squared",
                "relative_squared_contribution",
                "error_share",
                "cumulative_error_share",
                "cumulative_relative_L2",
                *inputs,
                "dGenTq_dh",
                "healthy_tip_m",
                "healthy_moment_Nm",
                "J_native_tip",
            ]
            values = np.column_stack(
                (
                    time,
                    native_j[:, 1],
                    jac[:, 1],
                    fixed,
                    jac[:, 1] - fixed,
                    err,
                    e2,
                    relative,
                    share,
                    np.cumsum(share),
                    np.sqrt(np.cumsum(relative)),
                    control["healthy"],
                    du[:, -1],
                    truth["healthy"][:, ix],
                    native_j[:, 0],
                )
            )
            with trace_path.open("x") as stream:
                np.savetxt(
                    stream,
                    values,
                    fmt="%.12g",
                    delimiter="\t",
                    header="\t".join(columns),
                    comments="",
                )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fastfarm", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument(
        "seed_dirs", nargs="+", type=Path, help="test/s<seed> directories"
    )
    parser.add_argument(
        "--traces", type=Path, help="write a per-seed moment-gradient TSV here"
    )
    parser.add_argument(
        "--target",
        choices=("plus1_5", "plus1"),
        default="plus1_5",
        help="native observation for prediction and inversion (default: plus1_5)",
    )
    args = parser.parse_args()
    with ZipFile(EXAMPLE) as bundle:
        spec = json.loads(bundle.read("calibration.json"))
    if args.traces:
        args.traces.mkdir(parents=True, exist_ok=True)
    for seed_dir in args.seed_dirs:
        trace = args.traces / f"{seed_dir.name}.tsv" if args.traces else None
        metrics = evaluate(
            args.fastfarm.resolve(strict=True),
            args.model,
            seed_dir,
            spec,
            trace,
            args.target,
        )
        print(json.dumps({"seed": seed_dir.name, **metrics}, allow_nan=False))
