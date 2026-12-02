"""Recompute the two NREL 5 MW held-out comparisons with the compiled FAST.Farm model."""

import argparse
import io
import json
from pathlib import Path
import subprocess
import tempfile
from zipfile import ZipFile

import numpy as np

from initialize import read_heads


def verify_softening(bundle, folder, binary, model, targets, indices, scales):
    record = json.loads(bundle.read("fixed/softening.json"))
    true_h = record["true_h"]
    driver = folder / "fixed-drivers.tsv"
    driver.write_bytes(bundle.read("fixed/drivers.tsv"))

    def trajectory(name):
        return np.loadtxt(
            io.BytesIO(bundle.read(f"fixed/reference/{name}.out")), skiprows=2
        )

    healthy = trajectory("healthy")
    measured = trajectory("softening")
    checked = trajectory("softening-estimate")
    np.testing.assert_array_equal(healthy[:, 0], measured[:, 0])
    np.testing.assert_array_equal(checked[:, 0], measured[:, 0])
    changes = measured[:, 1:] - healthy[:, 1:]
    observed = folder / "softening-observed.tsv"
    np.savetxt(
        observed,
        np.column_stack((measured[:, 0], changes)),
        fmt="%.16g",
        header="Time " + " ".join(targets),
        comments="",
    )
    result, prediction = (
        folder / "softening-inverse.tsv",
        folder / "softening-prediction.tsv",
    )
    subprocess.run(
        [
            str(binary),
            "--world-model",
            "infer-delta",
            str(model),
            "0",
            str(driver),
            str(result),
            str(observed),
        ],
        check=True,
    )
    subprocess.run(
        [
            str(binary),
            "--world-model",
            "rollout",
            str(model),
            str(true_h),
            str(driver),
            str(prediction),
        ],
        check=True,
    )
    estimate = float(np.loadtxt(result, skiprows=1)[0])
    pred = np.loadtxt(prediction, skiprows=1)[:, 1 + np.array(indices)]
    nrmse = np.sqrt(np.mean((pred - measured[:, 1:]) ** 2, axis=0)) / scales[indices]
    native_fraction = np.linalg.norm(
        (checked[:, 1:] - measured[:, 1:]) / scales[indices]
    ) / np.linalg.norm(changes / scales[indices])
    np.testing.assert_allclose(estimate, record["estimated_h"], rtol=5.0e-6)
    np.testing.assert_allclose(nrmse, record["forecast_nrmse"], rtol=5.0e-6)
    np.testing.assert_allclose(
        native_fraction, record["native_recheck_scaled_rms_fraction"], rtol=5.0e-6
    )
    print(
        f"Fixed-control softening: native {true_h:.4%}, model {estimate:.4%}, native residual {native_fraction:.4%}"
    )


def verify(binary):
    example = Path(__file__).resolve().parent / "examples" / "nrel5mw"
    model = example / "blade1.wm"
    _, _, labels, scales, _ = read_heads(model)
    target = ["B1N049_TDxr", "B1N025_MyL"]
    ix = [labels.index(k) for k in target]
    print(
        "seed  tip_NRMSE  moment_NRMSE  tip_J_err  moment_J_err  absolute_h  differential_h"
    )
    with (
        ZipFile(example / "reference-data.zip") as bundle,
        tempfile.TemporaryDirectory() as folder,
    ):
        cfg = json.loads(bundle.read("calibration.json"))
        inputs = [item["name"] for item in cfg["inputs"]]
        ref_labels = [item["name"] for item in cfg["outputs"]]
        assert ref_labels == labels
        for seed in (91, 137):
            root = Path(folder) / str(seed)
            root.mkdir()

            def load(tag, name, skip):
                data = bundle.read(f"test/s{seed}/{tag}/{name}")
                return np.loadtxt(io.BytesIO(data), skiprows=skip, ndmin=2)[:401]

            def table(name, header, time, values):
                path = root / name
                np.savetxt(
                    path,
                    np.column_stack((time, values)),
                    fmt="%.16g",
                    header="Time " + " ".join(header),
                    comments="",
                )
                return path

            def run(mode, h, driver, tag, *extras):
                path = root / tag
                subprocess.run(
                    [
                        str(binary),
                        "--world-model",
                        mode,
                        str(model),
                        str(h),
                        str(driver),
                        str(path),
                        *map(str, extras),
                    ],
                    check=True,
                )
                return np.loadtxt(path, skiprows=1, ndmin=2)

            truth = load("plus1_5", "native.out", 2)[:, 1:]
            healthy = load("healthy", "native.out", 2)[:, 1:]
            condition = load("plus1_5", "drivers.tsv", 1)
            time = condition[:, 0]
            driver = table("drivers", inputs, time, condition[:, 1:])
            base = table(
                "healthy_drivers",
                inputs,
                time,
                load("healthy", "drivers.tsv", 1)[:, 1:],
            )
            dp = (
                load("plus1", "drivers.tsv", 1)[:, 1:]
                - load("minus1", "drivers.tsv", 1)[:, 1:]
            ) / 0.02
            ddriver = table("direction", inputs, time, dp)
            grad = (
                load("plus1", "native.out", 2)[:, 1:]
                - load("minus1", "native.out", 2)[:, 1:]
            ) / 0.02
            pred = run("rollout", 0.015, driver, "prediction")[:, 1 : 1 + len(labels)]
            tangent = run("tangent", 0.0, base, "tangents", 1.0, ddriver)[
                :, 1 + len(labels) :
            ]
            nrmse = (
                np.sqrt(np.mean((pred[:, ix] - truth[:, ix]) ** 2, axis=0)) / scales[ix]
            )
            jerr = np.linalg.norm(
                tangent[:, ix] - grad[:, ix], axis=0
            ) / np.linalg.norm(grad[:, ix], axis=0)
            estimates = []
            for mode, obs in [("infer", truth), ("infer-delta", truth - healthy)]:
                observed = table(mode + "-observed", target, time, obs[:, ix])
                estimates.append(
                    run(mode, 0.0, driver, mode + "-result", observed)[0, 0]
                )
            expected = {
                91: [0.02295904, 0.02483488, 0.06246833, 0.24498578, 0.02, 0.01433128],
                137: [0.01971659, 0.02255842, 0.04006843, 0.12880746, 0.02, 0.01447836],
            }
            measured = np.r_[nrmse, jerr, estimates]
            np.testing.assert_allclose(
                measured, expected[seed], rtol=5.0e-5, atol=5.0e-7
            )
            checked = np.loadtxt(
                io.BytesIO(bundle.read(f"checks/s{seed}/native-recheck.out")),
                skiprows=2,
                ndmin=2,
            )[: len(time)]
            np.testing.assert_allclose(checked[:, 0], time, atol=1.0e-9, rtol=0)
            residual_ratio = np.linalg.norm(
                checked[:, 1:] - truth[:, ix], axis=0
            ) / np.linalg.norm(healthy[:, ix] - truth[:, ix], axis=0)
            archived = json.loads(bundle.read(f"checks/s{seed}/native-recheck.json"))
            np.testing.assert_allclose(
                residual_ratio, archived["retained_rms_fraction"], rtol=1.0e-9
            )
            print(f"{seed:4d}  " + "  ".join(f"{v:9.4%}" for v in measured))
        verify_softening(bundle, Path(folder), binary, model, target, ix, scales)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fastfarm", type=Path)
    verify(parser.parse_args().fastfarm.resolve(strict=True))
