"""Score frozen NREL 5 MW startup trajectories and diagnose rotor-phase and input extrapolation."""

import argparse
import hashlib
import json
from pathlib import Path
import tempfile
from zipfile import Path as ZipPath, ZipFile

import numpy as np

from calibrate import calibrate, native_channels
from evaluate_stiffness import EXAMPLE, TARGETS, evaluate
from nrel5mw_drivers import (
    ROTOR_COLUMNS,
    drivers_from_diagnostics,
    integrated_azimuth,
    read_table,
    rotor_spec,
)
from uncertainty import TrainingData, WorldModel, native_coverage


MODEL = EXAMPLE.with_name("blade1.wm")
MODEL_SHA256 = "218bbb475df7944ac4a067178c51d46e1ad5c28b8eebc63127800574d60f45c4"
CASES = {"healthy": 0, "minus1": -0.01, "plus1": 0.01, "plus1_5": 0.015}
TARGET = "plus1_5"
TIME = np.arange(401) * 0.025
PITCH_THRESHOLD_DEG = 0.01


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verified_paths(root, split, group, tag, h, record):
    case = root / split / group / tag
    native, driver = case / "native.out", case / "drivers.tsv"
    rotor = root / "rotor" / group / f"{tag}.tsv"
    if record["h"] != h or any(
        digest(path) != record[field]
        for path, field in (
            (native, "native_sha256"),
            (driver, "drivers_sha256"),
            (rotor, "rotor_sha256"),
        )
    ):
        raise ValueError(f"{group}/{tag}: material or file differs from manifest")
    return native, driver, rotor


def limits(values):
    return [float(np.min(values)), float(np.max(values))]


def group_ranges(drivers):
    return {
        "sector_wind_mps": limits(drivers[:, :3]),
        "pitch_deg": limits(drivers[:, 3:6]),
        "torque_kNm": limits(drivers[:, 6]),
    }


def calibration_ranges(bundle, spec, inputs):
    groups = {}
    for case in spec["cases"]:
        rows = read_table(ZipPath(bundle) / case["drivers"], inputs)
        np.testing.assert_allclose(
            rows[:, 0], np.arange(481) * 0.025, rtol=0, atol=1e-9
        )
        groups.setdefault(case["group"], []).append(rows[:, 1:])
    groups = {key: np.vstack(tables) for key, tables in groups.items()}
    stacked = np.vstack(list(groups.values()))
    return {
        "window_s": [0, 12],
        "trajectories": len(spec["cases"]),
        "rows": len(stacked),
        "inputs": inputs,
        "center": [c["center"] for c in spec["inputs"]],
        "scale": [c["scale"] for c in spec["inputs"]],
        "empirical_min": stacked.min(axis=0).tolist(),
        "empirical_max": stacked.max(axis=0).tolist(),
        "group_ranges": {name: group_ranges(data) for name, data in groups.items()},
    }


def outside(mask):
    return {
        "by_channel_fraction": mask.mean(axis=0).tolist(),
        "channel_samples_outside": int(mask.sum()),
        "channel_sample_fraction": float(mask.mean()),
        "rows_with_any_outside": int(mask.any(axis=1).sum()),
        "row_fraction": float(mask.any(axis=1).mean()),
    }


def driver_ranges(data, calibration):
    normalized = (data - calibration["center"]) / calibration["scale"]
    return {
        "rows": len(data),
        "min": data.min(axis=0).tolist(),
        "max": data.max(axis=0).tolist(),
        "unit_scale": outside(abs(normalized) > 1),
        "training_envelope": outside(
            (data < calibration["empirical_min"])
            | (data > calibration["empirical_max"])
        ),
    }


def rotor_summary(driver, rotor):
    rpm, azimuth = rotor[:, 0], np.rad2deg(np.unwrap(np.deg2rad(rotor[:, 1])))
    advance = azimuth - azimuth[0]
    phase_error = advance - 6 * 9 * TIME
    integrated = integrated_azimuth(TIME, rpm, 0.0)
    diff = rotor[:, 2:] - driver[:, :3]
    pitch = driver[:, 3:6]
    pitched = (abs(pitch) > PITCH_THRESHOLD_DEG).any(axis=1)
    return {
        "rpm_range": limits(rpm),
        "rpm_mean": float(rpm.mean()),
        "rpm_end": float(rpm[-1]),
        "initial_azimuth_deg": float(azimuth[0]),
        "native_minus_9rpm_end_deg": float(phase_error[-1]),
        "native_minus_9rpm_max_abs_deg": float(np.max(abs(phase_error))),
        "native_minus_integrated_rpm_max_abs_deg": float(
            np.max(abs(advance - integrated))
        ),
        "sector_rmse_by_blade_mps": np.sqrt(np.mean(diff**2, axis=0)).tolist(),
        "sector_rmse_mps": float(np.sqrt(np.mean(diff**2))),
        "sector_max_abs_mps": float(np.max(abs(diff))),
        "pitch_range_deg": limits(pitch),
        "rows_any_abs_pitch_above_0p01_deg": int(pitched.sum()),
        "first_abs_pitch_above_0p01_deg_s": (
            float(TIME[pitched][0]) if pitched.any() else None
        ),
    }


def prediction_by_pitch(model, driver_file, drivers, truth, scales):
    rollout = model.run("rollout", CASES[TARGET], driver_file)[: len(TIME)]
    np.testing.assert_allclose(rollout[:, 0], TIME, rtol=0, atol=1e-9)
    columns = [1 + model.labels.index(name) for name in TARGETS]
    relative_error = (rollout[:, columns] - truth) / scales
    active = (abs(drivers[:, 3:6]) > PITCH_THRESHOLD_DEG).any(axis=1)
    return {
        name: {
            "samples": int(mask.sum()),
            "nrmse": np.sqrt(np.mean(relative_error[mask] ** 2, axis=0)).tolist(),
        }
        for name, mask in (
            ("at_or_below_0p01_deg", ~active),
            ("above_0p01_deg", active),
        )
        if mask.any()
    }


def condition(model, spec, root, seed, source, calibration):
    inputs = calibration["inputs"]
    test = root / "test" / f"s{seed}"
    scores = evaluate(model.binary, model.path, test, spec)
    drivers, rotor_stats, truth = {}, {}, {}
    outputs = [
        next(o for o in spec["outputs"] if o["name"] == name) for name in TARGETS
    ]
    with tempfile.TemporaryDirectory(prefix="wm-native-azimuth-") as tmp:
        diagnostic = Path(tmp)
        for tag, h in CASES.items():
            native, driver, sidecar = verified_paths(
                root, "test", f"s{seed}", tag, h, source["cases"][tag]
            )
            rows = read_table(driver, inputs)
            rotor = read_table(sidecar, ["RotSpeed_rpm", "Azimuth_deg", *inputs[:3]])
            np.testing.assert_allclose(rows[:, 0], rotor[:, 0], rtol=0, atol=1e-9)
            np.testing.assert_allclose(rows[: len(TIME), 0], TIME, rtol=0, atol=1e-9)
            drivers[tag] = rows[: len(TIME), 1:].copy()
            truth[tag] = native_channels(native, outputs)[: len(TIME), 1:]
            rotor_stats[tag] = rotor_summary(drivers[tag], rotor[: len(TIME), 1:])
            # The two evaluations share native observations and all actuator samples.
            rows[:, 1:4] = rotor[:, 3:]
            (diagnostic / tag).mkdir()
            (diagnostic / tag / "native.out").symlink_to(native.resolve(strict=True))
            np.savetxt(
                diagnostic / tag / "drivers.tsv",
                rows,
                fmt="%.14g",
                header="Time " + " ".join(inputs),
                comments="",
            )
        alternate = evaluate(model.binary, model.path, diagnostic, spec)
    scales = model.scales[[model.labels.index(name) for name in TARGETS]]
    rmse = scores["nrmse"] * scales
    paired_rms = np.sqrt(np.mean((truth[TARGET] - truth["healthy"]) ** 2, axis=0))
    native_j = (truth["plus1"] - truth["minus1"]) / (CASES["plus1"] - CASES["minus1"])
    return {
        "wind_speed_90m_mps": source["target_wind_at_90m_mps"],
        "wind_at_90m": source["wind_at_90m"],
        "wind_sha256": source["wind_sha256"],
        "wind_input_sha256": source["wind_input_sha256"],
        "native_cases": source["cases"],
        "fixed_9rpm": scores,
        "rmse_m_Nm": rmse.tolist(),
        "fixed_9rpm_prediction_by_abs_pitch": prediction_by_pitch(
            model, test / TARGET / "drivers.tsv", drivers[TARGET], truth[TARGET], scales
        ),
        "native_paired_shift_rms_m_Nm": paired_rms.tolist(),
        "native_gradient_rms_m_Nm_per_h": np.sqrt(
            np.mean(native_j**2, axis=0)
        ).tolist(),
        "native_azimuth_diagnostic": {
            key: alternate[key] for key in ("nrmse", "gradient_relative_l2")
        },
        "rotor": rotor_stats,
        "target_driver": driver_ranges(drivers[TARGET], calibration),
        "four_drivers": driver_ranges(np.vstack(list(drivers.values())), calibration),
        "target_minus_healthy_driver_max_abs_by_channel": np.max(
            abs(drivers[TARGET] - drivers["healthy"]), axis=0
        ).tolist(),
        "plus1_minus_minus1_driver_max_abs_by_channel": np.max(
            abs(drivers["plus1"] - drivers["minus1"]), axis=0
        ).tolist(),
    }


def summarize(binary, root):
    manifest = json.loads((root / "sources.json").read_text())
    if (
        digest(MODEL) != MODEL_SHA256
        or digest(EXAMPLE) != manifest["reference_zip_sha256"]
    ):
        raise ValueError(
            "frozen model or reference package differs from expected inputs"
        )
    model = WorldModel(binary, MODEL)
    with ZipFile(EXAMPLE) as bundle:
        spec = json.loads(bundle.read("calibration.json"))
        inputs = [c["name"] for c in spec["inputs"]]
        calibration = calibration_ranges(bundle, spec, inputs)
    conditions = {
        f"s{seed}": condition(model, spec, root, seed, source, calibration)
        for seed, source in manifest["seeds"].items()
    }
    training = TrainingData.load(model, EXAMPLE, paired=True)
    intervals = native_coverage(model, training, EXAMPLE, root)
    for case in intervals["cases"]:
        name, tag, mode = case["case"], case["target"], case["mode"]
        if name in conditions:
            result = conditions[name]
            if tag == TARGET:
                point = result["fixed_9rpm"][mode]
                if (point["h"], point["at_bound"]) != (case["h"], case["at_bound"]):
                    raise ValueError(
                        f"{name}/{mode}: interval and point evaluations disagree"
                    )
            result.setdefault("inversions", {}).setdefault(tag, {})[mode] = {
                key: case[key]
                for key in (
                    "true_h",
                    "status",
                    "h",
                    "at_bound",
                    "bound",
                    "sd_h",
                    "interval90",
                    "interval95",
                    "covers90",
                    "covers95",
                )
            }
    return {
        "model_sha256": MODEL_SHA256,
        "reference_zip_sha256": manifest["reference_zip_sha256"],
        "native_solver_sha256": manifest["native_solver_sha256"],
        "world_model_solver_sha256": digest(model.binary),
        "turbsim_sha256": manifest["turbsim_sha256"],
        "closed_loop_inputs_sha256": manifest["closed_loop_inputs_sha256"],
        "sources_json_sha256": digest(root / "sources.json"),
        "window_s": [0, 10],
        "samples": len(TIME),
        "dt_s": model.dt,
        "target": TARGET,
        "output_order": TARGETS,
        "nrmse_denominator_m_Nm": [
            float(model.scales[model.labels.index(n)]) for n in TARGETS
        ],
        "calibration": calibration,
        "conditions": conditions,
    }


def score_rotor_condition(frozen, models, spec, heldout, group, source, work, evidence):
    folders = {
        "fixed": heldout / "test" / group,
        "azimuth": work / group / "azimuth",
        "rpm": work / group / "rpm",
    }
    rpm_cases = sum("rpm_drivers_sha256" in source["cases"][tag] for tag in CASES)
    if rpm_cases not in (0, len(CASES)):
        raise ValueError(
            f"{group}: integrated-rpm drivers are required for all stiffness cases"
        )
    if rpm_cases:
        folders["rpm_integrated"] = work / group / "rpm-integrated"
        models = {
            **models,
            "matched_rpm_integrated": (models["matched_rpm"][0], "rpm_integrated"),
        }
    for tag, h in CASES.items():
        native, driver, rotor = verified_paths(
            heldout, "test", group, tag, h, source["cases"][tag]
        )
        for mode in ("azimuth", "rpm"):
            case = folders[mode] / tag
            case.mkdir(parents=True)
            (case / "native.out").symlink_to(native.resolve(strict=True))
            drivers_from_diagnostics(driver, rotor, case / "drivers.tsv", mode)
        if rpm_cases:
            path = rotor.with_name(f"{tag}-rpm-drivers.tsv")
            if digest(path) != source["cases"][tag]["rpm_drivers_sha256"]:
                raise ValueError(
                    f"{group}/{tag}: integrated-rpm driver differs from manifest"
                )
            case = folders["rpm_integrated"] / tag
            case.mkdir(parents=True)
            (case / "native.out").symlink_to(native.resolve(strict=True))
            (case / "drivers.tsv").symlink_to(path.resolve(strict=True))
    scores, series = {}, {}
    for name, (model_path, mode) in models.items():
        model_spec = (
            rotor_spec(spec, "rpm") if mode in ("rpm", "rpm_integrated") else spec
        )
        score = evaluate(
            frozen.binary,
            model_path,
            folders[mode],
            model_spec,
            nrmse_scales=frozen.scales,
            include_series=True,
        )
        samples = score.pop("series")
        for key in ("prediction", "tangent"):
            series[f"{name}_{key}"] = samples.pop(key)
        if name == "frozen_fixed":
            series.update(samples)
        scores[name] = score
    trace = evidence / f"{group}.npz"
    np.savez_compressed(trace, **series)
    target_rotor = read_table(
        heldout / "rotor" / group / f"{TARGET}.tsv", ROTOR_COLUMNS
    )
    legacy = read_table(
        folders["fixed"] / TARGET / "drivers.tsv", [i["name"] for i in spec["inputs"]]
    )
    return {
        "wind_speed_90m_mps": source["target_wind_at_90m_mps"],
        "wind_sha256": source["wind_sha256"],
        "native_cases": source["cases"],
        "rotor": rotor_summary(legacy[: len(TIME), 1:], target_rotor[: len(TIME), 1:]),
        "scores": scores,
        "trace": trace.name,
        "trace_sha256": digest(trace),
    }


def compare_rotor_calibration(binary, heldout, training, destination):
    """Fit three models on identical independent pairs and score them on common native records."""
    from generate_heldout import CALIBRATION_CASES, calibration_spec

    if destination.exists():
        raise FileExistsError(destination)
    train, test = [
        json.loads((root / "sources.json").read_text()) for root in (training, heldout)
    ]
    if not train["seeds"] or not test["seeds"]:
        raise ValueError("supply nonempty training and held-out sets")
    if digest(MODEL) != MODEL_SHA256 or digest(EXAMPLE) != test["reference_zip_sha256"]:
        raise ValueError(
            "frozen model or reference package differs from expected inputs"
        )
    for key in (
        "native_solver_sha256",
        "turbsim_sha256",
        "reference_zip_sha256",
        "closed_loop_inputs_sha256",
    ):
        if train[key] != test[key]:
            raise ValueError(f"training and held-out protocols differ: {key}")
    shared_wind = any(
        {s[key] for s in train["seeds"].values()}
        & {s[key] for s in test["seeds"].values()}
        for key in ("wind_sha256", "wind_input_sha256")
    )
    if train["seeds"].keys() & test["seeds"].keys() or shared_wind:
        raise ValueError("training and held-out seeds and wind boxes must be disjoint")
    with ZipFile(EXAMPLE) as bundle:
        template = json.loads(bundle.read("calibration.json"))
    spec_path = training / "calibration.json"
    spec = json.loads(spec_path.read_text())
    if spec != calibration_spec(template, train["seeds"]):
        raise ValueError(
            "calibration manifest must contain only the training pairs and reference settings"
        )
    training_ranges = {}
    for seed, source in train["seeds"].items():
        speeds, pitches = [], []
        for tag, h in CALIBRATION_CASES.items():
            _, driver, rotor = verified_paths(
                training, "train", f"s{seed}", tag, h, source["cases"][tag]
            )
            speeds.append(read_table(rotor, ROTOR_COLUMNS)[:, 1])
            pitches.append(
                read_table(driver, [i["name"] for i in spec["inputs"]])[:, 4:7]
            )
        training_ranges[seed] = {
            "rpm": limits(np.concatenate(speeds)),
            "pitch_deg": limits(np.vstack(pitches)),
        }

    frozen = WorldModel(binary, MODEL)
    result = {
        "output_order": TARGETS,
        "window_s": [float(TIME[0]), float(TIME[-1])],
        "samples": len(TIME),
        "dt_s": frozen.dt,
        "target_h": CASES[TARGET],
        "difference_h": [CASES["minus1"], CASES["plus1"]],
        "nrmse_denominator_m_Nm": [
            float(frozen.scales[frozen.labels.index(n)]) for n in TARGETS
        ],
        "reference_zip_sha256": digest(EXAMPLE),
        "world_model_solver_sha256": digest(frozen.binary),
        "native_solver_sha256": train["native_solver_sha256"],
        "turbsim_sha256": train["turbsim_sha256"],
        "training_manifest_sha256": digest(training / "sources.json"),
        "heldout_manifest_sha256": digest(heldout / "sources.json"),
        "calibration_spec_sha256": digest(spec_path),
        "training": train["seeds"],
        "training_ranges": training_ranges,
        "model_sha256": {"frozen": MODEL_SHA256},
        "conditions": {},
    }
    with tempfile.TemporaryDirectory(
        prefix="wm-rotor-fit-"
    ) as tmp, tempfile.TemporaryDirectory(dir=destination.parent) as staging:
        work, evidence = Path(tmp), Path(staging) / "evidence"
        evidence.mkdir()
        models = {
            "frozen_fixed": (MODEL, "fixed"),
            "frozen_azimuth": (MODEL, "azimuth"),
        }
        for mode in ("fixed", "azimuth", "rpm"):
            path = evidence / "blade1-rpm.wm" if mode == "rpm" else work / f"{mode}.wm"
            calibrate(
                spec_path,
                frozen.binary,
                path,
                rotor_schedule=None if mode == "fixed" else mode,
            )
            models[f"matched_{mode}"] = (path, mode)
            result["model_sha256"][f"matched_{mode}"] = digest(path)
        for seed, source in test["seeds"].items():
            group = f"s{seed}"
            result["conditions"][group] = score_rotor_condition(
                frozen, models, spec, heldout, group, source, work, evidence
            )
        destination.mkdir()
        try:
            evidence.replace(destination)
        except BaseException:
            destination.rmdir()
            raise
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fastfarm", type=Path)
    parser.add_argument(
        "heldout", type=Path, help="generate_heldout output with --rotor-diagnostics"
    )
    parser.add_argument(
        "--rotor-comparison",
        nargs=2,
        type=Path,
        metavar=("TRAINING", "EVIDENCE"),
        help="fit fixed, azimuth and rpm controls from --calibration-pairs and save the rpm model and score traces",
    )
    args = parser.parse_args()
    result = (
        compare_rotor_calibration(args.fastfarm, args.heldout, *args.rotor_comparison)
        if args.rotor_comparison
        else summarize(args.fastfarm, args.heldout)
    )
    print(json.dumps(result, indent=2, allow_nan=False))
