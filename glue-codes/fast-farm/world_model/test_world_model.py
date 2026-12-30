"""Exercise the compiled FAST.Farm command, initial-state restart and directional derivatives."""

import argparse
from contextlib import redirect_stdout
from io import StringIO
import json
import os
from pathlib import Path
import runpy
import subprocess
import tempfile
from types import SimpleNamespace
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np

from build_physics import write_physics
from calibrate import calibrate, fit, healthy_tangent_basis, write_model
from material_case import TOKEN, inside, lines, prepare, replace, scalar
from nrel5mw_drivers import (
    INPUTS,
    ROTOR_COLUMNS,
    SPEED_SQUARED,
    drivers_from_diagnostics,
    integrated_azimuth,
    prepare as prepare_drivers,
    read_rotor_schedule,
    read_table,
    rotor_spec,
    sector_winds,
    write_drivers,
)
import uncertainty as interval_cli
from uncertainty import (
    TrainingData,
    WorldModel,
    _synthetic_observations,
    infer_interval,
    laplace_interval,
)


def check_interval():
    from scipy.special import ndtr

    t = np.arange(39)
    scales = np.array([2.0, 7.0])
    bounds = (-0.02, 0.02)
    j = np.column_stack((1 + 0.1 * np.cos(t / 6), 0.7 + 0.2 * np.sin(t / 5)))
    e = 0.002 * np.column_stack((np.sin(t / 4), np.cos(t / 4 + 0.25)))
    e[5:8] = np.nan
    e[::6, 1] = np.nan
    offsets = np.array([-0.004, 0.001, 0.008])
    train = offsets[:, None, None] * j * scales

    def interval(h, errors):
        return laplace_interval(
            h, errors * scales, j * scales, scales, bounds, train, mode="infer"
        )

    result = interval(0.003, e)
    valid = np.isfinite(e)
    centered = e - np.nanmean(e, axis=0)
    pairs = valid[:-1] & valid[1:]
    left, right = centered[:-1][pairs], centered[1:][pairs]
    rho = left @ right / (np.linalg.norm(left) * np.linalg.norm(right))
    # Dense time and channel covariance gives an independent check of the AR(1) sum.
    temporal = rho ** np.abs(t[:, None] - t)
    noise = np.nan_to_num(e) / np.sqrt(valid.sum(axis=0))
    channels = noise.T @ noise * valid.sum() / (valid.sum() - 1)
    slopes = np.where(valid, j, 0.0)
    hessian = np.sum(slopes**2)
    variance = (
        np.einsum("tc,tu,cd,ud->", slopes, temporal, channels, slopes) / hessian**2
    )
    np.testing.assert_allclose(result["rho"], rho)
    np.testing.assert_allclose(result["residual_sd_h"] ** 2, variance)
    np.testing.assert_allclose(result["sd_h"] ** 2, variance + np.var(offsets, ddof=1))
    assert 1 <= result["effective_times"] < result["observed_times"] / 2
    assert result["observations"] == valid.sum()
    gains = np.array([-0.01, 0.02, 0.05])
    train_j = j * np.array([[1, 2], [3, 1], [2, 4]])[:, None, :]
    paired = gains[:, None, None] * train_j
    both = valid.all(axis=1)
    # A component perpendicular in range-normalized units must project to zero.
    paired[:, both, 0] += 0.02 * train_j[:, both, 1]
    paired[:, both, 1] -= 0.02 * train_j[:, both, 0]
    paired[:, ~valid] = 10
    expected_gain = np.sqrt(np.var(gains, ddof=1) + gains.mean() ** 2)
    for h in (-0.006, 0, 0.003):
        delta = laplace_interval(
            h,
            e * scales,
            j * scales,
            scales,
            bounds,
            paired * scales,
            mode="infer-delta",
            train_jacobian=train_j * scales,
        )
        np.testing.assert_allclose(delta["train_projection_mean_h"], h * gains.mean())
        np.testing.assert_allclose(delta["model_gain_scale"], expected_gain)
        np.testing.assert_allclose(delta["model_sd_h"], abs(h) * expected_gain)
        np.testing.assert_allclose(
            delta["sd_h"] ** 2, variance + (h * expected_gain) ** 2
        )
    sparse = e.copy()
    sparse[1::2] = np.nan
    assert interval(0.003, sparse)["rho_source"] == "train"

    for end, direction in ((0, -1), (1, 1)):
        h = bounds[end]
        bounded = interval(h, direction * 0.003 * j)
        assert bounded["at_bound"] and bounded["bound"] == ("lower", "upper")[end]
        mu, sd = bounded["local_normal_center"], bounded["sd_h"]
        assert direction * (mu - h) > 0
        support_mass = np.diff(ndtr((np.asarray(bounds) - mu) / sd))[0]
        for level in (90, 95):
            ci = bounded[f"interval{level}"]
            assert bounded[f"truncated{level}"] and ci[end] == h
            assert bounds[0] <= ci[0] <= ci[1] <= bounds[1]
            mass = np.diff(ndtr((np.asarray(ci) - mu) / sd))[0] / support_mass
            np.testing.assert_allclose(mass, level / 100)

    exact = laplace_interval(
        0.003, np.zeros_like(j), j, scales, bounds, 0 * train, mode="infer"
    )
    assert exact["sd_h"] == 0 and exact["interval90"] == exact["interval95"] == [
        0.003,
        0.003,
    ]
    with np.testing.assert_raises_regex(ValueError, "unobservable"):
        laplace_interval(0.003, e, 0 * j, scales, bounds, train, mode="infer")


def check_synthetic_observations():
    time = np.arange(8)
    healthy = np.column_stack((2 * time, -time))
    donors = healthy + 10 * np.arange(3)[:, None, None]
    absolute = donors + 200
    paired = {-0.02: donors - 30, 0.02: 40 - donors}
    for h in (-0.015, 0.0, 0.01):
        truth = healthy + h * (time + 1)[:, None]
        observations = _synthetic_observations(
            truth, healthy, h, absolute, paired, 3, np.random.default_rng(42)
        )
        rng = np.random.default_rng(42)
        absolute_ids, delta_ids = rng.integers(3, size=(2, 3)).repeat(3, axis=1)[:, :8]
        np.testing.assert_allclose(
            observations["infer"], truth + absolute[absolute_ids, time]
        )
        endpoint = paired[-0.02 if h < 0 else 0.02]
        np.testing.assert_allclose(
            observations["infer-delta"], truth - healthy + h * endpoint[delta_ids, time]
        )


def run_calibration_cli(*args):
    script = str(Path(__file__).with_name("calibrate.py"))
    with patch("sys.argv", [script, *map(str, args)]):
        runpy.run_path(script, run_name="__main__")


def check_calibration_sweep(spec_path, executable, single_positive):
    directory = spec_path.parent / "sweep"
    with patch("subprocess.run", wraps=subprocess.run) as runs:
        run_calibration_cli(
            spec_path, executable, directory,
            "--lambda-j", "0", "0.1", "--rotor-schedule", "rpm",
        )
    stiffness = [
        float(call.args[0][4])
        for call in runs.call_args_list
        if call.args[0][1:3] == ["--world-model", "basis"]
    ]
    assert sorted(stiffness) == [-0.02, 0.0, 0.02]

    single_zero = spec_path.parent / "single-zero.wm"
    calibrate(spec_path, executable, single_zero, rotor_schedule="rpm")
    assert single_zero.read_bytes() != single_positive.read_bytes()
    assert (directory / "lambda-0.0.wm").read_bytes() == single_zero.read_bytes()
    assert (directory / "lambda-0.1.wm").read_bytes() == single_positive.read_bytes()

    single_cli = spec_path.parent / "single-cli.wm"
    run_calibration_cli(
        "--lambda-j", "0.1", spec_path, executable, single_cli, "--rotor-schedule", "rpm"
    )
    assert single_cli.read_bytes() == single_positive.read_bytes()


def check_calibration_preflight(executable):
    with tempfile.TemporaryDirectory(prefix="wm-preflight-") as temp:
        directory = Path(temp)
        occupied = directory / "lambda-0.1.wm"
        occupied.write_bytes(b"existing model")
        missing_spec = directory / "missing.json"
        with patch("subprocess.run", wraps=subprocess.run) as runs:
            with np.testing.assert_raises(FileExistsError):
                run_calibration_cli(
                    missing_spec, directory / "missing-fastfarm", directory,
                    "--lambda-j", "0", "0.1",
                )
            with np.testing.assert_raises(FileExistsError):
                calibrate(missing_spec, executable, occupied)
            runs.assert_not_called()
        assert list(directory.iterdir()) == [occupied]
        assert occupied.read_bytes() == b"existing model"


def check_calibration_link_conflict(spec_path, executable):
    directory = spec_path.parent / "link-conflict"
    occupied = directory / "lambda-0.1.wm"
    link = os.link

    def competing_link(source, target):
        if target == occupied:
            occupied.write_bytes(b"concurrent model")
        link(source, target)

    with patch("os.link", side_effect=competing_link):
        with np.testing.assert_raises(FileExistsError):
            run_calibration_cli(spec_path, executable, directory, "--lambda-j", "0", "0.1")
    assert list(directory.iterdir()) == [occupied]
    assert occupied.read_bytes() == b"concurrent model"


def check_rotor_schedules(executable):
    # A linear rpm ramp integrates exactly on a nonuniform clock, including a wrapped angle.
    time = np.array([0.0, 0.2, 0.7, 1.5])
    rpm = 7 + 2 * time
    angle = 350 + 6 * (7 * time + time**2)
    np.testing.assert_allclose(
        integrated_azimuth(time + 3, rpm, 350), angle, atol=1e-12, rtol=0
    )
    np.testing.assert_array_equal(integrated_azimuth([3], [0], 28), [28])
    for clock, speed in ((time, rpm[:-1]), (time[::-1], rpm), (time, rpm * np.nan)):
        with np.testing.assert_raises(ValueError):
            integrated_azimuth(clock, speed, 0)
    y, z = np.array([-70.0, 70.0]), np.array([20.0, 160.0])
    grid = y[:, None] / 10 + z / 20
    box = dict(
        u=np.broadcast_to(grid, (1, 20, 2, 2)), dt=1.0, uRef=10.0, ID=8, y=y, z=z
    )
    legacy = sector_winds(box, time, azimuth=350)
    np.testing.assert_allclose(
        legacy, sector_winds(box, time, rotor_azimuth=(350 + 54 * time) % 360)
    )
    wind = sector_winds(box, time, rotor_azimuth=angle % 360)
    blade_angles = np.deg2rad(angle[:, None] + np.arange(3) * 120)
    radius = 63 * np.mean([0.35, 0.55, 0.75, 0.9])
    np.testing.assert_allclose(
        wind, 90 / 20 + radius * (np.cos(blade_angles) / 20 - np.sin(blade_angles) / 10)
    )
    assert not np.allclose(legacy, wind)

    with tempfile.TemporaryDirectory(prefix="wm-rotor-test-") as temp:
        root = Path(temp)
        rotor_file = root / "speed.tsv"
        write_drivers(rotor_file, np.column_stack((time, rpm)), ROTOR_COLUMNS[:1])
        speed, integrated = read_rotor_schedule(rotor_file, time, 350)
        np.testing.assert_array_equal(speed, rpm)
        np.testing.assert_allclose(integrated, angle)
        measured = root / "measured.tsv"
        write_drivers(
            measured, np.column_stack((time, rpm, angle % 360)), ROTOR_COLUMNS[:2]
        )
        np.testing.assert_allclose(
            read_rotor_schedule(measured, time, 0)[1], angle % 360
        )
        with np.testing.assert_raises_regex(ValueError, "clock"):
            read_rotor_schedule(measured, time + 0.01, 0)

        actuators = np.column_stack((time, time + 1, time + 2, 20 - time))
        controls = root / "actuators.tsv"
        write_drivers(controls, np.column_stack((time, actuators)), INPUTS[3:])
        with patch.dict(
            "sys.modules",
            {"openfast_toolbox.io": SimpleNamespace(TurbSimFile=lambda _: box)},
        ):
            for name, schedule, expected_wind in (
                ("legacy", None, legacy),
                ("from-speed", rotor_file, wind),
                ("from-angle", measured, wind),
            ):
                output = root / name
                prepare_drivers(
                    "synthetic.bts",
                    controls,
                    output,
                    azimuth=350,
                    rotor_schedule=schedule,
                )
                names = INPUTS if schedule is None else [*INPUTS, SPEED_SQUARED["name"]]
                rows = read_table(output, names)
                np.testing.assert_allclose(
                    rows[:, 1:4], expected_wind, rtol=1e-12, atol=1e-12
                )
                np.testing.assert_allclose(rows[:, 4:8], actuators)
                if schedule is not None:
                    np.testing.assert_allclose(rows[:, 8], rpm**2)

        spec = dict(
            dt=0.025,
            stiffness_range=[-0.02, 0.02],
            modes=[[0.7, 0.05, 0.3]],
            inputs=[dict(name=n, center=0.0, scale=1.0) for n in INPUTS],
            outputs=[dict(name="Tip", unit="(m)")],
            ridge_response=0.01,
            ridge_tangent=0.01,
            cases=[],
            pairs=[["minus", "plus"]],
        )
        t = np.arange(20) * spec["dt"]
        explicit = []
        for tag, h in (("minus", -0.02), ("healthy", 0.0), ("plus", 0.02)):
            speed = 7 + (3 + h) * t
            actual_wind = np.column_stack((6 + t + h, 8 - t, 9 + t - h))
            actuators = np.column_stack((t, t * 2, t - h, 18 + t + h))
            base, side = root / f"{tag}-base.tsv", root / f"{tag}-rotor.tsv"
            truth = root / f"{tag}.out"
            write_drivers(
                base, np.column_stack((t, actual_wind + 1, actuators)), INPUTS
            )
            write_drivers(
                side, np.column_stack((t, speed, 40 * t, actual_wind)), ROTOR_COLUMNS
            )
            np.savetxt(
                truth,
                np.column_stack((t, t + h * (1 + t))),
                header="Time Tip\n(s) (m)",
                comments="",
            )
            case = dict(
                id=tag,
                group="one",
                stiffness=h,
                drivers=base.name,
                native=truth.name,
                rotor=side.name,
            )
            spec["cases"].append(case)
            manual = root / f"{tag}-explicit.tsv"
            expected = np.column_stack((t, actual_wind, actuators, speed**2))
            write_drivers(manual, expected, [*INPUTS, SPEED_SQUARED["name"]])
            explicit.append({**case, "drivers": manual.name})
            phase = root / f"{tag}-phase.tsv"
            drivers_from_diagnostics(base, side, phase, "azimuth")
            np.testing.assert_allclose(read_table(phase, INPUTS), expected[:, :-1])
        with np.testing.assert_raises_regex(ValueError, "clock"):
            bad = root / "bad-side.tsv"
            write_drivers(
                bad,
                np.column_stack((t + 0.025, speed, 40 * t, actual_wind)),
                ROTOR_COLUMNS,
            )
            drivers_from_diagnostics(base, bad, root / "bad-input.tsv", "rpm")
        assert not (root / "bad-input.tsv").exists()
        original = root / "spec.json"
        original.write_text(json.dumps(spec))
        fitted = root / "scheduled.wm"
        calibrate(original, executable, fitted, lambda_j=0.1, rotor_schedule="rpm")
        full = root / "explicit.json"
        full.write_text(json.dumps({**rotor_spec(spec, "rpm"), "cases": explicit}))
        control = root / "explicit.wm"
        calibrate(full, executable, control, lambda_j=0.1)
        assert fitted.read_bytes() == control.read_bytes()
        check_calibration_sweep(original, executable, fitted)
        check_calibration_link_conflict(original, executable)
        del spec["cases"][0]["rotor"]
        original.write_text(json.dumps(spec))
        with np.testing.assert_raises_regex(ValueError, "rotor table"):
            calibrate(original, executable, root / "missing.wm", rotor_schedule="rpm")
        assert not (root / "missing.wm").exists()

        from evaluate_extrapolation import EXAMPLE, compare_rotor_calibration, digest

        protocol = dict(
            reference_zip_sha256=digest(EXAMPLE),
            native_solver_sha256="native",
            turbsim_sha256="wind",
            closed_loop_inputs_sha256={},
        )
        wind_record = dict(wind_sha256="same-box", wind_input_sha256="same-input")
        for split, seed in (("training", "1"), ("heldout", "2")):
            (root / split).mkdir()
            (root / split / "sources.json").write_text(
                json.dumps({**protocol, "seeds": {seed: wind_record}})
            )
        with np.testing.assert_raises_regex(ValueError, "disjoint"):
            compare_rotor_calibration(
                executable, root / "heldout", root / "training", root / "evidence"
            )
        assert not (root / "evidence").exists()


def check_material_isolation():
    """Exercise turbines sharing an FST and blades sharing a BeamDyn property table."""
    archive = Path(__file__).parent / "examples/nrel5mw/reference-data.zip"
    relative = Path("FarmInputs/Case.fstf")
    with tempfile.TemporaryDirectory() as tmp, ZipFile(archive) as data:
        folder = Path(tmp).resolve()
        for name in data.namelist():
            if name.startswith("fixed/case/"):
                data.extract(name, folder)
        source = folder / "fixed/case"
        farm = source / relative
        original = lines(farm)
        replace(original, scalar(original, "NumTurbines"), "2")
        row = (
            next(
                i for i, line in enumerate(original) if "WT_FASTInFile" in line.split()
            )
            + 2
        )
        original.insert(row + 1, original[row])
        farm.write_bytes("".join(original).encode("latin-1"))
        output = folder / "altered"
        active = prepare(source, relative, output, 2, 2, 0.35, 0.55, -0.01)
        np.testing.assert_allclose(
            active, [0.36098, 0.39350, 0.42602, 0.45855, 0.49106, 0.52358]
        )
        changed = lines(output / relative)
        assert changed[row] == original[row] and changed[row + 1] != original[row + 1]
        for file in source.rglob("*"):
            if file.is_file() and file != farm:
                assert (
                    file.read_bytes()
                    == (output / file.relative_to(source)).read_bytes()
                )

        def turbine_reference(index):
            token = list(TOKEN.finditer(changed[index]))[3]
            return inside(token, output / relative, output)

        def property_file(owner, label):
            return inside(scalar(lines(owner), label)[1], owner, output)

        shared, distinct = turbine_reference(row), turbine_reference(row + 1)
        for blade in (1, 3):
            label = f"BDBldFile({blade})"
            assert property_file(shared, label) == property_file(distinct, label)
        before = property_file(property_file(shared, "BDBldFile(2)"), "BldFile")
        after = property_file(property_file(distinct, "BDBldFile(2)"), "BldFile")
        assert before != after

        def station_rows(path):
            raw = lines(path)
            start = next(
                i for i, line in enumerate(raw) if "DISTRIBUTED PROPERTIES" in line
            )
            return [
                np.fromstring(line, sep=" ")
                for line in raw[start + 1 :]
                if line.strip()
            ]

        healthy, altered = station_rows(before), station_rows(after)
        assert len(healthy) == len(altered) and len(healthy) % 13 == 0
        for offset in range(0, len(healthy), 13):
            position = healthy[offset][0]
            np.testing.assert_equal(altered[offset][0], position)
            factor = 0.99 if 0.35 <= position <= 0.55 else 1.0
            np.testing.assert_allclose(
                altered[offset + 1 : offset + 7],
                np.array(healthy[offset + 1 : offset + 7]) * factor,
                rtol=1.0e-14,
            )
            np.testing.assert_array_equal(
                altered[offset + 7 : offset + 13], healthy[offset + 7 : offset + 13]
            )


def check_profile(backend, training, driver, initial, table):
    time = training.time
    zero = backend.run("rollout", 0, driver, initial)[:, 2:0:-1]
    for mode in ("infer", "infer-delta"):
        truth = backend.run("rollout", 0.014, driver, initial)[:, 2:0:-1]
        obs = truth.copy() if mode == "infer" else truth - zero
        obs[:, 0] += 0.001 * np.sin(time)
        obs[::4, 0] = np.nan
        obs[::3, 1] = np.nan
        measured = table("profile-obs", ["Moment", "Tip"], time, obs)
        args = backend, training, mode, driver, measured
        plain = infer_interval(*args, initial_state=initial)
        with patch.object(backend, "run", wraps=backend.run) as runs:
            assert infer_interval(*args, initial_state=initial, profile=0) == plain
            assert runs.call_count == (3 if mode == "infer-delta" else 2)
        result = infer_interval(*args, initial_state=initial, profile=5)
        assert {k: v for k, v in result.items() if k in plain} == plain
        assert set(result) - set(plain) == {
            "loss_profile", "grid_min_h", "profile_min_h", "monotone_toward",
        }
        sample = result["loss_profile"]
        grid = np.linspace(*backend.bounds, 5)
        np.testing.assert_array_equal(sample["h"], sorted([*grid, plain["h"]]))
        expected = []
        for point in sample["h"]:
            pred = backend.run("rollout", point, driver, initial)[:, 2:0:-1]
            residual = pred - obs
            if mode == "infer-delta":
                residual -= zero
            expected.append(np.nanmean((residual / backend.scales[::-1]) ** 2))
        np.testing.assert_allclose(sample["loss"], expected, rtol=1e-13, atol=0)
        grid_losses = [expected[sample["h"].index(x)] for x in grid]
        assert result["grid_min_h"] == grid[np.argmin(grid_losses)]
        assert result["profile_min_h"] == plain["h"]
        assert result["monotone_toward"] is None

    for invalid in (1, -1, True, 2.5):
        with np.testing.assert_raises_regex(ValueError, "profile"):
            infer_interval(*args, initial_state=initial, profile=invalid)

    for side, bound in zip(("lower", "upper"), backend.bounds):
        target = backend.run("rollout", bound, driver, initial)[:, 2:3]
        measured = table("bound-obs", ["Moment"], time, target)
        result = infer_interval(
            backend, training, "infer", driver, measured, initial_state=initial,
            start_h=bound, profile=5,
        )
        assert len(result["loss_profile"]["h"]) == 5
        assert result["monotone_toward"] == side
        assert result["grid_min_h"] == result["profile_min_h"] == bound


def check_profile_loss_guard(backend, training, driver, initial, obs):
    run = backend.run

    def wrong_loss(mode, *args):
        fit = run(mode, *args)
        if mode == "infer":
            fit[0, 2] += 1e-6
        return fit

    with patch.object(backend, "run", side_effect=wrong_loss):
        with np.testing.assert_raises_regex(ValueError, "final_loss"):
            infer_interval(backend, training, "infer", driver, obs, initial_state=initial, profile=3)


def check_reference_drivers(backend, training, driver, initial, obs, table):
    args = backend, training, "infer", driver, obs
    assert "reference_driver_differences" not in infer_interval(*args, initial_state=initial)
    drives = np.loadtxt(driver, skiprows=1)[:, 1:]
    offsets = np.column_stack((training.time, 2 - training.time))
    ref = table("reference", ["Pitch", "Wind"], training.time, (drives + offsets)[:, ::-1])
    result = infer_interval(*args, initial_state=initial, reference_drivers=ref)
    diffs = result["reference_driver_differences"]
    assert set(diffs) == {"Pitch", "Wind"}
    for values, name in zip(offsets.T, training.inputs):
        np.testing.assert_allclose(
            [diffs[name]["rms"], diffs[name]["max_abs"]],
            [np.sqrt(np.mean(values**2)), np.max(abs(values))],
        )
    ref = table("bad-clock", training.inputs, training.time + 0.01, drives)
    with np.testing.assert_raises_regex(ValueError, "clocks"):
        infer_interval(*args, initial_state=initial, reference_drivers=ref)


def check_interval_batch(backend, archive, driver, initial, observations):
    def cli(mode, *args):
        argv = ["uncertainty.py", mode, backend.binary, backend.path, *args, "--reference", archive]
        with patch("sys.argv", list(map(str, argv))), redirect_stdout(StringIO()) as output:
            interval_cli.main()
        return json.loads(output.getvalue())

    manifest = driver.parent / "batch.json"
    items, singles = [], []
    for mode, obs in observations.items():
        item = dict(mode=mode, drivers=driver.name, observations=obs.name, initial_state=initial.name)
        options = ["--initial-state", initial]
        if mode == "infer":
            item.update(id="absolute", start_h=0.005, reference_drivers=driver.name)
            options.extend(["--start-h", "0.005", "--reference-drivers", driver])
        else:
            item["profile"] = 0
        items.append(item)
        singles.append(cli(mode, driver, obs, *options, "--profile", item.get("profile", 3)))
        manifest.write_text(json.dumps(items))
        with patch.object(TrainingData, "load", wraps=TrainingData.load) as loads, patch.object(
            interval_cli, "WorldModel", wraps=WorldModel
        ) as models:
            assert cli("batch", manifest, "--profile", 3) == singles
            models.assert_called_once()
            loads.assert_called_once()
            assert loads.call_args.kwargs["paired"] == (mode == "infer-delta")


def check(executable):
    rng = np.random.default_rng(41)
    spec = dict(
        dt=0.025,
        stiffness_range=[-0.05, 0.05],
        modes=[[0.7, 0.055, 0.3], [2.1, 0.08, 0.6]],
        inputs=[
            dict(name="Wind", center=8.0, scale=1.5),
            dict(name="Pitch", center=0.0, scale=2.0),
        ],
        outputs=[dict(name="Tip"), dict(name="Moment")],
    )
    nb = 5 * 5
    w, wd, wh = rng.normal(size=(3, 2, nb))
    time = np.arange(121) * spec["dt"]
    drives = np.column_stack((8 + np.cos(time * 1.3), 0.35 * np.sin(time * 0.8)))
    du = rng.normal(size=drives.shape) * 0.1
    x = rng.normal(size=(2, 2, 2, 5)) * 0.1
    dx = rng.normal(size=x.shape) * 0.2
    h, dh, eps = 0.014, 0.27, 1.0e-5
    with tempfile.TemporaryDirectory(prefix="fastfarm-worldmodel-test-") as folder:
        d = Path(folder)
        model = d / "modal.wm"
        with model.open("w") as stream:
            write_model(stream, spec, [1, 2], w, wd, wh)

        def table(name, cols, times, data):
            path = d / name
            np.savetxt(
                path,
                np.column_stack((times, data)),
                fmt="%.17g",
                comments="",
                header="Time " + " ".join(cols),
            )
            return path

        def state(name, arr):
            path = d / name
            with path.open("w") as stream:
                stream.write("FASTFARM_MODAL_STATE_2\n5 2\n")
                np.savetxt(stream, arr.reshape(-1, 5), fmt="%.17g")
            return path

        def run(mode, stiffness, inputs, name, *extra, ok=True):
            output = d / name
            cp = subprocess.run(
                [
                    str(executable),
                    "--world-model",
                    mode,
                    str(model),
                    str(stiffness),
                    str(inputs),
                    str(output),
                    *map(str, extra),
                ],
                text=True,
                capture_output=True,
            )
            if ok:
                if cp.returncode:
                    raise RuntimeError(cp.stderr + cp.stdout)
                if mode == "state":
                    return output
                return np.loadtxt(output, skiprows=1, ndmin=2)
            if not cp.returncode or output.exists():
                raise AssertionError(f"invalid {mode} input accepted")

        controls = ["Wind", "Pitch"]
        driver = table("u", controls, time, drives)
        direction = table("du", controls, time, du)
        initial, dinitial = state("x", x), state("dx", dx)
        full = run("rollout", h, driver, "base", initial)

        def compare_jvp(health_dir, control_dir, init_dir, tag):
            dirs = table("dir" + tag, controls, time, control_dir)
            init_dirs = state("dx" + tag, init_dir)
            tangent = run(
                "tangent",
                h,
                driver,
                "tangent" + tag,
                health_dir,
                dirs,
                initial,
                init_dirs,
            )[:, 3:]
            predictions = []
            for sign in (1, -1):
                uname = tag + str(sign)
                xs = state("xs" + uname, x + sign * eps * init_dir)
                us = table(
                    "us" + uname, controls, time, drives + sign * eps * control_dir
                )
                predictions.append(
                    run("rollout", h + sign * eps * health_dir, us, "pred" + uname, xs)[
                        :, 1:3
                    ]
                )
            fd = (predictions[0] - predictions[1]) / (2 * eps)
            np.testing.assert_allclose(tangent, fd, rtol=2e-7, atol=2e-8)

        compare_jvp(1.0, 0 * du, 0 * dx, "H")
        compare_jvp(0.0, du, 0 * dx, "U")
        compare_jvp(0.0, 0 * du, dx, "X")
        compare_jvp(dh, du, dx, "all")

        cases, endpoints = {}, {}
        for tag, step in (("minus", -0.02), ("healthy", 0.0), ("plus", 0.02)):
            u = table(tag + "-controls", controls, time, drives + step * du)
            features = run("basis", step, u, tag + "-basis")[:, 1:]
            response = run("rollout", step, u, tag + "-response")
            cases[tag] = (step, time, features, response[:, 1:3], "group")
            if step:
                endpoints[step] = (tag + "2", u, response)
        base = cases["healthy"][2][:, :nb]
        jac = healthy_tangent_basis(base, du / [1.5, 2.0], spec["modes"], spec["dt"])
        expected_jvp = run("tangent", 0, driver, "healthy-jvp", 1, direction)[:, 3:]
        np.testing.assert_allclose(
            jac @ np.hstack((w, wd, wh)).T, expected_jvp, rtol=2e-13, atol=2e-13
        )

        arguments = (cases, [("minus", "plus")], 0.003, 0.05, 5, 2.0)
        plain = fit(*arguments)
        for old, zero_weight in zip(plain, fit(*arguments, lambda_j=0)):
            np.testing.assert_array_equal(old, zero_weight)
        weight = 3.0
        scales, healthy, dynamic, material = fit(
            *arguments, lambda_j=weight, modes=spec["modes"], dt=spec["dt"]
        )
        np.testing.assert_array_equal(plain[0], scales)
        np.testing.assert_array_equal(plain[1], healthy)
        secant = (cases["plus"][2] - cases["minus"][2]) / 0.04
        native_j = (cases["plus"][3] - cases["minus"][3]) / 0.04
        design = np.vstack((secant[:, nb:], np.sqrt(weight) * jac[:, nb:]))
        target = np.vstack(
            (
                native_j - secant[:, :nb] @ healthy.T,
                np.sqrt(weight) * (native_j - jac[:, :nb] @ healthy.T),
            )
        )
        penalty = np.where(np.arange(2 * nb) % 5 == 0, 1.0, 2.0)
        expected = np.linalg.solve(
            design.T @ design + len(time) * 0.05 * np.diag(penalty**2),
            design.T @ target,
        )
        np.testing.assert_allclose(
            np.hstack((dynamic, material)).T, expected, rtol=3e-11, atol=1e-12
        )
        for invalid in (-1, np.nan, np.inf):
            with np.testing.assert_raises_regex(ValueError, "lambda_j"):
                fit(*arguments, lambda_j=invalid)
        other_group = {**cases, "healthy": (*cases["healthy"][:4], "other")}
        with np.testing.assert_raises_regex(ValueError, "matching healthy"):
            fit(
                other_group,
                *arguments[1:],
                lambda_j=1,
                modes=spec["modes"],
                dt=spec["dt"],
            )
        seed = rng.normal(size=(len(time), 2))
        cot = table("cot", ["Tip", "Moment"], time, seed)
        adjout = d / "adj"
        subprocess.run(
            [
                str(executable),
                "--world-model",
                "adjoint",
                str(model),
                str(h),
                str(driver),
                str(adjout),
                str(cot),
                str(initial),
            ],
            check=True,
        )
        with adjout.open() as stream:
            assert stream.readline().strip() == "FASTFARM_MODAL_ADJOINT_1"
            gh = float(stream.readline().split()[1])
            n = int(stream.readline())
            assert stream.readline().split() == ["Time", "Wind", "Pitch"]
            gu = np.loadtxt([next(stream) for _ in range(n)])[:, 1:]
            assert stream.readline().strip() == "FASTFARM_MODAL_STATE_2"
            assert stream.readline().split() == ["5", "2"]
            gx = np.loadtxt(stream).reshape(x.shape)
        tangent = run(
            "tangent", h, driver, "inner_product", dh, direction, initial, dinitial
        )[:, 3:]
        np.testing.assert_allclose(
            np.sum(tangent * seed),
            dh * gh + np.sum(du * gu) + np.sum(dx * gx),
            rtol=3e-12,
            atol=3e-12,
        )
        cut = 52
        first = table("first", controls, time[: cut + 1], drives[: cut + 1])
        second = table("second", controls, time[cut:], drives[cut:])
        saved = run("state", h, first, "restart", initial)
        resumed = run("rollout", h, second, "resumed", saved)
        # A fixed saved state carries no derivative of the elapsed history.
        np.testing.assert_allclose(
            full[cut:, 1:3], resumed[:, 1:3], rtol=1e-13, atol=1e-13
        )
        from initialize import initialize

        true_x = np.zeros_like(x)
        true_x[:, :, :, 0] = rng.normal(size=(1, 2, 2)) * 0.2
        true_state = state("hidden", true_x)
        real = run("rollout", h, driver, "with_hidden", true_state)
        past = table(
            "pastobs", ["Tip", "Moment"], time[: cut + 1], real[: cut + 1, 1:3]
        )
        inferred = d / "initialized"
        initialize(model, h, first, past, executable, inferred, ridge=1e-11)
        forecast = run("rollout", h, second, "from_history", inferred)
        np.testing.assert_allclose(
            forecast[:, 1:3], real[cut:, 1:3], rtol=3e-7, atol=3e-7
        )
        zero = run("rollout", 0.0, driver, "healthy", initial)
        rest = run("rollout", 0.0, driver, "healthy-from-rest")
        archive = d / "synthetic.zip"
        offsets = {"a": -0.002, "b": 0.002}

        def archive_case(bundle, group, tag, inputs, values):
            path = d / "native.out"
            np.savetxt(
                path,
                np.column_stack((time, values)),
                header="Time Tip Moment\n(s) (m) (N-m)",
                comments="",
            )
            bundle.write(path, f"train/{group}/{tag}/native.out")
            bundle.write(inputs, f"train/{group}/{tag}/drivers.tsv")

        with ZipFile(archive, "w") as bundle:
            outputs = [dict(name="Tip", unit="(m)"), dict(name="Moment", unit="(N-m)")]
            bundle.writestr(
                "calibration.json", json.dumps({**spec, "outputs": outputs})
            )
            for group, offset in offsets.items():
                native = rest[:, 1:3] + offset * rest[:, 3:]
                archive_case(bundle, group, "healthy", driver, native)
            bundle.writestr(
                "test/unused/healthy/native.out", "excluded from calibration"
            )
        backend = WorldModel(executable, model)
        healthy_only = TrainingData.load(backend, archive)
        np.testing.assert_allclose(
            healthy_only.residuals[1], 0.002 * rest[:, 3:], atol=1e-14
        )
        with np.testing.assert_raises_regex(ValueError, "paired"):
            healthy_only.paired_window(time, ["Tip"], h)
        expected = {}
        with ZipFile(archive, "a") as bundle:
            for step, (tag, u, response) in endpoints.items():
                zero_on_target = run("rollout", 0, u, tag + "-zero")[:, 1:3]
                feedback = (zero_on_target - rest[:, 1:3]) / step
                assert np.linalg.norm(feedback) > 0
                expected[step] = []
                for group, offset in offsets.items():
                    gain = 10 * offset
                    native = (
                        response[:, 1:3] + offset * rest[:, 3:]
                        + step * gain * response[:, 3:]
                    )
                    archive_case(bundle, group, tag, u, native)
                    expected[step].append(feedback + gain * response[:, 3:])
        training = TrainingData.load(backend, archive)
        np.testing.assert_array_equal(training.residuals, healthy_only.residuals)
        for step, (_, _, response) in endpoints.items():
            gains, slopes = training.paired_window(
                time[1::3], ["Moment", "Tip"], step / 2
            )
            np.testing.assert_allclose(
                gains, np.array(expected[step])[:, 1::3, ::-1], atol=1e-12
            )
            for slope in slopes:
                np.testing.assert_array_equal(slope, response[1::3, 3:][:, ::-1])
        for mode, signal in [
            ("infer", full[:, 1:2]),
            ("infer-delta", full[:, 1:2] - zero[:, 1:2]),
        ]:
            obs = signal.copy()
            obs[::4] = np.nan
            measured = table(mode + "obs", ["Tip"], time, obs)
            estimate = run(mode, 0.0, driver, mode + "result", measured, initial)[0, 0]
            np.testing.assert_allclose(estimate, h, rtol=0, atol=1e-8)
            uncertainty = infer_interval(
                backend, training, mode, driver, measured, initial_state=initial
            )
            assert uncertainty["status"] == "ok" and not uncertainty["at_bound"]
            np.testing.assert_allclose(uncertainty["h"], estimate, atol=1e-12)
            assert uncertainty["interval90"][0] < h < uncertainty["interval90"][1]
            assert uncertainty["model_sd_h"] > 0 and uncertainty["residual_sd_h"] < 1e-8
        observations = {mode: d / (mode + "obs") for mode in ("infer", "infer-delta")}
        check_profile(backend, training, driver, initial, table)
        check_profile_loss_guard(backend, training, driver, initial, observations["infer"])
        check_reference_drivers(backend, training, driver, initial, observations["infer"], table)
        check_interval_batch(backend, archive, driver, initial, observations)
        run("rollout", 0.9, driver, "outside", ok=False)
        run(
            "rollout",
            0.0,
            table("badclock", controls, time * 2, drives),
            "badtime",
            ok=False,
        )
        run(
            "rollout",
            0.0,
            table("badcols", controls[::-1], time, drives),
            "badname",
            ok=False,
        )
        missing = table("missing", ["Tip"], time, np.full((len(time), 1), np.nan))
        run("infer", 0.0, driver, "unobserved", missing, ok=False)


NMODE = 5


class PhysicsCase:
    """Synthetic rotor with a five-dimensional span closed under rotation about the blade axis.

    Lateral shapes come in x/y pairs. The fifth shape is axial, so the pitch-rate turn annihilates
    it and its transverse slope is zero. Orthogonal mixing preserves closure and mass normalization,
    making the moving-pitch conservation check independent of modal truncation.
    """

    gear, efficiency, gravity, dt = 97.0, 0.944, 9.81, 0.025
    tilt, cone = np.deg2rad([-5.0, -2.5])

    def __init__(self, rng):
        s = np.linspace(0, 60, 61)
        self.radius = s + 1.5
        weight = np.full(len(s), s[1])
        weight[[0, -1]] /= 2
        line_mass = 600 * np.exp(-s / 30)
        self.mass = line_mass * weight
        plain = np.column_stack((s**2, s**3))
        lower = np.linalg.cholesky(plain.T * self.mass @ plain)
        lateral = np.linalg.solve(lower, plain.T).T
        slope = np.linalg.solve(lower, np.column_stack((2 * s, 3 * s**2)).T).T
        mix = np.linalg.qr(rng.normal(size=(NMODE, NMODE)))[0]
        axes = np.eye(3)[:2]
        shapes = np.zeros((len(s), 3, NMODE))
        slopes = np.zeros_like(shapes)
        shapes[:, :, :-1] = np.einsum("sa,bk->skab", lateral, axes).reshape(len(s), 3, -1)
        slopes[:, :, :-1] = np.einsum("sa,bk->skab", slope, axes).reshape(len(s), 3, -1)
        shapes[:, 2, -1] = s / np.sqrt(self.mass @ s**2)
        self.shape = shapes @ mix
        transverse = slopes @ mix
        self.arm = np.einsum("s,ski->ki", self.mass * self.radius, self.shape)
        self.part = np.einsum("s,ski->ki", self.mass, self.shape)
        self.pair = np.einsum("s,ski,slj->klij", self.mass, self.shape, self.shape)

        def stiffening(load):
            tail = np.r_[np.cumsum(((load[1:] + load[:-1]) / 2 * np.diff(s))[::-1])[::-1], 0]
            return np.einsum("s,ski,skj->ij", weight * tail, transverse, transverse)

        self.kt, self.kw = stiffening(line_mass * self.radius), stiffening(line_mass)
        self.k0 = mix.T @ np.diag([19.0, 46.0, 160.0, 220.0, 320.0]) @ mix
        zone = rng.normal(size=(6, NMODE))
        self.kz = zone.T @ zone
        self.c0, self.cz = 0.004 * self.k0, 0.004 * self.kz
        self.rigid = np.cos(self.cone) ** 2 * self.mass @ self.radius**2
        self.rotor_inertia = 3 * self.rigid + 1e6
        self.generator_inertia = 5e6 / self.gear**2
        self.shaft_stiffness, self.shaft_damping = 8.67637e8, 6.215e6

    def model(self, folder, name, damping=1.0, gravity=None, speed=9.0, substeps=4, channels=None):
        values = dict(
            k0=self.k0, kz=self.kz, c0=damping * self.c0, cz=damping * self.cz, kt=self.kt, kw=self.kw,
            arm=self.arm, part=self.part, pair=self.pair, rotor_inertia=self.rotor_inertia, gear=self.gear,
            generator_inertia=self.generator_inertia, shaft_stiffness=self.shaft_stiffness,
            shaft_damping=damping * self.shaft_damping,
            efficiency=self.efficiency, tilt=np.rad2deg(self.tilt), cone=np.rad2deg(self.cone),
            gravity=self.gravity if gravity is None else gravity, azimuth=40.0, speed=speed,
            dt=self.dt, substeps=substeps, stiffness_range=(-0.05, 0.05),
        )
        path = folder / name
        write_physics(path, values, channels or self.channels())
        return path

    def channels(self):
        tip = self.shape[-1]
        rows = [(f"B{b}{n}", "displacement", b, tip[a]) for b in (1, 2, 3) for a, n in enumerate(("Flap", "Edge"))]
        rows += [(f"B{b}{n}Vel", "velocity", b, tip[a]) for b in (1, 3) for a, n in enumerate(("Flap", "Edge"))]
        zero = np.zeros(NMODE)
        rows += [("ShaftTwist_rad", "twist", 0, zero), ("GenSpeed", "gen_speed", 0, zero)]
        return rows + [("Azimuth", "azimuth", 0, zero), ("RotSpeed", "speed", 0, zero), ("GenPwr", "power", 0, zero)]

    def every_state(self):
        rows = [(f"q{b}{i}", "displacement", b, np.eye(NMODE)[i]) for b in (1, 2, 3) for i in range(NMODE)]
        rows += [(f"v{b}{i}", "velocity", b, np.eye(NMODE)[i]) for b in (1, 2, 3) for i in range(NMODE)]
        rows += [("Azimuth", "azimuth", 0, np.zeros(NMODE)), ("RotSpeed", "speed", 0, np.zeros(NMODE))]
        return rows + [("ShaftTwist_rad", "twist", 0, np.zeros(NMODE)), ("GenSpeed", "gen_speed", 0, np.zeros(NMODE))]

    def gravity_axes(self, psi):
        """Weight per unit mass in root axes at zero pitch."""
        tilt, cone = self.tilt, self.cone
        down = np.array([np.sin(tilt), 0, np.cos(tilt)])  # -gravity direction in shaft axes at psi = 0
        about = np.array([down[0], np.sin(psi) * down[2], np.cos(psi) * down[2]])
        lean = np.array([[np.cos(cone), 0, -np.sin(cone)], [0, 1, 0], [np.sin(cone), 0, np.cos(cone)]])
        return -self.gravity * lean @ about

    def invariants(self, row, pitch, weight=True):
        """Angular momentum about the shaft and energy of a free, undamped, healthy rotor."""
        q, v = row[:-4].reshape(2, 3, NMODE)
        psi, omega = np.deg2rad(row[-4]), row[-3] * np.pi / 30
        spun = np.cos(self.cone) ** 2 * omega
        twist, generator = row[-2], row[-1] * np.pi / 30
        momentum = self.rotor_inertia * omega + self.gear * self.generator_inertia * generator
        energy = (self.rotor_inertia * omega**2 + self.generator_inertia * generator**2 + self.shaft_stiffness * twist**2) / 2
        for b in range(3):
            cos, sin = np.cos(pitch[b]), np.sin(pitch[b])
            turn = np.array([[cos, -sin, 0], [sin, cos, 0], [0, 0, 1]])
            axis = turn @ [np.cos(self.cone), 0, np.sin(self.cone)]
            place = self.shape @ q[b] + self.radius[:, None] * [0, 0, 1]
            # The state velocity is relative to axes that turn with the rotor but not with the pitch.
            speed = self.shape @ v[b] + omega * np.cross(axis, place)
            shortened = q[b] @ self.kt @ q[b]
            momentum += self.mass @ (np.cross(place, speed) @ axis) - self.rigid * omega - spun * shortened
            energy += self.mass @ (speed**2).sum(1) / 2 - self.rigid * omega**2 / 2 - spun * omega * shortened / 2
            energy += q[b] @ self.k0 @ q[b] / 2
            if weight:
                pull = turn @ self.gravity_axes(psi + 2 * np.pi * b / 3)
                energy += pull[2] * q[b] @ self.kw @ q[b] / 2 - pull @ self.part @ q[b]
        return momentum, energy


def check_physics(executable):
    rng = np.random.default_rng(73)
    case = PhysicsCase(rng)
    names = [f"PitchB{b}_deg" for b in (1, 2, 3)] + ["GenTq_kNm"] + [f"AeroTqB{b}_kNm" for b in (1, 2, 3)]
    names += [f"AeroB{b}Mode{i}" for b in (1, 2, 3) for i in range(1, NMODE + 1)]
    rotor = ["Azimuth_deg", "RotSpeed_rpm"]
    count, eps, h, dh = 121, 1.0e-5, 0.014, 0.27
    time = np.arange(count) * case.dt
    nforce = 3 * NMODE
    waves = np.sin(time[:, None] * rng.uniform(0.5, 5, len(names)) + rng.uniform(0, 6, len(names)))
    drives = waves * np.r_[[4.0] * 3, 3.0, [400.0] * 3, [40.0] * nforce]
    drives += np.r_[[3.0, 2.0, 5.0], 40.0, [1300.0] * 3, np.tile(100 * case.shape[-1, 0] / 0.03, 3)]
    speed = 9 + 0.3 * np.sin(1.1 * time)
    azimuth = 200 + 6 * np.r_[0, np.cumsum((speed[1:] + speed[:-1]) / 2 * case.dt)]
    given = np.column_stack((drives, azimuth, speed))
    du = rng.normal(size=given.shape) * np.r_[[0.3] * 3, 1.0, [100.0] * 3, [10.0] * nforce, 2.0, 0.2]
    start = np.r_[3.6, 0.95, 0.002, 91.0, rng.normal(size=2 * nforce) * np.tile(np.repeat([40.0, 20.0], NMODE), 3)]
    dstart = rng.normal(size=start.size) * np.r_[0.1, 0.05, 0.001, 1.0, [4.0] * (2 * nforce)]
    with tempfile.TemporaryDirectory(prefix="fastfarm-physics-test-") as folder:
        d = Path(folder)
        model = case.model(d, "rotor.wm")
        outputs = [x[0] for x in case.channels()]
        serial = iter(range(10**6))

        def table(data, columns=None, times=None):
            data = np.asarray(data, float)
            path = d / f"table{next(serial)}"
            columns = columns or (names + rotor)[: data.shape[1]]
            np.savetxt(
                path, np.column_stack((time[: len(data)] if times is None else times, data)),
                fmt="%.17g", comments="", header="Time " + " ".join(columns),
            )
            return path

        def state(values):
            path = d / f"state{next(serial)}"
            rows = [np.r_[values[:4], 0., 0., 0.], *values[4:].reshape(6, NMODE)]
            text = "".join(" ".join(f"{x:.17g}" for x in row) + "\n" for row in rows)
            path.write_text("FASTFARM_PHYSICS_STATE_4\n" + text)
            return path

        def command(mode, health, inputs, *extra, using=model):
            output = d / f"out{next(serial)}"
            arguments = [executable, "--world-model", mode, using, health, inputs, output, *extra]
            return output, subprocess.run([str(x) for x in arguments], text=True, capture_output=True)

        def run(mode, *arguments, **options):
            output, done = command(mode, *arguments, **options)
            if done.returncode:
                raise RuntimeError(done.stderr + done.stdout)
            return output if mode in ("state", "adjoint") else np.loadtxt(output, skiprows=1, ndmin=2)[:, 1:]

        def rejected(expected, mode, *arguments, **options):
            output, done = command(mode, *arguments, **options)
            assert done.returncode and not output.exists(), f"accepted: {expected}"
            assert expected in done.stderr + done.stdout, done.stderr + done.stdout

        ny = len(outputs)
        # Turns, 10 rpm and MW bring every channel to order one, where a central difference in double
        # precision can resolve the tolerance below.
        size = np.r_[np.ones(ny - 5), 0.01, 1000, 360, 10, 1000]
        for columns in (len(names), len(names) + len(rotor)):
            u, du_here = given[:, :columns], du[:, :columns]
            for resumed in (False, True):

                def rollout(health, inputs, x):
                    return run("rollout", health, table(inputs), *([state(x)] if resumed else []))[:, :ny]

                def tangent(health, inputs, x):
                    extra = [state(start), state(x)] if resumed else []
                    return run("tangent", h, table(u), health, table(inputs), *extra)[:, ny:]

                for health, inputs, x in (
                    (1.0, 0 * du_here, 0 * dstart),
                    (0.0, du_here, 0 * dstart),
                    (0.0, 0 * du_here, dstart),
                    (dh, du_here, dstart),
                ):
                    if not (health or inputs.any() or resumed):
                        continue
                    ends = [rollout(h + e * health, u + e * inputs, start + e * x) for e in (eps, -eps)]
                    np.testing.assert_allclose(
                        tangent(health, inputs, x) / size, (ends[0] - ends[1]) / (2 * eps) / size,
                        rtol=2e-7, atol=2e-8,
                    )
                seed = rng.normal(size=(count, ny))
                extra = [state(start)] if resumed else []
                with run("adjoint", h, table(u), table(seed, outputs), *extra).open() as stream:
                    assert stream.readline().strip() == "FASTFARM_PHYSICS_ADJOINT_4"
                    gh, n = float(stream.readline().split()[1]), int(stream.readline())
                    assert stream.readline().split() == ["Time", *(names + rotor)[:columns]]
                    gu = np.loadtxt([next(stream) for _ in range(n)])[:, 1:]
                    assert stream.readline().strip() == "FASTFARM_PHYSICS_STATE_4"
                    gx = np.array(stream.read().split(), float)
                    np.testing.assert_array_equal(gx[4:7], np.zeros(3))
                    gx = np.r_[gx[:4], gx[7:]]
                np.testing.assert_allclose(
                    np.sum(tangent(dh, du_here, dstart) * seed),
                    dh * gh + np.sum(du_here * gu) + resumed * dstart @ gx,
                    rtol=3e-12, atol=3e-12,
                )

            # Restart, also across a driver azimuth that starts again at a whole turn.
            whole = run("rollout", h, table(u), state(start))[:, :ny]
            cuts = [52]
            if columns == given.shape[1]:
                cuts.append(np.flatnonzero(u[:, -2] >= 360)[0])
            for cut in cuts:
                saved = run("state", h, table(u[: cut + 1]), state(start))
                for wrapped in (False, True):
                    rest = u[cut:].copy()
                    if wrapped and columns == given.shape[1]:
                        rest[:, -2] %= 360
                        if cut == cuts[0]:
                            assert np.diff(rest[:, -2]).min() < -300
                        else:
                            assert rest[0, -2] < 180
                    again = run("rollout", h, table(rest, times=time[cut:]), saved)[:, :ny]
                    np.testing.assert_allclose(whole[cut:], again, rtol=1e-13, atol=1e-13)

            # Stiffness from the blade 1 displacements alone.
            seen = whole[:, :2].copy()
            seen[::4] = np.nan
            healthy = run("rollout", 0.0, table(u), state(start))[:, :2]
            for mode, signal in (("infer", seen), ("infer-delta", seen - healthy)):
                output, done = command(mode, 0.0, table(u), table(signal, outputs[:2]), state(start))
                assert not done.returncode, done.stderr + done.stdout
                estimate = np.loadtxt(output, skiprows=1, ndmin=2)[0, 0]
                np.testing.assert_allclose(estimate, h, rtol=0, atol=1e-8)

        # Both modes integrate the generator even when rotor motion is supplied.
        for u in (drives, given):
            series = run("rollout", 0.0, table(u))[:, :ny]
            generator = series[:, outputs.index("GenSpeed")]
            twist = series[:, outputs.index("ShaftTwist_rad")]
            np.testing.assert_allclose(generator[0], case.gear * series[0, outputs.index("RotSpeed")], rtol=1e-14)
            assert twist[0] == 0 and np.ptp(twist) > 0
            np.testing.assert_allclose(series[:, -1], case.efficiency * u[:, 3] * generator * np.pi / 30, rtol=1e-13, atol=0)
            idle = u.copy()
            idle[:, 3] = 0
            np.testing.assert_array_equal(run("rollout", 0.0, table(idle))[:, ny - 1], 0)

        # One step per row exposes the midpoint directly. Check each shaft equation in SI units.
        single = case.model(d, "single.wm", substeps=1)
        for u in (drives, given):
            y = run("rollout", h, table(u), state(start), using=single)
            theta = y[:, outputs.index("ShaftTwist_rad")]
            gen = y[:, outputs.index("GenSpeed")] * np.pi / 30
            omega = y[:, outputs.index("RotSpeed")] * np.pi / 30

            def midpoint(a):
                return (a[1:] + a[:-1]) / 2

            slip = midpoint(omega - gen / case.gear)
            torque = case.shaft_stiffness * midpoint(theta) + case.shaft_damping * slip
            np.testing.assert_allclose(np.diff(theta), case.dt * slip, rtol=1e-12, atol=1e-15)
            np.testing.assert_allclose(
                np.diff(gen), case.dt * (torque / case.gear - 1000 * midpoint(u[:, 3])) / case.generator_inertia,
                rtol=1e-12, atol=1e-13,
            )

        # A standing rotor keeps the static deflection under its own weight.
        still = np.zeros_like(given)
        still[:, -2] = 75
        rest = run("rollout", h, table(still))[:, :ny]
        expected = []
        for b in range(3):
            pull = case.gravity_axes(np.deg2rad(75 + 120 * b))
            stiffness = case.k0 + h * (b == 0) * case.kz + pull[2] * case.kw
            expected += list(case.shape[-1, :2] @ np.linalg.solve(stiffness, pull @ case.part))
        np.testing.assert_allclose(rest[:, :6], np.tile(expected, (count, 1)), rtol=1e-11, atol=1e-12)
        np.testing.assert_allclose(rest[:, 6:10], 0, atol=1e-11)

        # A free, undamped rotor keeps its energy under gravity at fixed pitch, and its angular
        # momentum without gravity while the pitch moves. The step error falls with its square.
        unloaded = np.zeros_like(drives)
        fixed, moving = unloaded.copy(), unloaded.copy()
        fixed[:, :3] = [3.0, -8.0, 15.0]
        moving[:, :3] = 15 * np.sin(time[:, None] * [2.1, 1.3, 1.7] + [0, 1, 2])
        for number, gravity, u in ((1, case.gravity, fixed), (0, 0.0, moving), (0, 0.0, fixed), (1, 0.0, fixed)):
            drift = []
            for substeps in (8, 16):
                undamped = case.model(
                    d, f"free{next(serial)}", damping=0, gravity=gravity, substeps=substeps, channels=case.every_state()
                )
                rows = run("rollout", 0.0, table(u), state(start), using=undamped)[:, :start.size]
                kept = [case.invariants(r, np.deg2rad(p), gravity > 0)[number] for r, p in zip(rows, u)]
                drift.append(abs(np.array(kept) - kept[0]).max() / abs(kept[0]))
            print(f"{('momentum', 'energy')[number]}, g={gravity}, moving={u is moving}: {drift}, ratio={drift[0]/drift[1]}")
            assert drift[0] < 1e-5 and 3.6 < drift[0] / drift[1] < 4.4, drift

        # A constant rotor keeps the once-per-turn weight response for ten minutes.
        long_time = np.arange(24001) * case.dt
        steady = np.zeros((len(long_time), given.shape[1]))
        steady[:, -2], steady[:, -1] = 54 * long_time, 9
        edge = run("rollout", 0.0, table(steady, times=long_time))[:, outputs.index("B1Edge")]
        turns = np.exp(-1j * np.deg2rad(54 * long_time))
        early, late = (abs(np.mean((edge * turns)[(long_time >= a) & (long_time < a + 40)])) for a in (100, 560))
        assert early > 0 and abs(late / early - 1) <= 0.01

        text = model.read_text()
        shaft = next(line for line in text.splitlines() if line.startswith("shaft "))
        for old, new, expected in (
            (shaft, "shaft 0 1 1", "invalid shaft constants"),
            (shaft, "shaft 1 0 1", "invalid shaft constants"),
            (shaft, "shaft 1 1 -1", "invalid shaft constants"),
            ("aerodynamics given", "aerodynamics other", "unsupported aerodynamics"),
            ("substeps 4", "substeps 0", "invalid substep count"),
            ("substeps 4", "substeps 2.5", "invalid substep count"),
            ("\nkw\n", "\nkc\n", "expected physics matrix: kw"),
            ("B1Flap 1 displacement 1", "B1Flap 1 displacement 4", "invalid output blade"),
            ("B1Flap 1 displacement 1", "B1Flap 1 strain 1", "unknown physics output kind"),
        ):
            broken = d / f"broken{next(serial)}"
            assert text.count(old) == 1
            broken.write_text(text.replace(old, new))
            rejected(expected, "rollout", 0.0, table(drives), using=broken)
        rejected("outside model range", "rollout", 0.9, table(drives))
        rejected("time step differs", "rollout", 0.0, table(drives, times=2 * time))
        rejected("names/order differ", "rollout", 0.0, table(drives, names[::-1]))
        rejected("unexpected driver count", "rollout", 0.0, table(given[:, :-1]))
        rejected("driver columns", "tangent", 0.0, table(drives), 1, table(du))
        rejected("basis needs a modal model", "basis", 0.0, table(drives))
        rejected("no finite observations", "infer", 0.0, table(drives), table(np.full((count, 1), np.nan), ["B1Flap"]))
        wrong = d / "wrong-state"
        assert text.count("FASTFARM_PHYSICS_4") == 1
        for version, model_gap, state_gap in (
            (1, "shaft parameters", "shaft states"),
            (2, "edge mode 2", "edge mode 2"),
            (3, "yaw parameters", "yaw states"),
        ):
            header = f"FASTFARM_PHYSICS_{version}"
            broken = d / f"model-v{version}"
            broken.write_text(text.replace("FASTFARM_PHYSICS_4", header))
            expected = f"unsupported {header}: missing {model_gap}, rebuild the model"
            rejected(expected, "rollout", 0.0, table(drives), using=broken)
            header = f"FASTFARM_PHYSICS_STATE_{version}"
            wrong.write_text(header + "\n")
            expected = f"unsupported {header}: missing {state_gap}, regenerate the state"
            rejected(expected, "rollout", 0.0, table(drives), wrong)
            rejected(expected, "tangent", h, table(given), dh, table(du), state(start), wrong)
        wrong.write_text("FASTFARM_PHYSICS_ADJOINT_3\n")
        rejected("missing yaw gradients, rerun adjoint", "rollout", 0.0, table(drives), wrong)
        wrong.write_text("FASTFARM_PHYSICS_STATE_4\n0 1\n" + ("0 " * NMODE + "\n") * 6)
        rejected("unexpected number of numeric fields", "rollout", 0.0, table(drives), wrong)
        wrong.write_text("FASTFARM_MODAL_STATE_2\n5 2\n")
        rejected("invalid initial state", "rollout", 0.0, table(drives), wrong)


def check_modal_reference(executable, reference):
    """Compare all command outputs byte for byte on the same blade1.wm inputs."""
    example = Path(__file__).resolve().parent / "examples/nrel5mw"
    with tempfile.TemporaryDirectory() as folder, ZipFile(example / "reference-data.zip") as bundle:
        d = Path(folder)
        drivers = d / "drivers.tsv"
        drivers.write_bytes(bundle.read("test/s137/plus1_5/drivers.tsv"))

        def compare(mode, *args, h="0.015"):
            outputs = []
            for index, binary in enumerate((reference, executable)):
                output = d / f"{mode}-{h}-{index}"
                command = [binary, "--world-model", mode, example / "blade1.wm", h, drivers, output, *args]
                subprocess.run(command, check=True, capture_output=True)
                outputs.append(output)
            assert outputs[0].read_bytes() == outputs[1].read_bytes(), mode
            return outputs[0]

        for mode in ("state", "basis"):
            compare(mode)
        compare("tangent", "0.25", drivers)
        prediction, healthy = compare("rollout"), compare("rollout", h="0")
        with prediction.open() as stream:
            columns = stream.readline().split()
        width = (len(columns) + 1) // 2
        observed = np.loadtxt(prediction, skiprows=1)[:, :width]
        delta = observed.copy()
        delta[:, 1:] -= np.loadtxt(healthy, skiprows=1)[:, 1:width]
        for name, values in (("observed", observed), ("delta", delta)):
            np.savetxt(d / name, values, header=" ".join(columns[:width]), comments="")
        compare("adjoint", d / "observed")
        compare("infer", d / "observed", h="0")
        compare("infer-delta", d / "delta", h="0")
        print("blade1.wm: all seven commands match the reference byte for byte.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fastfarm", type=Path)
    parser.add_argument("--modal-reference", type=Path, help="FAST.Farm executable for byte comparisons on blade1.wm")
    args = parser.parse_args()
    executable = args.fastfarm.resolve(strict=True)
    if args.modal_reference:
        check_modal_reference(executable, args.modal_reference.resolve(strict=True))
    check(executable)
    check_physics(executable)
    check_rotor_schedules(executable)
    check_calibration_preflight(executable)
    check_interval()
    check_synthetic_observations()
    check_material_isolation()
    print(
        "Passed JVPs, gradient-supervised calibration, adjoint inner product, restart, "
        "history initialization, inversion, stiffness intervals, loss profiles, "
        "reference driver differences, batch intervals, material isolation, "
        "rotor scheduling, lambda sweeps, physics model derivatives, restart, "
        "conservation laws and invalid-input checks."
    )
