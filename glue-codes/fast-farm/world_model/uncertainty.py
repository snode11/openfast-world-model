"""Stiffness intervals and coverage checks using the compiled FAST.Farm world model."""

import argparse
from dataclasses import dataclass, field
import json
from pathlib import Path
import subprocess
import tempfile
from zipfile import Path as ZipPath, ZipFile

import numpy as np
from scipy.signal import lfilter
from scipy.special import erf, erfinv
from scipy.stats import binomtest, truncnorm

from calibrate import native_channels
from evaluate_stiffness import EXAMPLE, TARGETS
from initialize import read_heads


MODES = ("infer-delta", "infer")
PAIR_STEP = 0.02
PAIR_CASES = (("minus2", -PAIR_STEP), ("plus2", PAIR_STEP))


def _lag_one(values):
    """Pooled lag-one correlation within each trajectory and observed channel."""
    valid = np.isfinite(values)
    mean = np.nansum(values, axis=-2, keepdims=True) / np.maximum(
        1, valid.sum(axis=-2, keepdims=True)
    )
    centered = np.where(valid, values - mean, 0.0)
    pairs = valid[..., :-1, :] & valid[..., 1:, :]
    left, right = centered[..., :-1, :][pairs], centered[..., 1:, :][pairs]
    norm = np.linalg.norm(left) * np.linalg.norm(right)
    if left.size >= 2 and norm > 0:
        return float(np.clip(left @ right / norm, -1, 1))
    return None


def _bounded_interval(center, sd, lower, upper, mass):
    """Shortest interval of the specified mass under the bounded local normal."""
    if sd == 0:
        point = float(np.clip(center, lower, upper))
        return [point, point]
    a, b = (lower - center) / sd, (upper - center) / sd
    if a < 0 < b:
        normal_mass = (erf(b / np.sqrt(2)) - erf(a / np.sqrt(2))) / 2
        radius = np.sqrt(2) * erfinv(mass * normal_mass)
        if radius <= min(-a, b):
            return [float(center - sd * radius), float(center + sd * radius)]
    if a >= -b:
        end = truncnorm.ppf(mass, a, b, loc=center, scale=sd)
        return [lower, float(np.clip(end, lower, upper))]
    start = truncnorm.ppf(1 - mass, a, b, loc=center, scale=sd)
    return [float(np.clip(start, lower, upper)), upper]


def laplace_interval(
    h, residual, jacobian, scales, bounds, train_residuals, *, mode, train_jacobian=None
):
    """Interval from observed-minus-fitted residuals and fixed-drive dy/dh, in physical units.

    Training arrays are group by time by observed channel, on the observation grid.
    For infer, supply healthy native-minus-model residuals. For infer-delta, supply
    one paired response discrepancy per group divided by the signed perturbation
    on the estimate's side of zero, and its matching fixed-drive sensitivity.
    """
    residual, jacobian, scales, train = (
        np.asarray(array, dtype=float)
        for array in (residual, jacobian, scales, train_residuals)
    )
    lower, upper = map(float, bounds)
    if mode not in MODES or not (
        np.isfinite([lower, upper]).all() and lower <= h <= upper and lower < upper
    ):
        raise ValueError("invalid inversion mode, estimate or stiffness bounds")
    if (
        residual.ndim != 2
        or jacobian.shape != residual.shape
        or scales.shape != (residual.shape[1],)
        or train.ndim != 3
        or train.shape[0] < 2
        or train.shape[1:] != residual.shape
        or np.isinf(residual).any()
        or not np.isfinite(jacobian).all()
        or not np.isfinite(train).all()
        or not np.isfinite(scales).all()
        or np.any(scales <= 0)
    ):
        raise ValueError("invalid residual, sensitivity, scale or training array")
    valid = np.isfinite(residual)
    n_times, n_obs = int(valid.any(axis=1).sum()), int(valid.sum())
    if n_times < 2:
        raise ValueError("an interval requires observations at two or more times")

    j = np.where(valid, jacobian / scales, 0.0)
    hessian = float(np.sum(j**2))
    if hessian / n_obs <= 1e-20:
        raise ValueError("stiffness is unobservable on the supplied channels")
    errors = residual / scales
    train = train / scales
    rho = _lag_one(errors)
    rho_source = "fit"
    if rho is None:
        rho = _lag_one(train[:, :, valid.any(axis=0)])
        rho_source = "train"
    if rho is None:
        rho, rho_source = 1.0, "persistent_fallback"

    # Joint zero-mean residual second moment with one fitted stiffness parameter.
    e = np.where(valid, errors, 0.0)
    per_channel = e / np.sqrt(np.maximum(1, valid.sum(axis=0)))
    covariance = (per_channel.T @ per_channel) * (n_obs / (n_obs - 1))
    weighted = j @ covariance
    independent = max(0.0, float(np.sum(j * weighted)))
    # lagged[t] = sum_{s<t} rho**(t-s) j[s], including gaps on the original clock.
    lagged = lfilter([0.0, rho], [1.0, -rho], j, axis=0)
    correlated = independent + 2 * float(np.sum(weighted * lagged))
    score_variance = max(independent, correlated)
    effective = (
        n_times * independent / score_variance if score_variance > 0 else n_times
    )
    residual_var = score_variance / hessian**2

    if mode == "infer-delta":
        train_j = np.asarray(train_jacobian, dtype=float)
        if train_j.shape != train.shape or not np.isfinite(train_j).all():
            raise ValueError(
                "paired training sensitivities must match the discrepancies"
            )
        train_j = np.where(valid, train_j / scales, 0.0)
        curvature = np.sum(train_j**2, axis=(1, 2))
        if np.any(curvature / n_obs <= 1e-20):
            raise ValueError(
                "stiffness is unobservable in a paired training trajectory"
            )
        gain = np.sum(train_j * train, axis=(1, 2)) / curvature
        # The Fortran estimate retains any systematic gain error across conditions.
        gain_scale = float(np.sqrt(np.var(gain, ddof=1) + gain.mean() ** 2))
        model_var = (h * gain_scale) ** 2
        projection_mean = h * gain.mean()
    else:
        projection = np.einsum("tc,ktc->k", j, train) / hessian
        model_var = float(np.var(projection, ddof=1))
        projection_mean = projection.mean()
    sd = float(np.sqrt(residual_var + model_var))
    bound = "lower" if h == lower else "upper" if h == upper else None
    # At an active constraint the objective can still slope towards the exterior.
    center = float(h + np.sum(j * e) / hessian) if bound else float(h)
    result = {
        "status": "ok",
        "h": float(h),
        "sd_h": sd,
        "at_bound": bound is not None,
        "bound": bound,
        "residual_sd_h": float(np.sqrt(residual_var)),
        "model_sd_h": float(np.sqrt(model_var)),
        "train_projection_mean_h": float(projection_mean),
        "rho": rho,
        "rho_source": rho_source,
        "effective_times": float(effective),
        "observed_times": n_times,
        "observations": n_obs,
        "gn_hessian": hessian,
        "local_normal_center": center,
    }
    if mode == "infer-delta":
        result["model_gain_scale"] = gain_scale
    for level in (90, 95):
        interval = _bounded_interval(center, sd, lower, upper, level / 100)
        result[f"interval{level}"] = interval
        result[f"truncated{level}"] = interval[0] == lower or interval[1] == upper
    return result


def _read_table(path):
    with path.open() as stream:
        header = stream.readline().split()
        data = np.loadtxt(stream, ndmin=2)
    if (
        header[:1] != ["Time"]
        or len(header) < 2
        or len(set(header)) != len(header)
        or data.shape[1] != len(header)
        or not np.isfinite(data[:, 0]).all()
    ):
        raise ValueError(f"{path}: invalid time series")
    return header[1:], data


def _write_table(path, names, time, values):
    np.savetxt(
        path,
        np.column_stack((time, values)),
        fmt="%.16g",
        header="Time " + " ".join(names),
        comments="",
    )
    return path


def _same_times(actual, expected):
    if actual.shape != expected.shape or not np.allclose(
        actual, expected, atol=1e-9, rtol=0
    ):
        raise ValueError("driver, observation and reference clocks must agree")


class WorldModel:
    def __init__(self, binary, model):
        self.binary, self.path = Path(binary).resolve(strict=True), Path(model)
        _, _, self.labels, self.scales, _ = read_heads(self.path)
        with self.path.open() as stream:
            next(stream)
            next(stream)
            self.dt, *self.bounds = map(float, next(stream).split())

    def run(self, mode, h, driver, *extra):
        with tempfile.TemporaryDirectory(prefix="wm-interval-") as tmp:
            output = Path(tmp) / "result.tsv"
            process = subprocess.run(
                [
                    self.binary,
                    "--world-model",
                    mode,
                    self.path,
                    str(h),
                    driver,
                    output,
                    *extra,
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
            )
            if process.returncode:
                if (
                    mode in MODES
                    and "stiffness inversion did not converge" in process.stdout
                ):
                    return None
                raise RuntimeError(f"{mode} failed: {process.stdout}")
            return np.loadtxt(output, skiprows=1, ndmin=2)


@dataclass
class TrainingData:
    """Group × time × channel arrays, with (discrepancy / step, dy/dh) per endpoint."""

    groups: list
    inputs: list
    outputs: list
    time: np.ndarray
    drivers: np.ndarray
    healthy: np.ndarray
    residuals: np.ndarray
    pairs: dict[float, tuple[np.ndarray, np.ndarray]] = field(default_factory=dict)

    @classmethod
    def load(cls, model, archive=EXAMPLE, *, paired=None):
        """Load train/ only. Healthy-only archives support absolute inference."""
        drivers, healthy, residuals = [], [], []
        with ZipFile(archive) as bundle, tempfile.TemporaryDirectory(
            prefix="wm-training-"
        ) as tmp:
            spec = json.loads(bundle.read("calibration.json"))
            inputs = [item["name"] for item in spec["inputs"]]
            outputs = [item["name"] for item in spec["outputs"]]
            if outputs != model.labels or not np.isclose(spec["dt"], model.dt):
                raise ValueError("reference channels or time step differ from model")
            conditions = sorted(
                (p for p in (ZipPath(bundle) / "train").iterdir() if p.is_dir()),
                key=lambda p: p.name,
            )
            if len(conditions) < 2:
                raise ValueError("at least two training groups are required")
            if paired is None:
                paired = any(
                    (group / tag).is_dir()
                    for group in conditions
                    for tag, _ in PAIR_CASES
                )
            endpoints = PAIR_CASES if paired else ()
            pairs = {step: ([], []) for _, step in endpoints}
            channels = slice(1, 1 + len(outputs))

            def read_case(source):
                names, control = _read_table(source / "drivers.tsv")
                if names != inputs:
                    raise ValueError(f"{source}: unexpected driver columns")
                path = Path(tmp) / f"{source.name}-drivers.tsv"
                path.write_bytes((source / "drivers.tsv").read_bytes())
                native = native_channels(source / "native.out", spec["outputs"])
                _same_times(native[:, 0], control[:, 0])
                return path, control, native[:, 1:]

            def predict(h, driver, time):
                rollout = model.run("rollout", h, driver)
                _same_times(rollout[:, 0], time)
                return rollout

            for group in conditions:
                driver, control, native_zero = read_case(group / "healthy")
                if not healthy:
                    time = control[:, 0]
                    if len(time) < 2 or not np.allclose(
                        np.diff(time), model.dt, rtol=1e-6, atol=0
                    ):
                        raise ValueError("training requires a regular model time grid")
                _same_times(control[:, 0], time)
                baseline = predict(0, driver, time)[:, channels]
                drivers.append(control[:, 1:])
                healthy.append(baseline)
                residuals.append(native_zero - baseline)
                for tag, step in endpoints:
                    driver, control, native = read_case(group / tag)
                    _same_times(control[:, 0], time)
                    # Both predicted branches use the measured endpoint's driver.
                    rollout = predict(step, driver, time)
                    zero_on_measured = predict(0, driver, time)
                    model_delta = rollout[:, channels] - zero_on_measured[:, channels]
                    gains, sensitivities = pairs[step]
                    gains.append(((native - native_zero) - model_delta) / step)
                    sensitivities.append(rollout[:, channels.stop :])
        return cls(
            [group.name for group in conditions],
            inputs,
            outputs,
            time,
            np.stack(drivers),
            np.stack(healthy),
            np.stack(residuals),
            {step: (np.stack(g), np.stack(j)) for step, (g, j) in pairs.items()},
        )

    def _indices(self, time, names):
        rows = np.rint((time - self.time[0]) / (self.time[1] - self.time[0])).astype(
            int
        )
        if np.any(rows < 0) or np.any(rows >= len(self.time)):
            raise ValueError("observation times outside the training window")
        _same_times(self.time[rows], time)
        cols = [self.outputs.index(name) for name in names]
        return rows, cols

    def window(self, time, names):
        rows, cols = self._indices(time, names)
        return self.residuals[:, rows][:, :, cols]

    def paired_window(self, time, names, h):
        """Per-group discrepancy per unit signed h and dy/dh on the same driver."""
        if not self.pairs:
            raise ValueError(
                "infer-delta requires paired minus2 and plus2 training cases"
            )
        gains, sensitivities = self.pairs[np.copysign(PAIR_STEP, h)]
        rows, cols = self._indices(time, names)
        return gains[:, rows[:, None], cols], sensitivities[:, rows[:, None], cols]


def _driver_differences(drivers, reference_drivers):
    names, measured = _read_table(Path(drivers))
    ref_names, reference = _read_table(Path(reference_drivers))
    _same_times(measured[:, 0], reference[:, 0])
    if set(names) != set(ref_names):
        raise ValueError("reference driver columns must match measured driver columns")
    delta = measured[:, 1:] - reference[:, [1 + ref_names.index(name) for name in names]]
    if not np.isfinite(delta).all():
        raise ValueError("driver differences must be finite")
    return {
        name: {
            "rms": float(np.sqrt(np.mean(column**2))),
            "max_abs": float(np.max(abs(column))),
        }
        for name, column in zip(names, delta.T)
    }


def _loss_profile(bounds, count, h, final_loss, fitted, predict, observed, scales, healthy):
    valid = np.isfinite(observed)

    def loss(prediction):
        # Match the subtraction order in the Fortran estimate/objective.
        residual = prediction - observed
        if healthy is not None:
            residual -= healthy
        value = float(np.mean(((residual / scales)[valid]) ** 2))
        if not np.isfinite(value):
            raise ValueError("nonfinite profile loss")
        return value

    at_estimate = loss(fitted)
    if not np.isclose(at_estimate, final_loss, rtol=1e-10, atol=1e-28):
        raise ValueError(f"profile loss {at_estimate} differs from Fortran final_loss {final_loss}")

    grid = np.linspace(*bounds, count)
    points = np.union1d(grid, [h])
    losses = np.array([at_estimate if x == h else loss(predict(x)) for x in points])
    changes = np.diff(losses)
    direction = None
    if np.all(changes <= 0) and np.any(changes < 0):
        direction = "upper"
    elif np.all(changes >= 0) and np.any(changes > 0):
        direction = "lower"
    grid_losses = losses[np.searchsorted(points, grid)]
    return {
        "loss_profile": {"h": points.tolist(), "loss": losses.tolist()},
        "grid_min_h": float(grid[np.argmin(grid_losses)]),
        "profile_min_h": float(points[np.argmin(losses)]),
        "monotone_toward": direction,
    }


def infer_interval(
    model, training, mode, drivers, observations, *, start_h=0.0, initial_state=None,
    profile=0, reference_drivers=None,
):
    """Run the bounded Fortran inversion, then evaluate its local interval."""
    if mode not in MODES:
        raise ValueError("expected infer or infer-delta")
    if (
        isinstance(profile, bool) or not isinstance(profile, (int, np.integer))
        or profile < 0 or profile == 1
    ):
        raise ValueError("profile must be zero or an integer of at least two")
    diagnostics = {}
    if reference_drivers is not None:
        diagnostics["reference_driver_differences"] = _driver_differences(
            drivers, reference_drivers
        )
    names, observed = _read_table(Path(observations))
    if mode == "infer":
        train = training.window(observed[:, 0], names)
    state = [] if initial_state is None else [initial_state]
    fit = model.run(mode, start_h, drivers, observations, *state)
    if fit is None:
        return dict.fromkeys(
            (
                "h",
                "sd_h",
                "at_bound",
                "bound",
                "interval90",
                "interval95",
                "truncated90",
                "truncated95",
            ),
            None,
        ) | {"status": "did_not_converge", **diagnostics}
    h, initial_loss, final_loss, rms_j, n_obs, at_bound = fit[0]
    cols = np.array([model.labels.index(name) for name in names])
    rollout = model.run("rollout", h, drivers, *state)
    _same_times(rollout[:, 0], observed[:, 0])
    fitted = rollout[:, 1 + cols]
    prediction = fitted
    healthy = train_j = None
    if mode == "infer-delta":
        healthy = model.run("rollout", 0, drivers, *state)[:, 1 + cols]
        prediction = fitted - healthy
        train, train_j = training.paired_window(observed[:, 0], names, h)
    if profile:
        def predict(point):
            if point == 0 and healthy is not None:
                return healthy
            sample = model.run("rollout", point, drivers, *state)
            _same_times(sample[:, 0], observed[:, 0])
            return sample[:, 1 + cols]

        diagnostics.update(
            _loss_profile(
                model.bounds, profile, h, final_loss, fitted, predict,
                observed[:, 1:], model.scales[cols], healthy,
            )
        )
    result = laplace_interval(
        h,
        observed[:, 1:] - prediction,
        rollout[:, 1 + len(model.labels) + cols],
        model.scales[cols],
        model.bounds,
        train,
        mode=mode,
        train_jacobian=train_j,
    )
    if (
        result["observations"] != n_obs
        or result["at_bound"] != bool(at_bound)
        or not np.isclose(result["gn_hessian"] / n_obs, rms_j**2, rtol=1e-9, atol=0)
    ):
        raise ValueError("interval inputs differ from the Fortran inverse objective")
    return {
        **result,
        "initial_loss": initial_loss,
        "final_loss": final_loss,
        "rms_sensitivity": rms_j,
        **diagnostics,
    }


def _block_length(residuals):
    """Median integrated correlation time up to the first nonpositive sample ACF."""
    times = []
    for trajectory in residuals:
        for channel in trajectory.T:
            x = channel - channel.mean()
            acf = np.correlate(x, x, mode="full")[len(x) - 1 :]
            if acf[0] > 0:
                nonpositive = np.flatnonzero(acf[1:] <= 0)
                stop = nonpositive[0] + 1 if nonpositive.size else len(x)
                times.append(1 + 2 * acf[1:stop].sum() / acf[0])
    return min(residuals.shape[1], int(np.ceil(np.median(times))) if times else 1)


def _sample_blocks(residuals, length, rng):
    """Draw whole multichannel blocks at matching times in the startup transient."""
    k, n, _ = residuals.shape
    donors = rng.integers(k, size=(n + length - 1) // length)
    return residuals[np.repeat(donors, length)[:n], np.arange(n)]


def _synthetic_observations(
    truth, healthy, h, absolute_errors, paired_gains, length, rng
):
    """Generate both observation protocols for one common stiffness and driver."""
    measured = truth + _sample_blocks(absolute_errors, length, rng)
    gains = paired_gains[np.copysign(PAIR_STEP, h)]
    delta = truth - healthy + h * _sample_blocks(gains, length, rng)
    return {"infer-delta": delta, "infer": measured}


def _coverage(case, truth):
    return {
        f"covers{level}": (
            case[f"interval{level}"][0] <= truth <= case[f"interval{level}"][1]
            if case["status"] == "ok"
            else None
        )
        for level in (90, 95)
    }


def _summary(cases):
    valid = [case for case in cases if case["status"] == "ok"]
    total = len(cases)
    summary = {
        "attempted": total,
        "intervals": len(valid),
        "did_not_converge": total - len(valid),
        "at_bound": sum(case["at_bound"] for case in valid),
    }
    for level in (90, 95):
        hits = sum(case[f"covers{level}"] for case in valid)
        mc = binomtest(hits, total).proportion_ci(
            confidence_level=0.95, method="wilson"
        )
        widths = [hi - lo for lo, hi in (case[f"interval{level}"] for case in valid)]
        summary[str(level)] = {
            "covered": hits,
            "coverage_all": hits / total,
            "coverage_all_mc95": [float(mc.low), float(mc.high)],
            "coverage_given_interval": hits / len(valid) if valid else None,
            "median_width_h": float(np.median(widths)) if widths else None,
        }
    return summary


def _startup(model):
    time = np.arange(round(10 / model.dt) + 1) * model.dt
    if not np.isclose(time[-1], 10):
        raise ValueError("10 s is not on the model time grid")
    return time


def synthetic_coverage(model, training, trials=256, seed=20261130):
    """Paired random stiffness/driver draws for the two observation protocols."""
    if trials < 1 or model.bounds[0] > -0.02 or model.bounds[1] < 0.02:
        raise ValueError(
            "positive trial count and a model covering [-0.02, 0.02] required"
        )
    rng = np.random.default_rng(seed)
    time = _startup(model)
    train = training.window(time, TARGETS)
    length = _block_length(train)
    gains = {
        step: training.paired_window(time, TARGETS, step)[0] for _, step in PAIR_CASES
    }
    cols = np.array([model.labels.index(name) for name in TARGETS])
    cases = {mode: [] for mode in MODES}
    with tempfile.TemporaryDirectory(prefix="wm-synthetic-") as tmp:
        folder = Path(tmp)
        drivers = [
            _write_table(folder / group, training.inputs, time, data[: len(time)])
            for group, data in zip(training.groups, training.drivers)
        ]
        for _ in range(trials):
            h = rng.uniform(-0.02, 0.02)
            group = rng.integers(len(drivers))
            driver = drivers[group]
            truth = model.run("rollout", h, driver)[:, 1 + cols]
            healthy = training.healthy[group, : len(time)][:, cols]
            observations = _synthetic_observations(
                truth, healthy, h, train, gains, length, rng
            )
            for mode, values in observations.items():
                obs = _write_table(folder / "observed", TARGETS, time, values)
                case = infer_interval(model, training, mode, driver, obs)
                cases[mode].append({**case, **_coverage(case, h)})
    return {
        "seed": seed,
        "groups": training.groups,
        "block_samples": length,
        "time_points": len(time),
        "model": model.path.name,
        "modes": {mode: _summary(cases[mode]) for mode in MODES},
    }


def native_coverage(model, training, archive=EXAMPLE, heldout=None):
    """Score archived native responses at their known stiffness, without a native solve."""
    time = _startup(model)
    cases = []
    with ZipFile(archive) as bundle, tempfile.TemporaryDirectory(
        prefix="wm-native-intervals-"
    ) as tmp:
        folder = Path(tmp)
        root = ZipPath(bundle)
        outputs = json.loads(bundle.read("calibration.json"))["outputs"]
        targets = [
            next(out for out in outputs if out["name"] == name) for name in TARGETS
        ]

        def reference(path):
            rows = native_channels(path, targets)[: len(time)]
            _same_times(rows[:, 0], time)
            return rows[:, 1:]

        def record(group, tag, h, driver_path, baseline, measured, modes):
            names, data = _read_table(driver_path)
            if names != training.inputs:
                raise ValueError(f"{driver_path}: unexpected driver columns")
            rows = data[: len(time)]
            _same_times(rows[:, 0], time)
            driver = _write_table(folder / "driver", names, time, rows[:, 1:])
            for mode in modes:
                values = measured - baseline if mode == "infer-delta" else measured
                obs = _write_table(folder / "observed", TARGETS, time, values)
                case = infer_interval(model, training, mode, driver, obs)
                cases.append(
                    {
                        "case": group,
                        "target": tag,
                        "true_h": h,
                        "mode": mode,
                        **case,
                        **_coverage(case, h),
                    }
                )

        targets_h = {"plus1_5": 0.015, "plus1": 0.01, "minus1": -0.01}

        def closed_loop(path, modes, stiffness):
            healthy = reference(path / "healthy" / "native.out")
            for tag, h in stiffness.items():
                record(
                    path.name,
                    tag,
                    h,
                    path / tag / "drivers.tsv",
                    healthy,
                    reference(path / tag / "native.out"),
                    modes,
                )

        for seed in (91, 137):
            closed_loop(root / "test" / f"s{seed}", ("infer-delta",), targets_h)
        fixed = root / "fixed"
        if (fixed / "softening.json").is_file():
            truth = json.loads((fixed / "softening.json").read_text())["true_h"]
            record(
                "fixed/s137",
                "softening",
                truth,
                fixed / "drivers.tsv",
                reference(fixed / "reference" / "healthy.out"),
                reference(fixed / "reference" / "softening.out"),
                ("infer-delta",),
            )
        if heldout is not None:
            heldout = Path(heldout)
            seeds = json.loads((heldout / "sources.json").read_text())["seeds"]
            for seed, run in sorted(seeds.items()):
                reported = run["cases"]
                if reported["healthy"]["h"] != 0:
                    raise ValueError(
                        f"s{seed}: healthy reference must have zero stiffness change"
                    )
                stiffness = {
                    tag: reported[tag]["h"] for tag in targets_h if tag in reported
                }
                closed_loop(heldout / "test" / f"s{int(seed)}", MODES, stiffness)
    return {"model": model.path.name, "time_points": len(time), "cases": cases}


def _batch(model, archive, manifest, profile):
    items = json.loads(manifest.read_text())
    if not isinstance(items, list):
        raise ValueError("batch manifest must be a JSON list")
    cases = []
    for index, item in enumerate(items):
        if not isinstance(item, dict) or item.get("mode") not in MODES:
            raise ValueError(f"batch[{index}]: expected a case with mode infer or infer-delta")
        options = item.copy()
        label = f"batch[{index}]"
        if "id" in options:
            label += f" ({options.pop('id')})"
        for key in ("drivers", "observations", "initial_state", "reference_drivers"):
            if key in ("drivers", "observations") or options.get(key) is not None:
                if not isinstance(options.get(key), str) or not options[key]:
                    raise ValueError(f"{label}: expected a path for {key}")
                options[key] = manifest.parent / options[key]
        options.setdefault("profile", profile)
        cases.append((label, options))

    paired = any(options["mode"] == "infer-delta" for _, options in cases)
    training = TrainingData.load(model, archive, paired=paired)
    results = []
    for label, options in cases:
        try:
            results.append(infer_interval(model, training, **options))
        except (OSError, ValueError, TypeError, RuntimeError) as exc:
            raise ValueError(f"{label}: {exc}") from exc
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="mode", required=True)
    for mode in (*MODES, "batch", "synthetic", "native"):
        cmd = commands.add_parser(mode)
        cmd.add_argument("fastfarm", type=Path)
        cmd.add_argument("model", type=Path)
        cmd.add_argument("--reference", type=Path, default=EXAMPLE)
        if mode in (*MODES, "batch"):
            cmd.add_argument("--profile", type=int, default=0, help="loss grid points (0 or >=2)")
        if mode in MODES:
            cmd.add_argument("--reference-drivers", type=Path, help="healthy reference driver TSV")
            cmd.add_argument("drivers", type=Path)
            cmd.add_argument(
                "observations", type=Path, help="absolute or already differenced TSV"
            )
            cmd.add_argument("--start-h", type=float, default=0.0)
            cmd.add_argument("--initial-state", type=Path)
        elif mode == "batch":
            cmd.add_argument("manifest", type=Path, help="JSON list of interval cases")
        elif mode == "synthetic":
            cmd.add_argument("--trials", type=int, default=256, help="trials per mode")
            cmd.add_argument("--seed", type=int, default=20261130)
        else:
            cmd.add_argument(
                "--heldout", type=Path, help="FD directory with sources.json and test/"
            )
    args = parser.parse_args()
    model = WorldModel(args.fastfarm, args.model)
    if args.mode == "batch":
        result = _batch(model, args.reference, args.manifest, args.profile)
        print(json.dumps(result, allow_nan=False, indent=2))
        return
    training = TrainingData.load(model, args.reference, paired=args.mode != "infer")
    if args.mode == "synthetic":
        result = synthetic_coverage(model, training, args.trials, args.seed)
    elif args.mode == "native":
        result = native_coverage(model, training, args.reference, args.heldout)
    else:
        result = infer_interval(
            model,
            training,
            args.mode,
            args.drivers,
            args.observations,
            start_h=args.start_h,
            initial_state=args.initial_state,
            profile=args.profile,
            reference_drivers=args.reference_drivers,
        )
    print(json.dumps(result, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
