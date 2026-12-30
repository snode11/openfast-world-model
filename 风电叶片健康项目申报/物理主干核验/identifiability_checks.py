"""Smallest changes of inflow, pitch, stiffness and temperature that one 100 s window can resolve.

Reads the derivatives of identifiability_runs.py. All unknowns enter one weighted linear least squares fit
around the healthy run. Two things blur the measured signals: sensor noise, and the turbulence that the
inflow of the fit (mean wind and two shears every 4 s) leaves out. Limits are two standard deviations.
Errors are what the fit reads for a healthy turbine, from that turbulence and from the difference between
the model and the native run. Nothing is fitted to choose a model. Writes JSON to stdout.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.linalg import solve_triangular

from identifiability_runs import (
    BLADE, BLADE_STATES, KNOT, PAIR_SIGNALS, ROTOR_STATES, SHEARS, SHIFTS, START, WIND_STEP, YAW_STATES, hat,
)
from moment_checks import DT, rms
from multispeed_native import CONDITIONS, DURATION

CAMERA, CORRELATION = 0.010, 0.20  # m and s, the scenario of the camera error budget
MOMENT, SPEED = 10e3, 0.01  # N m and rpm, assumed here
TORQUE = 1.0  # %, constant error of the measured torque, assumed here
SCALE, TURN = 1.0, 0.5  # % and deg, camera scale and turn about the blade axis, assumed here
CROSS_WIND = 1.0  # m/s
TURBULENCE = 0.08  # standard deviation of each inflow value over the mean wind speed
THIN, LAGS, SPEED_LAGS = 4, 40, 20  # samples of 0.1 s, lags of the weights
FLAP, EDGE = [x for x in BLADE if x.endswith("xr")], [x for x in BLADE if x.endswith("yr")]
SETS = {"flap": FLAP, "edge": EDGE, "flap and edge": FLAP + EDGE, "flap, edge and moment": BLADE}
MAIN = "flap and edge"
TARGET, UNIFORM = "stiffness target", "uniform stiffness"
INFLOW, PITCH = ("U", "SZ", "SY", "V", "W"), ("pitch", "pitch blade 2", "pitch blade 3")
PARAMETERS = ("mean wind m/s", "vertical shear m/s", "common pitch deg", "pitch of blade 1 against the others deg",
              "target stiffness %", "uniform stiffness %")
COMMON_PITCH = (1, 1 / 3, 1 / 3)  # pitch of blade 1, then the two offsets relative to blade 1
NOISE_DRAWS = 40


def knot_weight(knot):
    """Mean of one piecewise linear hat over the observation window."""
    start = START * DT
    times = np.clip([knot - KNOT, knot, knot + KNOT], start, DURATION)
    values = hat(times, knot)
    return float(np.diff(times) @ (values[:-1] + values[1:])) / (2 * (DURATION - start))


class Window:
    """Signals and derivatives of one wind speed, with weights."""

    def __init__(self, folder, speed, channels, rotor=True, camera=CAMERA):
        blades = np.load(folder / f"blades_u{speed}.npz")
        turbulence = np.load(folder / f"turbulence_u{speed}.npz")["residual"]
        rotors = np.load(folder / f"rotor_u{speed}.npz")
        self.channels, self.rotor = channels, rotor
        at = [BLADE.index(x) for x in channels]
        zero = np.zeros((len(blades["base"]), 1))

        def signal(name, scale=1.0):
            """Blade signals, then the predicted rotor speed."""
            last = rotors[name][:, None] if name in rotors.files else zero
            first = blades[name][:, at] if name in blades.files else np.zeros((len(zero), len(at)))
            return scale * np.hstack([first, last])

        self.base, self.native = signal("base"), signal("native")
        self.unresolved = signal("base") - signal("low")
        self.residuals = [np.hstack([x[:, at], zero]) for x in turbulence]
        self.loss = {x[5:]: np.hstack([blades[x][:, at], signal("d " + TARGET, -0.01 * float(x[5:-1]))[:, -1:]])
                     for x in blades.files if x.startswith("loss ")}
        self.knots = [x[2:] for x in blades.files if x.startswith("d ") and "@" in x]
        self.d = {x: signal("d " + x) for x in (*self.knots, "V", "W")}
        for name in SHEARS:
            self.d[name] = sum(self.d[x] for x in self.knots if x.startswith(name + "@"))
        for name in (TARGET, "stiffness inner", "stiffness outer", "stiffness blade 1", UNIFORM):
            self.d[name] = signal("d " + name, 0.01)
        for b in (1, 2, 3):
            self.d[f"pitch blade {b}"] = signal(f"d pitch blade {b}")
        self.d["pitch"] = sum(self.d[f"pitch blade {b}"] for b in (1, 2, 3))
        self.fine = signal("fine " + TARGET, 0.01)
        self.d["torque"] = signal("d torque", 0.01 * float(rotors["mean torque"]))
        self.prior = {"V": CROSS_WIND, "W": CROSS_WIND, "torque": TORQUE}
        self.prior |= {x: TURBULENCE * speed for x in self.knots}

        # Removed from every fit: the initial states (yaw shared by blades and rotor speed) and the channel offsets.
        self.removed = {f"state {i} blade {b}": signal(f"d state {i} blade {b}")
                        for b in (1, 2, 3) for i in range(BLADE_STATES)}
        self.removed |= {f"yaw state {i}": signal(f"d yaw state {i}") for i in range(YAW_STATES)}
        if rotor:
            self.removed |= {f"rotor state {i}": signal(f"d rotor state {i}") for i in range(ROTOR_STATES)}
        for kind in ("xr", "yr", "MyL"):
            self.removed["offset " + kind] = np.zeros_like(self.base)
            self.removed["offset " + kind][:, self.which(kind)] = 1

        self.noise = np.array([MOMENT if x.endswith("MyL") else camera for x in channels])
        self.weigh()

    def which(self, kind, blade=""):
        return [i for i, x in enumerate(self.channels) if x.endswith(kind) and x.startswith(blade)]

    def weigh(self, training=None):
        """Whitening filters: one vector autoregression per blade and one for the increments of the rotor speed."""
        training = self.residuals if training is None else training
        blades = [[i for i, x in enumerate(self.channels) if x.startswith(f"B{b}")] for b in (1, 2, 3)]
        samples, self.filters = [x[::THIN] - x[::THIN].mean(0) for x in training], []
        damping = np.exp(-THIN * DT / CORRELATION * np.arange(LAGS + 1))
        for group in blades:
            alike = [x for x in blades if len(x) == len(group)]
            lagged = covariances([x[:, g] for x in samples for g in alike], LAGS)
            lagged = [a + d * np.diag(self.noise[group] ** 2) for a, d in zip(lagged, damping)]
            self.filters.append((group, *autoregression(lagged)))
        lagged = covariances([np.diff(self.unresolved[::THIN, -1:], axis=0)], SPEED_LAGS)
        noise = {0: 2 * SPEED**2, 1: -(SPEED**2)}
        self.speed_filter = autoregression([a + noise.get(k, 0) for k, a in enumerate(lagged)])
        self.white, self.basis = {}, None
        removed = np.stack([self.whiten(x) for x in self.removed.values()], 1)
        size = np.linalg.norm(removed, axis=0)
        left, values, _ = np.linalg.svd(removed[:, size > 0] / size[size > 0], full_matrices=False)
        self.basis = left[:, values > 1e-7 * values[0]]

    def whiten(self, x):
        """Independent unit noise, without the part of the initial states and offsets."""
        x = x[::THIN]
        parts = [apply_filter(a, root, x[:, group]) for group, a, root in self.filters]
        if self.rotor:
            parts.append(apply_filter(*self.speed_filter, np.diff(x[:, -1:], axis=0)))
        out = np.concatenate([p.ravel() for p in parts])
        return out if self.basis is None else out - self.basis @ (self.basis.T @ out)

    def column(self, name):
        if name not in self.white:
            self.white[name] = self.whiten(self.d[name])
        return self.white[name]

    def fit(self, names, prior=()):
        return Fit(self, list(names), self.prior | dict(prior))

    def unknowns(self, without=(), more=()):
        names = [*INFLOW, *PITCH, TARGET, UNIFORM, *self.knots, *(["torque"] if self.rotor else []), *more]
        return [x for x in names if x not in without]


class Fit:
    """Weighted least squares for the named unknowns, with independent zero-mean priors."""

    def __init__(self, window, names, prior):
        self.window, self.names = window, names
        rows = np.stack([window.column(x) for x in names], 1)
        rows = np.vstack([rows, np.diag([1 / prior[x] if x in prior else 0 for x in names])])
        size = np.linalg.norm(rows, axis=0)
        inverse = np.linalg.pinv(rows / size, rcond=1e-9) / size[:, None]
        self.covariance, self.gain = inverse @ inverse.T, inverse[:, : len(rows) - len(names)]

    def combination(self, parameter):
        """Weights of the unknowns in one reported parameter."""
        out = np.zeros(len(self.names))
        if parameter in ("mean wind m/s", "vertical shear m/s"):
            name = "U" if parameter.startswith("mean") else "SZ"
            out[self.names.index(name)] = 1
            for i, x in enumerate(self.names):
                if x.startswith(name + "@"):
                    out[i] = knot_weight(float(x.split("@")[1]))
        elif parameter == "common pitch deg":
            out[[self.names.index(x) for x in PITCH]] = COMMON_PITCH
        elif parameter.startswith("pitch of blade 1"):
            out[[self.names.index(x) for x in PITCH[1:]]] = -0.5
        else:
            names = {"target stiffness %": TARGET, "uniform stiffness %": UNIFORM}
            out[self.names.index(names.get(parameter, parameter))] = 1
        return out

    def limit(self, parameter):
        weights = self.combination(parameter)
        return 2 * float(weights @ self.covariance @ weights) ** 0.5

    def read(self, signal, parameter):
        return float(self.combination(parameter) @ (self.gain @ self.window.whiten(signal)))


def covariances(samples, lags):
    count = sum(map(len, samples))
    return [sum(x[k:].T @ x[: len(x) - k] for x in samples) / count for k in range(lags + 1)]


def autoregression(lagged):
    """Coefficients of the Yule-Walker equations and the root of the covariance of the innovations."""
    order, size = len(lagged) - 1, len(lagged[0])
    block = np.block([[lagged[j - i] if j >= i else lagged[i - j].T for j in range(order)] for i in range(order)])
    block += 1e-9 * np.trace(block) / len(block) * np.eye(len(block))
    right = np.hstack(lagged[1:])
    a = np.linalg.solve(block, right.T).T
    rest = lagged[0] - a @ right.T
    return a.reshape(size, order, size).transpose(1, 0, 2), np.linalg.cholesky((rest + rest.T) / 2)


def apply_filter(a, root, x):
    order = len(a)
    out = x[order:].copy()
    for k in range(order):
        out -= x[order - 1 - k : len(x) - 1 - k] @ a[k].T
    return solve_triangular(root, out.T, lower=True).T


def alone(window, parameter):
    """Limit when the parameter is the only unknown besides the initial states and offsets."""
    if parameter.startswith("pitch of blade 1"):
        # One unit turns blade 1 by 2/3 deg and the others by -1/3 deg.
        blades = [window.column(f"pitch blade {b}") for b in (1, 2, 3)]
        column = (2 * blades[0] - blades[1] - blades[2]) / 3
    else:
        names = {"mean wind m/s": "U", "vertical shear m/s": "SZ", "common pitch deg": "pitch"}
        column = window.column(names.get(parameter, TARGET if parameter.startswith("target") else UNIFORM))
    return 2 / float(np.linalg.norm(column))


def limits(window):
    fit = window.fit(window.unknowns())
    return {
        x: dict(
            alone=alone(window, x), all_unknown=fit.limit(x),
            error_from_unresolved_turbulence=fit.read(window.unresolved, x),
            error_from_the_model=fit.read(window.native - window.base, x),
        )
        for x in PARAMETERS
    }


def calibration(window, blade, scale=SCALE, turn=TURN):
    """Camera scale of the two directions (%) and turn about the blade axis (deg), for all blades or one."""
    names = {}
    for kind in ("xr", "yr"):
        at, column = window.which(kind, blade), np.zeros_like(window.base)
        column[:, at] = 0.01 * window.base[:, at]
        names[f"scale {kind} {blade}"] = column, scale
    column = np.zeros_like(window.base)
    for i, name in enumerate(window.channels):
        if name.startswith(blade) and name[-2:] in ("xr", "yr"):
            other = name[:-2] + ("yr" if name.endswith("xr") else "xr")
            column[:, i] = np.deg2rad(1 if name.endswith("xr") else -1) * window.base[:, window.channels.index(other)]
    names[f"turn {blade}"] = column, turn
    window.d |= {k: v for k, (v, _) in names.items()}
    return {k: v for k, (_, v) in names.items()}


def noise(window, count=NOISE_DRAWS):
    """Camera noise as a stationary first-order process, rotor speed noise as white noise."""
    rng, ratio = np.random.default_rng(0), np.exp(-DT / CORRELATION)
    draws = rng.standard_normal((count, *window.base.shape))
    for t in range(1, draws.shape[1]):
        draws[:, t, :-1] = ratio * draws[:, t - 1, :-1] + np.sqrt(1 - ratio**2) * draws[:, t, :-1]
    return draws * np.r_[window.noise, SPEED]


def readings(window):
    """Stiffness that the fit reads for the native healthy run, and with the model response to a loss added."""
    common, own = calibration(window, ""), calibration(window, "B1")
    segments = ("stiffness inner", "stiffness outer")
    cases = {
        "camera calibrated": ({}, ()),
        "calibration common to the blades unknown": (common, ()),
        "calibration of blade 1 also unknown": (common | own, ()),
        "stiffness of the neighbouring segments also unknown": (common, segments),
    }
    draws, out = noise(window), {}
    healthy, parameter = window.native - window.base + window.unresolved, "target stiffness %"
    for name, (prior, more) in cases.items():
        fit = window.fit(window.unknowns(more=(*prior, *more)), prior)
        out[name] = dict(
            limit=fit.limit(parameter), healthy=fit.read(healthy, parameter),
            noise_standard_deviation=float(np.std([fit.read(x, parameter) for x in draws])),
        ) | {f"loss of {k}": fit.read(healthy + v, parameter) for k, v in window.loss.items()}
    whole = window.fit(window.unknowns(without=[TARGET], more=(*common, "stiffness blade 1")), common)
    out["whole blade 1 in place of the target segment"] = dict(
        limit=whole.limit("stiffness blade 1"), healthy=whole.read(healthy, "stiffness blade 1"),
    ) | {f"loss of {k} in the target segment": whole.read(healthy + v, "stiffness blade 1")
         for k, v in window.loss.items()}
    return out


def false_readings(window):
    """Target stiffness (%) read for a disturbance that the fit leaves out while it estimates the rest."""
    drop = {
        "mean wind +0.1 m/s": ("U", 0.1, [*INFLOW, *window.knots]),
        "pitch of blade 1 +0.1 deg": ("pitch blade 1", 0.1, PITCH),
        "common pitch +0.1 deg": ("pitch", 0.1, PITCH),
        "uniform stiffness -1%": (UNIFORM, -1.0, [UNIFORM]),
    }
    return {
        k: window.fit(window.unknowns(without=names)).read(size * window.d[x], "target stiffness %")
        for k, (x, size, names) in drop.items()
    }


def known(window):
    """Limit of the target stiffness when some of the other unknowns are given."""
    given = {"inflow": [*INFLOW, *window.knots], "pitch": PITCH, "uniform stiffness": [UNIFORM]}
    given["pitch and uniform stiffness"] = [*PITCH, UNIFORM]
    return {k: window.fit(window.unknowns(without=v)).limit("target stiffness %") for k, v in given.items()}


def camera_noise(folder, speed):
    out = {}
    for size in (5, 10, 20, 50, 100):
        window = Window(folder, speed, SETS[MAIN], camera=size / 1e3)
        prior = calibration(window, "")
        fit = window.fit(window.unknowns(more=prior), prior)
        wide = window.fit(window.unknowns(more=(*prior, "stiffness inner", "stiffness outer")), prior)
        out[f"{size} mm"] = {x: fit.limit(x) for x in PARAMETERS}
        out[f"{size} mm"]["target stiffness %, neighbouring segments unknown"] = wide.limit("target stiffness %")
    return out


def held_out(window):
    """Errors of the target stiffness for six wind realisations; weights from the other starts in the box.

    The derivatives are those of the unshifted box, the rotor speed is not used.
    """
    errors = []
    for i, residual in enumerate(window.residuals):
        window.weigh([x for j, x in enumerate(window.residuals) if (i - j) % len(SHIFTS)])
        errors.append(window.fit(window.unknowns()).read(residual, "target stiffness %"))
    window.weigh()
    limit = window.fit(window.unknowns()).limit("target stiffness %")
    return dict(errors=errors, twice_their_rms=2 * rms(np.array(errors)), limit=limit)


def together(windows):
    """Limits when the five windows share pitch and stiffness but not the inflow."""
    if len(windows) != len(CONDITIONS):
        raise ValueError("joint limits require all five wind speeds")
    shared, total = [*PITCH, TARGET, UNIFORM], 0
    for window in windows:
        names = window.unknowns()
        rows = np.stack([window.column(x) for x in names], 1)
        information = rows.T @ rows + np.diag([window.prior.get(x, np.inf) ** -2.0 for x in names])
        i = [names.index(x) for x in shared]
        j = [k for k in range(len(names)) if k not in i]
        coupling = information[np.ix_(i, j)]
        total = total + information[np.ix_(i, i)] - coupling @ np.linalg.solve(information[np.ix_(j, j)], coupling.T)
    c = np.linalg.inv(total)
    common = np.array([*COMMON_PITCH, 0, 0])
    difference = np.array([0, -0.5, -0.5, 0, 0])
    sizes = [common @ c @ common, difference @ c @ difference, c[3, 3], c[4, 4]]
    return {x: 2 * float(v) ** 0.5 for x, v in zip(PARAMETERS[2:], sizes)}


def derivative_checks(folder, speed):
    """Relative differences of the blade derivatives for each channel."""
    d = np.load(folder / f"blades_u{speed}.npz")
    pitch = sum(d[f"d pitch blade {b}"] for b in (1, 2, 3))
    wind = sum(d[x] for x in d.files if x.startswith("d U@"))
    pairs = {
        "stiffness, 4 against 2 steps per interval": (d["fine " + TARGET], d["d " + TARGET]),
        "pitch, 4 against 2 steps per interval": (d["fine pitch"], pitch),
        "pitch, central difference against tangent": (d["difference pitch"], pitch),
        "wind, constant change against the sum of the knots": (d["difference U"], wind),
        "loss of 1% against tangent": (d["loss 1%"] / -0.01, d["d " + TARGET]),
        "loss of 5% against tangent": (d["loss 5%"] / -0.05, d["d " + TARGET]),
    }
    # The target segment belongs to blade 1.
    use = {k: [i for i, x in enumerate(BLADE) if x.startswith("B1") or "stiffness" not in k and "loss" not in k]
           for k in pairs}
    error = {k: {BLADE[i]: rms((a - b)[:, i]) / rms(b[:, i]) for i in use[k]} for k, (a, b) in pairs.items()}
    gap = d["base"] - d["native"]
    blade_1 = {x: dict(bias=float(gap[:, i].mean()), rmse=rms(gap[:, i])) for i, x in enumerate(BLADE) if x[1] == "1"}
    return dict(relative_difference=error, healthy_error=blade_1)


def pair_readings(path):
    """Reading per 1 % of native stiffness change, and the error of the derivative, over 1-10 s at 8 m/s."""
    data, late = np.load(path), slice(41, 401)
    ratio, out = np.exp(-DT / CORRELATION), {}

    def whiten(x):
        return ((x[1:] - ratio * x[:-1]) / (1 - ratio**2) ** 0.5).T.ravel()

    model = data["model"][late]
    for p in (1, 2):
        native, entry = data[f"native {p}%"][late], {}
        for name, use in {"flap": [0, 1], "edge": [2, 3], "flap and edge": [0, 1, 2, 3]}.items():
            offsets = np.stack([whiten(np.isin(use, g) * np.ones((len(model), 1))) for g in ((0, 1), (2, 3))], 1)
            basis = np.linalg.qr(offsets[:, abs(offsets).max(0) > 0])[0]
            ours, theirs = (whiten(x[:, use]) for x in (model, native))
            ours, theirs = (x - basis @ (basis.T @ x) for x in (ours, theirs))
            entry[name] = float(ours @ theirs / (ours @ ours))
        error = {x: rms((model - native)[:, i]) / rms(native[:, i]) for i, x in enumerate(PAIR_SIGNALS)}
        out[f"+-{p}%"] = dict(reading_per_percent=entry, relative_error_of_the_derivative=error)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="output folder of identifiability_runs.py")
    args = parser.parse_args()
    missing = [f"{kind}_u{u}.npz" for u in CONDITIONS for kind in ("blades", "rotor", "turbulence")
               if not (args.folder / f"{kind}_u{u}.npz").is_file()]
    if missing:
        parser.error("missing derivative files: " + ", ".join(missing))
    result = dict(
        assumptions=dict(
            window_s=[20, 120], camera_noise_m=CAMERA, camera_correlation_s=CORRELATION, moment_noise_nm=MOMENT,
            rotor_speed_noise_rpm=SPEED, torque_error_percent=TORQUE, camera_scale_percent=SCALE,
            camera_turn_deg=TURN, cross_wind_mps=CROSS_WIND, inflow_standard_deviation_over_mean_wind=TURBULENCE,
            wind_difference_step_mps=WIND_STEP,
        ),
        limits={}, five_windows_together={}, conditions={},
    )
    for rotor in (True, False):
        for name, channels in SETS.items():
            label = name + (", rotor speed" if rotor else "")
            windows = {u: Window(args.folder, u, channels, rotor) for u in CONDITIONS}
            result["limits"][label] = {f"{u} m/s": limits(w) for u, w in windows.items()}
            result["five_windows_together"][label] = together(windows.values())
    for u in CONDITIONS:
        full, blades = (Window(args.folder, u, SETS[MAIN], x) for x in (True, False))
        result["conditions"][f"{u} m/s"] = dict(
            target_stiffness_limit_with_known=known(full), false_target_stiffness_percent=false_readings(full),
            readings_percent=readings(full), readings_percent_without_rotor_speed=readings(blades),
            held_out_turbulence=held_out(blades), camera_noise=camera_noise(args.folder, u),
            derivative_checks=derivative_checks(args.folder, u),
            reading_per_percent_with_4_steps=blades.fit(blades.unknowns()).read(blades.fine, "target stiffness %"),
        )
    result["native_runs_with_other_stiffness"] = {
        x.stem.removeprefix("pair_"): pair_readings(x) for x in sorted(args.folder.glob("pair_*.npz"))
    }
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
