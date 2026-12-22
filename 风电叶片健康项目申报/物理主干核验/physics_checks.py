"""Check the physical relations behind the world-model plan against native runs and blade1.wm.

Inputs: a FAST.Farm executable with --world-model, the extracted native-pairs archive
(runs/base and baseline-inputs), and the 60 s blade-field directory. Writes JSON to stdout.
"""

import argparse
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from zipfile import ZipFile

import numpy as np

WM = Path(__file__).resolve().parents[2] / "glue-codes" / "fast-farm" / "world_model"
sys.path.insert(0, str(WM))
from initialize import read_heads  # noqa: E402

EXAMPLE = WM / "examples" / "nrel5mw"
GEAR, RHO, HUB, TIP = 97.0, 1.225, 1.5, 63.0
RPM = np.pi / 30
TARGETS = ["B1N049_TDxr", "B1N025_MyL"]
FOILS = "Cylinder1 Cylinder2 DU40_A17 DU35_A17 DU30_A17 DU25_A17 DU21_A17 NACA64_A17"


class Frozen:
    """Run the packaged model on in-memory driver tables."""

    def __init__(self, binary, folder):
        self.binary, self.folder, self.count = binary, Path(folder), 0
        self.model = EXAMPLE / "blade1.wm"
        _, _, self.labels, _, _ = read_heads(self.model)
        lines = self.model.read_text().splitlines()
        self.inputs = [line.split()[0] for line in lines[3:10]]

    def table(self, names, rows):
        self.count += 1
        path = self.folder / f"table{self.count}"
        head = "Time " + " ".join(names)
        np.savetxt(path, rows, header=head, comments="", fmt="%.16g")
        return path

    def run(self, mode, drivers, *extra):
        out = self.folder / f"out{self.count}-{mode}"
        source = self.table(self.inputs, drivers)
        command = [self.binary, "--world-model", mode, self.model, 0, source, out, *extra]
        subprocess.run([str(c) for c in command], check=True)
        return np.loadtxt(out, skiprows=1, ndmin=2)

    def rollout(self, drivers):
        return self.run("rollout", drivers)[:, 1 : 1 + len(self.labels)]


def constant_drivers(seconds, wind, pitch, torque):
    time = np.arange(round(seconds / 0.025) + 1) * 0.025
    return np.column_stack([time, np.tile([wind] * 3 + [pitch] * 3 + [torque], (len(time), 1))])


def frozen_checks(model):
    edge, tip, power = (model.labels.index(k) for k in ("B1N049_TDyr", TARGETS[0], "GenPwr"))
    y = model.rollout(constant_drivers(600, 8, 0, 19.5))[:, edge]
    phase = np.exp(-2j * np.pi * 0.15 * np.arange(800) * 0.025)
    amplitude = {}
    for start in (0, 100, 200, 400, 580):
        part = y[start * 40 : start * 40 + 800]
        amplitude[f"{start}-{start + 20} s"] = 2 * abs(np.mean((part - part.mean()) * phase))
    steady = {}
    for wind, pitch, torque in ((0, 0, 0), (8, 0, 19.5), (25, 23, 43)):
        mean = model.rollout(constant_drivers(600, wind, pitch, torque))[-800:].mean(0)
        steady[f"{wind} m/s, {pitch} deg, {torque} kNm"] = dict(tip_x_m=mean[tip], power_kw=mean[power])
    return dict(edge_1p_amplitude_m=amplitude, steady=steady)


def driver_error_checks(model):
    """Stiffness change reported when a healthy blade is observed through biased drivers."""
    ids = [model.labels.index(k) for k in TARGETS]
    result = {}
    with ZipFile(EXAMPLE / "reference-data.zip") as bundle:
        for seed in (91, 137):
            with bundle.open(f"test/s{seed}/healthy/drivers.tsv") as stream:
                base = np.loadtxt(stream, skiprows=1)[:401]
            for name, cols, step in (("pitch B1 +0.05 deg", [4], 0.05), ("wind +0.05 m/s", [1, 2, 3], 0.05)):
                biased = base.copy()
                biased[:, cols] += step
                change = (model.rollout(biased) - model.rollout(base))[:, ids]
                seen = model.table(TARGETS, np.column_stack([base[:, 0], change]))
                result[f"s{seed}, {name}"] = model.run("infer-delta", base, seen)[0, 0]
    return result


def native_table(path):
    lines = path.read_text(errors="replace").splitlines()
    head = next(i for i, line in enumerate(lines) if line.split()[:1] == ["Time"])
    rows = np.array([line.split() for line in lines[head + 2 :]], float)
    return dict(zip(lines[head].split(), rows.T))


def azimuth_fit(azimuth_deg, values):
    angle = np.deg2rad(azimuth_deg)
    design = np.column_stack([np.ones(len(angle)), np.sin(angle), np.cos(angle)])
    c = np.linalg.lstsq(design, values, rcond=None)[0]
    r2 = 1 - np.var(values - design @ c) / np.var(values)
    return dict(sin_m=c[1], cos_m=c[2], amplitude_m=np.hypot(c[1], c[2]), r2=r2)


def rotor_checks(run):
    late = run["Time"] >= 1
    omega = run["RotSpeed"] * RPM
    ratio = run["GenPwr"] / (run["GenTq"] * run["GenSpeed"] * RPM)
    net = run["RtAeroPwr"] / omega - GEAR * run["GenTq"] * 1e3
    impulse = np.r_[0, np.cumsum((net[1:] + net[:-1]) / 2 * np.diff(run["Time"]))]
    design = np.column_stack([impulse[late], np.ones(late.sum())])
    c = np.linalg.lstsq(design, omega[late], rcond=None)[0]
    rigid = 0.944 * GEAR * run["GenTq"][late] * omega[late]
    return dict(
        rigid_shaft_power_rmse_kw=np.sqrt(np.mean((rigid - run["GenPwr"][late]) ** 2)),
        generator_power_std_kw=run["GenPwr"][late].std(),
        power_over_torque_speed=[ratio[late].min(), ratio[late].max()],
        inertia_kg_m2=1 / c[0],
        rpm_residual_std=np.std(design @ c - omega[late]) / RPM,
        rpm_std=np.std(omega[late]) / RPM,
    )


def gravity_checks(folder):
    result = {}
    for case in ("generating-8-270", "generating-12-300"):
        data = np.load(folder / case / "field.npz")
        for blade in range(3):
            for low, high in ((2, 22), (40, 60)):
                keep = (data["time_s"] >= low) & (data["time_s"] <= high)
                result[f"{case}, blade {blade + 1}, {low}-{high} s"] = azimuth_fit(
                    data["azimuth_deg"][keep] + 120 * blade,
                    data["displacement_r_m"][keep, blade, -1, 1],
                )
    return result


class BladeElement:
    """Steady BEM (Glauert correction, tip and hub loss) for one blade in uniform wind."""

    def __init__(self, folder):
        rows = [x.split() for x in (folder / "NRELOffshrBsline5MW_AeroDyn_blade.dat").open()]
        rows = [x for x in rows if len(x) == 10 and re.match(r"^[0-9.]+E", x[0])][:19]
        span, twist, self.chord, foil = np.array([[float(x[i]) for i in (0, 4, 5, 6)] for x in rows]).T
        self.r, self.twist, self.foil = span + HUB, np.deg2rad(twist), foil.astype(int) - 1
        self.polars = [self.polar(folder / "Airfoils" / f"{name}.dat") for name in FOILS.split()]

    @staticmethod
    def polar(path):
        rows = []
        for line in path.open(errors="replace"):
            try:
                rows.append([float(x) for x in line.split()[:3]])
            except ValueError:
                continue
        rows = [x for x in rows if len(x) == 3 and "!" not in x]
        first = next(i for i, x in enumerate(rows) if x[0] == -180)
        last = next(i for i, x in enumerate(rows) if i > first and x[0] >= 180)
        return np.array(rows[first : last + 1]).T

    def section(self, i, phi, wind, speed, pitch):
        r, s, c = self.r[i], np.sin(phi), np.cos(phi)
        alpha = np.rad2deg((phi - self.twist[i] - pitch + np.pi) % (2 * np.pi) - np.pi)
        a, cl, cd = self.polars[self.foil[i]]
        cl, cd = np.interp(alpha, a, cl), np.interp(alpha, a, cd)
        cn, ct = cl * c + cd * s, cl * s - cd * c
        tip = np.arccos(np.exp(-1.5 * (TIP - r) / (r * s)))
        hub = np.arccos(np.exp(-1.5 * (r - HUB) / (HUB * s)))
        loss = max(4 / np.pi**2 * tip * hub, 1e-4)
        solidity = 3 * self.chord[i] / (2 * np.pi * r)
        k, kp = solidity * cn / (4 * loss * s * s), solidity * ct / (4 * loss * s * c)
        if k <= 2 / 3:
            axial = k / (1 + k)
        else:
            g1 = 2 * loss * k - (10 / 9 - loss)
            g2 = 2 * loss * k - loss * (4 / 3 - loss)
            g3 = 2 * loss * k - (25 / 9 - 2 * loss)
            axial = (g1 - np.sqrt(max(g2, 0))) / g3 if abs(g3) > 1e-6 else 1 - 0.5 / np.sqrt(g2)
        residual = s / (1 - axial) - wind * c / (speed * r) * (1 - kp)
        return residual, axial, kp / (1 - kp), cn, ct

    def __call__(self, wind, rpm, pitch_deg):
        """Thrust (N) and torque (N m) of one blade."""
        speed, pitch = rpm * RPM, np.deg2rad(pitch_deg)
        load = np.zeros((2, len(self.r)))
        grid = np.linspace(1e-4, np.pi / 2 - 1e-4, 60)
        for i in range(1, len(self.r) - 1):
            signs = np.sign([self.section(i, x, wind, speed, pitch)[0] for x in grid])
            crossing = np.flatnonzero(signs[1:] != signs[:-1])
            if not len(crossing):
                raise ValueError(f"no inflow solution at r={self.r[i]:.2f} m")
            low, high = grid[crossing[0]], grid[crossing[0] + 1]
            for _ in range(30):
                mid = (low + high) / 2
                if np.sign(self.section(i, mid, wind, speed, pitch)[0]) == signs[crossing[0]]:
                    low = mid
                else:
                    high = mid
            _, axial, swirl, cn, ct = self.section(i, low, wind, speed, pitch)
            square = (wind * (1 - axial)) ** 2 + (speed * self.r[i] * (1 + swirl)) ** 2
            load[:, i] = 0.5 * RHO * square * self.chord[i] * np.array([cn, ct * self.r[i]])
        return ((load[:, 1:] + load[:, :-1]) / 2) @ np.diff(self.r)


def aero_checks(bem, run):
    gusts = {}
    for rpm in (9.0, 12.1):
        for pitch in (0, 5, 10, 15):
            step = (bem(13, rpm, pitch) - bem(12, rpm, pitch)) / 1e3
            gusts[f"{rpm} rpm, {pitch} deg"] = dict(thrust_kn=step[0], torque_knm=step[1])
    with ZipFile(EXAMPLE / "reference-data.zip") as bundle:
        with bundle.open("train/s73/healthy/drivers.tsv") as stream:
            drivers = np.loadtxt(stream, skiprows=1)
    n = len(drivers)
    if not np.array_equal(run["GenTq"][:n], drivers[:, 7]) or drivers[:, 4:7].any():
        raise ValueError("the archived base run must match the zero-pitch seed 73 drivers")
    winds, speeds = np.arange(5, 11.01, 0.5), (8.6, 9.1)
    grid = np.array([[bem(v, w, 0) for w in speeds] for v in winds])
    rpm, late = run["RotSpeed"][:n], run["Time"][:n] >= 1
    share = np.clip((rpm - speeds[0]) / (speeds[1] - speeds[0]), 0, 1)
    # Mean of (r/R)^2 over the four radii that define the sector wind.
    weight = np.mean(np.square([0.35, 0.55, 0.75, 0.9]))
    tip = np.column_stack([run[f"B{b}TipTDxr"][:n] for b in (1, 2, 3)])
    velocity = np.gradient(tip, 0.025, axis=0)
    comparison = {}
    for name, relative in (("sector wind", drivers[:, 1:4]), ("minus blade velocity", drivers[:, 1:4] - weight * velocity)):
        if relative[late].min() < winds[0] or relative[late].max() > winds[-1]:
            raise ValueError("relative wind outside the sampled aerodynamic range")
        force, torque = (
            sum(
                np.interp(relative[:, b], winds, grid[:, 0, j]) * (1 - share)
                + np.interp(relative[:, b], winds, grid[:, 1, j]) * share
                for b in range(3)
            )
            for j in (0, 1)
        )
        for label, x, y in (
            ("thrust_kn", force / 1e3, run["RtAeroFxh"][:n] / 1e3),
            ("power_kw", torque * rpm * RPM / 1e3, run["RtAeroPwr"][:n] / 1e3),
        ):
            x, y = x[late], y[late]
            comparison[f"{label}, {name}"] = dict(
                mean_bias=x.mean() / y.mean() - 1,
                rmse=np.sqrt(np.mean((x - y) ** 2)),
                native_std=y.std(),
                correlation=np.corrcoef(x, y)[0, 1],
            )
    return dict(wind_12_to_13_per_blade=gusts, seed_73_from_1s=comparison)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fastfarm", type=Path)
    parser.add_argument("native_pairs", type=Path)
    parser.add_argument("blade_field", type=Path)
    args = parser.parse_args()
    run = native_table(args.native_pairs / "runs/base/Case.T1.out")
    bem = BladeElement(args.native_pairs / "baseline-inputs/5MW_Baseline")
    with tempfile.TemporaryDirectory() as folder:
        model = Frozen(args.fastfarm.resolve(strict=True), folder)
        result = dict(
            frozen_model=frozen_checks(model),
            stiffness_seen_from_driver_bias=driver_error_checks(model),
            rotor=rotor_checks(run),
            edge_tip_vs_azimuth=gravity_checks(args.blade_field),
            aerodynamics=aero_checks(bem, run),
        )
    print(json.dumps(result, indent=2, ensure_ascii=False, default=float))


if __name__ == "__main__":
    main()
