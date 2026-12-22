"""Attribute the station 25 moment-sensitivity error with the native diagnostic runs.

First closes the balance with native loads and motion, then replaces native terms by
the approximations of the reduced model. Seed 73, +-1% and +-2% at both native time steps.
No fitted coefficients. Writes JSON to stdout.
"""

import argparse
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from moment_checks import EXAMPLE, GRAVITY, MODE_SETS, STATION, WINDOW, Blade, Recovery, Run, error, rate, rms
from physics_checks import native_table

TILT, PRECONE = np.deg2rad(5), np.deg2rad(2.5)
PAIRS = {
    "+-1%, dt 1.25 ms": ("", 1),
    "+-2%, dt 1.25 ms": ("", 2),
    "+-1%, dt 0.625 ms": ("refined_", 1),
    "+-2%, dt 0.625 ms": ("refined_", 2),
}
SPANS = {"0.05-10 s": WINDOW, "0.05-1 s": slice(2, 41), "1-10 s": slice(41, 401)}


def rotation(p):
    """Rotation matrices of Wiener-Milenkovic parameters."""
    square = (p**2).sum(-1)[..., None, None]
    p0 = 2 - square / 8
    x, y, z = np.moveaxis(p, -1, 0)
    zero = 0 * x
    skew = np.stack([zero, -z, y, z, zero, -x, -y, x, zero], -1).reshape(*x.shape, 3, 3)
    outer = p[..., :, None] * p[..., None, :]
    return ((p0**2 - square) * np.eye(3) + 2 * p0 * skew + 2 * outer) / (4 - p0) ** 2


def gravity(azimuth):
    """Gravity in blade 1 root axes; the shaft points down by the tilt and tips lean upwind."""
    shaft = np.array([np.cos(TILT), 0, -np.sin(TILT)])
    up = np.array([np.sin(TILT), 0, np.cos(TILT)])
    radial = np.cos(azimuth)[:, None] * up + np.sin(azimuth)[:, None] * np.cross(shaft, up)
    z = np.cos(PRECONE) * radial - np.sin(PRECONE) * shaft
    x = np.cos(PRECONE) * shaft + np.sin(PRECONE) * radial
    return -GRAVITY * np.stack([x[:, 2], np.cross(z, x)[:, 2], z[:, 2]], -1)


class Diagnostic:
    def __init__(self, path, blade, folder):
        data = native_table(path)
        keep = data["Time"] <= 10.1 + 1e-9

        def beam(name):
            head, tail = name[:-1], name[-1]
            columns = [[data[f"B1N{j:03d}_{head}{a}{tail}"][keep] for j in range(1, 50)] for a in "xyz"]
            return np.array(columns).transpose(2, 1, 0)

        rows = [x.split() for x in (folder / "NRELOffshrBsline5MW_AeroDyn_blade.dat").open()]
        rows = [x for x in rows if len(x) == 10 and x[0][0].isdigit()][:19]
        span, curve, sweep = np.array([[float(v) for v in x[:3]] for x in rows]).T

        def aero(name):
            values = np.column_stack([data[f"AB1N{j:03d}{name}"][keep] for j in range(1, 20)])
            return np.array([np.interp(blade.s, span, row) for row in values])

        self.blade = blade
        self.motion, self.velocity, self.acceleration = beam("TDr"), beam("TVr"), beam("TAr")
        self.axes = rotation(beam("RDr"))
        self.force, self.moment = beam("Fr"), beam("Mr")
        self.normal, self.tangential, self.pitching = aero("Fx"), aero("Fy"), aero("Mm")
        self.offset = np.stack([np.interp(blade.s, span, v) for v in (curve, sweep, 0 * span)], -1)
        self.gravity = gravity(np.deg2rad(data["Azimuth"][keep]))
        self.my = data["B1N025_MyL"][keep]
        self.torsion = np.arctan2(self.axes[..., 1, 0], self.axes[..., 0, 0])

    def balance(self, i):
        """Root-axis moment at station i from every native load outboard of it."""
        s, mass = self.blade.s, self.blade.mass[:, None]
        # AeroDyn loads act in axes that follow the flapwise slope but not sweep or twist.
        slope = np.arctan2(self.axes[..., 0, 2], self.axes[..., 2, 2])
        cos, sin = np.cos(slope), np.sin(slope)
        aero = np.stack([self.normal * cos, -self.tangential, -self.normal * sin], -1)
        body = mass * (self.gravity[:, None] - self.acceleration)
        position = self.motion + np.stack([0 * s, 0 * s, s], -1)
        center = np.einsum("tjab,jb->tja", self.axes, self.offset)
        density = np.cross(position - position[:, [i]], aero + body) + np.cross(center, aero)
        density += self.pitching[..., None] * np.stack([sin, 0 * sin, cos], -1)
        return np.einsum("tjc,j->tc", (density[:, i + 1 :] + density[:, i:-1]) / 2, np.diff(s[i:]))

    def local(self, moment, i=STATION):
        """Sectional MyL of a root-axis moment."""
        x, y, _ = np.einsum("tba,tb->at", self.axes[:, i], moment)
        return np.sin(self.blade.twist[i]) * x + np.cos(self.blade.twist[i]) * y


def budget(blade, recovery, runs, archive):
    """Sensitivity errors of one perturbation pair; h is its relative stiffness change."""
    plus, minus, h = runs
    upper, lower = archive

    def half(value):
        return (value(plus) - value(minus)) / 2

    truth = half(lambda x: x.my)
    omega = recovery.base.omega[:, None]
    speed = (upper.omega - lower.omega) / 2
    motion = half(lambda x: x.motion).transpose(2, 0, 1)
    velocity = rate(motion[:2], 1)
    # Remove the centripetal part, which the balance counts through the edgewise position.
    acceleration = half(lambda x: x.acceleration).transpose(2, 0, 1)[:2].copy()
    acceleration[1] += omega**2 * motion[1]
    torsion, normal = half(lambda x: x.torsion), half(lambda x: x.normal)
    static = recovery.static_torsion(upper, h, velocity[0])
    static = (static - recovery.static_torsion(lower, -h, -velocity[0])) / 2

    chosen = MODE_SETS["flap 1-3, edge 1"]
    flat = {
        "motion": blade.project(motion, chosen)[1],
        "acceleration": blade.project(acceleration, chosen)[1],
    }
    flat["velocity"] = rate(flat["motion"][:2], 1)
    ladder = {
        "native loads and motion, full geometry": half(lambda x: x.local(x.balance(STATION))),
        "linearized balance": recovery.moment(motion, torsion, speed, acceleration=acceleration, normal=normal),
        "+ aerodynamic table": recovery.moment(motion, torsion, speed, acceleration=acceleration),
        "+ quasi-static torsion": recovery.moment(motion, static, speed, acceleration=acceleration),
        "+ flap 1-3, edge 1": recovery.moment(
            flat["motion"], static, speed, velocity=flat["velocity"], acceleration=flat["acceleration"]
        ),
        "+ acceleration from 40 Hz displacement": recovery.moment(flat["motion"], static, speed),
    }
    table = {
        "native torsion": recovery.normal_force(velocity, torsion, speed),
        "quasi-static torsion": recovery.normal_force(velocity, static, speed),
        "no torsion": recovery.normal_force(velocity, 0 * torsion, speed),
    }
    arm = blade.s - blade.s[STATION]

    def moment_of(force):
        q = (force * arm)[:, STATION:]
        return ((q[:, 1:] + q[:, :-1]) / 2) @ np.diff(blade.s[STATION:])

    second = rate(motion[:2], 2)[0]
    return dict(
        native_half_difference_rms_nm={k: rms(truth[w]) for k, w in SPANS.items()},
        sensitivity_error={k: {n: error(v[w], truth[w]) for n, v in ladder.items()} for k, w in SPANS.items()},
        aerodynamic_moment_change_error={
            k: error(moment_of(v)[WINDOW], moment_of(normal)[WINDOW]) for k, v in table.items()
        },
        displacement_derived_acceleration_error={
            f"station {i + 1}": {k: error(second[w, i], acceleration[0][w, i]) for k, w in SPANS.items()}
            for i in (24, 36, 48)
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("native_pairs", type=Path)
    parser.add_argument("diagnostics", type=Path, help="output of native_diagnostics.py")
    args = parser.parse_args()
    agreement = json.loads((args.diagnostics / "agreement.json").read_text())
    if any(x["largest_relative_difference"] for x in agreement.values()):
        raise ValueError("diagnostic runs differ from the archived trajectories")
    blade = Blade(args.native_pairs / "baseline-inputs")
    folder = args.native_pairs / "baseline-inputs/5MW_Baseline"
    base = Run(args.native_pairs / "runs/base/Case.T1.out")
    with ZipFile(EXAMPLE / "reference-data.zip") as bundle, bundle.open("train/s73/healthy/drivers.tsv") as stream:
        wind = np.loadtxt(stream, skiprows=1)[: len(base.time), 1]
    recovery = Recovery(blade, base, wind)

    def diagnostic(name):
        return Diagnostic(args.diagnostics / name / "FarmInputs/Case.T1.out", blade, folder)

    pairs = {}
    for label, (prefix, percent) in PAIRS.items():
        names = [f"{prefix}{sign}{percent}" for sign in ("plus", "minus")]
        archive = [Run(args.native_pairs / "runs" / name / "Case.T1.out") for name in names]
        pairs[label] = budget(blade, recovery, (*map(diagnostic, names), percent / 100), archive)
    healthy = diagnostic("base")
    result = dict(
        agreement_with_archive=agreement,
        healthy_balance_error={
            f"station {i + 1}": error(healthy.balance(i)[WINDOW, 1], healthy.moment[WINDOW, i, 1])
            for i in (0, 12, STATION)
        },
        pairs=pairs,
    )
    print(json.dumps(result, indent=2, ensure_ascii=False, default=lambda x: np.asarray(x).tolist()))


if __name__ == "__main__":
    main()
