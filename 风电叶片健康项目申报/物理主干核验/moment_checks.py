"""Test how modal truncation and moment recovery reproduce native stiffness sensitivities.

The input is the extracted native-pairs archive (seed 73, 8 m/s, 0-10 s). Every recovery
except the affine local one is free of fitted coefficients. Writes JSON to stdout.
"""

import argparse
import json
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np
from scipy.interpolate import BarycentricInterpolator
from scipy.linalg import eigh
from scipy.special import roots_jacobi

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "模态核验数据")]
from physics_checks import EXAMPLE, HUB, RHO, RPM, BladeElement, native_table  # noqa: E402
from 曲率指标复算 import constrained_matrix  # noqa: E402

LENGTH, GRAVITY, DT = 61.5, 9.80665, 0.025
STATION = 24  # zero-based index of B1N025
WINDOW = slice(2, 401)  # 0.05-10 s, where five-point differences exist
NODES = np.r_[-1, roots_jacobi(4, 1, 1)[0], 1]
ROTATION_STATIONS = [0, 9, 18, 27, 36, 48]
# Mode order of the archived blade: flap 1, edge 1, flap 2, edge 2, flap 3.
MODE_SETS = {
    "flap 1, edge 1": [0, 1],
    "flap 1-2, edge 1": [0, 1, 2],
    "flap 1-2, edge 1-2": [0, 1, 2, 3],
    "flap 1-3, edge 1": [0, 1, 2, 4],
    "flap 1-3, edge 1-2": [0, 1, 2, 3, 4],
}


def rms(values):
    return float(np.sqrt(np.mean(np.square(values))))


def error(estimate, truth):
    return rms(estimate - truth) / rms(truth)


def rate(values, order):
    """Fourth-order central time derivative along axis -2; the outer samples stay zero."""
    out = np.zeros_like(values)
    a, b, c, d, e = (values[..., i : values.shape[-2] - 4 + i, :] for i in range(5))
    if order == 1:
        out[..., 2:-2, :] = (a - 8 * b + 8 * d - e) / (12 * DT)
    else:
        out[..., 2:-2, :] = (-a + 16 * b - 30 * c + 16 * d - e) / (12 * DT**2)
    return out


class Blade:
    def __init__(self, inputs):
        folder = inputs / "5MW_Baseline"
        rows = [x.split() for x in (folder / "B1_material.dat").read_text().splitlines()[10:]]
        self.eta = np.array([float(x[0]) for x in rows if len(x) == 1])
        matrices = np.array([x for x in rows if len(x) == 6], float).reshape(-1, 2, 6, 6)
        self.s, self.mass = self.eta * LENGTH, matrices[:, 1, 0, 0]
        self.ei_x, self.ei_y, self.gj = (matrices[:, 0, i, i] for i in (3, 4, 5))
        self.zone = (self.eta >= 0.35) & (self.eta <= 0.55)
        points = (folder / "NRELOffshrBsline5MW_BeamDyn.dat").read_text().splitlines()
        points = [x.split() for x in points]
        points = [x for x in points if len(x) == 4 and x[:2] == ["0", "0"]]
        self.twist = np.deg2rad([float(x[3]) for x in points])
        with ZipFile(HERE.parent / "模态核验数据/停机模态复算.zip") as bundle:

            def matrix(case, name):
                text = bundle.read(f"single/5/{case}.sum.yaml").decode()
                return constrained_matrix(text.splitlines(), name)

            self.K, self.M = matrix("healthy", "K_BD"), matrix("healthy", "M_BD")
            self.dK = (matrix("target-plus", "K_BD") - matrix("target-minus", "K_BD")) / 0.02
        self.eigenvalues, self.modes = eigh(self.K, self.M)
        self.tabulate(BladeElement(folder), folder)

    def tabulate(self, bem, folder):
        """Sectional normal, tangential and pitching loads per length at zero pitch, 9 rpm."""
        cm = []
        for name in "Cylinder1 Cylinder2 DU40_A17 DU35_A17 DU30_A17 DU25_A17 DU21_A17 NACA64_A17".split():
            rows = []
            for line in (folder / "Airfoils" / f"{name}.dat").open(errors="replace"):
                try:
                    row = [float(x) for x in line.split()[:4]]
                except ValueError:
                    continue
                if len(row) == 4 and abs(row[0]) <= 180:
                    rows.append(row)
            cm.append(np.array(rows).T)
        rows = [x.split() for x in (folder / "NRELOffshrBsline5MW_AeroDyn_blade.dat").open()]
        rows = [x for x in rows if len(x) == 10 and x[0][0].isdigit()][:19]
        curve, sweep = np.array([[float(x[1]), float(x[2])] for x in rows]).T
        self.offset = [np.interp(self.s + HUB, bem.r, x) for x in (curve, sweep)]

        def loads(wind, rpm=9.0, pitch=0.0):
            out, speed, grid = np.zeros((3, 19)), rpm * RPM, np.linspace(1e-3, 1.5, 400)
            for i in range(1, 18):
                sign = np.sign([bem.section(i, x, wind, speed, pitch)[0] for x in grid])
                first = np.flatnonzero(sign[1:] != sign[:-1])[0]
                low, high = grid[first], grid[first + 1]
                for _ in range(40):
                    mid = (low + high) / 2
                    if np.sign(bem.section(i, mid, wind, speed, pitch)[0]) == sign[first]:
                        low = mid
                    else:
                        high = mid
                _, axial, swirl, cn, ct = bem.section(i, low, wind, speed, pitch)
                square = (wind * (1 - axial)) ** 2 + (speed * bem.r[i] * (1 + swirl)) ** 2
                alpha = np.rad2deg(low - bem.twist[i] - pitch)
                moment = np.interp(alpha, cm[bem.foil[i]][0], cm[bem.foil[i]][3])
                out[:, i] = 0.5 * RHO * square * bem.chord[i] * np.array([cn, ct, moment * bem.chord[i]])
            return np.array([np.interp(self.s + HUB, bem.r, x) for x in out])

        self.winds = np.arange(5.5, 10.6, 0.5)
        self.table = np.array([loads(v) for v in self.winds])
        self.pitch_slope = (loads(8, pitch=1e-3)[0] - loads(8, pitch=-1e-3)[0]) / 2e-3
        self.swirl_slope = (loads(8, rpm=9.05)[0] - loads(8, rpm=8.95)[0]) / (0.1 * RPM * (self.s + HUB))

    def lookup(self, table, wind):
        place = (wind - self.winds[0]) / (self.winds[1] - self.winds[0])
        # Momentum theory has no solution at the lowest startup winds, so hold the edge load.
        place = np.clip(place, 0, len(self.winds) - 1)
        left = np.minimum(place.astype(int), len(self.winds) - 2)
        share, j = place - left, np.arange(len(self.s))
        return table[left, j] * (1 - share) + table[left + 1, j] * share

    def shapes(self, chosen):
        nodal = np.vstack([np.zeros((6, len(chosen))), self.modes[:, chosen]]).reshape(6, 6, -1)
        return BarycentricInterpolator(NODES, nodal[:, :2], axis=0)(2 * self.eta - 1).reshape(-1, len(chosen))

    def project(self, motion, chosen):
        """Least-squares modal coordinates of the x, y station motion, and that motion rebuilt."""
        shapes = self.shapes(chosen)
        flat = motion[:2].transpose(1, 2, 0).reshape(len(motion[0]), -1)
        q = np.linalg.lstsq(shapes, flat.T, rcond=None)[0].T
        rebuilt = motion.copy()
        rebuilt[:2] = (q @ shapes.T).reshape(len(q), -1, 2).transpose(2, 0, 1)
        return q, rebuilt


class Run:
    def __init__(self, path):
        data = native_table(path)
        keep = data["Time"] <= 10.1 + 1e-9
        self.time = data["Time"][keep]

        def stations(name, ids):
            return np.column_stack([data[f"B1N{name.format(i)}"][keep] for i in ids])

        every = [f"{i:03d}" for i in range(1, 50)]
        self.motion = np.stack([stations("{}_TD" + a + "r", every) for a in "xyz"])
        self.torsion = stations("{}RDzr", range(1, 7))
        self.mx, self.my = (stations("{}_M" + a + "L", every) for a in "xy")
        self.omega = data["RotSpeed"][keep] * RPM
        self.azimuth = np.deg2rad(data["Azimuth"][keep])


def outboard(values, s, i):
    part = values[..., i:]
    return ((part[..., 1:] + part[..., :-1]) / 2) @ np.diff(s[i:])


class Recovery:
    """Linearized load balance about the healthy trajectory.

    Axes follow the blade root: x downwind, z to the tip, y = z cross x. The blade moves
    toward -y, so +y velocity lowers the tangential airspeed and the driving force acts
    along -y. Positive pitch turns about -z (FAST_Solver.f90, RootMxc), so positive
    torsion acts as negative pitch and a nose-up airfoil moment acts along +z.
    """

    def __init__(self, blade, base, wind):
        self.blade, self.base = blade, base
        relative = wind[:, None] - rate(base.motion[:2], 1)[0]
        low, high = blade.winds[[0, -1]]
        outside = (relative < low) | (relative > high)
        self.held = dict(
            table_range_m_per_s=[low, high],
            relative_wind_range_m_per_s=[relative[WINDOW].min(), relative[WINDOW].max()],
            sample_share=outside[WINDOW].mean(),
            sample_share_after_1s=outside[40:401].mean(),
        )
        self.force, self.drive, self.pitching = (blade.lookup(blade.table[:, j], relative) for j in range(3))
        self.damping = blade.lookup(np.gradient(blade.table[:, 0], 0.5, axis=0), relative)

    def normal_force(self, velocity, torsion, speed):
        """Change of the sectional normal force from the aerodynamic table slopes."""
        b = self.blade
        change = -self.damping * velocity[0] - b.swirl_slope * velocity[1] - b.pitch_slope * torsion
        return change + b.swirl_slope * (b.s + HUB) * speed[:, None]

    def moment(self, change, torsion, speed, i=STATION, velocity=None, acceleration=None, normal=None):
        """Section moment change MyL (N m) from motion, torsion and rotor-speed changes.

        Velocity and acceleration default to finite differences of the motion, and the
        normal force to the table slopes.
        """
        b, base = self.blade, self.base
        velocity = rate(change[:2], 1) if velocity is None else velocity
        acceleration = rate(change[:2], 2) if acceleration is None else acceleration
        normal = self.normal_force(velocity, torsion, speed) if normal is None else normal
        omega, r, arm = base.omega[:, None], b.s + HUB, b.s - b.s[i]
        axial = b.mass * (omega**2 * r - GRAVITY * np.cos(base.azimuth)[:, None])
        fx = normal - b.mass * acceleration[0]
        fy = -b.mass * acceleration[1] + b.mass * omega**2 * change[1]
        steady = self.force - b.mass * rate(base.motion[:2], 2)[0]
        bend = base.motion[0] - base.motion[0][:, [i]]
        shift = change - change[:, :, [i]]
        my = outboard(fx * arm + steady * shift[2] - axial * shift[0], b.s, i)
        my -= outboard(2 * b.mass * omega * speed[:, None] * r * bend, b.s, i)
        mx = outboard(axial * shift[1] - fy * arm, b.s, i)
        return np.cos(b.twist[i]) * my + np.sin(b.twist[i]) * mx - torsion[:, i] * base.mx[:, i]

    def static_torsion(self, run, h, velocity_change=0.0):
        """Quasi-static torsion from bending-torsion coupling, Cm and aerodynamic-center offsets."""
        b = self.blade
        gain = np.where(b.zone, 1 + h, 1.0)
        normal = self.force - self.damping * velocity_change
        load = run.mx * run.my * (1 / b.ei_x - 1 / b.ei_y) / gain + self.pitching
        load = load - b.offset[0] * self.drive - b.offset[1] * normal
        ds = np.diff(b.s)
        torque = np.zeros_like(load)
        torque[:, :-1] = np.cumsum(((load[:, 1:] + load[:, :-1]) / 2 * ds)[:, ::-1], axis=1)[:, ::-1]
        slope = torque / (b.gj * gain)
        return np.c_[np.zeros(len(slope)), np.cumsum((slope[:, 1:] + slope[:, :-1]) / 2 * ds, axis=1)]


def native_checks(blade, archive, wind):
    runs = {}
    for name in ("base", *(f"{p}{s}{n}" for p in ("", "refined_") for s in ("plus", "minus") for n in (1, 2))):
        runs[name] = Run(archive / "runs" / name / "Case.T1.out")
    base = runs["base"]
    recovery = Recovery(blade, base, wind)
    stations = blade.eta[ROTATION_STATIONS]

    def spread(values):
        return np.array([np.interp(blade.eta, stations, row) for row in values])

    result = {}
    for prefix, label in (("", "dt 1.25 ms"), ("refined_", "dt 0.625 ms")):
        for percent in (1, 2):
            plus, minus = (runs[f"{prefix}{s}{percent}"] for s in ("plus", "minus"))
            h = percent / 100
            change = (plus.motion - minus.motion) / 2
            speed = (plus.omega - minus.omega) / 2
            truth = ((plus.my - minus.my) / 2)[:, STATION]
            native = spread((plus.torsion - minus.torsion) / 2)
            velocity = rate(change[:2], 1)[0]
            static = (
                recovery.static_torsion(plus, h, velocity) - recovery.static_torsion(minus, -h, -velocity)
            ) / 2
            entry = dict(
                native_half_difference_rms_nm=rms(truth[WINDOW]),
                static_torsion_change_error=error(static[WINDOW][:, STATION:], native[WINDOW][:, STATION:]),
            )
            for torsion_name, torsion in (("none", 0 * native), ("quasi-static", static), ("native", native)):
                for name, chosen in (*MODE_SETS.items(), ("all stations", None)):
                    motion = change if chosen is None else blade.project(change, chosen)[1]
                    found = recovery.moment(motion, torsion, speed)
                    entry[f"{torsion_name} torsion; {name}"] = error(found[WINDOW], truth[WINDOW])
            result[f"+-{percent}%, {label}"] = entry
    truth = ((runs["plus1"].my - runs["minus1"].my) / 2)[:, STATION]
    local = {}
    for count in (3, 5, 8):
        chosen = list(range(count))
        q = blade.project(base.motion, chosen)[0]
        weights = np.linalg.lstsq(np.c_[q, np.ones(len(q))], base.my[:, STATION], rcond=None)[0]
        up, down = (blade.project(runs[x].motion, chosen)[0] for x in ("plus1", "minus1"))
        found = ((1.01 * up - 0.99 * down) / 2) @ weights[:count]
        fitted = q @ weights[:count] + weights[count]
        local[f"first {count} modes"] = dict(
            healthy_fit_rmse_nm=rms(fitted - base.my[:, STATION]),
            sensitivity_error=error(found[WINDOW], truth[WINDOW]),
        )
    healthy = recovery.static_torsion(base, 0.0)[WINDOW, -1]
    tip = base.torsion[WINDOW, -1]
    torsion = dict(
        native_tip_mean_rad=tip.mean(),
        computed_tip_mean_rad=healthy.mean(),
        correlation=np.corrcoef(healthy, tip)[0, 1],
    )
    return dict(
        held_aerodynamic_samples=recovery.held,
        load_balance=result,
        local_stiffness_times_curvature=local,
        healthy_static_torsion=torsion,
    )


def linear_checks(blade, base, wind):
    """Truncate a 30-DOF linear blade (no torsional aero coupling) under seed 73 wind and gravity."""
    x = np.linspace(-1, 1, 401)
    s = (x + 1) / 2 * LENGTH
    shape = np.column_stack([BarycentricInterpolator(NODES, row)(x) for row in np.eye(6)])[:, 1:]
    slope = np.gradient(shape, s, axis=0)
    weight = np.full(len(s), s[1])
    weight[[0, -1]] /= 2
    middle = np.argmin(abs(blade.winds - 8))
    mass, force, damping = (
        np.interp(s, blade.s, v)
        for v in (blade.mass, blade.table[middle, 0], np.gradient(blade.table[:, 0], 0.5, axis=0)[middle])
    )
    omega = 9 * RPM
    pull = mass * omega**2 * (s + HUB) * weight
    tension = np.cumsum(pull[::-1])[::-1]

    def block(left, density, axis):
        out = np.zeros((30, 30))
        out[axis::6, axis::6] = left.T @ (left * (weight * density)[:, None])
        return out

    geometric = block(slope, tension, 0) + block(slope, tension, 1) - block(shape, mass * omega**2, 1)
    aero = block(shape, damping, 0)
    load = np.zeros((30, 3))
    load[::6, 0], load[::6, 1] = shape.T @ (weight * force), shape.T @ (weight * damping)
    load[1::6, 2] = -shape.T @ (weight * mass * GRAVITY)
    j = np.argmin(abs(s - blade.s[STATION]))
    outer, arm = weight * (s >= s[j]), np.clip(s - s[j], 0, None) * weight
    step, substeps = DT / 4, 4
    angle = np.unwrap(base.azimuth)

    def simulate(h, chosen):
        basis = np.eye(30) if chosen is None else blade.modes[:, chosen]

        def reduce(a):
            return basis.T @ a @ basis

        elastic = blade.K + h * blade.dK
        # Representative stiffness-proportional damping within the input 0.0014-0.0022 s range.
        k, c, m = reduce(elastic + geometric), reduce(0.0018 * elastic + aero), reduce(blade.M)
        f = basis.T @ load

        def drive(t):
            return f @ [1, np.interp(t, base.time, wind) - 8, np.sin(np.interp(t, base.time, angle))]

        q = np.linalg.solve(k, drive(0))
        v, rows = 0 * q, []
        left = np.linalg.inv(m + step / 2 * c + step**2 / 4 * k)
        for n in range(401 * substeps):
            t = n * step
            if n % substeps == 0:
                a = np.linalg.solve(m, drive(t) - c @ v - k @ q)
                rows.append([basis @ q, basis @ v, basis @ a])
            half = left @ (m @ v + step / 2 * (drive(t + step / 2) - k @ q))
            q, v = q + step * half, 2 * half - v
        u, v, a = np.array(rows).transpose(1, 0, 2)
        ux, vx, ax = (z[:, ::6] @ shape.T for z in (u, v, a))
        gust = wind[:401, None] - 8
        balance = (force + damping * (gust - vx) - mass * ax) @ arm
        balance -= ((ux - ux[:, [j]]) * mass * omega**2 * (s + HUB)) @ outer
        return u[:, 24], balance, (1 + h) * blade.ei_y[STATION] * (u[:, 4::6] @ slope[j])

    def sensitivity(chosen):
        return [(p - n) / 2 for p, n in zip(simulate(0.01, chosen), simulate(-0.01, chosen))]

    tip, balance, local = sensitivity(None)
    result = {"full model, local recovery against load balance": error(local, balance)}
    for name, chosen in MODE_SETS.items():
        found = sensitivity(chosen)
        result[name] = dict(tip_error=error(found[0], tip), balance_error=error(found[1], balance))
    return result


def cancellation():
    """Compare the direct 1% stiffness term with the native half difference for the test seeds."""
    result = {}
    with ZipFile(EXAMPLE / "reference-data.zip") as bundle:

        def moment(seed, case):
            with bundle.open(f"test/s{seed}/{case}/native.out") as stream:
                column = stream.readline().split().index(b"B1N025_MyL")
                return np.loadtxt(stream, skiprows=1, usecols=column)[:401]

        for seed in (91, 137):
            direct = 0.01 * rms(moment(seed, "healthy"))
            half = (moment(seed, "plus1") - moment(seed, "minus1")) / 2
            result[f"s{seed}"] = dict(
                direct_term_rms_nm=direct, half_difference_rms_nm=rms(half), ratio=direct / rms(half), initial_nm=half[0]
            )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("native_pairs", type=Path)
    archive = parser.parse_args().native_pairs
    blade = Blade(archive / "baseline-inputs")
    base = Run(archive / "runs/base/Case.T1.out")
    with ZipFile(EXAMPLE / "reference-data.zip") as bundle, bundle.open("train/s73/healthy/drivers.tsv") as stream:
        wind = np.loadtxt(stream, skiprows=1)[: len(base.time), 1]
    phi = blade.modes[:, :5]
    result = dict(
        frequencies_hz=np.sqrt(blade.eigenvalues[:5]) / (2 * np.pi),
        zone_stiffness_projection_per_s2=phi.T @ blade.dK @ phi,
        healthy_one_percent_moment_rms_nm=0.01 * rms(base.my[WINDOW, STATION]),
        cancellation=cancellation(),
        native=native_checks(blade, archive, wind),
        linear_blade=linear_checks(blade, base, wind),
    )
    print(json.dumps(result, indent=2, ensure_ascii=False, default=lambda x: np.asarray(x).tolist()))


if __name__ == "__main__":
    main()
