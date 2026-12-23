"""Check the compiled physics world model against the offline equations and one native seed.

Native rotor motion and nodal loads of blade 1 drive the command `FAST.Farm --world-model` with a
model file from build_physics.py. Covers agreement with structure_checks.py, the errors to the
native run and their thresholds, step halving, derivatives, restart, long-time weight response and
a free rotor with the native torque. Nothing is fitted. Writes JSON to stdout.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import itertools
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from moment_budget import SPANS, gravity
from moment_checks import DT, STATION, error, rate, rms
from moment_checks import Blade as Sections
from physics_checks import RPM
from structure_checks import (
    MATRICES, SUBSTEPS, Blade, Case, Turbine, compare, half_difference, make, native_seen, seen, simulate,
)
from build_physics import inside, lines, model_values, output_channels, scalar, structure, write_physics

PERTURBATIONS = {"base": 0.0, "plus1": 0.01, "minus1": -0.01, "plus2": 0.02, "minus2": -0.02}
SIGNALS = {
    "tip_flap": "B1N049_TDxr", "tip_edge": "B1N049_TDyr", "station_25_flap": "B1N025_TDxr",
    "station_25_edge": "B1N025_TDyr", "tip_flap_velocity": "B1N049_VxRel", "tip_edge_velocity": "B1N049_VyRel",
}
NMODE = 5
DRIVERS = ["PitchB1_deg", "PitchB2_deg", "PitchB3_deg", "GenTq_kNm", "AeroTqB1_kNm", "AeroTqB2_kNm", "AeroTqB3_kNm"]
DRIVERS += [f"AeroB{b}Mode{i}" for b in (1, 2, 3) for i in range(1, NMODE + 1)] + ["Azimuth_deg", "RotSpeed_rpm"]
HEALTHY_LIMIT, DERIVATIVE_LIMIT, START_LIMIT = 0.10, 0.20, 0.05


class Backend:
    """Calls of the compiled command in one folder."""

    def __init__(self, executable, folder, turbine, matrices):
        self.executable, self.folder = executable.resolve(strict=True), Path(folder)
        self.count, self.models = itertools.count(), {}
        self.channels = output_channels(matrices["shapes"], [STATION + 1, 49])
        self.names = [x[0] for x in self.channels]
        for n in (1, 2, 4, 8, 16):
            self.models[n] = self.folder / f"model-{n}.wm"
            write_physics(self.models[n], model_values(turbine, matrices, DT, n), self.channels)

    def path(self):
        return self.folder / f"file{next(self.count)}"

    def table(self, values, names):
        path = self.path()
        rows = np.column_stack((DT * np.arange(len(values)), values))
        np.savetxt(path, rows, fmt="%.17g", comments="", header="Time " + " ".join(names))
        return path

    def call(self, mode, h, drivers, *extra, substeps=SUBSTEPS):
        output = self.path()
        command = [self.executable, "--world-model", mode, self.models[substeps], h, drivers, output, *extra]
        subprocess.run([str(x) for x in command], check=True, capture_output=True, text=True)
        return output

    def series(self, *arguments, **options):
        return np.loadtxt(self.call(*arguments, **options), skiprows=1)[:, 1:]

    def signals(self, rows, first=0):
        return {k: rows[:, first + self.names.index(v)] for k, v in SIGNALS.items()}


def drivers(case, load):
    """Rows of one native run. The other blades take the loads of blade 1, which alone are recorded."""
    data, n = case.data, len(case.speed)
    torque = data["RtAeroPwr"][:n] / case.speed / 1e3
    pitch = np.column_stack([data[f"BlPitch{b}"][:n] for b in (1, 2, 3)])
    return np.column_stack(
        (pitch, data["GenTq"][:n], *[torque / 3] * 3, load, load, load, np.rad2deg(case.azimuth), case.speed / RPM)
    )


def gate(result):
    """Thresholds of the response to given loads, for every window and perturbation size on its own."""
    rows = {}
    for window, entry in result.items():
        for name in ("tip_flap", "tip_edge"):
            rows[f"healthy {name}, {window}"] = entry["healthy"][name]["rmse_over_native_std"], HEALTHY_LIMIT
        for size, errors in entry["half_difference_error"].items():
            rows[f"tip_flap derivative {size}, {window}"] = errors["tip_flap"], DERIVATIVE_LIMIT
    return {k: dict(error=v, limit=limit, passed=bool(v <= limit)) for k, (v, limit) in rows.items()}


def start_checks(runs, truth):
    out = {}
    first = {k: {x: v[x][0] for x in ("tip_flap", "tip_edge")} for k, v in runs.items()}
    native = {k: {x: v[x][0] for x in ("tip_flap", "tip_edge")} for k, v in truth.items()}
    for x in ("tip_flap", "tip_edge"):
        ours, theirs = ((s["plus1"][x] - s["minus1"][x]) / 2 for s in (first, native))
        out[x] = dict(
            healthy_m=first["base"][x], native_m=native["base"][x],
            healthy_relative_error=abs(first["base"][x] / native["base"][x] - 1),
            half_difference_1pct_m=ours, native_half_difference_1pct_m=theirs,
            half_difference_absolute_error_m=abs(ours - theirs), half_difference_relative_error=abs(ours / theirs - 1),
        )
    limits = (out["tip_flap"]["healthy_relative_error"], out["tip_edge"]["healthy_relative_error"])
    out["healthy_and_flap_derivative_within_5pct"] = bool(
        max(*limits, out["tip_flap"]["half_difference_relative_error"]) <= START_LIMIT
    )
    out["edge_derivative_within_5pct"] = bool(out["tip_edge"]["half_difference_relative_error"] <= START_LIMIT)
    return out


def derivative_checks(backend, rows):
    """Tangent against central differences, adjoint against tangent, and restart, on the native drivers."""
    rng, ny, eps, h = np.random.default_rng(5), len(backend.names), 1e-5, 0.007
    out = {}
    for name, columns in (("native rotor motion", len(DRIVERS)), ("free rotor", len(DRIVERS) - 2)):
        u, names = rows[:, :columns], DRIVERS[:columns]
        size = np.r_[np.ones(ny - 5), 0.01, 1000, 360, 10, 1000]
        direction = rng.normal(size=u.shape) * np.r_[[0.3] * 3, 1, [100.0] * 3, [10.0] * (3 * NMODE), 2, 0.2][:columns]
        table = backend.table(u, names)
        entry = {}
        for kind, dh, du in (("stiffness at fixed drivers", 1.0, 0 * u), ("drivers", 0.0, direction)):
            ends = [
                backend.series("rollout", h + e * dh, backend.table(u + e * du, names))[:, :ny] for e in (eps, -eps)
            ]
            slope = backend.series("tangent", h, table, dh, backend.table(du, names))[:, ny:] / size
            difference = (ends[0] - ends[1]) / (2 * eps) / size
            entry[f"tangent, {kind}"] = dict(
                largest_absolute_error=abs(slope - difference).max(), largest_value=abs(difference).max(),
                within_test_tolerance=bool((abs(slope - difference) <= 2e-8 + 2e-7 * abs(difference)).all()),
            )
        seed = rng.normal(size=(len(u), ny))
        lines = backend.call("adjoint", h, table, backend.table(seed, backend.names)).read_text().splitlines()
        gh, gu = float(lines[1].split()[1]), np.loadtxt(lines[4 : 4 + len(u)])[:, 1:]
        forward = np.sum(backend.series("tangent", h, table, 0.27, backend.table(direction, names))[:, ny:] * seed)
        entry["adjoint_inner_product_relative_error"] = abs((0.27 * gh + np.sum(direction * gu)) / forward - 1)
        cut = len(u) // 2
        saved = backend.call("state", h, backend.table(u[: cut + 1], names))
        whole = backend.series("rollout", h, table)[cut:, :ny]
        again = backend.series("rollout", h, backend.table(u[cut:], names), saved)[:, :ny]
        entry["restart_largest_difference"] = abs(again - whole).max()
        out[name] = entry
    return out


def persistence_checks(backend):
    """Weight response of the healthy blade 1: once per turn at 9 rpm for 600 s, and at standstill."""
    time = DT * np.arange(24001)
    steady = np.zeros((len(time), len(DRIVERS)))
    steady[:, -2], steady[:, -1] = 54 * time, 9
    rows = backend.signals(backend.series("rollout", 0.0, backend.table(steady, DRIVERS)))
    turn, out = np.exp(-1j * np.deg2rad(54 * time)), {}
    for x in ("tip_flap", "tip_edge"):
        size = [2 * abs(np.mean((rows[x] * turn)[(time >= a) & (time < b)])) for a, b in ((100, 140), (560, 600))]
        out[x] = dict(amplitude_100_140_s_m=size[0], amplitude_560_600_s_m=size[1], change=size[1] / size[0] - 1)
    still = np.zeros((2001, len(DRIVERS)))
    still[:, -2] = 90
    rows = backend.signals(backend.series("rollout", 0.0, backend.table(still, DRIVERS)))
    out["standstill_at_90_deg"] = {
        x: dict(mean_m=rows[x].mean(), largest_change_m=np.ptp(rows[x])) for x in ("tip_flap", "tip_edge")
    }
    return out


def loads_from_motion(model, case, blade):
    """Modal loads that reproduce the recorded displacement of one blade, by the healthy equation."""
    n, sections = len(case.speed), model.blade
    moved = np.stack(
        [np.stack([case.data[f"B{blade}N{j:03d}_TD{x}r"][:n] for j in range(1, 50)], -1) for x in "xy"], -1
    )
    mass, shape = sections.line_mass * sections.weight, model.shape[:, :2]
    gram = np.einsum("j,jai,jak->ik", mass, shape, shape)
    q = np.linalg.solve(gram, np.einsum("j,jai,tja->it", mass, shape, moved)).T
    v, acceleration = np.gradient(q, DT, axis=0, edge_order=2), rate(q, 2)
    # The outer samples of the central difference take the nearest inner value.
    acceleration[:2], acceleration[-2:] = acceleration[2], acceleration[-3]
    change, pull = np.gradient(case.speed, DT, edge_order=2), gravity(case.azimuth + 2 * np.pi * (blade - 1) / 3)
    out = np.zeros_like(q)
    for i in range(n):
        extra, gyro, own = model.inertia(case.speed[i], change[i])
        stiffness = model.k + extra + pull[i, 2] * model.weight_tension
        out[i] = acceleration[i] + (model.c + gyro) @ v[i] + stiffness @ q[i] - own - pull[i] @ model.part
    return out


def offline_free_rotor(model, rotor_inertia, turbine, rows, shaft=None, count=8):
    """Rotor speed of the coupled equations by fourth-order Runge-Kutta.

    `shaft` gives the torsional stiffness and damping between hub and generator; None is rigid.
    """
    e, big, s, soft = model.coupling(0.0)
    fast = turbine.generator_inertia * turbine.gear**2
    inertia = rotor_inertia if shaft else rotor_inertia + fast
    psi0, omega0 = np.deg2rad(rows[0, -2]), rows[0, -1] * RPM
    start = []
    for b in range(3):
        pull = gravity(np.array([psi0 + 2 * np.pi * b / 3]))[0]
        extra, _, own = model.inertia(omega0)
        start.append(np.linalg.solve(model.k + extra + pull[2] * model.weight_tension, own + pull @ model.part))
    state = np.r_[psi0, omega0, np.ravel(start), np.zeros(3 * NMODE), 0, omega0]

    def slope(x, u):
        psi, omega = x[:2]
        q, v = x[2:-2].reshape(2, 3, NMODE)
        twist, generator = x[-2:]
        extra, gyro, own = model.inertia(omega)
        brake = turbine.gear * u[3] * 1e3
        torque = shaft[0] * twist + shaft[1] * (omega - generator) if shaft else brake
        angles = psi + 2 * np.pi * np.arange(3) / 3
        pull, step = gravity(angles), 1e-6
        change = (gravity(angles + step) - gravity(angles - step)) / (2 * step)
        reach, load = e + q @ big.T, np.empty_like(q)
        forces = u[7:-2].reshape(3, NMODE)
        for b in range(3):
            stiffness = model.k + extra + pull[b, 2] * model.weight_tension
            load[b] = forces[b] + own + pull[b] @ model.part
            load[b] -= stiffness @ q[b] + (model.c + gyro) @ v[b]
        total = u[4:7].sum() * 1e3 - torque - 2 * omega * ((v @ s).sum() - np.einsum("bi,ij,bj->", v, soft, q))
        total += np.einsum("ba,ai,bi->", change, model.part, q)
        total -= np.einsum("b,bi,ij,bj->", change[:, 2], q, model.weight_tension, q) / 2
        mass = inertia + 2 * (q @ s).sum() - np.einsum("bi,ij,bj->", q, soft, q)
        speeding = (total - (reach * load).sum()) / (mass - (reach**2).sum())
        slowing = (torque - brake) / fast if shaft else speeding
        return np.r_[omega, speeding, v.ravel(), (load - speeding * reach).ravel(), omega - generator, slowing]

    samples, dt = [state[[1, -2, -1]]], DT / count
    for i in range(len(rows) - 1):
        for j in range(count):
            u = [rows[i] + (rows[i + 1] - rows[i]) * (j + share) / count for share in (0, 0.5, 1)]
            a = slope(state, u[0])
            b = slope(state + dt / 2 * a, u[1])
            c = slope(state + dt / 2 * b, u[1])
            state = state + dt / 6 * (a + 2 * b + 2 * c + slope(state + dt * c, u[2]))
        samples.append(state[[1, -2, -1]])
    speed, twist, generator = np.array(samples).T
    return {"RotSpeed": speed / RPM, "ShaftTwist_rad": twist, "GenSpeed": generator * turbine.gear / RPM}


def shaft_properties(fst):
    """Torsional stiffness and damping between hub and generator, from the ElastoDyn input."""
    root, source = fst.resolve().parent.parent, lines(fst)
    elastodyn = lines(inside(scalar(source, "EDFile")[1], fst.resolve(), root))
    return [float(scalar(elastodyn, x)[1].group()) for x in ("DTTorSpr", "DTTorDmp")]


def free_rotor_checks(backend, model, case, rows, turbine, rotor_inertia, shaft):
    """Compare the coupled shaft to native motion and independent low-speed-side RK4 equations.

    The native low-speed shaft torque LSShftMxa checks Ks * twist + Cs * twist rate directly.
    """
    n = len(rows)
    native = case.data["RotSpeed"][:n]
    np.testing.assert_array_equal(shaft, [turbine.shaft_stiffness, turbine.shaft_damping])
    out = dict(
        rotor_inertia_kg_m2=rotor_inertia, generator_inertia_kg_m2=turbine.generator_inertia,
        shaft_stiffness_Nm_per_rad=shaft[0], shaft_damping_Nm_s_per_rad=shaft[1],
    )

    def misses(values, truth=native):
        return {w: rms((values - truth)[span]) for w, span in SPANS.items()}

    def ratio(coarse, fine, truth):
        errors = misses(coarse, truth)
        return {w: x / errors[w] for w, x in misses(coarse, fine).items()}

    def run(u, steps):
        table = backend.table(u, DRIVERS[:u.shape[1]])
        y = backend.series("rollout", 0.0, table, substeps=steps)
        y = {k: y[:, backend.names.index(k)] for k in ("RotSpeed", "ShaftTwist_rad", "GenSpeed", "GenPwr")}
        slip = (y["RotSpeed"] - y["GenSpeed"] / turbine.gear) * RPM
        return y | {"LSShftMxa": (shaft[0] * y["ShaftTwist_rad"] + shaft[1] * slip) / 1e3}

    def generator_halving(coarse, fine):
        return {k: ratio(coarse[k], fine[k], case.data[k][:n]) for k in ("GenSpeed", "GenPwr")}

    def generator_checks(u, coarse, fine):
        idle = u.copy()
        idle[:, 3] = 0
        unloaded = run(idle, SUBSTEPS)["GenPwr"]
        identity = turbine.efficiency * u[:, 3] * coarse["GenSpeed"] * RPM
        np.testing.assert_allclose(coarse["GenPwr"], identity, rtol=1e-13, atol=0)
        np.testing.assert_array_equal(unloaded, 0)
        active, torque = identity != 0, case.data["LSShftMxa"][:n]
        gap = misses(coarse["LSShftMxa"], torque)
        return dict(
            shaft_torque_rmse_knm=gap,
            shaft_torque_rmse_over_native_std={w: gap[w] / torque[span].std() for w, span in SPANS.items()},
            generator_speed_rmse_rpm=misses(coarse["GenSpeed"], case.data["GenSpeed"][:n]),
            power_rmse_kw=misses(coarse["GenPwr"], case.data["GenPwr"][:n]),
            power_identity_largest_relative_error=abs(coarse["GenPwr"][active] / identity[active] - 1).max(initial=0),
            largest_power_without_generator_torque_kw=abs(unloaded).max(),
            generator_step_halving_change_over_native_error=generator_halving(coarse, fine),
        )

    matched = rows.copy()
    matched[:, 7 + NMODE : -2] = np.hstack([loads_from_motion(model, case, b) for b in (2, 3)])
    for name, u in (("blade 1 loads on every blade", rows), ("blades 2 and 3 matching their motion", matched)):
        runs = {k: run(u[:, :-2], k) for k in (SUBSTEPS, 2 * SUBSTEPS, 16)}
        coarse, fine = runs[SUBSTEPS], runs[2 * SUBSTEPS]
        rigid = offline_free_rotor(model, rotor_inertia, turbine, u)
        flexible = offline_free_rotor(model, rotor_inertia, turbine, u, shaft)
        out[name] = dict(
            rmse_rpm=misses(coarse["RotSpeed"]),
            rmse_with_flexible_shaft_offline_rpm=misses(flexible["RotSpeed"]),
            rmse_with_rigid_shaft_offline_rpm=misses(rigid["RotSpeed"]),
            largest_difference_from_offline_flexible_shaft={
                key: {k: abs(v[key] - ref).max() for k, v in runs.items()} for key, ref in flexible.items()
            },
            step_halving_change_over_native_error=ratio(coarse["RotSpeed"], fine["RotSpeed"], native),
        )
        if u is rows:
            out.update(generator_checks(u[:, :-2], coarse, fine))
    out["native_speed_std_rpm"] = {w: native[span].std() for w, span in SPANS.items()}
    fine = run(rows, 2 * SUBSTEPS)
    prescribed = generator_checks(rows, run(rows, SUBSTEPS), fine)
    prescribed["generator_step_halving_from_8_substeps"] = generator_halving(fine, run(rows, 4 * SUBSTEPS))
    for entry in (out, prescribed):
        ratios = entry["generator_step_halving_change_over_native_error"]
        entry["generator_step_halving_below_10pct"] = all(max(x.values()) < 0.10 for x in ratios.values())
    return out, prescribed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("executable", type=Path, help="FAST.Farm with the physics world model")
    parser.add_argument("native_pairs", type=Path)
    parser.add_argument("diagnostics", type=Path, help="runs of one seed with the outputs of native_diagnostics.py")
    args = parser.parse_args()
    agreement = json.loads((args.diagnostics / "agreement.json").read_text())
    if any(x["largest_relative_difference"] for x in agreement.values()):
        raise ValueError("diagnostic runs differ from the reference trajectories")
    # Fix the order of products in SciPy's barycentric interpolation weights.
    np.random.seed(0)
    inputs = args.native_pairs / "baseline-inputs"
    fst = inputs / "FarmInputs/FFTest_WT1.fst"
    turbine, sections = Turbine(fst), Sections(inputs)
    matrices = structure(turbine, MATRICES)
    offline = make(turbine, Blade(turbine, MATRICES), NMODE)
    cases = {
        k: Case(args.diagnostics / k / "FarmInputs/Case.T1.out", sections, inputs / "5MW_Baseline", turbine)
        for k in PERTURBATIONS
    }
    truth = {k: native_seen(c) for k, c in cases.items()}
    loads = {k: offline.generalized(c.force, c.moment) for k, c in cases.items()}
    with tempfile.TemporaryDirectory(prefix="physics-fortran-") as folder, ThreadPoolExecutor(6) as pool:
        backend = Backend(args.executable, folder, turbine, matrices)
        rows = {k: drivers(c, loads[k]) for k, c in cases.items()}
        tables = {k: backend.table(v, DRIVERS) for k, v in rows.items()}
        jobs = {
            (n, k): pool.submit(backend.series, "rollout", h, tables[k], substeps=n)
            for n in backend.models for k, h in PERTURBATIONS.items()
        }
        runs = {n: {k: backend.signals(jobs[n, k].result()) for k in PERTURBATIONS} for n in backend.models}
        ours = runs[SUBSTEPS]
        reference = {
            k: seen(offline, *simulate(offline, loads[k], c.speed, c.azimuth, PERTURBATIONS[k]))
            for k, c in cases.items()
        }
        healthy = backend.table(rows["base"], DRIVERS)
        fixed = {k: backend.signals(backend.series("rollout", h, healthy)) for k, h in PERTURBATIONS.items()}
        slope = backend.signals(
            backend.series("tangent", 0.0, healthy, 0.01, backend.table(0 * rows["base"], DRIVERS)), len(backend.names)
        )
        response = compare(ours, truth)
        halving = {}
        for n in (1, 2, 4, 8):
            halving[f"{DT / n * 1e3:g} ms"] = {}
            for w, span in SPANS.items():
                sets = {"healthy": (runs[n]["base"], runs[2 * n]["base"], truth["base"])}
                for p in (1, 2):
                    sets[f"half difference +-{p}%"] = [half_difference(x, p) for x in (runs[n], runs[2 * n], truth)]
                halving[f"{DT / n * 1e3:g} ms"][w] = {
                    s: {x: rms((a[x] - b[x])[span]) / rms((a[x] - c[x])[span]) for x in a}
                    for s, (a, b, c) in sets.items()
                }
        chosen = halving[f"{DT / SUBSTEPS * 1e3:g} ms"]
        result = dict(
            largest_difference_from_offline_equations={
                x: max(abs(ours[k][x] - reference[k][x]).max() for k in cases) for x in SIGNALS
            },
            largest_offline_value={x: max(abs(reference[k][x]).max() for k in cases) for x in SIGNALS},
            thresholds=gate(response),
            initial_state=start_checks(ours, truth),
            response_to_native_loads=response,
            fixed_driver_half_difference_1pct_error_of_tangent={
                x: error(slope[x], half_difference(fixed, 1)[x]) for x in SIGNALS
            },
            step_halving_change_over_native_error=halving,
            largest_step_halving_ratio_at_chosen_step=max(
                v[x] for w in chosen.values() for v in w.values() for x in ("tip_flap", "tip_edge")
            ),
            derivatives_and_restart=derivative_checks(backend, rows["base"]),
            weight_response=persistence_checks(backend),
        )
        result["free_rotor_with_native_torque"], result["prescribed_rotor_generator"] = free_rotor_checks(
            backend, offline, cases["base"], rows["base"], turbine, matrices["rotor_inertia"], shaft_properties(fst)
        )
    print(json.dumps(result, indent=2, ensure_ascii=False, default=lambda x: np.asarray(x).tolist()))


if __name__ == "__main__":
    main()
