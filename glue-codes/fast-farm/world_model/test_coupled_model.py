"""Checks of the physics model that computes its own aerodynamic loads, through the command line.

Run with python -B test_coupled_model.py <FAST.Farm executable> [--fst turbine.fst]. The turbine is the
NREL 5 MW rotor, by default from the bundled reference data, and the wind a synthetic periodic box.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import itertools
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
from openfast_toolbox.io import TurbSimFile

from aero_data import aero_lines, aero_values
from blade_data import blade_lines, blade_values
from build_physics import Turbine, air_records, model_values, output_channels, structure, write_physics
from nrel5mw_drivers import cut_wind_section, write_wind_section
from test_aero import Rotor, turbine  # also puts the folder of the Python reference on the path
from test_blade_sections import outboard, rotation, shortening_energy
from autonomous_checks import MATRICES
from refined_moment import root_axes

DT, NMODE, RPM, STATION = 0.025, 5, np.pi / 30, 25
# Each section moment of the compiled model and its name in the Python rotor.
MOMENTS = {f"B1N{STATION:03d}_MyL": "station_25_moment", f"B1N{STATION:03d}_MyPhys": "station_25_physical_moment"}
GIVEN = [f"PitchB{b}_deg" for b in (1, 2, 3)] + ["GenTq_kNm"]
ROTOR = ["Azimuth_deg", "RotSpeed_rpm"]


def smooth_box(path, rng, count=160):
    """Periodic TurbSim box with sheared mean wind and smooth turbulence, as read back from its file."""
    y, z = np.arange(-80.0, 81.0, 10.0), np.arange(10.0, 171.0, 10.0)
    t, across, up = np.ix_(2 * np.pi * np.arange(count) / count, y, z)
    u = np.zeros((3, count, len(y), len(z)))
    for wind, size in zip(u, (0.9, 0.5, 0.4)):
        for cycle in range(1, 9):
            ky, kz = rng.uniform(-0.05, 0.05, 2)
            wind += size / 2 * np.sin(cycle * t + ky * across + kz * up + rng.uniform(0, 2 * np.pi))
    u[0] += 8.5 * (z / 90) ** 0.14
    box = TurbSimFile()
    box.update(ID=8, t=0.1 * np.arange(count), y=y, z=z, u=u)
    box.write(str(path))
    return TurbSimFile(str(path))


class Commands:
    """World model command with numbered files in one folder."""

    def __init__(self, executable, folder, model, section, outputs):
        self.executable, self.folder = Path(executable).resolve(strict=True), folder
        self.model, self.section, self.outputs = model, section, outputs
        self.serial = itertools.count()
        # Turns, 10 rpm, MW and 10 MN m bring every channel to order one, where a central difference
        # in double precision can resolve the tolerances.
        self.size = np.r_[np.ones(len(outputs) - 5), 0.01, 1000, 360, 10, 1000]
        self.size[[outputs.index(x) for x in MOMENTS]] = 1e7

    def path(self, kind):
        return self.folder / f"{kind}{next(self.serial)}"

    def table(self, data, first=0, columns=None):
        """Table whose first row is driver sample `first`."""
        columns = columns or (GIVEN + ROTOR)[: data.shape[1]]
        path = self.path("table")
        rows = np.column_stack((DT * np.arange(first, first + len(data)), data))
        np.savetxt(path, rows, fmt="%.17g", comments="", header="Time " + " ".join(columns))
        return path

    def state(self, values):
        if values.size == 4 + 6 * NMODE:
            values = np.insert(values, 4, [0., 0., 0.])
        rows = [values[:7], *values[7:].reshape(6, NMODE)]
        path = self.path("state")
        text = "\n".join(" ".join(f"{x:.17g}" for x in row) for row in rows)
        path.write_text(f"FASTFARM_PHYSICS_STATE_4\n{text}\n")
        return path

    def command(self, mode, h, inputs, *extra, model=None, wind=True, wind_derivative=None):
        output = self.path("out")
        arguments = [self.executable, "--world-model", mode, model or self.model, h, inputs, output, *extra]
        if wind:
            arguments += ["--wind", self.section if wind is True else wind]
        if wind_derivative is not None:
            arguments += ["--wind-direction" if mode == "tangent" else "--wind-gradient", wind_derivative]
        return output, subprocess.run([str(x) for x in arguments], text=True, capture_output=True)

    def run(self, mode, *arguments, **options):
        output, done = self.command(mode, *arguments, **options)
        if done.returncode:
            raise RuntimeError(done.stderr + done.stdout)
        return output if mode in ("state", "adjoint") else np.loadtxt(output, skiprows=1, ndmin=2)[:, 1:]

    def values(self, *arguments, **options):
        return self.run("rollout", *arguments, **options)[:, : len(self.outputs)]

    def adjoint(self, h, inputs, seed, columns, *extra):
        with self.run("adjoint", h, inputs, seed, *extra).open() as stream:
            assert stream.readline().strip() == "FASTFARM_PHYSICS_ADJOINT_4"
            gh, n = float(stream.readline().split()[1]), int(stream.readline())
            assert stream.readline().split() == ["Time", *columns]
            gu = np.loadtxt([next(stream) for _ in range(n)], ndmin=2)[:, 1:]
            assert stream.readline().strip() == "FASTFARM_PHYSICS_STATE_4"
            return gh, gu, np.array(stream.read().split(), float)


def moving_drivers(rng, count, first, psi):
    """Pitch of every blade, generator torque, azimuth and speed from sample `first`."""
    time = DT * np.arange(first, first + count)
    waves = np.sin(time[:, None] * rng.uniform(0.5, 5, 4) + rng.uniform(0, 6, 4))
    speed = 9 + 0.3 * np.sin(1.1 * time)
    azimuth = psi + 6 * np.r_[0, np.cumsum((speed[1:] + speed[:-1]) / 2 * DT)]
    return np.column_stack((waves * [2, 2, 2, 3] + [3, 2, 4, 40], azimuth, speed))


def settled_state(commands, rng, h, drivers, first):
    """State at sample `first` after a run with the first row of the drivers, disturbed a little.

    The unloaded blades of a start from rest first swing with the wind until the axial inflow of some
    outer elements vanishes. The blade element loads jump there, so checks from a state start later.
    """
    saved = commands.run("state", h, commands.table(np.repeat(drivers[:1, :4], first + 1, 0)))
    state = np.array(saved.read_text().split()[1:], float)
    noise = rng.normal(size=4 + 6 * NMODE) * np.r_[0, 0, 1e-4, 0.1, [2.0] * (6 * NMODE)]
    return state + np.insert(noise, 4, [0., 0., 0.])


def check_derivatives(commands, pool, rng):
    """Tangents against central differences and adjoints against tangents, across the inflow clock jump at 3 s."""
    count, first, eps, h, dh, ny = 33, 104, 1e-5, 0.007, 0.27, len(commands.outputs)
    given = moving_drivers(rng, count, first, 200.0)
    directions = rng.normal(size=given.shape) * [0.3, 0.3, 0.3, 1, 2, 0.2]
    start = settled_state(commands, rng, h, given, first)
    dstart = rng.normal(size=4 + 6 * NMODE) * np.r_[0.1, 0.05, 0.001, 1.0, [4.0] * (6 * NMODE)]
    yaw = [.001, .01, -.001] if "YawPzn" in commands.outputs else [0.] * 3
    dstart = np.insert(dstart, 4, yaw)
    # A common offset of the three pitch angles is the direction of a pitch calibration.
    offset = np.zeros_like(directions)
    offset[:, :3] = 0.3
    jobs, products = {}, {}
    for columns in (4, 6):
        u, du = given[:, :columns], directions[:, :columns]
        for resumed in (False, True):
            cases = {
                "stiffness": (1.0, 0 * du, 0 * dstart), "drivers": (0.0, du, 0 * dstart),
                "initial state": (0.0, 0 * du, dstart), "all": (dh, du, dstart),
                "pitch offset": (0.0, offset[:, :columns], 0 * dstart),
            }
            if resumed:
                del cases["pitch offset"]
            else:
                del cases["initial state"]
            for name, (health, inputs, x) in cases.items():

                def end(e, u=u, health=health, inputs=inputs, x=x, resumed=resumed):
                    extra = [commands.state(start + e * x)] if resumed else []
                    return commands.values(h + e * health, commands.table(u + e * inputs, first), *extra)

                def slope(u=u, health=health, inputs=inputs, x=x, resumed=resumed):
                    extra = [commands.state(start), commands.state(x)] if resumed else []
                    tables = commands.table(u, first), commands.table(inputs, first)
                    return commands.run("tangent", h, tables[0], health, tables[1], *extra)[:, ny:]

                key = "prescribed" if columns == 6 else "free", "from a state" if resumed else "from rest", name
                jobs[key] = pool.submit(slope), pool.submit(end, eps), pool.submit(end, -eps)
            seed = rng.normal(size=(count, ny)) / commands.size
            extra = [commands.state(start)] if resumed else []
            products[key[:2]] = seed, du, resumed, pool.submit(
                commands.adjoint, h, commands.table(u, first), commands.table(seed, first, commands.outputs),
                (GIVEN + ROTOR)[:columns], *extra,
            )
    worst = {}
    for key, (slope, *ends) in jobs.items():
        tangent = slope.result() / commands.size
        difference = (ends[0].result() - ends[1].result()) / (2 * eps) / commands.size
        assert abs(difference).max() > 0 and np.isfinite(tangent).all()
        gap = abs(tangent - difference) / (2e-8 + 2e-7 * abs(difference))
        worst[key] = gap.max()
        print(*key, f"largest error {abs(tangent - difference).max():.3g} of {abs(difference).max():.3g}, "
              f"{gap.max():.3g} of the tolerance, at {commands.outputs[gap.max(0).argmax()]}")
    assert max(worst.values()) < 1, worst
    for key, (seed, du, resumed, adjoint) in products.items():
        gh, gu, gx = adjoint.result()
        forward = np.sum(jobs[*key, "all"][0].result() * seed)
        backward = dh * gh + np.sum(du * gu) + resumed * dstart @ gx
        print(*key, f"adjoint inner product relative error {abs(backward / forward - 1):.3g}")
        np.testing.assert_allclose(forward, backward, rtol=3e-12, atol=3e-12)


def check_yaw_directions(commands, pool, rng):
    """Isolate each driver and state, including the two overwritten prescribed rotor coordinates."""
    first, count, h, eps = 118, 6, .007, 1e-5
    given = moving_drivers(rng, count, first, 200.)
    start = settled_state(commands, rng, h, given, first)
    start[4:7] += [.0001, -.002, .00012]
    scales = np.r_[.1, .05, .001, 1., .001, .01, .001, [4.] * (6 * NMODE)]
    ny = len(commands.outputs)
    for n in (4, 6):
        u = given[:, :n]
        table, initial = commands.table(u, first), commands.state(start)
        seed = rng.normal(size=(count, ny)) / commands.size
        gh, gu, gx = commands.adjoint(h, table, commands.table(seed, first, commands.outputs),
                                      (GIVEN + ROTOR)[:n], initial)
        directions = [("h", 1., 0*u, 0*start)]
        for i, name in enumerate((GIVEN + ROTOR)[:n]):
            du = np.zeros_like(u)
            du[:, i] = rng.normal(size=count) * [.3, .3, .3, 1., 2., .2][i]
            directions.append((name, 0., du, 0*start))
        directions += [(f"state {i}", 0., 0*u, dx) for i, dx in enumerate(np.diag(scales))]

        def check(item):
            name, dh, du, dx = item
            tangent = commands.run("tangent", h, table, dh, commands.table(du, first), initial, commands.state(dx))[:, ny:]
            plus, minus = (commands.values(h+e*dh, commands.table(u+e*du, first), commands.state(start+e*dx))
                           for e in (eps, -eps))
            fd = (plus-minus)/(2*eps)
            np.testing.assert_allclose(tangent/commands.size, fd/commands.size, rtol=2e-7, atol=2e-8, err_msg=name)
            lhs, rhs = np.sum(tangent*seed), dh*gh+np.sum(du*gu)+dx@gx
            np.testing.assert_allclose(lhs, rhs, rtol=3e-12, atol=3e-12, err_msg=name)
            return np.max(abs((tangent-fd)/commands.size)), abs(lhs-rhs)

        gaps = np.array(list(pool.map(check, directions)))
        print(f"Free yaw, {n} drivers, {len(gaps)} directions: max scaled FD and inner product errors", gaps.max(0))


def check_start_gradient(commands, rng):
    """The yaw gradient of a start from rest against that of the same start read from a state file."""
    given = moving_drivers(rng, 9, 0, 200.)
    seed = rng.normal(size=(len(given), len(commands.outputs))) / commands.size
    seed = commands.table(seed, columns=commands.outputs)
    for n in (4, 6):
        table = commands.table(given[:, :n])
        rest = commands.run("state", .007, commands.table(given[:1, :n]))
        products = [commands.adjoint(.007, table, seed, (GIVEN + ROTOR)[:n], *start)[2][4:7] for start in ((), (rest,))]
        assert np.all(products[1] != 0)
        np.testing.assert_allclose(*products, rtol=1e-10, atol=0)
        print(f"Start from rest, {n} drivers: gradients of yaw, rate and command", products[0])


def check_torque_directions(commands, pool):
    """A generator torque direction can give nearly cancelling aerodynamic torques."""
    inputs = commands.table(np.tile([0., 0., 0., 20.], (2, 1)))

    def tangent(value):
        du = np.zeros((2, 4))
        du[1, 3] = value
        return commands.command("tangent", 0., inputs, 0., commands.table(du))

    values = np.arange(1, 101) / 10
    wrong = []
    for value, (output, done) in zip(values, pool.map(tangent, values)):
        if done.returncode or not output.is_file():
            wrong.append((value, done.returncode, (done.stderr + done.stdout)[:160]))
    assert not wrong, "\n".join(map(str, wrong))
    print(f"{len(values)} generator torque directions passed")


def check_moment_products(commands):
    """Pair the last torque input with one section moment at the same sample."""
    drivers = np.tile([0., 0., 0., 20.], (9, 1))
    inputs = commands.table(drivers)
    du = np.zeros_like(drivers)
    du[-1, 3] = 1
    tangent = commands.run("tangent", 0., inputs, 0., commands.table(du))[:, len(commands.outputs):]
    seed = np.zeros((len(drivers), 1))
    seed[-1] = 1
    errors = {}
    for name in MOMENTS:
        _, gu, _ = commands.adjoint(0., inputs, commands.table(seed, columns=[name]), GIVEN)
        forward = seed[:, 0] @ tangent[:, commands.outputs.index(name)]
        backward = np.sum(du * gu)
        assert forward != 0
        errors[name] = abs(backward / forward - 1)
        print(f"{name} single-sample adjoint inner product relative error {errors[name]:.3g}")
    assert all(error <= 1e-11 for error in errors.values()), errors


def check_wind_derivatives(commands, section):
    """Perturb all three wind components on the frozen grid, including the clock jump."""
    rng = np.random.default_rng(79)
    first, eps, h = 112, 1e-5, .008
    given = moving_drivers(rng, 17, first, 200.)
    direction = rng.normal(size=section.values.shape)
    files = [commands.path("section") for _ in range(3)]
    for path, values in zip(files, (direction, section.values + eps*direction, section.values - eps*direction)):
        write_wind_section(path, section._replace(values=values))
    start = commands.state(settled_state(commands, rng, h, given, first))
    for n in (4, 6):
        u = commands.table(given[:, :n], first)
        du = commands.table(0 * given[:, :n], first)
        tangent = commands.run("tangent", h, u, 0., du, start, wind_derivative=files[0])[:, len(commands.outputs):]
        plus, minus = (commands.values(h, u, start, wind=file) for file in files[1:])
        fd = (plus - minus) / (2 * eps)
        np.testing.assert_allclose(tangent / commands.size, fd / commands.size, rtol=2e-7, atol=2e-8)
        seed = rng.normal(size=tangent.shape) / commands.size
        gradient = commands.path("wind_gradient")
        commands.run("adjoint", h, u, commands.table(seed, first, commands.outputs), start, wind_derivative=gradient)
        bar = np.loadtxt(gradient, skiprows=5).reshape(direction.shape)
        lhs, rhs = (tangent * seed).sum(), (direction * bar).sum()
        assert abs(lhs) > 1e-5
        np.testing.assert_allclose(lhs, rhs, rtol=3e-12, atol=3e-12)
        print(f"Wind, {n} drivers: max scaled FD error {abs((tangent-fd)/commands.size).max():.3g}, "
              f"adjoint difference {abs(lhs-rhs):.3g}")
    bad = commands.path("grid")
    write_wind_section(bad, section._replace(dx=2*section.dx))
    _, done = commands.command("tangent", h, u, 0., du, start, wind_derivative=bad)
    assert done.returncode == 2 and "wind direction grid differs" in done.stderr + done.stdout


def check_conservation(commands, fst, values, rotor=None):
    """Free shaft and blades with zero polar coefficients, gravity, damping and generator torque."""
    aero, blade = aero_values(fst), blade_values(fst, MATRICES)
    aero["coeff"].fill(0)
    # Isolate the kinetic coupling from the quasi-static section and curvature corrections.
    for name in ("rotary", "bending"):
        blade[name].fill(0)
    air = [f"moment_station {STATION}", *aero_lines(aero), "blade", *blade_lines(blade)]
    model = dict(values, c0=0*values["c0"], cz=0*values["cz"], shaft_damping=0., gravity=0.)
    pitch = np.array([4., 8., 12.])
    drivers = commands.table(np.tile(np.r_[pitch, 0.], (41, 1)))
    initial = np.array([[85., 22., 2., .5, 1.], [-51., 60., 7., 3., 5.]])
    start = commands.state(np.r_[.2, 1., .001, 96., np.tile(initial, (3, 1)).ravel()])
    channels = [(f"{kind}{b}_{i}", kind, b, row) for kind in ("displacement", "velocity")
                for b in (1, 2, 3) for i, row in enumerate(np.eye(NMODE))]
    channels += [(kind, kind, 0, np.zeros(NMODE)) for kind in ("speed", "gen_speed", "twist")]

    if model["yaw_free"]:
        model.update(shaft_stiffness=0., yaw_spring=0., yaw_damping=0., yaw_gain=0.)
        start = commands.state(np.r_[.2, 1., 0., 0., 0., .02, 0., np.tile(initial, (3, 1)).ravel()])
        channels[-3:] = [(kind, kind, 0, np.zeros(NMODE)) for kind in ("azimuth", "speed", "yaw_rate")]
        return check_vertical_energy(commands, model, blade, air, pitch, drivers, start, channels)

    def invariants(row):
        q, v = row[:-3].reshape(2, 3, NMODE)
        omega, gen, twist = row[-3:] * [RPM, RPM, 1.]
        inertia, relative = model["rotor_inertia"], 0.
        for b, beta in enumerate(np.deg2rad(pitch)):
            lever, spin, pull, stiff = rotor.model.coupling(beta)
            inertia += 2 * pull @ q[b] - q[b] @ stiff @ q[b]
            relative += v[b] @ (lever + spin @ q[b]) + shortening_energy(blade, q[b], v[b], 1., beta)
        momentum = inertia*omega + relative + model["gear"]*model["generator_inertia"]*gen
        energy = (inertia*omega**2 + model["generator_inertia"]*gen**2 + model["shaft_stiffness"]*twist**2
                  + (v**2).sum() + (q * (q @ model["k0"])).sum()) / 2 + omega*relative
        return momentum, energy

    drift = []
    for steps in (8, 16):
        path = commands.path("undamped")
        write_physics(path, dict(model, substeps=steps), channels, air)
        rows = commands.run("rollout", 0., drivers, start, model=path)[:, :len(channels)]
        kept = np.array([invariants(row) for row in rows])
        drift.append(abs(kept / kept[0] - 1).max(0))
    ratio = drift[0] / drift[1]
    print("Free rotor (momentum, energy) relative drift", *drift, "ratio", ratio)
    assert np.all(drift[0] < 1e-5) and np.all((3.6 < ratio) & (ratio < 4.4))


def check_vertical_energy(commands, model, blade, air, pitch, drivers, start, channels):
    """World-frame nodal kinetic energy. Its yaw-rate derivative is vertical angular momentum."""
    mesh = model["blade"]
    mass = mesh.mass[::6, ::6]
    radius = blade["hub"] + mesh.height
    nodal = np.linalg.lstsq(mesh.shape, model["shapes"].reshape(len(mesh.s), -1), rcond=None)[0].reshape(-1, 3, NMODE)
    tilt, cone = blade["tilt"], blade["cone"]
    shaft = np.array([np.cos(tilt), 0., np.sin(tilt)])
    up = np.array([0., 0., 1.])
    arm = np.cross(up, model["overhang"] * shaft)
    axial = model["rotor_inertia"] - 3 * (radius @ mass @ radius) * np.cos(cone)**2
    inertia = model["yaw_inertia"] + model["hub_mass"] * (arm @ arm)

    def invariants(row):
        q, v = row[:-3].reshape(2, 3, NMODE)
        psi, omega, rate = row[-3:] * [np.pi/180, RPM, np.pi/180]
        frames = root_axes(psi + 2*np.pi*np.arange(3)/3)
        beta = np.deg2rad(pitch)

        def kinetic(r):
            spin, hub = omega * shaft + r * up, r * arm
            energy = .5 * (axial * (spin @ shaft)**2 + inertia * r**2)
            for b in range(3):
                axes = frames[b].T @ rotation(-beta[b])
                pos = np.outer(radius, up) + nodal @ q[b]
                vel = nodal @ v[b]
                world = hub + np.cross(spin, pos @ axes.T) + vel @ axes.T
                # Modal mass includes rotary inertia. Only its translational part is in the nodal sum.
                energy += .5 * ((world * (mass @ world)).sum() + v[b] @ v[b] - (vel * (mass @ vel)).sum())
                w, h = axes.T @ spin, axes.T @ hub
                energy -= .5 * (w[:2] @ w[:2]) * (q[b] @ model["kt"] @ q[b])
                energy -= .5 * (h @ np.cross(w, up)) * (q[b] @ model["kw"] @ q[b])
                energy -= h[2] * (q[b] @ model["kw"] @ v[b])
                energy += shortening_energy(blade, q[b], v[b], omega, beta[b], r * axes.T @ up)
            return energy

        momentum = (kinetic(rate+.1)-kinetic(rate-.1))/.2  # exact for a quadratic in rate
        return momentum, kinetic(rate) + .5 * np.sum(q * (q @ model["k0"]))

    drift = []
    for steps in (8, 16):
        path = commands.path("vertical")
        write_physics(path, dict(model, substeps=steps), channels, air)
        rows = commands.run("rollout", 0., drivers, start, model=path)[:, :len(channels)]
        kept = np.array([invariants(row) for row in rows])
        drift.append(abs(kept / kept[0] - 1).max(0))
    ratio = drift[0] / drift[1]
    print("Vertical momentum and total energy relative drift", *drift, "ratio", ratio)
    assert np.all(drift[0] < 1e-5) and np.all((3.6 < ratio) & (ratio < 4.4))


def check_restart(commands, pool, rng):
    """A run continued from its saved state repeats the whole run, also across the inflow clock jump at 3 s."""
    count, first, h, moments = 40, 104, -0.012, [commands.outputs.index(x) for x in MOMENTS]
    given = moving_drivers(rng, count, first, 200.0)
    ramp = given[0] + np.arange(count)[:, None] * [0.01, -0.02, 0.015, 0.1, 0, 0.002]
    ramp[:, 4] = 200 + 6 * DT * np.r_[0, np.cumsum((ramp[1:, 5] + ramp[:-1, 5]) / 2)]
    start = commands.state(settled_state(commands, rng, h, given, first))

    def gap(drivers, cut, whole):
        saved = commands.run("state", h, commands.table(drivers[: cut + 1], first), start)
        again = commands.values(h, commands.table(drivers[cut:], first + cut), saved)
        return whole.result()[cut:], again

    jobs = []
    for steady, drivers in ((False, given), (True, ramp)):
        for columns in (4, 6):
            u = drivers[:, :columns]
            whole = pool.submit(commands.values, h, commands.table(u, first), start)
            jobs += [(steady, pool.submit(gap, u, cut, whole)) for cut in (9, 16, 27)]
    largest = 0
    for steady, job in jobs:
        whole, again = job.result()
        if not steady:
            # The moments of a sample contain the pitch and rotor accelerations of the interval that ends
            # there, and at the first row of a table those of the interval that starts there.
            again[0, moments] = whole[0, moments]
        np.testing.assert_allclose(whole, again, rtol=1e-13, atol=1e-13)
        largest = max(largest, (abs(whole - again) / commands.size).max())
    print(f"restart: largest scaled difference {largest:.3g}")


def reference_rotor(folder, wind, pitch):
    """Offline Python rotor, which has no pitch input, with blade data turned by a constant pitch (rad)."""
    rotor = Rotor(folder, wind, NMODE, "nodes")
    m, cos, sin = rotor.model, np.cos(pitch), np.sin(pitch)
    turn = np.array([[cos, sin, 0], [-sin, cos, 0], [0, 0, 1]])  # positive pitch turns about -z
    m.shape, m.turning = (np.einsum("ab,jbi->jai", turn, x) for x in (m.shape, m.turning))
    m.slopes, rotor.curving = (np.einsum("ab,jbi->jai", turn[:2, :2], x) for x in (m.slopes, rotor.curving))
    rotor.rotary = turn @ rotor.rotary @ turn.T
    rotor.bending = turn[:2, :2] @ rotor.bending @ turn[:2, :2].T
    m.arm, m.part, m.pair = turn @ m.arm, turn @ m.part, np.einsum("ka,lb,abij->klij", turn, turn, m.pair)
    rotor.spin_k, rotor.spin_c, rotor.pull = m.inertia(1.0)
    rotor.lever, rotor.big = m.coupling(0.0)[:2]
    rotor.offset = rotor.offset @ turn.T
    rotor.principal = rotor.principal + pitch
    rotor.element.bem.twist = rotor.element.bem.twist + pitch
    return rotor


def check_reference(commands, pool, folder, wind, values):
    """Motion and section moments of free and prescribed rotors at two pitch angles against the Python rotor."""
    count, h = 31, 0.013
    time = DT * np.arange(count)
    # A constant rotor acceleration has the same slope at the samples in both programs.
    speed = values["speed"] + 0.4 * time
    azimuth = values["azimuth"] + 6 * (values["speed"] * time + 0.2 * time**2)
    torque = 20 + 5 * np.sin(3 * time)
    data = dict(GenTq=torque, **{f"BlPitch{b}": 0 * time for b in (1, 2, 3)})
    case = SimpleNamespace(azimuth=np.deg2rad(azimuth), speed=speed * RPM, data=data)
    turned = {}
    for pitch in (0.0, 4.0):
        drivers = np.column_stack((*[np.full(count, pitch)] * 3, torque, azimuth, speed))
        runs = [pool.submit(commands.values, h, commands.table(drivers[:, :n])) for n in (4, 6)]
        rotor = reference_rotor(folder, wind, np.deg2rad(pitch))
        states = rotor.run([(case, h, False), (case, h, True)], last=count - 1)
        settled = rotor.settle(states, [0, 1])
        moments = {x: settled[name] for x, name in MOMENTS.items()}
        # Tip displacements of the three blades along the pitched root axes, which the outputs use.
        cos, sin = np.cos(np.deg2rad(pitch)), np.sin(np.deg2rad(pitch))
        tip = np.einsum("ba,ai,tkni->tknb", [[cos, -sin], [sin, cos]], rotor.model.shape[-1, :2], states.q)
        for k, run in enumerate(runs):
            y = dict(zip(commands.outputs, run.result().T))
            ours = np.stack([[y[f"B{b}N049_TD{a}r"] for a in "xy"] for b in (1, 2, 3)]).transpose(2, 0, 1)
            errors = (
                abs(ours - tip[:, k]).max(), abs(y["RotSpeed"] - states.omega[:, k] / RPM).max(),
                *(abs(y[x] - v[:, k]).max() for x, v in moments.items()),
            )
            print(f"Python rotor, pitch {pitch:g} deg, {'prescribed' if k else 'free'}: tip {errors[0]:.3g} m of "
                  f"{abs(tip[:, k]).max():.3g}, speed {errors[1]:.3g} rpm, " + ", ".join(
                      f"{x} {e:.3g} of {abs(v[:, k]).max():.3g} N m"
                      for e, (x, v) in zip(errors[2:], moments.items())))
            # The Python iterations stop at 1e-7 in the modal speeds and 1e-9 rad in the section angles.
            assert errors[0] < 1e-7 and errors[1] < 1e-7 and max(errors[2:]) < 1, errors
        turned[pitch] = moments
        assert min(abs(np.subtract(*moments.values()))[1:].ravel()) > 1e3
    for x in MOMENTS:
        assert abs(turned[4.0][x] - turned[0.0][x]).max() > 1e4


def check_pitch_rate(commands, pool, fst, values, channels):
    """Section moment of the rotary inertia of pitching blades against the change of its angular momentum.

    The part that is odd in the pitch rate is taken from blades that pass the same angle in both directions,
    each with and without rotary inertia. Their sections do not twist, which keeps the air loads of both the
    same. The expected value is that of a straight blade.
    """
    data = blade_values(fst, MATRICES)
    data |= {name: 1e9 * data[name] for name in ("stiffness", "dk", "rigidity")}
    records = [f"moment_station {STATION}", *aero_lines(aero_values(fst)), "blade"]
    models = [commands.path("blade") for _ in range(2)]
    for path, share in zip(models, (1, 0)):
        write_physics(path, values, channels, records + blade_lines(dict(data, rotary=share * data["rotary"])))
    count, angle, rate, speed = 13, 4.0, 8.0, values["speed"]
    time = DT * np.arange(1 - count, 1)
    azimuth = values["azimuth"] + 6 * speed * time
    runs = []
    for sign in (1, -1):
        drivers = np.column_stack((*[angle + sign * rate * time] * 3, 0 * time + 20, azimuth, 0 * time + speed))
        table = commands.table(drivers)
        runs.append([pool.submit(commands.values, 0.0, table, model=model) for model in models])
    column = commands.outputs.index(f"B1N{STATION:03d}_MyPhys")
    up, down = ((full.result() - bare.result())[-1, column] for full, bare in runs)

    def momentum(t, turn):
        pitch, psi = np.deg2rad(angle) + turn * t, np.deg2rad(azimuth[-1]) + speed * RPM * t
        ground = root_axes(np.array([psi]))[0].T @ rotation(-pitch)
        spin = speed * RPM * rotation(pitch) @ [np.cos(data["cone"]), 0, np.sin(data["cone"])] - [0, 0, turn]
        return ground, np.einsum("ab,bcj,c->ja", ground, data["rotary"], spin)

    dt, odd = 1e-4, 0
    for turn in np.deg2rad([rate, -rate]):
        couple = (momentum(-dt, turn)[1] - momentum(dt, turn)[1]) / (2 * dt) @ momentum(0, turn)[0]
        odd = outboard(couple, data["s"])[STATION - 1] - odd
    expected = -odd @ values["blade"].turn[STATION - 1, :3, 1]
    print(f"pitch rate: moment of the rotary inertia {up - down:.4g} N m, straight blade {expected:.4g} N m")
    assert abs(expected) > 50 and abs((up - down) / expected - 1) < 0.1


def check_errors(commands, t, matrices, pool):
    d, h = commands.folder, 0.0
    drivers = np.column_stack((np.zeros((5, 3)), np.full(5, 20.0)))
    inputs = commands.table(drivers)
    names = GIVEN + [f"AeroTqB{b}_kNm" for b in (1, 2, 3)]
    names += [f"AeroB{b}Mode{i}" for b in (1, 2, 3) for i in range(1, NMODE + 1)]
    loaded = commands.table(np.zeros((5, len(names))), columns=names)
    values, channels = model_values(t, matrices), output_channels(matrices["shapes"], [STATION, 49])
    given = d / "given.wm"
    write_physics(given, values, channels)
    accepted = commands.run("rollout", h, loaded, model=given, wind=False)
    assert accepted.shape == (5, 2 * len(channels)) and np.isfinite(accepted).all()
    unloaded = d / "moment-of-given-loads.wm"
    write_physics(unloaded, values, output_channels(matrices["shapes"], [STATION, 49], STATION))
    modal = Path(__file__).resolve().parent / "examples/nrel5mw/blade1.wm"
    text = commands.model.read_text().splitlines()
    station, blade = text.index(f"moment_station {STATION}"), text.index("blade")

    def broken(lines):
        path = commands.path("broken")
        path.write_text("\n".join(lines) + "\n")
        return path

    def replaced(line, column, value):
        row = text[line].split()
        row[column] = value
        return broken([*text[:line], " ".join(row), *text[line + 1 :]])

    yaw = text.index("yaw locked")
    free = "yaw free 1 1 -1 1 1 1 3"
    given_text = given.read_text().splitlines()
    given_text[given_text.index("yaw locked")] = free
    swapped = [GIVEN[1], GIVEN[0], *GIVEN[2:]]
    cases = [
        ("expected physics record: yaw", inputs, dict(model=broken(text[:yaw] + text[yaw+1:]))),
        ("free yaw requires blade_element", loaded, dict(model=broken(given_text), wind=False)),
        ("invalid yaw parameters", inputs, dict(model=replaced(yaw, 1, "free 0 1 -1 1 1 1 3"))),
        ("invalid yaw parameters", inputs, dict(model=replaced(yaw, 1, "free -1 1 -1 1 1 1 3"))),
        ("nonfinite input", inputs, dict(model=replaced(yaw, 1, "free 1 1 -1 1 1 NaN 3"))),
        ("this model computes its loads and needs --wind SECTION", inputs, dict(wind=False)),
        ("this model takes given loads, not --wind", loaded, dict(model=given)),
        ("a modal model takes no --wind", inputs, dict(model=modal)),
        ("a section moment needs computed aerodynamic loads", loaded, dict(model=unloaded, wind=False)),
        ("unexpected driver count", loaded, {}),
        ("unexpected driver count", commands.table(drivers[:, :3]), {}),
        ("driver names/order differ from model", commands.table(drivers, columns=swapped), {}),
        ("cannot open wind section", inputs, dict(wind=d / "missing")),
        ("time outside wind section at blade", commands.table(np.repeat(drivers, 3, 0), 155), {}),
        ("invalid moment station", inputs, dict(model=replaced(station, 1, "50"))),
        ("invalid moment station", inputs, dict(model=replaced(station, 1, "0"))),
        ("expected physics record: moment_station", inputs, dict(model=broken(text[:station] + text[station + 1 :]))),
        ("expected physics record: aero", inputs, dict(model=broken(text[: station + 1] + text[station + 2 :]))),
        ("invalid airfoil number", inputs, dict(model=replaced(station + 2, 3, "99"))),
        ("invalid aerodynamic nodes", inputs, dict(model=replaced(station + 2, 1, "-1"))),
        ("airfoil angles must increase", inputs, dict(model=replaced(station + 21, 1, "-9"))),
        ("expected physics record: blade", inputs, dict(model=replaced(blade, 0, "blades"))),
        ("incomplete input record", inputs, dict(model=broken(text[:blade]))),
        ("incomplete input record", inputs, dict(model=broken(text[: blade - 5]))),
        ("unexpected number of numeric fields", inputs, dict(model=broken(text[: blade - 1] + text[blade:]))),
        ("time outside wind section at blade", commands.table(drivers[:1], -40), {}),
        ("incomplete input record", inputs, dict(model=broken(text[:-1]))),
        ("invalid numeric record", inputs, dict(model=replaced(blade + 1, 0, "x"))),
        ("invalid numeric record", inputs, dict(model=replaced(blade + 3, 4, ","))),
        ("invalid numeric record", inputs, dict(model=replaced(blade + 3, 4, "2*1.0"))),
        ("invalid numeric record", inputs, dict(model=replaced(blade + 3, 4, "/"))),
        ("unexpected number of numeric fields", inputs, dict(model=replaced(blade + 3, 4, "1.0 1.0"))),
        ("unexpected number of numeric fields", inputs, dict(model=replaced(blade + 3, 4, ""))),
        ("invalid blade data", inputs, dict(model=replaced(blade + 1, 0, "-1.5"))),
        ("unexpected record at end of file", inputs, dict(model=broken([*text, "blade"]))),
    ]
    jobs = [pool.submit(commands.command, "rollout", h, table, **options) for _, table, options in cases]
    wrong = []
    for (expected, *_), job in zip(cases, jobs):
        output, done = job.result()
        if done.returncode != 2 or output.exists() or expected not in done.stderr + done.stdout:
            wrong.append((expected, done.returncode, output.exists(), (done.stderr + done.stdout)[:160]))
    assert not wrong, "\n".join(map(str, wrong))
    print(f"{len(cases)} invalid inputs rejected")


def check_wind_options(commands):
    inputs = commands.table(np.tile([0., 0., 0., 20.], (2, 1)))
    seed = commands.table(np.ones((2, 1)), columns=[next(iter(MOMENTS))])
    section = commands.section
    existing = commands.path("existing")
    existing.write_text("reserved")
    missing = commands.path("missing") / "gradient"
    gradient = commands.path("gradient")
    cases = [
        (f"output exists or cannot be created: {path}", ["--wind", section, "--wind-gradient", path])
        for path in (existing, missing)
    ] + [
        ("unexpected option: --wind-gradient", ["--wind-gradient", gradient, "--wind", section]),
        ("unexpected option: --wind", ["--wind", section, "--wind", section]),
        ("unexpected option: --wind-direction", ["--wind", section, "--wind-direction", section]),
    ]
    wrong = []
    for expected, options in cases:
        output, done = commands.command("adjoint", 0., inputs, seed, *options, wind=False)
        if done.returncode != 2 or output.exists() or expected not in done.stderr + done.stdout:
            wrong.append((expected, done.returncode, output.exists(), (done.stderr + done.stdout)[:160]))
    assert existing.read_text() == "reserved" and not missing.exists() and not gradient.exists()
    assert not wrong, "\n".join(map(str, wrong))
    print(f"{len(cases)} invalid wind options and output paths rejected")


def check_convergence(folder):
    """Exercise the internal stop test directly, with converged blades and independent rotor corrections."""
    physics = Path(__file__).resolve().parents[1] / "src/FAST_Farm_WorldModel_Physics.f90"
    source = physics.read_text()
    start = source.index("logical function small(c)")
    stop = source.index("end function", start) + len("end function")
    driver = folder / "convergence.f90"
    driver.write_text(f"""
program check
   use iso_fortran_env, only: wp => real64
   implicit none
   integer, parameter :: ny = 16, nz = ny+1
   type motion
      real(wp) :: p(5,3)=0, a(5,3)=0, omega=-3, accel=-7, rate_y=-3, acc_y=-7
   end type
   type solution
      type(motion) :: at
   end type
   type(solution) :: e
   real(wp) :: half, change(nz), limit
   integer :: i
   do i=0,1
      half = i*0.125_wp
      limit = merge(4.e-12_wp/0.125_wp,8.e-11_wp,i==1)
      change = 0
      change(ny) = -limit
      if (.not.small(change)) error stop 'rotor at tolerance'
      change(ny) = -nearest(limit,1._wp)
      if (small(change)) error stop 'rotor outside tolerance'
      change(ny) = 0
      change(nz) = -limit
      if (.not.small(change)) error stop 'yaw at tolerance'
      change(nz) = -nearest(limit,1._wp)
      if (small(change)) error stop 'yaw outside tolerance'
      change(nz) = 0
      change(1) = 1.e-10_wp
      if (small(change)) error stop 'blade outside tolerance'
   end do
contains
   {source[start:stop]}
end program
""")
    subprocess.run(["gfortran", driver, "-o", "convergence"], cwd=folder, check=True)
    subprocess.run(["./convergence"], cwd=folder, check=True)
    print("Rotor and blade convergence at samples and midpoints passed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fastfarm", type=Path)
    parser.add_argument("--fst", type=Path, help="NREL 5 MW turbine input file")
    args = parser.parse_args()
    # SciPy's barycentric interpolators permute the abscissae, which moves the model data by round-off.
    np.random.seed(12)
    rng = np.random.default_rng(12)
    with TemporaryDirectory(prefix="fastfarm-coupled-test-") as folder, ThreadPoolExecutor(
        max(2, (os.cpu_count() or 4) * 2 // 3)
    ) as pool:
        d = Path(folder)
        check_convergence(d)
        fst = turbine(d, args.fst)
        t = Turbine(fst)
        matrices = structure(t, MATRICES)
        channels = output_channels(matrices["shapes"], [STATION, 49], STATION)
        model, values = d / "coupled.wm", model_values(t, matrices, lock_yaw=True)
        write_physics(model, values, channels, air_records(fst, MATRICES, STATION))
        wind = d / "box.bts"
        box = smooth_box(wind, rng)
        section = d / "section"
        grid = cut_wind_section(box, 4.0, (-16.0, 8.0))
        write_wind_section(section, grid)
        commands = Commands(args.fastfarm, d, model, section, [c[0] for c in channels])
        check_errors(commands, t, matrices, pool)
        check_wind_options(commands)
        check_torque_directions(commands, pool)
        check_moment_products(commands)
        check_derivatives(commands, pool, rng)
        check_wind_derivatives(commands, grid)
        check_restart(commands, pool, rng)
        (d / "baseline-inputs").symlink_to(fst.parent.parent)
        check_reference(commands, pool, d, wind, values)
        check_conservation(commands, fst, values, Rotor(d, wind, NMODE, "nodes"))
        check_pitch_rate(commands, pool, fst, values, channels)
        free = model_values(t, matrices)
        assert free["yaw_free"]
        channels = output_channels(matrices["shapes"], [STATION, 49], STATION, yaw_outputs=True)
        model = d / "yaw.wm"
        write_physics(model, free, channels, air_records(fst, MATRICES, STATION))
        (d / "yaw").mkdir()  # a second set of numbered files
        commands = Commands(args.fastfarm, d / "yaw", model, section, [c[0] for c in channels])
        check_derivatives(commands, pool, rng)
        check_yaw_directions(commands, pool, rng)
        check_start_gradient(commands, rng)
        check_conservation(commands, fst, free)
        check_wind_derivatives(commands, grid)
        check_restart(commands, pool, rng)
    print("coupled model tests passed")


if __name__ == "__main__":
    main()
