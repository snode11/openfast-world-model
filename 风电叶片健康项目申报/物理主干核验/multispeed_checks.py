"""Uncalibrated physics world model against the native healthy runs of multispeed_native.py.

The compiled command `FAST.Farm --world-model` reads the wind section, the native pitch and generator
torque. The rotor turns freely or follows the native azimuth and speed for 120 s. Both modes follow
ElastoDyn's YawDOF at four and eight steps per interval. Reports the errors of blade 1 in three
windows, their split into mean, amplitude and phase,
the errors of the rotor and the wind at the native blade motion. Two diagnostics, chosen after the
errors were known, locate the drift of the free rotor: the constant torque or pitch offset with the
same azimuth error, and the mean loads of the model's formulas at the native blade motion. There are
no thresholds and nothing is fitted. Writes JSON to stdout.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import json
from multiprocessing import get_context
from pathlib import Path
import re
import subprocess
import tempfile
from types import SimpleNamespace

import numpy as np

from autonomous_checks import NodeElement, Rotor, outer_integral, rotary_couple, rotation_matrices, sample_clock
from coupled_checks import COLUMNS, FREE, MOMENT, PRESCRIBED, ROTOR, CoupledBackend
from moment_budget import gravity, rotation
from moment_checks import Blade as Sections
from moment_checks import DT, STATION, error, rms
from multispeed_native import CONDITIONS, DURATION, FARM, INFLOW
from physics_checks import RPM
from refined_moment import HUB_HEIGHT, OVERHANG, TILT, Model, box_wind, root_axes, section_angle
from structure_checks import MATRICES, SUBSTEPS, shaft
from build_physics import Blade, Turbine, lines, scalar, structure
from nrel5mw_drivers import cut_wind_section, write_wind_section
from test_wind_section import compile_driver, evaluate

N = round(DURATION / DT) + 1
SPANS = {"0.05-10 s": slice(2, 401), "1-10 s": slice(41, 401), "20-120 s": slice(800, N)}
WHOLE, LATE = slice(2, N), "20-120 s"
SIGNALS = ("tip_flap", "tip_edge", MOMENT)
X_RANGE = (-20.0, 15.0)  # streamwise range of the blades covered by the wind section (m)
FST = "FarmInputs/FFTest_WT1.fst"
OFFSETS = {"torque": 1e-3, "pitch": 0.02}  # less generator torque (of its mean over 20-120 s), more pitch (deg)
OFFSET_RESULT = "constant_offsets_with_the_free_rotor_error"
MODEL_LOADS = "model inflow, static torsion (the model)"
TORSION_STATION = 36  # zero-based, 54 m from the root
AZIMUTH_LEVEL = 5.0  # deg, the proposed bound of the azimuth error in the plan


def read_native(path):
    """Channels of a native text output, complete and finite."""
    with path.open(errors="replace") as stream:
        for count, line in enumerate(stream):
            if line.split()[:1] == ["Time"]:
                break
    rows = np.loadtxt(path, skiprows=count + 2, encoding="latin-1")
    if rows.shape[0] != N or abs(rows[:, 0] - DT * np.arange(N)).max() > 1e-6 or not np.isfinite(rows).all():
        raise ValueError(f"{path}: incomplete or not finite")
    return dict(zip(line.split(), rows.T))


def native_grid(folder):
    """High-resolution grid and farm step of the native run, for the header of the wind section."""
    source = lines(folder / FARM)
    table = next(i for i, x in enumerate(source) if x.split()[:1] == ["WT_X"])
    row = dict(zip(source[table].split(), source[table + 2].split()))
    steps = {k: float(scalar(source, name)[1].group()) for k, name in (("grid_dt", "DT_High"), ("farm_step", "DT_Low"))}
    return dict(x0=float(row["X0_High"]), dx=float(row["dX_High"]), **steps)


def unwrapped(azimuth):
    return np.rad2deg(np.unwrap(np.deg2rad(azimuth)))


def split_error(ours, native, span):
    """RMSE, bias and the parts of the mean square error due to mean, amplitude and phase."""
    a, b = ours[span], native[span]
    bias, sa, sb = float((a - b).mean()), float(a.std()), float(b.std())
    square = float(np.mean((a - b) ** 2))
    cross = float(np.mean((a - a.mean()) * (b - b.mean())))
    return dict(
        rmse=square**0.5, bias=bias, native_mean=float(b.mean()), native_std=sb, rmse_over_native_std=square**0.5 / sb,
        std_ratio=sa / sb, correlation=cross / sa / sb,
        share_of_mean_square_error=dict(
            mean=bias**2 / square, amplitude=(sa - sb) ** 2 / square, phase=2 * (sa * sb - cross) / square
        ),
    )


def rollout(backend, rows, kind, substeps):
    """Outputs up to the end or to the last sample before the program stops, with its message."""
    try:
        return backend.series("rollout", 0.0, backend.table(rows, COLUMNS[kind]), substeps=substeps), None
    except subprocess.CalledProcessError as stop:
        text = " ".join(x for x in (stop.stderr + stop.stdout).splitlines() if x.startswith("FAST.Farm world model:"))
    found = re.search(r"time\s+([\d.]+) s", text)
    if not found:
        raise ValueError(f"the program stopped without a time: {text}")
    when = float(found.group(1))
    keep = int(np.ceil(when / DT - 1e-6))  # samples before the interval that failed
    done = None
    if keep > 1:
        done = backend.series("rollout", 0.0, backend.table(rows[:keep], COLUMNS[kind]), substeps=substeps)
    return done, dict(time_s=when, message=text)


def rotor_errors(rotor, azimuth, data):
    """Errors of rotor speed, generator speed and power, and the accumulated azimuth error."""
    n, out = len(azimuth), {}
    for name in ("RotSpeed", "GenSpeed", "GenPwr"):
        out[name] = {}
        for w, span in {"0.05-120 s": WHOLE, LATE: SPANS[LATE]}.items():
            if span.stop > n:
                continue
            gap, native = (rotor[name] - data[name][:n])[span], data[name][span]
            out[name][w] = dict(
                rmse=rms(gap), bias=float(gap.mean()), largest=float(abs(gap).max()),
                native_mean=float(native.mean()), native_std=float(native.std()),
            )
    drift = unwrapped(azimuth) - unwrapped(data["Azimuth"][:n])
    at = [x for x in (10, 20, 60, 120) if round(x / DT) < n]
    beyond = np.flatnonzero(abs(drift) > AZIMUTH_LEVEL)
    return out | dict(
        azimuth_error_deg={f"{x} s": float(drift[round(x / DT)]) for x in at},
        largest_azimuth_error_deg=float(abs(drift).max()),
        first_time_beyond_5_deg_s=float(DT * beyond[0]) if len(beyond) else None,
    )


def drift_checks(free, shifted, data):
    """Constant offsets of torque and pitch with the azimuth and speed errors of the free rotor.

    `free` and `shifted` hold azimuth and rotor speed. Linear in the offset; both estimates of the
    torque agree when this holds. A positive torque offset means that the model turns too fast.
    """
    late = SPANS[LATE]
    errors = (unwrapped(free[0]) - unwrapped(data["Azimuth"]))[-1], (free[1] - data["RotSpeed"])[late].mean()
    out = {}
    for name, size in OFFSETS.items():
        change = (unwrapped(shifted[name][0]) - unwrapped(free[0]))[-1], (shifted[name][1] - free[1])[late].mean()
        unit, scale = ("percent", 100 * size) if name == "torque" else ("deg", size)
        out[name] = {
            f"azimuth_change_at_120_s_deg_per_{unit}": change[0] / scale,
            f"offset_from_azimuth_error_{unit}": scale * errors[0] / change[0],
            f"offset_from_speed_error_{unit}": scale * errors[1] / change[1],
        }
    return out


def beam(data, name):
    """Vectors of the 49 stations of blade 1 along the root axes that turn with the pitch."""
    return np.stack([np.stack([data[f"B1N{j:03d}_{name}{a}r"] for j in range(1, 50)], -1) for a in "xyz"], -1)


def pitch_turn(data):
    """From the root axes that do not pitch, as root_axes(), to those that do."""
    c, s = (f(np.deg2rad(data["BlPitch1"])) for f in (np.cos, np.sin))
    zero = 0 * c
    return np.stack([c, -s, zero, s, c, zero, zero, zero, zero + 1], -1).reshape(-1, 3, 3)


def native_nodes(data, sections, element, offsets):
    """Aerodynamic centres of the 19 nodes of the three blades, with the native deflection of blade 1.

    Returns the azimuth and root axes of the blades, the ground positions of the centres and, for blade
    1, their offset from the blade axis along the root axes that do not pitch.
    """
    azimuth = np.unwrap(np.deg2rad(data["Azimuth"]))
    angles = (azimuth[:, None] + 2 * np.pi * np.arange(3) / 3).ravel()
    s, span = sections.s, element.span
    inward = np.stack([np.interp(span, s, x) for x in np.eye(49)], 1)
    outward = np.stack([np.interp(s, span, x) for x in np.eye(19)], 1)

    def at_nodes(values):
        return np.einsum("nj,tba,tjb->tna", inward, pitch_turn(data), values)

    arm = at_nodes(np.einsum("tjab,jb->tja", rotation(beam(data, "RD")), outward @ offsets))
    move = at_nodes(beam(data, "TD")) + arm + element.bem.r[:, None] * np.array([0, 0, 1.0])
    apex = np.array([OVERHANG * np.cos(TILT), 0, HUB_HEIGHT])
    frame = root_axes(angles)
    return angles, frame, apex + np.einsum("tba,tjb->tja", frame, move.repeat(3, 0)), arm


def inflow_checks(folder, section, box, data, nodes):
    """Wind at the native node positions of blade 1: compiled section reader, wind box and native inflow."""
    time = sample_clock(DT * np.arange(N))
    place = nodes[2][::3]
    direct = box_wind(box, time, place)
    read = evaluate(compile_driver(folder), section, np.repeat(time, 19), place.reshape(-1, 3)).reshape(N, 19, 3)
    native = np.stack([np.stack([data[f"AB1N{j:03d}{x}"] for j in range(1, 20)], -1) for x in INFLOW], -1)

    def gap(a, b):
        return np.linalg.norm(a - b, axis=-1)

    return dict(
        section_minus_box_largest_mps=gap(read, direct).max(),
        box_minus_native_rms_mps={
            w: rms(gap(direct, native)[x]) for w, x in ({"0-3 s": slice(0, 121), "3-120 s": slice(121, N)}).items()
        },
        box_minus_native_mean_downwind_mps=float((direct - native)[..., 0].mean()),
        native_wind_std_mps=float(native[..., 0].std()),
        node_position_range_m=dict(low=place.min((0, 1)), high=place.max((0, 1))),
    )


def load_sources(archive, turbine, box, data, nodes):
    """Mean loads of blade 1 over 20-120 s from the model's formulas at the native motion.

    Replaces, one at a time and together, the native inflow by the box wind minus the velocity of the
    aerodynamic centres, and the native torsion by the static torsion of the native loads. As in the
    model, that velocity is the native one of the blade axis plus the turning of the root axes, and the
    torsion includes the rotary inertia and the stiffening by the axial force.
    """
    model, late = Model(archive, box), SPANS[LATE]
    blade, element = model.blade, NodeElement(model.folder)
    span, r = element.span, element.bem.r
    inward = np.stack([np.interp(span, blade.s, x) for x in np.eye(49)], 1)
    outward = np.stack([np.interp(blade.s, span, x) for x in np.eye(19)], 1)
    pitching_rate, speeding = (np.gradient(x, DT)[late] for x in (np.deg2rad(data["BlPitch1"]), data["RotSpeed"] * RPM))
    data = {k: v[late] for k, v in data.items()}
    angles, frame, place = (x[3 * late.start :] for x in nodes[:3])
    arm = nodes[3][late]
    time = sample_clock(np.repeat(DT * np.arange(late.start, N), 3))

    def nodal(name):
        return np.column_stack([data[f"AB1N{k:03d}{name}"] for k in range(1, 20)])

    turn = pitch_turn(data)
    axes = rotation(beam(data, "RD"))
    level = np.einsum("tba,tjbc,tcd->tjad", turn, axes, turn)
    slope = np.arctan2(level[..., 0, 2], level[..., 2, 2])
    offset = np.array(Rotor.offsets(model.folder))
    axis, up, omega = shaft(turbine), np.array([0, 0, 1.0]), data["RotSpeed"] * RPM
    spin = np.outer(omega, axis) - np.outer(pitching_rate, up)
    velocity = np.einsum("nj,tba,tjb->tna", inward, turn, beam(data, "TV")) + np.cross(spin[:, None], arm)
    tilt = slope @ inward.T
    wind = np.einsum("rab,rjb->rja", frame, box_wind(box, time, place))
    flow = wind[::3] - velocity
    inflow = flow[..., 0] * np.cos(tilt) - flow[..., 2] * np.sin(tilt), flow[..., 1]
    skew = [x[::3] for x in Rotor.skew(SimpleNamespace(element=element), wind, frame, angles)]

    # Static torsion of the native loads, as in Rotor but with pitch.
    normal, tangential, pitching = (nodal(x) @ outward.T for x in ("Fx", "Fy", "Mm"))
    cos, sin = np.cos(slope), np.sin(slope)
    force = np.einsum("tab,tjb->tja", turn, np.stack([normal * cos, -tangential, -normal * sin], -1))
    couple = np.einsum("tab,tjb->tja", turn, pitching[..., None] * np.stack([sin, 0 * sin, cos], -1))
    couple += np.cross(np.einsum("tjab,jb->tja", axes, outward @ offset), force)
    beam_model = Blade(turbine, MATRICES)
    rotary, _, stretch = rotation_matrices(turbine, beam_model)
    change = np.outer(speeding, axis) + np.outer(omega * pitching_rate, np.cross(up, axis))
    couple += rotary_couple(rotary, axes, *(np.einsum("tab,tb->ta", turn, x) for x in (spin, change)))
    weight = np.einsum("tab,tb->ta", turn, gravity(np.deg2rad(data["Azimuth"])))
    total = force + blade.mass[:, None] * (weight[:, None] - beam(data, "TA"))
    station = beam(data, "TD") + blade.s[:, None] * up
    outboard = outer_integral(total, blade.s)
    moments = outer_integral(np.cross(station, total) + couple, blade.s) - np.cross(station, outboard)
    native_angle = section_angle(axes)
    beamed = SimpleNamespace(sections=blade, static=model, stretch=stretch, principal=beam_model.principal)
    static = Rotor.torsion(beamed, moments, axes, np.zeros(len(axes)), outboard)
    theta = np.deg2rad(nodal("Theta"))
    static_theta = theta - (static - native_angle) @ inward.T

    native_inflow = nodal("Vx"), nodal("Vy")
    truth = nodal("Fx"), nodal("Fy")
    variants = {
        "native inflow and torsion": (native_inflow, theta),
        "model inflow": (inflow, theta),
        "static torsion": (native_inflow, static_theta),
        MODEL_LOADS: (inflow, static_theta),
    }
    out = {}
    for name, (flow, angle) in variants.items():
        ours = element(*flow, angle, skew)[0]
        # Moment about the root (normal loads) and about the shaft (tangential loads).
        ratio = [np.trapz(a * r, r, axis=1).mean() / np.trapz(b * r, r, axis=1).mean() - 1 for a, b in zip(ours, truth)]
        out[name] = dict(
            normal_relative_error=error(ours[0], truth[0]), tangential_relative_error=error(ours[1], truth[1]),
            root_moment_mean_error_percent=100 * ratio[0], torque_mean_error_percent=100 * ratio[1],
        )
    turned = [np.rad2deg(x[:, TORSION_STATION]) for x in (native_angle, static)]
    return dict(
        mean_loads=out, mean_skew_angle_deg=float(np.rad2deg(skew[0].mean())),
        axial_inflow_rms_error_mps=rms(inflow[0] - native_inflow[0]),
        largest_centre_offset_m=float(np.linalg.norm(offset, axis=1).max()),
        torsion=dict(
            distance_from_root_m=float(blade.s[TORSION_STATION]), native_mean_deg=float(turned[0].mean()),
            static_minus_native_mean_deg=float((turned[1] - turned[0]).mean()),
        ),
    )


def single_torque_factor(result):
    """Constant relative torque correction that minimizes the largest azimuth error at 120 s, linear in it.

    An estimate of what one factor for all wind speeds could reach. The model does not use it.
    """
    pairs = [
        (
            x[FREE][f"{SUBSTEPS} steps per interval"]["rotor"]["azimuth_error_deg"]["120 s"],
            x[OFFSET_RESULT]["torque"]["azimuth_change_at_120_s_deg_per_percent"],
        )
        for x in result.values() if OFFSET_RESULT in x
    ]
    if len(pairs) < len(result):
        return None

    def largest(change):
        return max(abs(e + change * g) for e, g in pairs)

    crossings = [-(a + k * b) / (g + k * f) for a, g in pairs for b, f in pairs for k in (1, -1) if g + k * f]
    best = min(crossings, key=largest)
    return dict(change_percent=best, largest_azimuth_error_at_120_s_deg=largest(best))


def condition_checks(executable, archive, runs, speed, substeps, keep):
    from openfast_toolbox.io import TurbSimFile

    np.random.seed(0)  # as in coupled_checks.py
    folder, condition = runs / f"u{speed}", CONDITIONS[speed]
    data = read_native(folder / FARM.with_name("Case.T1.out"))
    box = TurbSimFile(str(runs / f"wind/seed{condition.seed}.bts"))
    turbine = Turbine(folder / FST)
    if not np.allclose([data["RotSpeed"][0], data["BlPitch1"][0]], [condition.rotor_speed, condition.pitch], atol=1e-5):
        raise ValueError("the native run does not start from the fixed conditions")
    grid = native_grid(folder)
    native = dict(zip(SIGNALS, (data[f"B1N{x}"] for x in ("049_TDxr", "049_TDyr", f"{STATION + 1:03d}_MyL"))))
    given = [data[f"BlPitch{b}"] for b in (1, 2, 3)] + [data["GenTq"]]
    turning = [unwrapped(data["Azimuth"]), data["RotSpeed"]]
    rows = {FREE: np.column_stack(given), PRESCRIBED: np.column_stack(given + turning)}
    offsets = {k: rows[FREE].copy() for k in OFFSETS}
    offsets["torque"][:, 3] -= OFFSETS["torque"] * data["GenTq"][SPANS[LATE]].mean()
    offsets["pitch"][:, :3] += OFFSETS["pitch"]
    pitch = data["BlPitch1"]
    result = dict(
        seed=condition.seed,
        wind_section=dict(advection_speed_mps=float(box["uRef"]), row_interval_s=float(box["dt"]), **grid),
        native_run={
            w: dict(
                pitch_deg=dict(mean=float(pitch[x].mean()), low=float(pitch[x].min()), high=float(pitch[x].max())),
                rotor_speed_rpm=dict(mean=float(data["RotSpeed"][x].mean()), low=float(data["RotSpeed"][x].min()),
                                     high=float(data["RotSpeed"][x].max())),
                power_kw=float(data["GenPwr"][x].mean()),
            )
            for w, x in {"0-120 s": slice(0, N), LATE: SPANS[LATE]}.items()
        } | dict(largest_pitch_rate_deg_per_s=float(abs(np.diff(pitch)).max() / DT)),
    )
    with tempfile.TemporaryDirectory(prefix="physics-multispeed-") as place, ThreadPoolExecutor(6) as pool:
        place = Path(place)
        write_wind_section(place / "section", cut_wind_section(box, DURATION, X_RANGE, **grid))
        matrices = structure(turbine, MATRICES)
        backend = CoupledBackend(executable, place, turbine, matrices, folder / FST, place / "section")
        jobs = {(x, n): pool.submit(rollout, backend, rows[x], x, n) for n in substeps for x in rows}
        moved = {k: pool.submit(rollout, backend, x, FREE, SUBSTEPS) for k, x in offsets.items()}
        element = NodeElement(folder / "5MW_Baseline")
        nodes = native_nodes(data, Sections(folder), element, np.array(Rotor.offsets(folder / "5MW_Baseline")))
        result["wind_at_native_nodes"] = inflow_checks(place, place / "section", box, data, nodes)
        result["loads_at_native_motion_20_120_s"] = load_sources(archive, turbine, box, data, nodes)
        done = {k: job.result() for k, job in jobs.items()}
        series, saved = {}, {f"native {k}": v for k, v in native.items()}
        for (kind, n), (y, stop) in done.items():
            entry = result.setdefault(kind, {}).setdefault(f"{n} steps per interval", dict(stopped=stop))
            if y is None:
                continue
            y = y[:, : len(backend.names)]
            series[kind, n] = ours = {k: backend.signals(y)[k] for k in SIGNALS}
            saved |= {f"{kind}, {n}, {k}": v for k, v in ours.items()}
            entry["response"] = {
                w: {k: split_error(ours[k], native[k], span) for k in SIGNALS}
                for w, span in SPANS.items() if span.stop <= len(y)
            }
            rotor = {k: y[:, backend.names.index(k)] for k in (*ROTOR, "Azimuth")}
            saved |= {f"{kind}, {n}, {k}": v for k, v in rotor.items()}
            entry["rotor"] = rotor_errors(rotor, rotor["Azimuth"], data)
        turned = {k: job.result() for k, job in moved.items()} | {FREE: done[FREE, SUBSTEPS]}
        if not any(stop for _, stop in turned.values()):
            at = [backend.names.index(x) for x in ("Azimuth", "RotSpeed")]
            turned = {k: y[:, at].T for k, (y, _) in turned.items()}
            result[OFFSET_RESULT] = drift_checks(turned[FREE], turned, data)
        result["free_minus_prescribed_rotor_rms_over_native_std"] = {
            w: {
                k: rms(series[FREE, SUBSTEPS][k][span] - series[PRESCRIBED, SUBSTEPS][k][span]) / native[k][span].std()
                for k in SIGNALS
            }
            for w, span in SPANS.items()
            if all((x, SUBSTEPS) in series and span.stop <= len(series[x, SUBSTEPS]["tip_flap"]) for x in rows)
        }
    if keep:
        keep.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(keep / f"u{speed}.npz", **saved)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("executable", type=Path, help="FAST.Farm with the physics world model")
    parser.add_argument("native_pairs", type=Path)
    parser.add_argument("runs", type=Path, help="output folder of multispeed_native.py")
    parser.add_argument("--series", type=Path, help="folder for the compared time series")
    args = parser.parse_args()
    executable, counts = args.executable.resolve(strict=True), (SUBSTEPS, 2 * SUBSTEPS)
    with ProcessPoolExecutor(len(CONDITIONS), mp_context=get_context("spawn")) as pool:
        jobs = {
            u: pool.submit(condition_checks, executable, args.native_pairs, args.runs, u, counts, args.series)
            for u in CONDITIONS
        }
        result = {f"{u} m/s": job.result() for u, job in jobs.items()}
    result = dict(conditions=result, one_torque_factor_for_all_wind_speeds=single_torque_factor(result))
    print(json.dumps(result, indent=1, default=lambda x: np.asarray(x).tolist()))


if __name__ == "__main__":
    main()
