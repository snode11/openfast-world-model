"""Construct external drive samples for the straight onshore NREL 5 MW example."""

import argparse
from pathlib import Path
import sys
from typing import NamedTuple

import numpy as np

INPUTS = [
    "WindB1_mps",
    "WindB2_mps",
    "WindB3_mps",
    "PitchB1_deg",
    "PitchB2_deg",
    "PitchB3_deg",
    "GenTq_kNm",
]
CONTROLS = [{"name": f"BlPitch{k}", "unit": "(deg)"} for k in (1, 2, 3)] + [
    {"name": "GenTq", "unit": "(kN-m)"}
]
ROTOR_COLUMNS = ["RotSpeed_rpm", "Azimuth_deg", *INPUTS[:3]]
SPEED_SQUARED = {"name": "RotSpeedSq_rpm2", "center": 81.0, "scale": 81.0}


def read_table(path, columns):
    with path.open("r") as stream:
        if stream.readline().split() != ["Time", *columns]:
            raise ValueError(f"{path}: unexpected columns")
        rows = np.loadtxt(stream, ndmin=2)
    if rows.shape[1] != 1 + len(columns) or not np.isfinite(rows).all():
        raise ValueError(f"{path}: invalid samples")
    return rows


def same_clock(time, other):
    if (
        time.shape != other.shape
        or not len(time)
        or np.any(np.diff(time) <= 0)
        or np.any(np.diff(other) <= 0)
        or not np.allclose(time, other, rtol=0, atol=1e-9)
    ):
        raise ValueError(
            "rotor and actuator schedules must share a strictly increasing clock"
        )


def integrated_azimuth(time, rpm, initial_deg):
    """Blade-1 angle at each sample from signed rpm and the angle at the first sample."""
    time, rpm = np.asarray(time, dtype=float), np.asarray(rpm, dtype=float)
    if (
        time.ndim != 1
        or not len(time)
        or time.shape != rpm.shape
        or not np.isfinite(time).all()
        or not np.isfinite(rpm).all()
        or not np.isfinite(initial_deg)
        or np.any(np.diff(time) <= 0)
    ):
        raise ValueError("invalid time, rotor speed or initial azimuth")
    return initial_deg + np.r_[0.0, np.cumsum(3 * (rpm[:-1] + rpm[1:]) * np.diff(time))]


def read_rotor_schedule(path, time, initial_deg):
    with path.open() as stream:
        columns = stream.readline().split()
        if columns not in (["Time", *ROTOR_COLUMNS[:1]], ["Time", *ROTOR_COLUMNS[:2]]):
            raise ValueError("rotor schedule requires Time RotSpeed_rpm [Azimuth_deg]")
        rows = np.loadtxt(stream, ndmin=2)
    if rows.shape[1] != len(columns) or not np.isfinite(rows).all():
        raise ValueError(f"{path}: invalid rotor samples")
    same_clock(time, rows[:, 0])
    rpm = rows[:, 1]
    angle = (
        rows[:, 2] if len(columns) == 3 else integrated_azimuth(time, rpm, initial_deg)
    )
    return rpm, angle


def rotor_spec(spec, mode):
    """Use the same modal model format with phase-corrected wind and optional speed forcing."""
    if mode not in ("azimuth", "rpm") or [i["name"] for i in spec["inputs"]] != INPUTS:
        raise ValueError("rotor scheduling requires the seven NREL 5 MW input channels")
    if mode == "azimuth":
        return spec
    return {**spec, "inputs": [*spec["inputs"], SPEED_SQUARED]}


def rotor_driver_rows(controls, winds, rpm=None):
    columns = [controls[:, 0], winds, controls[:, 1:]]
    if rpm is not None:
        with np.errstate(over="ignore"):
            squared = np.square(rpm)
        if not np.isfinite(squared).all():
            raise ValueError("nonfinite squared rotor speed")
        columns.append(squared)
    return np.column_stack(columns)


def write_drivers(path, rows, names):
    with path.open("x") as stream:
        np.savetxt(
            stream, rows, header="Time " + " ".join(names), comments="", fmt="%.14g"
        )


def drivers_from_diagnostics(driver_path, rotor_path, destination, mode):
    """Form one case's model inputs from the generate_heldout rotor sidecar."""
    if mode not in ("azimuth", "rpm"):
        raise ValueError("choose azimuth or rpm for the rotor schedule")
    base = read_table(driver_path, INPUTS)
    rotor = read_table(rotor_path, ROTOR_COLUMNS)
    same_clock(base[:, 0], rotor[:, 0])
    controls = np.column_stack((base[:, 0], base[:, 4:]))
    rpm = rotor[:, 1] if mode == "rpm" else None
    rows = rotor_driver_rows(controls, rotor[:, 3:], rpm)
    write_drivers(
        destination, rows, [*INPUTS, SPEED_SQUARED["name"]] if mode == "rpm" else INPUTS
    )


def bracket(grid, positions):
    if np.any((positions < grid[0]) | (positions > grid[-1])) or np.any(
        np.diff(grid) <= 0
    ):
        raise ValueError("blade wind sample outside a monotone TurbSim grid")
    i = np.clip(np.searchsorted(grid, positions, side="right") - 1, 0, len(grid) - 2)
    return i, (positions - grid[i]) / (grid[i + 1] - grid[i])


class WindSection(NamedTuple):
    """Periodic box rows in (time, y, z, component) order and their native grid."""

    speed: float
    step: float
    first: int
    y: np.ndarray
    z: np.ndarray
    values: np.ndarray
    x0: float
    dx: float
    grid_dt: float
    farm_step: float
    first_step_offset: bool
    duration: float
    x_range: tuple[float, float]


def cut_wind_section(
    box, duration, x_range, *, lateral=(-70.0, 70.0), vertical=(20.0, 160.0),
    x0=-76.4, dx=4.8, grid_dt=0.1, farm_step=3.0, first_step_offset=True,
):
    """Cover [0, duration] and the closed ground x range (m), including delayed neighbors."""
    if box["ID"] != 8:
        raise ValueError("wind sections require a periodic TurbSim box")
    speed, step = float(box["uRef"]), float(box["dt"])
    xmin, xmax = x_range
    intervals = (speed, step, dx, grid_dt, farm_step, duration)
    if (not np.isfinite([*intervals, x0, xmin, xmax]).all()
            or min(intervals) <= 0 or xmin >= xmax or first_step_offset not in (False, True)):
        raise ValueError("invalid wind section range, grid, clock or advection speed")

    def select(axis, limits):
        grid = np.asarray(box[axis], dtype=float)
        lo, hi = limits
        if (grid.ndim != 1 or grid.size < 2 or not np.isfinite(grid).all()
                or not grid[0] <= lo < hi <= grid[-1]):
            raise ValueError(f"invalid wind section {axis} range")
        delta = grid[1] - grid[0]
        if delta <= 0 or np.any(np.abs(np.diff(grid) / delta - 1) > 1e-9):
            raise ValueError(f"nonuniform {axis} grid")
        indices = np.flatnonzero((grid >= lo) & (grid <= hi))
        if len(indices) < 2:
            raise ValueError(f"too few {axis} points")
        return grid[indices], indices

    y, j = select("y", lateral)
    z, k = select("z", vertical)
    u = np.asarray(box["u"])
    if (u.ndim != 4 or u.shape[0] != 3 or not u.shape[1]
            or u.shape[2:] != (len(box["y"]), len(box["z"]))):
        raise ValueError("invalid TurbSim velocity dimensions")

    # The offset can take a short simulation beyond its nominal end in box time.
    end = max(duration, farm_step + min(duration, farm_step)) if first_step_offset else duration
    last_time = (np.floor(end / grid_dt + 1e-9) + 1) * grid_dt
    last_plane = np.ceil((xmax - x0) / dx - 1e-9)
    left = x0 + dx * min(np.floor((xmin - x0) / dx + 1e-9), last_plane - 1)
    right = x0 + dx * last_plane
    first = int(np.floor(-right / speed / step))
    last = int(np.floor((last_time - left / speed) / step + 1e-9)) + 1
    rows = np.arange(first, last + 1) % u.shape[1]
    values = u[:, rows[:, None, None], j[:, None], k]
    if not np.isfinite(values).all():
        raise ValueError("nonfinite wind section")
    return WindSection(speed, step, first, y, z, np.moveaxis(values, 0, -1),
                       x0, dx, grid_dt, farm_step, first_step_offset, duration, (xmin, xmax))


def write_wind_section(path, section):
    """After the signature, write nt ny nz first_row offset, then
    uRef row_dt x0 dx grid_dt farm_step duration xmin xmax, then y and z on
    separate lines. Each time row runs over y, then z, with u v w adjacent.
    """
    s = section
    with Path(path).open("x") as stream:
        print("FASTFARM_WIND_SECTION_1", file=stream)
        print(len(s.values), len(s.y), len(s.z), s.first, int(s.first_step_offset), file=stream)
        grid = [s.speed, s.step, s.x0, s.dx, s.grid_dt, s.farm_step, s.duration, *s.x_range]
        for line in (grid, s.y, s.z):
            print(*(format(v, ".17g") for v in line), file=stream)
        np.savetxt(stream, s.values.reshape(len(s.values), -1), fmt="%.17g")


def section_cli():
    from openfast_toolbox.io import TurbSimFile

    parser = argparse.ArgumentParser(description="Cut a periodic TurbSim wind section.")
    parser.add_argument("--wind-section", action="store_true", required=True)
    parser.add_argument("wind_bts", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--duration", required=True, type=float, help="simulation duration in s")
    parser.add_argument("--x-range", required=True, type=float, nargs=2, metavar=("MIN_M", "MAX_M"))
    parser.add_argument("--no-first-step-offset", action="store_true")
    args = parser.parse_args()
    section = cut_wind_section(
        TurbSimFile(str(args.wind_bts)), args.duration, args.x_range,
        first_step_offset=not args.no_first_step_offset,
    )
    write_wind_section(args.output, section)


def sector_winds(box, time, rpm=9.0, azimuth=0.0, *, rotor_azimuth=None):
    """Longitudinal wind averaged at four radial points per blade on a prescribed rotor plane."""
    if not np.isfinite([rpm, azimuth]).all():
        raise ValueError("nonfinite rotor schedule")
    if rotor_azimuth is not None:
        rotor_azimuth = np.asarray(rotor_azimuth, dtype=float)
        if (
            rotor_azimuth.shape != np.shape(time)
            or not np.isfinite(rotor_azimuth).all()
        ):
            raise ValueError("supply a finite blade-1 azimuth in degrees at each time")
    u = box["u"][0]
    dt = float(box["dt"])
    mean = float(box["uRef"])
    if not np.isfinite([dt, mean]).all() or min(dt, mean) <= 0:
        raise ValueError("invalid BTS clock or advection speed")
    periodic = box["ID"] == 8
    offset = 0.0 if periodic else (box["y"][-1] - box["y"][0]) / 2
    # InflowWind advects the BTS plane past x=-5 m using its header speed.
    tgrid = (time + (offset + 5.0) / mean) / dt
    if periodic:
        tgrid %= len(u)
    elif np.any((tgrid < 0) | (tgrid > len(u) - 1)):
        raise ValueError("time outside the nonperiodic wind box")
    it = np.floor(tgrid).astype(int)
    jt = (it + 1) % len(u) if periodic else np.minimum(it + 1, len(u) - 1)
    ft = tgrid - it
    values = np.zeros((len(time), 3))
    for blade in range(3):
        if rotor_azimuth is None:
            angle = np.deg2rad(azimuth + 120 * blade) + time * rpm * (2 * np.pi / 60)
        else:
            angle = np.deg2rad(rotor_azimuth + 120 * blade)
        for r in (0.35, 0.55, 0.75, 0.9):
            y, wy = bracket(box["y"], -63 * r * np.sin(angle))
            z, wz = bracket(box["z"], 90 + 63 * r * np.cos(angle))
            for dy, by in ((0, 1 - wy), (1, wy)):
                for dz, bz in ((0, 1 - wz), (1, wz)):
                    values[:, blade] += (
                        0.25
                        * by
                        * bz
                        * (
                            (1 - ft) * u[it, y + dy, z + dz]
                            + ft * u[jt, y + dy, z + dz]
                        )
                    )
    return values


def prepare(
    box_path,
    controls_path,
    destination,
    native=False,
    rpm=9.0,
    azimuth=0.0,
    *,
    rotor_schedule=None,
):
    from openfast_toolbox.io import TurbSimFile

    if native:
        from calibrate import native_channels

        controls = native_channels(controls_path, CONTROLS)
    else:
        with controls_path.open() as stream:
            if stream.readline().split() != ["Time", *INPUTS[3:]]:
                raise ValueError(
                    "control schedule requires Time and the four actuator channels in model order"
                )
            controls = np.loadtxt(stream, ndmin=2)
    if (
        controls.shape[1] != 5
        or len(controls) < 1
        or not np.isfinite(controls).all()
        or np.any(np.diff(controls[:, 0]) <= 0)
    ):
        raise ValueError("invalid time or actuator samples")
    time = controls[:, 0]
    speed = angle = None
    names = INPUTS
    if rotor_schedule is not None:
        speed, angle = read_rotor_schedule(rotor_schedule, time, azimuth)
        names = [*INPUTS, SPEED_SQUARED["name"]]
    wind = sector_winds(
        TurbSimFile(str(box_path)), time, rpm, azimuth, rotor_azimuth=angle
    )
    write_drivers(destination, rotor_driver_rows(controls, wind, speed), names)


if __name__ == "__main__":
    if "--wind-section" in sys.argv[1:]:
        sys.exit(section_cli())
    parser = argparse.ArgumentParser(
        description=__doc__, epilog="For periodic section tables use --wind-section --help."
    )
    parser.add_argument("wind_bts", type=Path)
    parser.add_argument("controls", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--native-controls",
        action="store_true",
        help="read actual pitch and torque from an OpenFAST text output",
    )
    rotation = parser.add_mutually_exclusive_group()
    rotation.add_argument("--rpm", type=float, default=9.0)
    rotation.add_argument(
        "--rotor-schedule",
        type=Path,
        help="synchronized Time RotSpeed_rpm [Azimuth_deg] table for an rpm-calibrated model",
    )
    parser.add_argument(
        "--azimuth",
        type=float,
        default=0.0,
        help="blade-1 degrees at t=0 for constant rpm, or at the first rpm-only sample",
    )
    args = parser.parse_args()
    prepare(
        args.wind_bts,
        args.controls,
        args.output,
        args.native_controls,
        args.rpm,
        args.azimuth,
        rotor_schedule=args.rotor_schedule,
    )
