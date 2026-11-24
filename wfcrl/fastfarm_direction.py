"""Flat-terrain meteorological direction through a wind-aligned solver frame."""
import copy
import json
from numbers import Real
from pathlib import Path

import numpy as np

SCHEMA = "fastfarm-direction.v1"
GRID_KEYS = tuple(f"{prefix}_{resolution}" for resolution in ("Low", "High")
                  for prefix in ("NX", "NY", "NZ")) + tuple(
    f"{prefix}_Low" for prefix in ("X0", "Y0", "Z0", "dX", "dY", "dZ")) + ("DT_High",)


def normalize_direction(value):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real) or not np.isfinite(value):
        raise ValueError("wind_direction must be a finite meteorological angle in degrees")
    direction = float(value) % 360.
    if abs((direction - 270. + 180.) % 360. - 180.) <= 1e-8:
        return 270.
    return direction


def rotate_layout(positions, direction, *, preserve_origin=False):
    """Rotate into wind axes, preserving the wave origin or centering the onshore domain."""
    points = np.asarray(positions, dtype=float)
    if points.ndim != 2 or points.shape[1] != 3 or not len(points) or not np.isfinite(points).all():
        raise ValueError("Layout must contain finite XYZ positions")
    direction = normalize_direction(direction)
    angle = np.radians(direction - 270.)
    matrix = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    offset = np.zeros(2)
    result = points.copy()
    if direction != 270. and preserve_origin:
        result[:, :2] = points[:, :2] @ matrix.T
    elif direction != 270.:
        center = (points[:, :2].min(axis=0) + points[:, :2].max(axis=0)) / 2
        rotated = (points[:, :2] - center) @ matrix.T
        anchor = np.array([points[:, 0].min() - rotated[:, 0].min(),
                           -(rotated[:, 1].min() + rotated[:, 1].max()) / 2])
        offset = anchor - matrix @ center
        result[:, :2] = points[:, :2] @ matrix.T + offset
    return result, dict(direction_deg=direction, rotation_deg=direction - 270.,
                        world_to_solver_matrix=matrix.tolist(), translation_m=offset.tolist(),
                        world_positions_m=points.tolist(), solver_positions_m=result.tolist(),
                        world_yaw_offset_deg=270. - direction)


def direction_state(path, farm):
    """Load the portable coordinate reference, or use an unrotated input as reference."""
    sidecar = Path(path).with_suffix(".direction.json")
    if sidecar.exists():
        state = json.loads(sidecar.read_text(encoding="utf-8"))
        if state.get("schema") != SCHEMA:
            raise ValueError("Unsupported FAST.Farm direction identity")
        actual = np.asarray(farm["WindTurbines"][:, :3], dtype=float)
        if not np.allclose(actual, state["transform"]["solver_positions_m"], atol=1e-3, rtol=0):
            raise ValueError("Layout does not match FAST.Farm direction identity")
        return state
    positions = np.asarray(farm["WindTurbines"][:, :3], dtype=float)
    _, transform = rotate_layout(positions, 270.)
    return dict(schema=SCHEMA, transform=transform,
                reference_geometry={key: farm[key] for key in GRID_KEYS},
                reference_turbines=farm["WindTurbines"].tolist())


def prepare_direction(path, direction, *, speed=None, state=None, preserve_origin=None):
    """Prepare only layout/grid fields; never mutate inputs or resample BTS velocities."""
    from .simul_utils import FASTInputFile, get_inflow_file_path, fastFarmBoxExtent, fastFarmTurbSimExtent
    path = Path(path)
    farm = FASTInputFile(str(path))
    state = copy.deepcopy(state or direction_state(path, farm))
    direction = normalize_direction(direction)
    if preserve_origin is not None:
        state["preserve_wave_origin"] = bool(preserve_origin)
    points, transform = rotate_layout(state["transform"]["world_positions_m"], direction,
                                      preserve_origin=state.get("preserve_wave_origin", False))
    if direction == 270.:
        for key, value in state["reference_geometry"].items():
            farm[key] = value
        rows = farm["WindTurbines"].copy()
        reference = np.asarray(state["reference_turbines"])
        rows[:, :3], rows[:, 4:] = reference[:, :3], reference[:, 4:]
        farm["WindTurbines"] = rows
    else:
        inflow = FASTInputFile(str(get_inflow_file_path(path)))
        if int(farm["Mod_AmbWind"]) != 2 or int(inflow["WindType"]) not in (1, 3):
            raise ValueError("Direction rotation requires Mod_AmbWind=2 and WindType=1 or 3")
        if float(inflow["PropagationDir"]) != 0. or float(inflow["VFlowAng"]) != 0.:
            raise ValueError("Direction rotation requires PropagationDir=VFlowAng=0")
        if np.any(points[:, 2] != 0.):
            raise ValueError("Direction rotation supports flat terrain with WT_Z=0 only")
        turbine = FASTInputFile(str(path.parent / str(farm["WindTurbines"][0, 3]).strip('"')))
        ed = FASTInputFile(str(path.parent / turbine["EDFile"].strip('"')))
        diameter, hub = 2 * float(ed["TipRad"]), float(ed["TowerHt"])
        x, y = points[:, 0], points[:, 1]
        # Same box construction as create_ff_case, so a rotated layout differs from
        # the 270 deg case only by turbine positions, not by grid resolution.
        options = dict(Cmeander=1.9, chord_max=5, extent_X=1.2, extent_YZ=1.2)
        if int(inflow["WindType"]) == 3:
            bts = str(path.parent / inflow["FileName_BTS"].strip('"'))
            extent = fastFarmTurbSimExtent(bts, hub, diameter, x, y, meanUAtHubHeight=True, **options)
        else:
            from .simul_utils import TEMPLATE_DIR
            mean = float(inflow["HWindSpeed"] if speed is None else speed)
            template = FASTInputFile(str(Path(TEMPLATE_DIR.format("fastfarm")) / "FarmInputs" / "Case.fstf"))
            dy, dz = float(template["dY_Low"]), float(template["dZ_Low"])
            ny = max(int(np.ceil((float(np.ptp(y)) + 2.4 * diameter + 4 * dy) / dy)),
                     int(template["NY_Low"]) - 1)
            nz = int(template["NZ_Low"]) - 1
            width = dy * ny
            extent = fastFarmBoxExtent(np.linspace(-width/2, width/2, ny),
                np.linspace(0, dz*nz, nz), np.arange(0, 200, float(template["DT_High"]) / 10),
                mean, hub, diameter, x, y, **options)
        # Validate the actual gridded high domains, including the toolbox's floor rounding.
        coverage = {}
        for axis in ("X", "Y", "Z"):
            low = float(extent[f"{axis}0_Low"])
            high = low + (extent[f"N{axis}_Low"] - 1) * extent[f"d{axis}_Low"]
            starts = np.broadcast_to(extent[f"{axis}0_High"], len(points))
            ends = starts + (extent[f"N{axis}_High"] - 1) * extent[f"d{axis}_High"]
            if np.any(starts < low - 1e-3) or np.any(ends > high + 1e-3):
                raise ValueError(f"Rotated {axis} high-resolution domains exceed ambient domain: "
                                 f"required [{min(starts):.3f}, {max(ends):.3f}], available [{low:.3f}, {high:.3f}]; "
                                 "select/generate a wider BTS or use another direction")
            coverage[axis] = dict(low_bounds_m=[low, high], high_bounds_m=list(zip(starts.tolist(), ends.tolist())))
        # A finite BTS must cover the entire rotor, not merely a clipped high-resolution box.
        for axis, center, radius in (("Y", y, diameter/2), ("Z", np.full(len(points), hub), diameter/2)):
            starts = np.broadcast_to(extent[f"{axis}0_High"], len(points))
            ends = starts + (extent[f"N{axis}_High"] - 1) * extent[f"d{axis}_High"]
            if np.any(center-radius < starts) or np.any(center+radius > ends):
                raise ValueError("Rotated high-resolution domain does not cover the rotor")
        for key in GRID_KEYS:
            farm[key] = extent[key]
        rows = farm["WindTurbines"].copy()
        rows[:, :3] = points
        for j, key in enumerate(("X0_High", "Y0_High", "Z0_High", "dX_High", "dY_High", "dZ_High"), start=4):
            rows[:, j] = np.broadcast_to(extent[key], len(points))
        farm["WindTurbines"] = rows
        transform["domain_coverage"] = coverage
    state["transform"] = transform
    return farm, state


def write_direction(path, farm, state):
    """Persist solver geometry and its world-frame identity beside the case."""
    path = Path(path)
    farm.write(str(path))
    path.with_suffix(".direction.json").write_text(
        json.dumps(state, indent=2, allow_nan=False) + "\n", encoding="utf-8")
