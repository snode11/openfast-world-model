import copy
import hashlib
import json
import os
import tempfile
import uuid
from numbers import Real
from wfcrl.fastfarm_direction import normalize_direction, direction_state, prepare_direction, write_direction
from pathlib import Path
import platform
import random
import shutil
import sys
import time
import warnings
from abc import ABC
from typing import Dict, Iterable, List, Union

import numpy as np
import pandas as pd
from floris import tools

try:
    from mpi4py import MPI
except ImportError:
    # mpi4py is only required for the FAST.Farm backend.
    # The FLORIS backend works without it.
    MPI = None

from typing import TYPE_CHECKING

if TYPE_CHECKING:  # Runtime import would cycle through wfcrl.environments.registration.
    from wfcrl.environments import FarmCase
from wfcrl.simul_utils import (
    FASTInputFile,
    create_dll,
    create_ff_case,
    create_floris_case,
    get_inflow_file_path,
    read_inflow_info,
    read_simul_info,
    reset_simul_file,
    write_inflow_info,
)


class BaseInterface(ABC):
    def __init__(self):
        self.num_turbines = None

    @property
    def wind_speed(self):
        pass

    @property
    def wind_dir(self):
        pass

    def set_yaw_angles(self, yaws: List):
        pass

    def get_yaw_angles(self) -> List:
        pass

    def avg_powers(self) -> List:
        pass

    def init(self):
        pass

    def next_wind(self):
        pass


class PowerBuffer:
    def __init__(self, num_turbines: int, size: int = 50_000, agg: str = np.mean):
        self._agg_fn = agg
        self._size = size
        self.pos = -1
        self._buffer = np.zeros((self._size, num_turbines))

    def add(self, measure: np.array):
        if self.pos < self._size - 1:
            self.pos += 1
        else:
            self._buffer = np.roll(self._buffer, -1, axis=0)

        self._buffer[self.pos, :] = measure

    def get_last(self):
        return self._buffer[self.pos, :]

    def get_all(self, window: int = 1):
        start = self.pos - window if self.pos > window else 0
        return self._buffer[start : self.pos + 1, :]

    def get_agg(self, window: int = 1):
        start = self.pos - window if self.pos > window else 0
        return self._agg_fn(self._buffer[start : self.pos + 1, :], 0)

    def empty(self):
        self._buffer[:] = 0.0
        self.pos = -1


class MPI_Interface(BaseInterface):
    CONTROL_SET = ["yaw", "pitch", "torque"]
    YAW_TAG = 1
    PITCH_TAG = 2
    TORQUE_TAG = 3
    COM_TAG = 0
    MEASURES_TAG = 4

    def __init__(
        self,
        measure_map: dict,
        num_turbines: int,
        buffer_size: int = 50_000,
        log_file: str = None,
        comm=None,
        target_process_rank: int = None,
        max_iter: int = 500,
        default_avg_window: int = 1,
    ):
        super().__init__()

        if MPI is None:
            raise ImportError(
                "mpi4py is required for the FAST.Farm (MPI) backend. "
                "Install it with an MPI implementation, or use the FLORIS backend."
            )
        if comm is None:
            comm = MPI.COMM_WORLD

        # Check communication channels
        self._comm = comm
        if target_process_rank is None:
            rank = self._comm.Get_rank()
            target_process_rank = 1 - rank
        self._target_process_rank = target_process_rank
        self._buffer_size = buffer_size
        self._default_avg_window = default_avg_window
        self._num_measures = None
        self.current_measures = None
        self.max_iter = max_iter

        # Validate measure map and store names of measure in array
        self._validate_measure_map(measure_map)
        self.num_turbines = num_turbines
        self._power_buffers = PowerBuffer(self.num_turbines, size=self._buffer_size)
        self._wind_buffers = PowerBuffer(2, size=self._buffer_size)
        self._current_yaw_command = np.zeros(num_turbines + 1, dtype=np.double)
        self._current_pitch_command = np.zeros(num_turbines + 1, dtype=np.double)
        self._current_torque_command = np.zeros(num_turbines + 1, dtype=np.double)
        self._num_iter = 0

        self._logging = False
        if log_file is not None:
            self._log_file = log_file
            self._logging = True

    @property
    def wind_speed(self):
        return self.avg_wind()[0]

    @property
    def wind_dir(self):
        return self.avg_wind()[1]

    def _validate_measure_map(self, measure_map):
        inv_measure_map = {}
        for name, indice in measure_map.items():
            if isinstance(indice, int):
                inv_measure_map[indice] = name
            elif isinstance(indice, Iterable):
                for j, indice_i in enumerate(indice):
                    inv_measure_map[indice_i] = f"{name}_{j}"

        assert min(inv_measure_map.keys()) == 0
        assert max(inv_measure_map.keys()) == len(inv_measure_map) - 1
        measure_names = list(inv_measure_map.values())
        self.measure_map = measure_map
        self.measure_names = measure_names

    def update_command(
        self,
        yaw: np.ndarray = None,
        pitch: np.ndarray = None,
        torque: np.ndarray = None,
    ):
        assert self.current_measures is not None, "Call `init` before `update_command`"
        if yaw is not None:
            self._current_yaw_command[1:] = np.radians(yaw.astype(np.double))
            self._current_yaw_command[0] = 1.0
        if pitch is not None:
            self._current_pitch_command[1:] = np.radians(pitch.astype(np.double))
            self._current_pitch_command[0] = 1.0
        if torque is not None:
            self._current_torque_command[1:] = torque.astype(np.double)
            self._current_torque_command[0] = 1.0

        self._comm.Send(
            buf=self._current_yaw_command,
            dest=self._target_process_rank,
            tag=self.YAW_TAG,
        )
        self._comm.Send(
            buf=self._current_pitch_command,
            dest=self._target_process_rank,
            tag=self.PITCH_TAG,
        )
        self._comm.Send(
            buf=self._current_torque_command,
            dest=self._target_process_rank,
            tag=self.TORQUE_TAG,
        )
        power, wind = self._wait_for_sim_output()
        self._power_buffers.add(power)
        self._wind_buffers.add(wind)

        self._num_iter += 1
        if self._num_iter == self.max_iter:
            self._finalize_mpi_comm()

        if self._logging:
            with open(self._log_file, "a") as fp:
                fp.write(
                    f"Sent command YAW {self.get_yaw_command()} - "
                    f" PITCH {self.get_pitch_command()}"
                    f" TORQUE {self.get_torque_command()}\n"
                    f"***********Received Power: {power} - "
                    f"Filtered Power: (window {self._default_avg_window}):"
                    f"{self.avg_powers()} - "
                    f" Wind : {self.avg_wind()}\n"
                )

        return self._num_iter == self.max_iter

    def set_comm(self, comm):
        self._comm = comm

    def init(self):
        self._num_iter = 0
        self._current_yaw_command = np.zeros(self.num_turbines + 1, dtype=np.double)
        self._current_pitch_command = np.zeros(self.num_turbines + 1, dtype=np.double)
        self._current_torque_command = np.zeros(self.num_turbines + 1, dtype=np.double)
        self._power_buffers.empty()
        self._wind_buffers.empty()

        num_measures = np.array([0], dtype=int)
        self._comm.Recv(
            num_measures, source=self._target_process_rank, tag=self.COM_TAG
        )
        self._comm.Send(
            buf=np.array([self.max_iter], dtype=np.double),
            dest=self._target_process_rank,
            tag=self.COM_TAG,
        )
        self._num_measures = num_measures[0]
        print(
            f"Interface: will receive {self._num_measures} measures at every iteration"
        )
        self.current_measures = (
            np.zeros((self.num_turbines, self._num_measures)) * np.nan
        )

    def _finalize_mpi_comm(self):
        # Disconnect from intercommunicator
        if isinstance(self._comm, MPI.Intercomm):
            self._comm.Disconnect()

    def get_yaw_command(self):
        if 1 - self._current_yaw_command[0]:
            return None
        return np.degrees(self._current_yaw_command).copy()[1:]

    def get_pitch_command(self):
        if 1 - self._current_pitch_command[0]:
            return None
        return np.degrees(self._current_pitch_command).copy()[1:]

    def get_torque_command(self):
        if 1 - self._current_torque_command[0]:
            return None
        return self._current_torque_command.copy()[1:]

    def avg_farm_power(self, window: int = None):
        powers = self.avg_powers(window).squeeze()
        return powers.sum()

    def avg_powers(self, window: int = None) -> List:
        if window is None:
            window = self._default_avg_window
        return np.atleast_1d(self._power_buffers.get_agg(window).squeeze())

    def avg_wind(self, window: int = None) -> List:
        if window is None:
            window = self._default_avg_window
        return self._wind_buffers.get_agg(window).squeeze()

    def last_powers(self, window: int = 0) -> np.ndarray:
        return np.atleast_1d(self._power_buffers.get_all(window).squeeze())

    def last_wind(self, window: int = 0) -> np.ndarray:
        return self._wind_buffers.get_all(window).squeeze()

    def get_measure(self, measure: str) -> np.ndarray:
        if measure == "freewind_measurements":
            return np.atleast_1d(self.last_wind().squeeze())
        return np.atleast_1d(
            self.current_measures[:, self.measure_map[measure]].squeeze()
        )

    def get_all_measures(self) -> Dict:
        df = pd.DataFrame(self.current_measures, columns=self.measure_names)
        # convert angles to degrees
        df[["yaw", "pitch"]] = np.degrees(df[["yaw", "pitch"]])
        return df

    def _wait_for_sim_output(self):
        size_buffer = self.num_turbines * self._num_measures
        measures = np.zeros(size_buffer, dtype=np.double)
        self._comm.Recv(
            measures, source=self._target_process_rank, tag=self.MEASURES_TAG
        )
        self._comm.Barrier()
        measures = measures.reshape((self.num_turbines, self._num_measures))
        # print(f"Received measures matrix from simulator: {measures}")

        # format wind directions - keep wind direction positive
        directions = measures[:, self.measure_map["wind_direction"]].flatten()
        directions = (np.degrees(directions) - 90) % 360
        if getattr(self, "_active_direction_deg", 270.) != 270.:
            directions = (directions + self._active_direction_deg - 270.) % 360
        measures[:, self.measure_map["wind_direction"]] = directions

        # retrieve wind speeds and power outputs
        speeds = measures[:, self.measure_map["wind_speed"]].flatten()
        powers = measures[:, self.measure_map["power"]].flatten()

        # get upstream point = point of maximum speed
        upstream_point = np.argmax(speeds)
        wspeed = speeds[upstream_point]
        wdir = directions[upstream_point]
        # wdir = np.degrees(directions[upstream_point])
        # wdir = wdir - 90
        # Keep wind direction positive
        # if wdir < 0:
        #     wdir = wdir + 360
        self.current_measures = measures
        if isinstance(self, FastFarmInterface):
            self._sample_wind_conditions(speeds, directions)
        return powers.astype(np.float32), np.array([wspeed, wdir], dtype=np.float32)


# The solver uses aligned +X inflow. Episode direction rotates the flat layout;
# public positions remain in the original east/north/up scene frame.
# Yaw commands/feedback remain OpenFAST angles in the wind-aligned solver frame.
# The world yaw for display adds 270 - episode_direction; turbulent fluctuations
# retain the established DISCON direction conversion with an episode offset.
WIND_COORDINATES = {
    "frame": "FAST.Farm global Cartesian; metres; +X downstream, +Y transverse, +Z up",
    "layout_transform": "identity",
    "wind_vector_transform": "identity",
    "propagation_dir_deg": 0.0,
    "vertical_flow_angle_deg": 0.0,
    "aligned_public_wind_direction_deg": 270.0,
    "nacelle_yaw": "OpenFAST yaw in the wind-aligned solver frame; degrees about +Z; 0 aligned with +X",
    "yaw_command_to_solver": "radians(command_deg); no bearing offset",
    "wind_direction_from_solver": "(degrees(yaw_error_rad + nacelle_yaw_rad) - 90) % 360",
    "rotation_supported": True,
    "direction_change": "episode boundary only; flat terrain",
}


class WindRequestError(ValueError):
    """A rejected request with a serializable audit record; no solver is started."""

    def __init__(self, record):
        self.record = copy.deepcopy(record)
        reasons = [f"{key}: {value['reason']}" for key, value in record["application"].items()
                   if value["status"] == "not_applied"]
        super().__init__("风况请求未应用 (not_applied): " + "; ".join(reasons))


def _wind_json(value):
    """Keep invalid requests explicit while writing strict JSON (no NaN literals)."""
    if isinstance(value, dict):
        return {str(k): _wind_json(v) for k, v in value.items()}
    if isinstance(value, np.ndarray):
        return _wind_json(value.tolist())
    if isinstance(value, (list, tuple)):
        return [_wind_json(v) for v in value]
    if isinstance(value, np.generic):
        return _wind_json(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return str(value)
    if isinstance(value, Path):
        return str(value)
    return value


def _wind_file_identity(path):
    path = Path(path).resolve()
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return {"path": str(path), "sha256": digest.hexdigest(), "size_bytes": path.stat().st_size}


class _WindMoments:
    """Temporal population moments of one scalar at one sampling location."""

    def __init__(self):
        self.count = self.invalid = 0
        self.mean = self.m2 = 0.0
        self.low = self.high = None

    def add(self, value):
        value = float(value)
        if not np.isfinite(value):
            self.invalid += 1
            return
        self.count += 1
        delta = value - self.mean
        self.mean += delta / self.count
        self.m2 += delta * (value - self.mean)
        self.low = value if self.low is None else min(self.low, value)
        self.high = value if self.high is None else max(self.high, value)

    def report(self):
        std = float(np.sqrt(max(0., self.m2 / self.count))) if self.count else None
        return {"count": self.count, "invalid_count": self.invalid,
                "mean_mps": self.mean if self.count else None, "std_mps": std,
                "min_mps": self.low, "max_mps": self.high, "std_ddof": 0,
                "ti_percent": 100 * std / self.mean if self.count >= 2 and self.mean > 0 else None}


def _bts_wind_statistics(path, hub_height):
    """Temporal streamwise statistics at each y, linearly interpolated to hub height.

    These are input-file statistics over the entire BTS duration, not runtime
    samples. TI is computed per point; spatial shear is not pooled into variance.
    A BTS alone does not identify the background or a superposed gust component.
    """
    from openfast_toolbox.io import TurbSimFile

    ts = TurbSimFile(str(path))
    z, y, times = (np.asarray(ts[key], dtype=float) for key in ("z", "y", "t"))
    u = np.asarray(ts["u"][0], dtype=float)
    if (u.shape != (len(times), len(y), len(z)) or len(z) < 1 or len(times) < 1 or len(y) < 1
            or not np.isfinite(z).all() or not np.isfinite(times).all()
            or not np.isfinite(y).all() or np.any(np.diff(z) <= 0)
            or np.any(np.diff(times) <= 0) or not z[0] <= hub_height <= z[-1]):
        raise ValueError("Invalid BTS grid/time axis or hub height outside its vertical extent")
    hi = min(int(np.searchsorted(z, hub_height)), len(z) - 1)
    lo = max(0, hi - 1)
    weight = (hub_height - z[lo]) / (z[hi] - z[lo]) if hi != lo else 0.
    layer = u[:, :, lo] * (1. - weight) + u[:, :, hi] * weight
    points = []
    for j, lateral in enumerate(y):
        moments = _WindMoments()
        for value in layer[:, j]:
            moments.add(value)
        points.append({"y_m": float(lateral), "z_m": float(hub_height), **moments.report()})
    means = [p["mean_mps"] for p in points if p["count"] and not p["invalid_count"]]
    return {"status": "available", "source": "BTS input file; streamwise u, not speed magnitude",
            "window_s": [float(times[0]), float(times[-1])],
            "sample_interval_s": float(times[1] - times[0]) if len(times) > 1 else None,
            "hub_height_m": float(hub_height), "height_interpolation": "linear for every time sample",
            "per_lateral_point": points,
            "mean_streamwise_speed_mps": float(np.mean(means)) if len(means) == len(points) and means else None,
            "ti_definition": "100 * temporal population std(u) / mean(u), separately at each y; no spatial pooling"}


WINDOWS_FASTFARM_DEFAULT = "simulators/fastfarm/bin/FAST.Farm_x64_OMP_2023.exe"


def default_fastfarm_executable(system_type, environ=os.environ, python_executable=sys.executable,
                                which=shutil.which, isfile=os.path.isfile):
    """Return the first existing FAST.Farm executable for this platform.

    ``WFCRL_FASTFARM_EXECUTABLE`` takes precedence on every platform. Conda
    environments expose the binary beside Python, which stays reliable when
    mpiexec launches an absolute Python path without the caller's PATH. Never
    pass a placeholder name to MPI.Spawn, which reports an opaque MPI_ERR_UNKNOWN.
    Windows keeps the working-directory-relative release location as its
    fallback, so a missing executable is still reported against that path.
    """
    names = (["FAST.Farm_x64_OMP_2023.exe", "FAST.Farm_x64_OMP.exe", "FAST.Farm_x64.exe", "FAST.Farm.exe"]
             if system_type == "windows" else ["FAST.Farm", "FAST.Farm_x64_OMP_2023"])
    folder = os.path.dirname(python_executable)
    candidates = [environ.get("WFCRL_FASTFARM_EXECUTABLE")]
    candidates += [os.path.join(folder, name) for name in names]
    if system_type == "windows":
        candidates += [WINDOWS_FASTFARM_DEFAULT, os.path.join(folder, "Library", "bin", names[-1])]
    else:
        candidates.append("simulators/fastfarm/bin/FAST.Farm")
    candidates += [which(name) for name in names]
    found = next((p for p in candidates if p and isfile(p)), None)
    return found or (WINDOWS_FASTFARM_DEFAULT if system_type == "windows" else None)


class FastFarmInterface(MPI_Interface):
    system_type = platform.system().lower()
    default_exe_path = default_fastfarm_executable(system_type)
    # `wind_measurements` is not read from the simulator
    # but computed by the interface
    measure_map = {
        "wind_speed": 0,
        "power": 1,
        "wind_direction": 2,
        "yaw": 3,
        "pitch": 4,
        "torque": 5,
        "load": [6, 7, 8, 9, 10, 11],
        "freewind_measurements": None,
    }

    def __init__(
        self,
        num_turbines: int,
        fstf_file: bool,
        buffer_size: int = 50_000,
        log_file: str = None,
        max_iter: int = int(1e4),
        fast_farm_executable: str = default_exe_path,
        default_avg_window: int = 1,
    ):
        self._path_to_fastfarm_exe = fast_farm_executable
        self._simul_file = fstf_file
        self._inflow_file = get_inflow_file_path(fstf_file)
        self._num_resets = 0
        self._live_wind_enabled = False
        self._live_wind = None
        self._direction_state = None
        self._default_direction = 270.
        if Path(fstf_file).with_suffix(".direction.json").exists():
            self._direction_state = direction_state(fstf_file, FASTInputFile(fstf_file))
            self._default_direction = self._direction_state["transform"]["direction_deg"]
        self._active_direction_deg = self._default_direction

        super().__init__(
            default_avg_window=default_avg_window,
            buffer_size=buffer_size,
            num_turbines=num_turbines,
            log_file=log_file,
            measure_map=self.measure_map,
            comm=None,
            target_process_rank=0,
            max_iter=max_iter,
        )

    @classmethod
    def from_file(
        cls,
        fstf_file,
        fast_farm_executable: str = default_exe_path,
        buffer_size: int = 50_000,
        log_file: str = None,
        default_avg_window: int = 1,
    ):
        print(f"Simulation will be started from fstf file {fstf_file}")
        num_turbines, max_iter = read_simul_info(fstf_file)
        print(f"Creating new DLLs for simulation {fstf_file}")
        create_dll(fstf_file)

        return cls(
            num_turbines=num_turbines,
            fstf_file=fstf_file,
            default_avg_window=default_avg_window,
            buffer_size=buffer_size,
            log_file=log_file,
            max_iter=max_iter,
            fast_farm_executable=fast_farm_executable,
        )

    @classmethod
    def from_case(
        cls,
        case: "FarmCase",
        fast_farm_executable: str = default_exe_path,
        buffer_size: int = 50_000,
        log_file: str = None,
        output_dir: str = None,
    ):
        if output_dir is None:
            name = f"{case.simulator}__{case.t_init + case.max_iter * case.dt}s"
            uniq = f"{time.time()}_{os.getpid()}_{random.SystemRandom().randint(0, 1_000_000)}"
            name += f"__{case.num_turbines}T_{uniq}"
            output_dir = f"__simul__/fastfarm/{name}/"

        parameters = case.dict()
        fstf_file = create_ff_case(parameters, output_dir=output_dir)
        interface = cls(
            num_turbines=case.num_turbines,
            fstf_file=fstf_file,
            default_avg_window=case.avg_window,
            buffer_size=buffer_size,
            log_file=log_file,
            max_iter=case.max_iter,
            fast_farm_executable=fast_farm_executable,
        )
        if 'live_wind_bearing' in parameters:
            interface.enable_live_wind(parameters['live_wind_bearing'])
        return interface

    def set_wind_request_context(self, requested, *, record_dir=None, background_bts=None,
                                 bts_role="unspecified", hub_height=90.0, episode_duration_s=None):
        """Capture caller intent before the environment samples default conditions.

        ``bts_role`` declares the selected file as ``background``,
        ``gust_superposed`` or ``unspecified``; it does not generate/change wind.
        ``background_bts`` is optional evidence, never a solver input override.
        Unsupported physical parameters belong in ``requested`` and are rejected.
        """
        self._wind_request_context = dict(requested=copy.deepcopy(requested), record_dir=record_dir,
                                          background_bts=background_bts, bts_role=bts_role,
                                          hub_height=hub_height, episode_duration_s=episode_duration_s)

    def _save_wind_record(self):
        target = Path(self.wind_record["record_path"])
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=target.parent,
                                             prefix=".wind-", suffix=".tmp", delete=False) as stream:
                temporary = Path(stream.name)
                json.dump(_wind_json(self.wind_record), stream, ensure_ascii=False, allow_nan=False, indent=2)
                stream.write("\n")
            os.replace(temporary, target)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)

    def _inspect_wind_inputs(self, simul_file=None):
        path = Path(simul_file or self._simul_file).resolve()
        farm = FASTInputFile(str(path))
        self._inflow_file = get_inflow_file_path(path)
        inflow = FASTInputFile(str(self._inflow_file))
        settings = {key: inflow[key] for key in ("WindType", "PropagationDir", "VFlowAng")}
        if int(settings["WindType"]) == 1:
            settings.update({key: inflow[key] for key in ("HWindSpeed", "RefHt", "PLExp")})
        result = {"farm_file": _wind_file_identity(path),
                  "inflow_file": _wind_file_identity(self._inflow_file),
                  "settings": _wind_json(settings),
                  "farm_settings": {key: _wind_json(farm[key]) for key in
                                    ("Mod_AmbWind", "DT_Low", "DT_High", "TMax")},
                  "turbines": [], "wind_file": None,
                  "identity_scope": "farm, InflowWind, BTS, turbine primary and ElastoDyn coordinate files"}
        for index, row in enumerate(farm["WindTurbines"]):
            turbine_path = (path.parent / str(row[3]).strip('"')).resolve()
            turbine = FASTInputFile(str(turbine_path))
            ed_path = (turbine_path.parent / turbine["EDFile"].strip('"')).resolve()
            ed = FASTInputFile(str(ed_path))
            result["turbines"].append({"id": f"T{index + 1}", "position_m": [float(v) for v in row[:3]],
                                       "primary_file": _wind_file_identity(turbine_path),
                                       "elastodyn_file": _wind_file_identity(ed_path),
                                       "initial_nacelle_yaw_deg": float(ed["NacYaw"])})
        if int(settings["WindType"]) == 3:
            reference = inflow["FileName_BTS"].strip('"')
            result["wind_file"] = _wind_file_identity(Path(self._inflow_file).parent / reference)
        return result

    def _prepare_wind_record(self, wind_speed, wind_direction, parameters):
        context = self.__dict__.pop("_wind_request_context", {})
        requested = context.get("requested", {"wind_speed": wind_speed, "wind_direction": wind_direction})
        requested = dict(requested, **parameters)
        record_id = uuid.uuid4().hex
        directory = context.get("record_dir") or Path(self._simul_file).resolve().parent / "wind_conditions"
        unavailable = lambda reason: {"status": "unavailable", "reason": reason}
        self.wind_record = {
            "schema": "fastfarm-wind-conditions.v1", "record_id": record_id,
            "record_path": str(Path(directory).resolve() / f"{record_id}.json"),
            "status": "preparing", "requested": _wind_json(requested),
            "environment_reset": _wind_json({"wind_speed": wind_speed, "wind_direction": wind_direction}),
            "application": {}, "loaded_inputs": None, "coordinates": copy.deepcopy(WIND_COORDINATES),
            "provenance_request": _wind_json({"bts_role": context.get("bts_role", "unspecified"),
                                               "background_bts": context.get("background_bts"),
                                               "bts_statistics_height_m": context.get("hub_height", 90.)}),
            "verification": {
                "input_application": "pending",
                "runtime_vs_requested": "unavailable: no independent ambient probe; hub speeds cannot verify requested free inflow",
                "convergence": "not assessed; input/control/output time steps are distinct",
            },
            "statistics": {
                "background_turbulence": unavailable("No separately identified background BTS"),
                "gust_superposed": unavailable("No identified gust-superposed BTS; cannot separate a BTS by inference"),
                "farm_inflow": unavailable("MPI reports turbine hub speeds, not an independent ambient field probe"),
                "downstream_wake_affected": unavailable("No runtime samples"),
            },
            "sampling": {"source": "DISCON hub wind speed and direction at every received MPI exchange",
                         "window": "all received exchanges, including initialization/warmup and shutdown drain",
                         "time_origin": "first received sample; absolute solver timestamps are not transmitted",
                         "sample_count": 0, "control_start_sample_index": None},
        }
        record = self.wind_record
        application = record["application"]

        def reject(key, reason):
            application[key] = {"status": "not_applied", "reason": reason}

        try:
            loaded = self._inspect_wind_inputs()
            record["loaded_inputs"] = loaded
            settings = loaded["settings"]
            wind_type = int(settings["WindType"])
            live = getattr(self, '_live_wind_enabled', False)
            if int(loaded['farm_settings']['Mod_AmbWind']) != 2 and not (live and self._live_wind is not None
                    and int(loaded['farm_settings']['Mod_AmbWind']) == 1):
                reject("Mod_AmbWind", "Only mode 2 input provenance is supported; mode 3 synchronization is unverified")
            if wind_type not in (1, 3):
                reject("WindType", "Only steady wind (1) and a selected BTS (3) are supported")
            if float(settings["PropagationDir"]) != 0. or float(settings["VFlowAng"]) != 0.:
                reject("coordinates", "Only PropagationDir=0 and VFlowAng=0; direction uses layout rotation")
            for key in requested:
                if key not in {"wind_speed", "wind_direction", "wind_time_series"}:
                    reject(key, "Unsupported physical parameter; no input generation or mutation is implemented")
            self._pending_direction = None
            self._pending_marine = None
            try:
                directions = [normalize_direction(value) for value in
                              (requested.get("wind_direction"), wind_direction) if value is not None]
                if len(directions) == 2 and abs((directions[0]-directions[1]+180.) % 360.-180.) > 1e-8:
                    raise ValueError("Caller direction does not match the direction forwarded by the environment")
                if requested.get("wind_direction") is not None and wind_direction is None:
                    raise ValueError("Caller direction was not forwarded by the environment")
                target = directions[-1] if directions else getattr(self, '_live_default_bearing', self._default_direction)
                if not live and (target != 270. or self._active_direction_deg != 270.):
                    if target != self._active_direction_deg:
                        from .fastfarm_substructure import wave_rotation_inputs
                        self._pending_marine = wave_rotation_inputs(self._simul_file)
                    self._pending_direction = prepare_direction(
                        self._simul_file, target, speed=wind_speed, state=self._direction_state,
                        preserve_origin=True if self._pending_marine else None)
                    transform = self._pending_direction[1]["transform"]
                    record["coordinates"].update(
                        layout_transform="rotation_and_translation" if target != 270. else "identity",
                        wind_vector_transform="solver_to_world_rotation" if target != 270. else "identity",
                        transform=copy.deepcopy(transform))
                application["wind_direction"] = {
                    "status": "pending" if self._pending_direction else (
                        "MATCHES_FIXED_COORDINATES" if directions else "input_file"),
                    "value": target,
                    "source": "reset_request" if directions else "case_direction",
                    "reason": "Flat-layout rotation; BTS local fluctuations retained" if target != 270. else
                              "Matches the fixed aligned coordinate convention; no rotation is performed; "
                              "not a prescribed turbulent direction"}
                if live:
                    application['wind_direction'] = dict(status='pending', value=target, source='live VTK fixed-site field')
            except (OSError, KeyError, TypeError, ValueError) as exc:
                reject("wind_direction", str(exc))
            if wind_speed is not None:
                if (isinstance(wind_speed, (bool, np.bool_)) or not isinstance(wind_speed, Real)
                        or not np.isfinite(wind_speed) or wind_speed <= 0):
                    reject("wind_speed", "Expected a finite positive scalar speed in m/s")
                elif wind_type != 1:
                    reject("wind_speed", "BTS determines wind; changing HWindSpeed cannot override its velocity samples")
                else:
                    application["wind_speed"] = {"status": "pending", "value": float(wind_speed)}
            else:
                application["wind_speed"] = {"status": "bts_determined" if wind_type == 3 else "input_file"}
            caller_speed = requested.get("wind_speed")
            if caller_speed is not None and (isinstance(caller_speed, (bool, np.bool_)) or caller_speed != wind_speed):
                reject("wind_speed", "Caller speed does not match the speed forwarded by the environment")
            selected = requested.get("wind_time_series")
            if selected is not None:
                try:
                    from wfrl.inflow import resolve_bts
                except ImportError:
                    resolve_bts = None
                if resolve_bts is not None:
                    original = Path(resolve_bts(selected))
                else:
                    original = Path(selected)
                    if not original.is_absolute():
                        original = Path(__file__).parent / "simulators/fastfarm/inputs/template/FarmInputs" / original
                selected_identity = _wind_file_identity(original)
                record["selected_wind_file"] = selected_identity
                if wind_type != 3 or selected_identity["sha256"] != loaded["wind_file"]["sha256"]:
                    reject("wind_time_series", "Selected BTS content does not match the resolved solver input")
                else:
                    application["wind_time_series"] = {"status": "bts_determined", "reason": "Selected and loaded BTS hashes match"}
            if any(not np.isfinite(t["position_m"]).all() or not np.isfinite(t["initial_nacelle_yaw_deg"])
                   for t in loaded["turbines"]):
                reject("layout", "Turbine positions and initial nacelle yaw must be finite")
            if len(loaded["turbines"]) != self.num_turbines or not loaded["turbines"]:
                reject("layout", "Input turbine count does not match the interface")
            for key in ("DT_Low", "DT_High", "TMax"):
                value = float(loaded["farm_settings"][key])
                if not np.isfinite(value) or value <= 0:
                    reject(key, "Expected a finite positive value in the farm input")
            role = context.get("bts_role", "unspecified")
            if role not in {"background", "gust_superposed", "unspecified"}:
                reject("bts_role", "Expected background, gust_superposed or unspecified")
            if wind_type != 3 and (role != "unspecified" or context.get("background_bts") is not None):
                reject("bts_role", "BTS evidence cannot describe a steady-wind input")
            duration = context.get("episode_duration_s")
            if duration is not None and (isinstance(duration, (bool, np.bool_)) or not isinstance(duration, Real)
                                         or not np.isfinite(duration) or duration <= 0):
                reject("episode_duration_s", "Expected a finite positive episode duration in seconds")
        except (OSError, KeyError, TypeError, ValueError) as exc:
            reject("loaded_inputs", str(exc))
        if any(value["status"] == "not_applied" for value in application.values()):
            for value in application.values():
                if value["status"] == "pending":
                    value.update(status="not_applied", reason="Request rejected atomically; inputs were not modified")
            record["status"] = "rejected"
            self._save_wind_record()
            raise WindRequestError(record)
        record["status"] = "validated"
        self._save_wind_record()
        return context

    def _load_wind_statistics(self, context):
        record = self.wind_record
        loaded = record["loaded_inputs"]
        stats = record["statistics"]
        if int(loaded["settings"]["WindType"]) != 3:
            stats["background_turbulence"] = {"status": "not_applicable", "reason": "Steady analytic wind input"}
            stats["gust_superposed"] = {"status": "not_applicable", "reason": "Steady analytic wind input"}
            record["verification"]["bts_duration"] = {"status": "not_applicable", "reason": "Steady analytic wind input"}
            return
        height = float(context.get("hub_height", 90.))
        stats["loaded_bts"] = _bts_wind_statistics(loaded["wind_file"]["path"], height)
        start, end = stats["loaded_bts"]["window_s"]
        span = end - start
        need = context.get("episode_duration_s")
        duration_basis = "driver max_steps * dt"
        if need is None:
            need = loaded["farm_settings"]["TMax"]
            duration_basis = "FAST.Farm TMax"
        need = float(need)
        if not np.isfinite(need) or need <= 0:
            raise ValueError("Episode duration must be finite and positive")
        exceeds = need > span
        warning = (f"[fastfarm-driver] 警告：回合需 {need:.0f}s 风场 > 盒子 "
                   f"{span:.0f}s，超出部分由 InflowWind 处理"
                   "（周期回绕或报错），长训练需重新生成 .bts") if exceeds else None
        record["verification"]["bts_duration"] = {
            "status": "exceeds_bts_duration" if exceeds else "within_bts_duration",
            "episode_duration_s": need, "duration_basis": duration_basis,
            "bts_duration_s": span, "exceeds_bts_duration": exceeds, "warning": warning,
        }
        if warning is not None:
            print(warning, flush=True)
        role = context.get("bts_role", "unspecified")
        record["bts_role"] = {"value": role, "source": "caller declaration; not inferred from file name or TI"}
        if role == "background":
            stats["background_turbulence"] = copy.deepcopy(stats["loaded_bts"])
            stats["background_turbulence"]["file"] = loaded["wind_file"]
            stats["gust_superposed"] = {"status": "not_applicable", "reason": "Caller identifies loaded BTS as background only"}
        elif role == "gust_superposed":
            stats["gust_superposed"] = copy.deepcopy(stats["loaded_bts"])
            stats["gust_superposed"]["file"] = loaded["wind_file"]
        if context.get("background_bts") is not None:
            if role != "gust_superposed":
                raise ValueError("Separate background evidence requires bts_role='gust_superposed'")
            identity = _wind_file_identity(context["background_bts"])
            stats["background_turbulence"] = _bts_wind_statistics(identity["path"], height)
            stats["background_turbulence"]["file"] = identity
            stats["background_turbulence"]["usage"] = "comparison evidence only; not loaded by solver"

    def _sample_wind_conditions(self, speeds, directions):
        if not hasattr(self, "wind_record") or self.wind_record["status"] != "running":
            return
        record = self.wind_record
        sampling = record["sampling"]
        sampling["sample_count"] += 1
        sampling["nominal_elapsed_s"] = (sampling["sample_count"] - 1) * float(record["loaded_inputs"]["farm_settings"]["DT_Low"])
        turbines = record["loaded_inputs"]["turbines"]
        reports = {}
        for index, turbine in enumerate(turbines):
            self._wind_moments[index].add(speeds[index])
            direction = float(directions[index])
            if np.isfinite(direction):
                self._wind_directions[index] += [np.sin(np.radians(direction)), np.cos(np.radians(direction)), 1.]
            sine, cosine, count = self._wind_directions[index]
            mean_direction = float(np.degrees(np.arctan2(sine, cosine)) % 360)
            if np.isclose(mean_direction, 360., rtol=0., atol=1e-10):
                mean_direction = 0.
            resultant = float(np.hypot(sine, cosine) / count) if count else None
            reports[turbine["id"]] = {
                "turbine_base_position_m": turbine["position_m"], **self._wind_moments[index].report(),
                "direction_mean_deg": mean_direction if count and resultant > 1e-12 else None,
                "direction_resultant": resultant, "direction_count": int(count),
                "direction_invalid_count": sampling["sample_count"] - int(count),
            }
        record["statistics"]["turbine_hub"] = {"status": "sampled", "per_turbine": reports,
            "quantity": "DISCON hub speed; not background longitudinal u or a rotor-area average",
            "ti_definition": "100 * temporal population std(hub speed) / mean(hub speed); includes wakes/transients"}
        if 'live_wind' in record:
            index = sampling['sample_count']
            record['application']['wind_direction'].update(value=self._live_wind.headings[index],
                    effective_native_time_s=index*self._live_wind.dt)
            record['statistics']['downstream_wake_affected'] = dict(status='unavailable',
                reason='A changing bearing requires time-dependent wake attribution; turbine hub samples are retained')
            self._save_wind_record()
            return
        first_x = min(t["position_m"][0] for t in turbines)
        downstream = {t["id"]: reports[t["id"]] for t in turbines if t["position_m"][0] > first_x}
        record["statistics"]["downstream_wake_affected"] = {
            "status": "sampled" if downstream else "not_applicable", "per_turbine": downstream,
            "selection": "solver x > minimum solver turbine x; potential wake exposure, not an isolated wake deficit",
            "ti_definition": "hub-speed temporal TI includes turbulence, gusts, wakes and transients"}
        self._save_wind_record()

    def _finalize_mpi_comm(self):
        super()._finalize_mpi_comm()
        restore = getattr(self, '_live_base_restore', None)
        if restore is not None:
            path, content = restore
            try:
                if path.read_bytes() != content:
                    path.write_bytes(content)
                self._live_base_restore = None
            except OSError as exc:
                print(f"Could not restore live wind base input {path}: {exc}", flush=True)
        if hasattr(self, "wind_record") and self.wind_record["status"] == "running":
            self.wind_record["status"] = "completed"
            self._save_wind_record()

    def enable_live_wind(self, initial_bearing=None, *, keep_frames=False):
        """Use clocked VTK fields for a horizontal, steady-profile, fixed-site episode."""
        if getattr(self, 'wind_record', {}).get('status') == 'running':
            raise RuntimeError('Enable live wind before starting the episode')
        farm = FASTInputFile(str(self._simul_file))
        wind = FASTInputFile(str(self._inflow_file))
        if (int(farm['Mod_AmbWind']) != 2 or int(wind['WindType']) != 1
                or float(wind['VFlowAng']) != 0. or float(wind['PropagationDir']) != 0.):
            raise ValueError('Live wind requires an aligned horizontal steady input in a fixed site frame')
        primary = FASTInputFile(str(Path(self._simul_file).parent / farm['WindTurbines'][0, 3].strip('"')))
        if int(primary['CompHydro']) or int(primary['CompSub']):
            raise ValueError('Live wind requires an onshore case')
        self._live_default_bearing = normalize_direction(self._default_direction if initial_bearing is None else initial_bearing)
        from threading import RLock
        if type(keep_frames) is not bool:
            raise ValueError('keep_frames must be boolean')
        self._live_keep_frames = keep_frames
        self._live_wind_lock = RLock()
        self._live_wind_enabled = True

    def set_wind_direction(self, bearing, *, transition_s=0.):
        """Queue a site bearing at the next unpublished AWAE timestamp, between MPI exchanges."""
        if not getattr(self, '_live_wind', None):
            raise RuntimeError('A running live-wind episode is required')
        with self._live_wind_lock:
            if self.wind_record['status'] != 'running':
                raise RuntimeError('A running live-wind episode is required')
            receipt = self._live_wind.command(bearing, transition_s)
            receipt['after_exchange'] = self._num_iter
            self.wind_record['live_wind']['commands'].append(receipt.copy())
            self._save_wind_record()
            return receipt

    def update_command(self, yaw=None, pitch=None, torque=None):
        if getattr(self, '_live_wind', None) is not None:
            with self._live_wind_lock:
                # Only completed MPI exchanges advance the safe retirement boundary.
                self._live_wind.retire_consumed(self._num_iter)
                self._live_wind.publish(self._num_iter + 2)
                return super().update_command(yaw=yaw, pitch=pitch, torque=torque)
        return super().update_command(yaw=yaw, pitch=pitch, torque=torque)

    def mark_wind_control_start(self):
        """Record the warmup boundary without discarding its received samples."""
        self.wind_record["sampling"]["control_start_sample_index"] = self.wind_record["sampling"]["sample_count"]
        self._save_wind_record()

    def update_wind(self, wind_speed=None, wind_direction=None, *, transition_s=0.):
        """Forward direction-only requests to a live episode's ambient field."""
        if getattr(self, '_live_wind_enabled', False) and wind_speed is None and wind_direction is not None:
            return self.set_wind_direction(wind_direction, transition_s=transition_s)
        raise NotImplementedError("This mid-run wind change requires an episode reset or an enabled live direction source")

    def _resolve_fastfarm_executable(self):
        exe = self._path_to_fastfarm_exe
        if not exe:
            raise RuntimeError(
                "FAST.Farm 可执行文件未配置。当前系统没有仓库自带的原生 Unix 版本；"
                "请安装原生 FAST.Farm 后设置 WFCRL_FASTFARM_EXECUTABLE，"
                "或在 Windows + MS-MPI 环境运行。"
            )
        resolved = shutil.which(exe) if not os.path.isfile(exe) else exe
        if not resolved or not os.path.isfile(resolved):
            raise FileNotFoundError(
                f"FAST.Farm 可执行文件不存在: {exe!r}。"
                "请检查 WFCRL_FASTFARM_EXECUTABLE 或安装路径。"
            )
        if not os.access(resolved, os.X_OK):
            raise PermissionError(
                f"FAST.Farm 文件不可执行: {resolved}。请添加执行权限，"
                "或重新设置 WFCRL_FASTFARM_EXECUTABLE。"
            )
        if self.system_type != "windows" and str(resolved).lower().endswith(".exe"):
            raise RuntimeError(
                f"当前系统是 {self.system_type}，不能直接运行 Windows FAST.Farm 二进制: {resolved}. "
                "请提供原生 Unix 可执行文件，或改在 Windows + MS-MPI 运行。"
            )
        self._path_to_fastfarm_exe = os.path.abspath(resolved)

    def init(self, wind_speed: float = None, wind_direction: float = None, **wind_parameters):
        """Validate and persist wind intent before changing inputs or spawning MPI.

        Unsupported requests raise WindRequestError with ``record`` and a saved
        ``not_applied`` reason. Only WindType=1 accepts a positive wind_speed.
        WindType=3 uses the resolved BTS, never the inactive HWindSpeed value.
        """
        if getattr(self, '_live_wind_enabled', False) and getattr(self, 'wind_record', {}).get('status') == 'running':
            raise RuntimeError('Use set_wind_direction between exchanges in a running live-wind episode')
        if (getattr(self, "wind_record", {}).get("status") == "running"
                and normalize_direction(self._default_direction if wind_direction is None else wind_direction)
                    != self._active_direction_deg):
            raise RuntimeError("Cannot change wind direction during an episode; finish/close it before reset")
        context = self._prepare_wind_record(wind_speed, wind_direction, wind_parameters)
        record = self.wind_record
        try:
            self._resolve_fastfarm_executable()
        except (OSError, RuntimeError) as exc:
            record.update(status="failed", error=str(exc))
            for value in record["application"].values():
                if value["status"] == "pending":
                    value.update(status="not_applied", reason="Solver executable validation failed")
            self._save_wind_record()
            raise
        original_inflow = Path(self._inflow_file).read_bytes()
        farm_path = Path(self._simul_file)
        sidecar = farm_path.with_suffix(".direction.json")
        original_farm = farm_path.read_bytes()
        original_sidecar = sidecar.read_bytes() if sidecar.exists() else None
        original_state, original_direction = self._direction_state, self._active_direction_deg
        previous_live = getattr(self, '_live_wind', None)
        # A disconnected intercommunicator means no native solver still reads the previous VTK frames.
        previous_solver_detached = not getattr(self, '_comm', None)
        marine_backup = {}
        record = self.wind_record
        try:
            self._load_wind_statistics(context)
            if wind_speed is not None:
                write_inflow_info(self._inflow_file, float(wind_speed))
            if self._pending_direction is not None:
                direction_farm, direction_identity = self._pending_direction
                write_direction(farm_path, direction_farm, direction_identity)
                self._direction_state = direction_identity
                if self._pending_marine:
                    from .fastfarm_physics import configure_physics, write_physics_record
                    from .fastfarm_substructure import solver_wave_direction, write_wave_fields
                    physics, sea, hydros = self._pending_marine
                    marine_backup = {p: p.read_bytes() for p in [*hydros, farm_path.with_suffix('.physics.json')]}
                    wave_angle = solver_wave_direction(sea['direction_deg'], direction_identity['transform']['rotation_deg'])
                    for hydro in hydros:
                        write_wave_fields(hydro, {'WaveDir': wave_angle})
                    write_physics_record(farm_path, configure_physics(farm_path, physics, substructure=sea))
            target = record["application"]["wind_direction"]["value"]
            if getattr(self, '_live_wind_enabled', False):
                from .fastfarm_live_wind import LiveWind
                farm = FASTInputFile(str(farm_path))
                wind = FASTInputFile(str(self._inflow_file))
                self._live_wind = LiveWind(farm_path, farm, wind, wind['HWindSpeed'], target,
                                           self._default_direction, keep_frames=self._live_keep_frames)
                farm['Mod_AmbWind'] = 1
                farm['ChkWndFiles'] = False
                farm['WindFilePath'] = '"' + self._live_wind.directory.name + '"'
                farm['DT_Low-VTK'], farm['DT_High-VTK'] = self._live_wind.dt, self._live_wind.high_dt
                farm.write(str(farm_path))
                record['live_wind'] = self._live_wind.describe()
                record['live_wind']['commands'] = []
                record['coordinates']['frame'] = 'Fixed episode Cartesian; world axes east, north, up'
                if self._direction_state is not None:
                    record['coordinates'].update(layout_transform='fixed_episode', wind_vector_transform='solver_to_world_rotation',
                                                 transform=copy.deepcopy(self._direction_state['transform']))
                record['application']['wind_direction']['status'] = 'applied'
            self._active_direction_deg = self._default_direction if getattr(self, '_live_wind_enabled', False) else target
            simul_file = reset_simul_file(self._simul_file, self._num_resets)
            if self._direction_state is not None and simul_file != self._simul_file:
                shutil.copy2(sidecar, Path(simul_file).with_suffix(".direction.json"))
            loaded = self._inspect_wind_inputs(simul_file)
            if loaded["wind_file"] != record["loaded_inputs"]["wind_file"]:
                raise ValueError("Wind file identity changed during preparation")
            if wind_speed is not None and float(loaded["settings"]["HWindSpeed"]) != float(wind_speed):
                raise ValueError("HWindSpeed readback does not match requested speed")
            record["loaded_inputs"] = loaded
            if self._pending_direction is not None:
                expected = self._direction_state["transform"]["solver_positions_m"]
                actual = [t["position_m"] for t in loaded["turbines"]]
                if not np.allclose(actual, expected, atol=1e-3, rtol=0):
                    raise ValueError("Rotated layout readback does not match requested direction")
                record["application"]["wind_direction"]["status"] = "applied"
                record["loaded_inputs"]["direction_identity"] = _wind_file_identity(sidecar)
            if wind_speed is not None:
                record["application"]["wind_speed"]["status"] = "applied"
            if getattr(self, '_live_wind_enabled', False):
                if (int(loaded['farm_settings']['Mod_AmbWind']) != 1 or
                        FASTInputFile(str(simul_file))['WindFilePath'].strip('"') != self._live_wind.directory.name):
                    raise ValueError('Live VTK source readback differs from the prepared episode')
                record['verification']['input_application'] = 'fixed-site VTK source and clocks read back'
            else:
                record['verification']['input_application'] = 'read_back; selected BTS hash checked when supplied'
            record["status"] = "prepared"
            self._save_wind_record()
        except (OSError, KeyError, TypeError, ValueError) as exc:
            farm_path.write_bytes(original_farm)
            for path, content in marine_backup.items():
                path.write_bytes(content)
            if original_sidecar is None:
                sidecar.unlink(missing_ok=True)
            else:
                sidecar.write_bytes(original_sidecar)
            self._direction_state, self._active_direction_deg = original_state, original_direction
            if getattr(self, '_live_wind', None) is not previous_live:
                shutil.rmtree(self._live_wind.directory)
                self._live_wind = previous_live
            if Path(self._inflow_file).read_bytes() != original_inflow:
                Path(self._inflow_file).write_bytes(original_inflow)
            record["application"]["loaded_inputs"] = {"status": "not_applied", "reason": str(exc)}
            for value in record["application"].values():
                if value["status"] == "pending":
                    value.update(status="not_applied", reason="Input application/readback could not be verified")
            record["status"] = "rejected"
            self._save_wind_record()
            raise WindRequestError(record) from exc
        if getattr(self, '_live_wind', None) is not previous_live:
            # The base case keeps its mode-2 inputs once the native run has finished reading them.
            self._live_base_restore = (farm_path, original_farm)
            if previous_live is not None and previous_solver_detached and not previous_live.keep_frames:
                try:
                    shutil.rmtree(previous_live.directory)
                except FileNotFoundError:
                    pass
                except OSError as exc:
                    print(f"Could not remove previous live wind frames {previous_live.directory}: {exc}", flush=True)
        self._wind_moments = [_WindMoments() for _ in range(self.num_turbines)]
        self._wind_directions = np.zeros((self.num_turbines, 3))
        print("Spawning process", self._path_to_fastfarm_exe, simul_file)
        try:
            if getattr(self, '_live_wind_enabled', False):
                # The v3.5.3 ASCII VTK reader shares Fortran unit allocation across turbine threads.
                info = MPI.Info.Create()
                try:
                    info.Set('env', 'OMP_NUM_THREADS=1')
                    spawn_comm = MPI.COMM_SELF.Spawn(self._path_to_fastfarm_exe, args=[simul_file],
                                                     maxprocs=1, info=info)
                finally:
                    info.Free()
            else:
                spawn_comm = MPI.COMM_SELF.Spawn(self._path_to_fastfarm_exe, args=[simul_file], maxprocs=1)
            self.set_comm(spawn_comm)
            self._num_resets += 1
            super().init()
        except Exception as exc:
            record.update(status="failed", error=str(exc))
            self._save_wind_record()
            raise
        record["status"] = "running"
        record["loaded_inputs"]["verification"] = "resolved files submitted to MPI.Spawn; no solver file-hash acknowledgement"
        self._save_wind_record()
        return copy.deepcopy(record)



class FlorisInterface(BaseInterface):
    CONTROL_SET = ["yaw"]
    # `wind_measurements` handled separately

    DEFAULT_MEASURE_MAP = {
        "yaw": 0,
        "wind_speed": 1,
        "wind_direction": 2,
        "load": [3, 4, 5, 6],
        "freewind_measurements": None,
    }

    YAW_TAG = 1
    PITCH_TAG = 2
    TORQUE_TAG = 3
    COM_TAG = 0
    MEASURES_TAG = 4

    def __init__(
        self,
        num_turbines: int,
        simul_file: str,
        max_iter: int = int(1e4),
        log_file: str = None,
        wind_speed: float = None,
        wind_direction: float = None,
        wind_time_series: Union[str, np.ndarray] = None,
    ):
        """
        time_series: np.numpy array or path to csv file
                    first column: speed, second column: direction
        """
        super().__init__()

        self.num_turbines = num_turbines
        self.fi = tools.FlorisInterface(simul_file)
        self.measure_map = self.DEFAULT_MEASURE_MAP
        self._num_measures = sum(
            [
                len(indices) if isinstance(indices, list) else 1
                for indices in self.measure_map.values()
            ]
        )
        self._num_measures -= 1
        self.dt = 60
        self.max_iter = max_iter
        self._logging = False

        # Handle wind as speed / direction time series
        self.wind_time_series = wind_time_series
        self.wind_generator = self._make_wind_generator(
            wind_speed, wind_direction, wind_time_series
        )
        wind_speed, wind_direction = next(self.wind_generator)
        self.init(wind_speed, wind_direction)
        if log_file is not None:
            self._log_file = log_file
            self._logging = True

    def _make_wind_generator(
        self, wind_speed=None, wind_direction=None, time_series=None
    ):
        if time_series is None:

            def wind_generator():
                while True:
                    yield wind_speed, wind_direction

        else:
            if isinstance(time_series, str):
                time_series = pd.read_csv(time_series).values
            assert isinstance(time_series, np.ndarray)
            # start at a random point in the time series
            start = np.random.randint(0, time_series.shape[0])
            time_series = np.r_[time_series[start:], time_series[:start]]

            def wind_generator():
                for ts in time_series:
                    yield ts

        return wind_generator()

    @classmethod
    def from_case(
        cls,
        case: "FarmCase",
        log_file: str = None,
        output_dir: str = None,
    ):
        if output_dir is None:
            name = f"{case.simulator}__{case.t_init + case.max_iter * case.dt}s"
            # Add PID + random suffix so parallel workers (SubprocVecEnv) that spawn
            # at the same instant don't collide on identical time.time() dir names.
            uniq = f"{time.time()}_{os.getpid()}_{random.randint(0, 1_000_000)}"
            name += f"__{case.num_turbines}T_{uniq}"
            output_dir = f"__simul__/floris/{name}/"

        simul_file = create_floris_case(case.dict(), output_dir=output_dir)
        return cls(
            num_turbines=case.num_turbines,
            simul_file=simul_file,
            max_iter=case.max_iter,
            log_file=log_file,
            wind_speed=float(case.simul_params["speed"]),
            wind_direction=float(case.simul_params["direction"]),
            wind_time_series=case.simul_params["wind_time_series"],
        )

    @property
    def wind_speed(self):
        return self.fi.floris.flow_field.wind_speeds[0]

    @property
    def wind_dir(self):
        return self.fi.floris.flow_field.wind_directions[0]

    def update_command(
        self,
        yaw: np.ndarray = None,
    ):
        if yaw is not None:
            self._current_yaw_command[0, 0, :] = yaw.astype(np.double)
        self.update_wind(*next(self.wind_generator))
        self.fi.calculate_wake(yaw_angles=self._current_yaw_command)
        self.current_measures[
            :, self.measure_map["yaw"]
        ] = self.fi.floris.farm.yaw_angles
        wind_measures_indices = [
            self.measure_map["wind_speed"],
            self.measure_map["wind_direction"],
        ]
        self.current_measures[:, wind_measures_indices] = np.array(
            self.local_wind_measurements()
        ).T
        self.current_measures[:, self.measure_map["load"]] = (
            np.array(self.local_load_proxies()).T * 1e7
        )
        self._num_iter += 1
        if self._logging:
            with open(self._log_file, "a") as fp:
                fp.write(
                    f"Sent command YAW {self.get_yaw_command()} - "
                    f"***********Received Power: {self.avg_powers()}"
                    f" Wind : {self.avg_wind()}\n"
                )
        return self._num_iter == self.max_iter

    def init(self, wind_speed: float = None, wind_direction: float = None):
        if self.wind_time_series and wind_speed is not None:
            warnings.warn(
                f"Wind direction = {wind_speed} requested, but wind_time_series"
                "mode is activated. Request will be ignored."
            )
            wind_speed = None
        if self.wind_time_series and wind_direction is not None:
            warnings.warn(
                f"Wind direction = {wind_direction} requested, but wind_time_series"
                "mode is activated. Request will be ignored."
            )
            wind_direction = None
        self.wind_generator = self._make_wind_generator(
            wind_speed, wind_direction, self.wind_time_series
        )
        self.update_wind(*next(self.wind_generator))
        # self.fi.reinitialize(
        #     wind_speeds=[wind_speed] if wind_speed is not None else None,
        #     wind_directions=[wind_direction] if wind_direction is not None else None,
        # )
        self._num_iter = 0
        self._current_yaw_command = np.zeros((1, 1, self.num_turbines))
        self.current_measures = (
            np.zeros((self.num_turbines, self._num_measures)) * np.nan
        )

    def get_yaw_command(self):
        return self._current_yaw_command.copy().flatten()

    def avg_farm_power(self):
        powers = self.avg_powers()
        return powers.sum()

    def avg_powers(self) -> List:
        return self.fi.get_turbine_powers().flatten()

    def avg_wind(self) -> List:
        """returns average free-stream wind"""
        return np.array([self.wind_speed, self.wind_dir]).squeeze()

    def local_load_proxies(self) -> np.ndarray:
        """we use local turbulences and wind speed variations on the rotors
        as expressed by standard deviation as proxies for loads"""
        turbulences = self.fi.floris.flow_field.turbulence_intensity_field.squeeze()
        # wind speed variations along the 3 axes - standard deviation on rotor speed
        var_u = np.std(self.fi.floris.flow_field.u, (3, 4)).squeeze()
        var_v = np.std(self.fi.floris.flow_field.v, (3, 4)).squeeze()
        var_w = np.std(self.fi.floris.flow_field.w, (3, 4)).squeeze()
        return turbulences, var_u, var_v, var_w

    def local_wind_measurements(self) -> np.ndarray:
        # u (np.array): x-component of velocity.
        # v (np.array): y-component of velocity.
        # w (np.array): z-component of velocity.
        velocities = np.cbrt(np.mean(self.fi.floris.flow_field.u**3, axis=(3, 4)))
        directions = self.wind_dir - np.degrees(
            np.arctan2(self.fi.floris.flow_field.v, self.fi.floris.flow_field.u)
        )
        directions = np.mean(directions, axis=(3, 4))
        return velocities.squeeze(), directions.squeeze()

    def get_measure(self, measure: str) -> np.ndarray:
        if measure not in self.measure_map:
            return None
        if measure == "freewind_measurements":
            return self.avg_wind()
        return self.current_measures[:, self.measure_map[measure]]

    def get_parameters(self):
        pass

    def sample_parameters(self):
        pass

    def update_wind(self, wind_speed: float = None, wind_direction: float = None):
        wind_direction = wind_direction % 360
        if wind_speed != self.wind_speed or wind_direction != self.wind_dir:
            self.fi.reinitialize(
                wind_speeds=[wind_speed] if wind_speed is not None else None,
                wind_directions=[wind_direction]
                if wind_direction is not None
                else None,
            )
