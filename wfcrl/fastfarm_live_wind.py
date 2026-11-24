"""Clocked ambient velocity fields for a fixed, flat FAST.Farm site."""

from collections import deque
from numbers import Real
import math
import os
import shutil
import tempfile
from pathlib import Path

import numpy as np

from .fastfarm_direction import normalize_direction


class LiveWind:
    """Publish immutable VTK frames ahead of the native AWAE read position."""

    def __init__(self, farm_path, farm, inflow, speed, bearing, frame_bearing=270.0, *, keep_frames=False):
        if type(keep_frames) is not bool:
            raise ValueError('keep_frames must be boolean')
        self.keep_frames = keep_frames
        self.speed = float(speed)
        self.height = float(inflow['RefHt'])
        self.exponent = float(inflow['PLExp'])
        self.initial_bearing = normalize_direction(bearing)
        self.frame_bearing = normalize_direction(frame_bearing)
        if not (
            math.isfinite(self.speed)
            and self.speed > 0
            and self.height > 0
            and math.isfinite(self.height)
            and math.isfinite(self.exponent)
            and self.exponent >= 0
        ):
            raise ValueError(
                'Live wind requires positive finite speed, reference height and nonnegative shear'
            )
        self.dt = float(farm['DT_Low'])
        self.high_dt = float(farm['DT_High'])
        duration = float(farm['TMax'])
        if not all(math.isfinite(value) and value > 0 for value in (self.dt, self.high_dt, duration)):
            raise ValueError('Live VTK input requires positive finite high, low and episode clocks')
        self.ratio = round(self.dt / self.high_dt)
        self.end = round(duration / self.dt)
        if (
            self.ratio < 1
            or not math.isclose(self.ratio * self.high_dt, self.dt)
            or not math.isclose(self.end * self.dt, duration)
        ):
            raise ValueError('Live VTK input requires aligned high, low and episode clocks')
        rows = farm['WindTurbines']
        points = np.asarray(rows[:, :3], dtype=float)
        if not np.isfinite(points).all() or np.any(points[:, 2] != 0.0):
            raise ValueError('Live wind requires a finite flat layout')
        self.grids = {}
        dims = tuple(int(farm[f'N{axis}_High']) for axis in 'XYZ')
        for index, row in enumerate(rows, 1):
            origin = np.asarray(row[4:7], dtype=float)
            spacing = np.asarray(row[7:10], dtype=float)
            self.grids[f'HighT{index}'] = (dims, origin, spacing)
        # Extend the low domain on both horizontal axes so reversed wind has upstream space.
        low_spacing = np.array([float(farm[f'd{axis}_Low']) for axis in 'XYZ'])
        lo = np.min([g[1] for g in self.grids.values()], axis=0)
        hi = np.max([g[1] + (np.array(g[0]) - 1) * g[2] for g in self.grids.values()], axis=0)
        margin = max(float(np.max((np.array(dims[:2]) - 1) * g[2][:2])) for g in self.grids.values())
        old_lo = np.array([float(farm[f'{axis}0_Low']) for axis in 'XYZ'])
        old_hi = old_lo + (np.array([farm[f'N{axis}_Low'] for axis in 'XYZ']) - 1) * low_spacing
        lo = np.minimum(old_lo, lo - [margin, margin, 0.0])
        hi = np.maximum(old_hi, hi + [margin, margin, 0.0])
        self.grids['Low'] = (tuple(np.ceil((hi - lo) / low_spacing).astype(int) + 1), lo, low_spacing)
        self.directory = Path(tempfile.mkdtemp(prefix='live-wind-', dir=Path(farm_path).parent))
        self.published = -1
        self._first_retained = 0
        self.templates = {}
        self.headings = []
        self.pending = deque()
        try:
            for name in self.grids:
                (self.directory / name).mkdir()
            self.publish(min(self.end, 2))
        except BaseException:
            shutil.rmtree(self.directory)
            raise

    def _templates(self, bearing):
        if bearing in self.templates:
            return self.templates[bearing]
        paths = {}
        angle = math.radians(self.frame_bearing - bearing)
        # Each heading shares immutable per-grid data across subsequent native time indices.
        for name, (dims, origin, spacing) in self.grids.items():
            path = self.directory / name / f'field-{bearing.hex()}.vtk'
            with path.open('wb') as stream:
                header = (
                    '# vtk DataFile Version 3.0\nAmbient velocity\nASCII\nDATASET STRUCTURED_POINTS\n'
                    + 'DIMENSIONS '
                    + ' '.join(map(str, dims))
                    + '\nORIGIN '
                    + ' '.join(map(str, origin))
                    + '\nSPACING '
                    + ' '.join(map(str, spacing))
                    + f'\nPOINT_DATA {math.prod(dims)}'
                    + '\nVECTORS Velocity float\n'
                )
                stream.write(header.encode('ascii'))
                for iz in range(dims[2]):
                    z = max(0.0, origin[2] + iz * spacing[2])
                    speed = self.speed * (z / self.height) ** self.exponent
                    vector = f'{speed * math.cos(angle):.9g} {speed * math.sin(angle):.9g} 0\n'.encode(
                        'ascii'
                    )
                    stream.write(vector * (dims[0] * dims[1]))
            paths[name] = path
        self.templates[bearing] = paths
        return paths

    def _frames(self, name, low):
        indices = ((low,) if name == 'Low' else
                   range(low * self.ratio, min((low + 1) * self.ratio, self.end * self.ratio + 1)))
        for index in indices:
            yield self.directory / name / f'Amb.t{index}.vtk'

    def _discard_templates(self, bearing):
        for name in self.grids:
            (self.directory / name / f'field-{bearing.hex()}.vtk').unlink(missing_ok=True)
        self.templates.pop(bearing, None)

    def _publish_interval(self, low, bearing):
        created = []
        try:
            for name, template in self._templates(bearing).items():
                for frame in self._frames(name, low):
                    if frame.exists():
                        if not os.path.samefile(frame, template):
                            raise RuntimeError(f'Conflicting live frame {frame}')
                    else:
                        os.link(template, frame)
                        created.append(frame)
        except BaseException:
            for frame in created:
                frame.unlink()
            if bearing not in self.headings[self._first_retained:]:
                self._discard_templates(bearing)
            raise

    def retire_consumed(self, completed):
        """Keep two previous low intervals for native interpolation, the current interval and all ahead."""
        if self.keep_frames:
            return
        for low in range(self._first_retained, min(completed - 2, self.published + 1)):
            for name in self.grids:
                for frame in self._frames(name, low):
                    frame.unlink(missing_ok=True)
            self._first_retained = low + 1
        active = set(self.headings[self._first_retained:])
        for bearing in self.templates.keys() - active:
            self._discard_templates(bearing)

    def publish(self, through):
        bearing = self.headings[-1] if self.headings else self.initial_bearing
        for low in range(self.published + 1, min(through, self.end) + 1):
            if self.pending:
                bearing = self.pending[0]
            self._publish_interval(low, bearing)
            self.published = low
            self.headings.append(bearing)
            if self.pending:
                self.pending.popleft()

    def command(self, bearing, transition_s=0.0):
        direction = normalize_direction(bearing)
        if self.published >= self.end:
            raise ValueError('No future ambient samples remain in this episode')
        if (
            isinstance(transition_s, (bool, np.bool_))
            or not isinstance(transition_s, Real)
            or not math.isfinite(transition_s)
            or transition_s < 0
        ):
            raise ValueError('transition_s must be finite and nonnegative')
        count = max(1, math.ceil(transition_s / self.dt))
        if self.published + count > self.end:
            raise ValueError('Wind transition exceeds the remaining episode')
        delta = (direction - self.headings[-1] + 180.0) % 360.0 - 180.0
        intermediate = [(self.headings[-1] + delta * j / count) % 360.0 for j in range(1, count)]
        self.pending = deque([*intermediate, direction])
        receipt = dict(bearing_deg=direction, effective_native_time_s=(self.published + count) * self.dt)
        if count > 1:
            receipt.update(
                first_change_native_time_s=(self.published + 1) * self.dt, transition_steps=count
            )
        return receipt

    def describe(self):
        return dict(
            model='live_vtk_power_law',
            coordinate_frame='fixed episode solver frame',
            frame_bearing_deg=self.frame_bearing,
            bearing_convention='meteorological from, clockwise from north',
            initial_bearing_deg=self.initial_bearing,
            speed_at_reference_m_s=self.speed,
            height_m=self.height,
            shear_exponent=self.exponent,
            directory=self.directory.name,
            low_dt_s=self.dt,
            high_dt_s=self.high_dt,
            frame_retention='full_episode' if self.keep_frames else 'rolling_window',
            grids={
                name: dict(
                    dimensions=list(map(int, dims)), origin_m=origin.tolist(), spacing_m=spacing.tolist()
                )
                for name, (dims, origin, spacing) in self.grids.items()
            },
        )
