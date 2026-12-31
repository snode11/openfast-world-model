"""Check the wind table made of one y-z section of the wind box in the free-rotor calculation.

The table keeps the three wind components on the lateral grid of the box at every time row of the
box. Reading it rebuilds the streamwise planes of the native FAST.Farm grid by a time delay of
x / uRef and interpolates between them at the deformed blade nodes. All runs use five modes (flap
1-3, edge 1-2), the computed azimuth, disk-mean skew and four substeps on the three development
seeds. Writes JSON to stdout.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from itertools import product
import json
from multiprocessing import get_context
import os
from pathlib import Path

import numpy as np

from autonomous_checks import FREE, LAST, Rotor, check
from fortran_checks import DERIVATIVE_LIMIT, HEALTHY_LIMIT, PERTURBATIONS
from moment_budget import SPANS
from moment_checks import DT
from physics_checks import BladeElement
from radial_checks import SEEDS, WINDOWS, inputs, summarize
from refined_moment import (
    FARM_STEP, GRID_DT, GRID_DX, GRID_X0, HUB_HEIGHT, OVERHANG, TILT, box_wind, root_axes,
)
from structure_checks import SUBSTEPS


MODES = 5
LATERAL, VERTICAL = (-70.0, 70.0), (20.0, 160.0)  # section around the rotor (m)
PLANES = range(13, 18)  # native planes from -14.0 to 5.2 m
APEX = np.array([OVERHANG * np.cos(TILT), 0, HUB_HEIGHT])
DIRECT, SECTION = "direct sampling", "section"
DELAY, ACROSS, HEALTHY = "section, delay without planes", "planes, rows across the jump", "wind at the healthy blade"
VARIANTS = (DIRECT, SECTION, DELAY, ACROSS, HEALTHY)


def lower(x, name, count):
    """Lower neighbor and weight of the upper one; positions outside the table are an error."""
    index = np.floor(x + 1e-9).astype(int)
    if index.min() < 0 or index.max() > count - 2:
        raise ValueError(f"{name} outside the wind table")
    return index, x - index


def blend(values, *axes):
    """Multilinear interpolation. Each axis is (lower index, upper index, weight of the upper one)."""
    out = 0.0
    for corner in product((0, 1), repeat=len(axes)):
        weight, index = 1.0, []
        for up, (low, high, part) in zip(corner, axes):
            weight = weight * (part if up else 1 - part)
            index.append(high if up else low)
        out = out + weight[..., None] * values[tuple(index)]
    return out


class Section:
    """Wind on the lateral grid of the box, with one row per time step of the box."""

    def __init__(self, box, first_step_offset=True):
        self.speed, self.step = float(box["uRef"]), float(box["dt"])
        self.first_step_offset = first_step_offset  # FAST.Farm v3.5.3 only
        y, z = np.asarray(box["y"], float), np.asarray(box["z"], float)
        self.lateral = np.flatnonzero((y >= LATERAL[0]) & (y <= LATERAL[1]))
        self.vertical = np.flatnonzero((z >= VERTICAL[0]) & (z <= VERTICAL[1]))
        self.y, self.z = y[self.lateral], z[self.vertical]
        ends = GRID_X0 + GRID_DX * np.array([PLANES[-1], PLANES[0]])
        begin, end = np.array([0, DT * LAST + GRID_DT]) - ends / self.speed
        self.first = int(np.floor(begin / self.step))
        rows = np.arange(self.first, int(np.ceil(end / self.step)) + 1) % box["u"].shape[1]
        part = np.asarray(box["u"], float)[:, rows][:, :, self.lateral][..., self.vertical]
        self.values = np.moveaxis(part, 0, -1)

    def clock(self, time):
        """Box time of a simulation time."""
        return np.where(self.first_step_offset & (time < FARM_STEP - 1e-6), time + FARM_STEP, time)[:, None]

    def across(self, place):
        j, wy = lower((place[..., 1] - self.y[0]) / (self.y[1] - self.y[0]), "lateral position", len(self.y))
        k, wz = lower((place[..., 2] - self.z[0]) / (self.z[1] - self.z[0]), "height", len(self.z))
        return (j, j + 1, wy), (k, k + 1, wz)

    def at(self, time, lateral):
        row, part = lower(time / self.step - self.first, "time", len(self.values))
        return blend(self.values, (row, row + 1, part), *lateral)

    def read(self, time, place):
        """Rebuild the two native planes and grid times around every position from the section."""
        late = self.clock(time) / GRID_DT
        n = np.floor(late + 1e-9)
        late = late - n
        m, down = np.divmod((place[..., 0] - GRID_X0) / GRID_DX, 1)
        lateral, out = self.across(place), 0.0
        for dn, dm in product((0, 1), repeat=2):
            weight = (late if dn else 1 - late) * (down if dm else 1 - down)
            delayed = (n + dn) * GRID_DT - (GRID_X0 + (m + dm) * GRID_DX) / self.speed
            out = out + weight[..., None] * self.at(delayed, lateral)
        return out

    def read_delay(self, time, place):
        """Delay by the exact position, without the interpolation between the native planes."""
        return self.at(self.clock(time) - place[..., 0] / self.speed, self.across(place))


class Planes(Section):
    """The native planes stored at every 25 ms sample of the simulation."""

    def __init__(self, box, split):
        super().__init__(box)
        x = GRID_X0 + GRID_DX * np.array(PLANES)
        points = np.stack(np.meshgrid(x, self.y, self.z, indexing="ij"), -1)
        times = DT * np.arange(LAST + 2)
        self.x, self.jump = x[0], int(round(FARM_STEP / DT))
        rows = [self.points(box, times, points)]
        if split:  # the wind just before the jump ends the last interval of the first farm step
            rows.append(self.points(box, np.array([2 * FARM_STEP]), points, offset=False))
        self.values, self.split = np.concatenate(rows), split

    @staticmethod
    def points(box, times, points, offset=True):
        place = np.broadcast_to(points.reshape(1, -1, 3), (len(times), points.size // 3, 3))
        return box_wind(box, times, place, offset).reshape(len(times), *points.shape)

    def read(self, time, place):
        row, part = lower(time[:, None] / DT, "time", LAST + 2)
        end = row + 1
        if self.split:
            end = np.where((end == self.jump) & (time[:, None] < FARM_STEP - 1e-6), len(self.values) - 1, end)
        m, down = lower((place[..., 0] - self.x) / GRID_DX, "streamwise position", len(PLANES))
        return blend(self.values, (row, end, part), (m, m + 1, down), *self.across(place))


class TableRotor(Rotor):
    """The free rotor with the wind taken from one of the sources."""

    def __init__(self, *args, source):
        super().__init__(*args)
        box = self.static.box
        self.healthy = source == HEALTHY
        self.low, self.high = np.full(3, np.inf), np.full(3, -np.inf)
        if source in (DIRECT, HEALTHY):
            self.read = partial(box_wind, box)
        elif source == ACROSS:
            self.read = Planes(box, split=False).read
        else:
            table = Section(box)
            self.read = table.read if source == SECTION else table.read_delay

    def sample_wind(self, azimuth, time, move):
        span, s = self.element.span, self.sections.s
        shift = np.stack([[np.interp(span, s, x) for x in move[..., a]] for a in range(3)], -1)
        offset = shift + self.element.bem.r[:, None] * np.array([0, 0, 1.0])
        place = APEX + np.einsum("tba,tjb->tja", root_axes(azimuth), offset)
        if self.healthy:  # all five runs read the wind where the blades of the first one are
            groups = place.reshape(-1, len(PERTURBATIONS), 3, *place.shape[1:])
            place = np.broadcast_to(groups[:, :1], groups.shape).reshape(place.shape)
        self.low = np.minimum(self.low, place.min((0, 1)))
        self.high = np.maximum(self.high, place.max((0, 1)))
        return self.read(time, place)


def rollout(root, paths, source):
    """Summary, blade 1 tip displacements of the five runs and the range of the node positions."""
    np.random.seed(0)  # fixed ordering for barycentric interpolation
    made = []

    def rotor_type(*args):
        made.append(TableRotor(*args, source=source))
        return made[0]

    run = check(root, *paths, MODES, "nodes", SUBSTEPS, (FREE,), False, rotor_type=rotor_type)
    keys = ("tip_flap", "tip_edge")
    tips, native = (
        {k: np.stack([run[FREE][name][case][k] for case in PERTURBATIONS], 1) for k in keys}
        for name in ("series", "truth")
    )
    return dict(summary=summarize(run), tips=tips, native=native, range_m=[made[0].low, made[0].high])


def point_checks(root, wind):
    """Largest difference from direct sampling at every step midpoint and sample, random positions."""
    from openfast_toolbox.io import TurbSimFile

    box, rng = TurbSimFile(str(wind)), np.random.default_rng(0)
    middle = DT / SUBSTEPS * (np.arange(SUBSTEPS * LAST) + 0.5)
    time = np.repeat(np.r_[middle, DT * np.arange(LAST + 1)], 3)
    radii = BladeElement(root / "baseline-inputs/5MW_Baseline").r
    bend = np.stack([rng.uniform(*x, len(time)) for x in ((0, 7), (-1, 1), (-0.5, 0))], -1)
    offset = bend[:, None] * (radii / radii[-1])[:, None] ** 2 + radii[:, None] * np.array([0, 0, 1.0])
    place = APEX + np.einsum("tba,tjb->tja", root_axes(rng.uniform(0, 2 * np.pi, len(time))), offset)
    truth, out = box_wind(box, time, place), {}
    sources = {SECTION: Section(box), "planes, rows split at the jump": Planes(box, True), ACROSS: Planes(box, False)}
    for name, table in sources.items():
        gap = np.linalg.norm(table.read(time, place) - truth, axis=-1).max(1)
        out[name] = dict(largest_difference_mps=gap.max(), time_s=time[gap.argmax()])
        out[name]["largest_difference_outside_last_interval_before_3_s_mps"] = gap[
            (time < FARM_STEP - DT) | (time > FARM_STEP - 1e-6)
        ].max()
    section = sources[SECTION]
    out["advection_speed_mps"], out["row_interval_s"] = section.speed, section.step
    out["section_points"] = [len(section.y), len(section.z)]
    center, hub = (abs(np.asarray(box[k]) - x).argmin() for k, x in (("y", 0), ("z", 90)))
    out["box_reference_height_m"] = float(box["zRef"])
    out["mean_speed_at_height"] = dict(
        height_m=float(box["z"][hub]), speed_mps=float(box["u"][0, :, center, hub].mean())
    )
    return out


def halves(tips):
    """Half differences of the +-1% and +-2% runs."""
    names = list(PERTURBATIONS)
    return {
        f"+-{n}%": (tips[:, names.index(f"plus{n}")] - tips[:, names.index(f"minus{n}")]) / 2 for n in (1, 2)
    }


def compare(run, direct):
    """Change of the tip displacements when the wind source replaces direct sampling."""
    out = {}
    for k, tips in run["tips"].items():
        gap = abs(tips - direct["tips"][k])
        ours, theirs, native = (halves(x["tips"][k] if x else run["native"][k]) for x in (run, direct, None))
        out[k] = dict(
            largest_difference_m=gap.max(),
            largest_healthy_difference_m=gap[:, 0].max(),
            largest_healthy_difference_before_3_s_m=gap[: int(round(FARM_STEP / DT)), 0].max(),
            half_difference_change_over_native_signal={
                p: {
                    w: np.linalg.norm((ours[p] - theirs[p])[SPANS[w]]) / np.linalg.norm(native[p][SPANS[w]])
                    for w in WINDOWS
                }
                for p in ours
            },
        )
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("native_pairs", type=Path, help="extracted archive containing diagnostics, s91 and s137")
    root = parser.parse_args().native_pairs
    if SUBSTEPS != 4:
        raise ValueError("the comparison requires four internal steps per sample")
    paths = {seed: inputs(root, seed) for seed in SEEDS}
    workers = max(1, min(15, (os.cpu_count() or 1) - 2))
    with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as pool:
        jobs = {(v, s): pool.submit(rollout, root, paths[s], v) for v in VARIANTS for s in SEEDS}
        points = {s: pool.submit(point_checks, root, paths[s][1]) for s in SEEDS}
        runs, points = ({k: job.result() for k, job in x.items()} for x in (jobs, points))
    results = {
        v: {s: runs[v, s]["summary"] | ({} if v == DIRECT else dict(
            change_from_direct_sampling=compare(runs[v, s], runs[DIRECT, s])
        )) for s in SEEDS}
        for v in VARIANTS
    }
    section = int(np.prod(points[73]["section_points"])) * 3
    report = dict(
        settings=dict(
            modes=MODES, rotor=FREE, substeps=SUBSTEPS, sample_interval_s=DT, last_sample=LAST,
            gate_windows=WINDOWS, healthy_tip_flap_and_edge_limit=HEALTHY_LIMIT,
            tip_flap_derivative_limit=DERIVATIVE_LIMIT, stiffness=PERTURBATIONS,
            wind_boxes={s: wind.name for s, (_, wind) in paths.items()},
            native_grid=dict(time_step_s=GRID_DT, first_plane_m=GRID_X0, plane_spacing_m=GRID_DX),
            section_lateral_m=LATERAL, section_vertical_m=VERTICAL,
            stored_planes_m=[GRID_X0 + GRID_DX * m for m in PLANES],
            values_per_row=dict(section=section, planes=section * len(PLANES)),
        ),
        node_position_range_m={
            "low": np.min([runs[DIRECT, s]["range_m"][0] for s in SEEDS], 0),
            "high": np.max([runs[DIRECT, s]["range_m"][1] for s in SEEDS], 0),
        },
        wind_at_random_positions=points,
        passed={v: all(row["passed"] for row in results[v].values()) for v in VARIANTS},
        results=results,
    )
    print(json.dumps(report, indent=1, allow_nan=False, default=lambda x: x.tolist()))


if __name__ == "__main__":
    main()
