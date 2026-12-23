"""Why the native section moment MyL differs from the integral of the loads outboard of the section.

BeamDyn turns the distributed loads into forces at the six nodes of its fifth-order element, sums
their moments from the tip and interpolates the nodal moments to the output stations with the shape
functions (BeamElement in autonomous_checks.py). This script compares these steps and the integral
with the native channel for the native loads and motion of seed 73 and for the offline five-mode rotor
of seeds 73, 91 and 137 with its own loads, and with the exact moment of loaded cantilevers. Nothing is
fitted. Writes JSON to stdout.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from unittest import mock

import numpy as np

from autonomous_checks import BeamElement, Rotor
from coupled_checks import FREE, MOMENT, PHYSICAL, interval_rate
from fortran_checks import PERTURBATIONS
from moment_budget import SPANS
from moment_checks import STATION, Blade, error, rms
from structure_checks import Case
from tangent_checks import SEEDS

STATIONS = (12, 18, 24, 30, 36)  # counted from zero
DIRECT, NODAL = "integral of the outboard loads", "nodal sums and interpolation"
INTERPOLATED = "integral at the nodes and interpolation"


def interpolated(beam, force, couple, place):
    """As BeamElement.moments, with the integral of the loads outboard of each node instead of the nodal sums."""
    r, nodal = np.einsum("ik,rkc->ric", beam.fit, place), []
    for i, z in enumerate(beam.nodes):
        grid = np.unique(np.append(beam.s[beam.s > z], z))
        f, m, x = (
            np.array([[np.interp(grid, beam.s, y) for y in row.T] for row in v]).transpose(0, 2, 1)
            for v in (force, couple, place)
        )
        nodal.append(np.trapz(np.cross(x - r[:, [i]], f) + m, grid, axis=1))
    return np.einsum("ij,ric->rjc", beam.shape, np.stack(nodal, 1))


def native_loads(d):
    """Force and couple per length and position of the stations, as in Diagnostic.balance."""
    s = d.blade.s
    slope = np.arctan2(d.axes[..., 0, 2], d.axes[..., 2, 2])
    cos, sin = np.cos(slope), np.sin(slope)
    aero = np.stack([d.normal * cos, -d.tangential, -d.normal * sin], -1)
    couple = np.cross(np.einsum("tjab,jb->tja", d.axes, d.offset), aero)
    couple += d.pitching[..., None] * np.stack([sin, 0 * sin, cos], -1)
    body = d.blade.mass[:, None] * (d.gravity[:, None] - d.acceleration)
    return aero + body, couple, d.motion + np.stack([0 * s, 0 * s, s], -1)


def compared(ours, native):
    """Errors of the healthy moment and of its half differences; arrays (time, run)."""
    order, out = list(PERTURBATIONS), {}
    for w, span in SPANS.items():
        gap = (ours - native)[span, 0]
        out[w] = dict(
            healthy_bias_nm=gap.mean(), healthy_rmse_nm=rms(gap),
            healthy_relative_error=rms(gap) / rms(native[span, 0]),
            healthy_rmse_over_native_std=rms(gap) / native[span, 0].std(),
        )
        for p in (1, 2):
            a, b = (x[span, order.index(f"plus{p}")] - x[span, order.index(f"minus{p}")] for x in (ours, native))
            out[w][f"half_difference_error_+-{p}%"] = error(a, b)
    return out


def start(ours, native):
    order = list(PERTURBATIONS)
    half = [(x[0, order.index("plus1")] - x[0, order.index("minus1")]) / 2 for x in (ours, native)]
    return dict(
        healthy_nm=ours[0, 0], native_nm=native[0, 0], healthy_relative_error=abs(ours[0, 0] / native[0, 0] - 1),
        half_difference_1pct_nm=half[0], native_half_difference_1pct_nm=half[1],
        half_difference_relative_error=abs(half[0] / half[1] - 1),
    )


def seed_cases(archive, seed):
    folder, name = SEEDS[seed]
    rotor = Rotor(archive, archive / folder / "base/FarmInputs" / name, 5, "nodes")
    return rotor, {
        k: Case(archive / folder / k / "FarmInputs/Case.T1.out", rotor.sections, rotor.static.folder, rotor.turbine)
        for k in PERTURBATIONS
    }


def native_balance(archive):
    """Seed 73 with the native loads and motion."""
    rotor, cases = seed_cases(archive, "73")
    beam, out, d = rotor.beam, {}, cases["base"].d
    out["largest_residual_of_a_quintic_through_the_native_moments_nm"] = abs(
        d.moment - np.einsum("ij,ric->rjc", beam.shape, np.einsum("ik,rkc->ric", beam.fit, d.moment))
    ).max()
    nodal = {k: beam.moments(*native_loads(c.d)) for k, c in cases.items()}
    for i in STATIONS:
        native = np.stack([c.d.local(c.d.moment[:, i], i) for c in cases.values()], 1)
        ours = {
            DIRECT: np.stack([c.d.local(c.d.balance(i), i) for c in cases.values()], 1),
            NODAL: np.stack([c.d.local(nodal[k][:, i], i) for k, c in cases.items()], 1),
        }
        out[f"station {i + 1}"] = {k: compared(v, native) for k, v in ours.items()}

    # The native moment of the first sample contains weight and rotation only.
    native = np.array([[c.d.my[0] for c in cases.values()]])
    still = {DIRECT: [], NODAL: [], INTERPOLATED: []}
    for case in cases.values():
        d = case.d
        for x in ("normal", "tangential", "pitching"):
            setattr(d, x, 0 * getattr(d, x))
        d.acceleration = case.speed[:, None, None] ** 2 * np.cross(
            case.axis, np.cross(case.axis, case.radius + d.motion))
        loads = native_loads(d)
        still[DIRECT].append(d.local(d.balance(STATION))[0])
        still[NODAL].append(d.local(beam.moments(*loads)[:, STATION])[0])
        still[INTERPOLATED].append(d.local(interpolated(beam, *loads)[:, STATION])[0])
    return out | {"first sample, " + k: start(np.array([v]), native) for k, v in still.items()}


def rollout(archive, seed):
    """The free five-mode rotor with its own loads, for both moments."""
    rotor, cases = seed_cases(archive, seed)
    states = rotor.run([(cases[k], h, False) for k, h in PERTURBATIONS.items()])
    with mock.patch.object(np, "gradient", interval_rate):
        settled = rotor.settle(states, list(range(len(cases))))
    native = np.stack([c.d.my[: len(settled[MOMENT])] for c in cases.values()], 1)
    return {
        k: compared(settled[x], native) | {"first sample": start(settled[x], native)}
        for k, x in ((DIRECT, PHYSICAL), (NODAL, MOMENT))
    }


def cantilevers(s):
    """Relative error at the stations for straight cantilevers whose section moment is known."""
    beam, out, n = BeamElement(s), {}, s[-1]
    loads = {
        "uniform load": (1 + 0 * s, (n - s) ** 2 / 2),
        "load rising linearly to the tip": (s / n, (n**3 / 3 - s * n**2 / 2 + s**3 / 6) / n),
    }
    for name, (load, exact) in loads.items():
        force, place = (np.stack(x, -1)[None] for x in ([load, 0 * s, 0 * s], [0 * s, 0 * s, s]))
        nodal = beam.moments(force, 0 * force, place)[0, :, 1]
        direct = [np.trapz((s[i:] - s[i]) * load[i:], s[i:]) for i in range(len(s))]
        out[name] = {
            k: {f"station {i + 1}": v[i] / exact[i] - 1 for i in STATIONS}
            for k, v in ((DIRECT, direct), (NODAL, nodal))
        }
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("native_pairs", type=Path)
    archive = parser.parse_args().native_pairs
    with ProcessPoolExecutor(4) as pool:
        native = pool.submit(native_balance, archive)
        runs = {seed: pool.submit(rollout, archive, seed) for seed in SEEDS}
        result = {
            "native loads and motion, seed 73": native.result(),
            f"{FREE} with its own loads": {seed: x.result() for seed, x in runs.items()},
            "relative error for known moments": cantilevers(Blade(archive / "baseline-inputs").s),
        }
    print(json.dumps(result, indent=1, default=lambda x: np.asarray(x).tolist()))


if __name__ == "__main__":
    main()
