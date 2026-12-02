"""Estimate a FAST.Farm modal state from a finite observation history at fixed stiffness."""

import argparse
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from calibrate import vector


def read_heads(path):
    with path.open() as stream:
        if stream.readline().strip() != "FASTFARM_MODAL_2":
            raise ValueError("unsupported model format")
        nm, nu, ny = map(int, stream.readline().split())
        stream.readline()
        for _ in range(nu):
            stream.readline()
        heads = [stream.readline().split() for _ in range(ny)]
        for _ in range(nm):
            stream.readline()
        weights = np.loadtxt(stream, ndmin=2).reshape(
            ny, 3, (1 + 2 * nu) * (1 + 2 * nm)
        )
    return (
        nm,
        1 + 2 * nu,
        [row[0] for row in heads],
        np.array([float(row[1]) for row in heads]),
        weights,
    )


def write_state(path, state):
    with path.open("x") as stream:
        stream.write(f"FASTFARM_MODAL_STATE_2\n{state.shape[-1]} {state.shape[1]}\n")
        for row in state.reshape(-1, state.shape[-1]):
            stream.write(vector(row) + "\n")


def initialize(
    model, h, driver, observations, executable, destination, ridge=1.0e-5, prior=None
):
    if not np.isfinite(ridge) or ridge <= 0:
        raise ValueError("state regularization must be positive")
    nm, nf, outputs, scales, weights = read_heads(model)
    with observations.open() as stream:
        names = stream.readline().split()
        if names[:1] != ["Time"] or len(names) < 2 or len(names) != len(set(names)):
            raise ValueError("invalid observation columns")
        ids = [outputs.index(n) for n in names[1:]]
        obs = np.loadtxt(stream, ndmin=2)
    if (
        obs.shape[1] != len(names)
        or np.isinf(obs).any()
        or not np.isfinite(obs[:, 0]).all()
    ):
        raise ValueError("invalid observation history")
    with tempfile.TemporaryDirectory(prefix="fastfarm-initialize-") as folder:
        d = Path(folder)
        initial = np.zeros((2, nm, 2, nf))
        if prior is not None:
            with prior.open() as stream:
                if stream.readline().strip() != "FASTFARM_MODAL_STATE_2" or list(
                    map(int, stream.readline().split())
                ) != [nf, nm]:
                    raise ValueError("initial-state model shape differs")
                initial = np.loadtxt(stream, ndmin=2).reshape(initial.shape)
        base = d / "prior"
        write_state(base, initial)

        def run(mode, state, name):
            path = d / name
            subprocess.run(
                [
                    str(executable),
                    "--world-model",
                    mode,
                    str(model),
                    str(h),
                    str(driver),
                    str(path),
                    str(state),
                ],
                check=True,
            )
            return np.loadtxt(path, skiprows=1, ndmin=2)

        nominal = run("rollout", base, "nominal")
        if len(obs) != len(nominal) or not np.allclose(
            obs[:, 0], nominal[:, 0], rtol=0, atol=1e-9
        ):
            raise ValueError(
                "observations must align with the supplied past driver window"
            )
        residual = (obs[:, 1:] - nominal[:, np.array(ids) + 1]) / scales[ids]
        mask = np.isfinite(residual)
        if not mask.any():
            raise ValueError("history has no valid observations")
        # Homogeneous modal responses share their 2x2 transition across forcing channels.
        # One displacement and one velocity probe recover every mode's exact native response.
        perturbed = initial.copy()
        perturbed[:, :, 0, 0] += 1
        perturbed[:, :, 1, 1] += 1
        pulse = d / "pulse"
        write_state(pulse, perturbed)
        design_delta = (
            run("basis", pulse, "probe")[:, 1:] - run("basis", base, "base")[:, 1:]
        )
        nb = nf * (1 + 2 * nm)
        q0 = design_delta[:, :nb]
        qh = q0 + design_delta[:, nb : 2 * nb]
        A = np.empty((len(obs), len(ids), 2 * nm))
        for k in range(nm):
            pos = nf * (1 + 2 * k)
            vel = pos + nf
            for state_index in (0, 1):
                col = 2 * k + state_index
                for j, out in enumerate(ids):
                    # Only shared free modal amplitudes are fitted. Driven states keep their known history.
                    wr, wd, wh = weights[out]
                    a = q0[:, pos + state_index] * (wr[pos] - wd[pos]) + q0[
                        :, vel + state_index
                    ] * (wr[vel] - wd[vel])
                    b = qh[:, pos + state_index] * (wd[pos] + h * wh[pos]) + qh[
                        :, vel + state_index
                    ] * (wd[vel] + h * wh[vel])
                    A[:, j, col] = (a + b) / scales[out]
        A = A[mask] / np.sqrt(mask.sum())
        target = residual[mask] / np.sqrt(mask.sum())
        left, sing, right = np.linalg.svd(A, full_matrices=False)
        delta = right.T @ ((sing / (sing**2 + ridge)) * (left.T @ target))
        initial[:, :, :, 0] += delta.reshape(nm, 2)[None, :, :]
        fitted = d / "fitted"
        write_state(fitted, initial)
        # The handoff belongs to the last observation time. Reuse that row at forecast start.
        subprocess.run(
            [
                str(executable),
                "--world-model",
                "state",
                str(model),
                str(h),
                str(driver),
                str(destination),
                str(fitted),
            ],
            check=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("stiffness", type=float)
    parser.add_argument("history_drivers", type=Path)
    parser.add_argument("observations", type=Path)
    parser.add_argument("fastfarm", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--ridge", type=float, default=1.0e-5)
    parser.add_argument("--prior", type=Path)
    args = parser.parse_args()
    initialize(
        args.model,
        args.stiffness,
        args.history_drivers,
        args.observations,
        args.fastfarm.resolve(strict=True),
        args.output,
        args.ridge,
        args.prior,
    )
