"""Fit FAST.Farm's modal output maps to native responses and paired stiffness perturbations."""

import argparse
from contextlib import suppress
from pathlib import Path
import json
import os
import subprocess
import tempfile

import numpy as np

from nrel5mw_drivers import drivers_from_diagnostics, rotor_spec


def native_channels(path, outputs):
    """Read named, unit-checked channels from one OpenFAST ASCII time series."""
    names = [out["name"] for out in outputs]
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            labels = line.split()
            if labels[:1] == ["Time"]:
                break
        else:
            raise ValueError(f"{path}: no native Time header")
        units = next(stream).split()
        if len(units) != len(labels) or len(set(labels)) != len(labels):
            raise ValueError(f"{path}: invalid channel header")
        cols = [labels.index(name) for name in ["Time", *names]]
        expected = ["(s)", *(out["unit"] for out in outputs)]
        if [units[i] for i in cols] != expected or any(
            "INVALID" in unit.upper() for unit in expected
        ):
            raise ValueError(f"{path}: native channel units differ from specification")
        values = np.loadtxt(stream, usecols=cols, ndmin=2)
    if not np.isfinite(values).all():
        raise ValueError(f"{path}: nonfinite native data")
    return values


def vector(values):
    return " ".join(format(x, ".17g") for x in values)


def write_model(
    stream, spec, scales=(), weights=(), dynamic_weights=(), stiffness_weights=()
):
    modes, inputs = spec["modes"], spec["inputs"]
    lines = [
        "FASTFARM_MODAL_2",
        f"{len(modes)} {len(inputs)} {len(scales)}",
        vector([spec["dt"], *spec["stiffness_range"]]),
    ]
    lines.extend(
        f"{item['name']} {vector([item['center'], item['scale']])}" for item in inputs
    )
    lines.extend(
        f"{out['name']} {scale:.17g}" for out, scale in zip(spec["outputs"], scales)
    )
    lines.extend(vector(mode) for mode in modes)
    for w, wd, wh in zip(weights, dynamic_weights, stiffness_weights):
        lines.extend((vector(w), vector(wd), vector(wh)))
    stream.write("\n".join(lines) + "\n")


def ridge(design, target, strength):
    """Ridge objective with one equal weight per trajectory in the stacked design."""
    if not np.isfinite(strength) or strength <= 0:
        raise ValueError("ridge strength must be finite and positive")
    u, singular, vt = np.linalg.svd(design, full_matrices=False)
    return vt.T @ ((singular / (singular**2 + strength))[:, None] * (u.T @ target))


def healthy_tangent_basis(base, du_scaled, modes, dt):
    """Differentiate the three readout blocks at h=0 along (dh=1, du), from rest."""
    nt, nb = base.shape
    nu = du_scaled.shape[1]
    nf = 1 + 2 * nu
    frequency, damping, alpha = np.asarray(modes, dtype=float).T[:, :, None]
    a = np.pi * dt * frequency
    den = 1 + a * (2 * damping + a)
    result = np.zeros((nt, 3 * nb))
    # At h=0 the material block gives phi, and the dynamic difference cancels the input tangent.
    result[:, 2 * nb :] = base
    df = result[:, :nf]
    df[:, 1 : 1 + nu] = du_scaled
    df[:, 1 + nu :] = (1 - base[:, 1 + nu : nf] ** 2) * du_scaled
    shape = (nt, len(modes), 2, nf)
    state = base[:, nf:].reshape(shape)
    dbase = result[:, nf:nb].reshape(shape)
    ddiff = result[:, nb + nf : 2 * nb].reshape(shape)
    for i in range(1, nt):
        vmid = (state[i - 1, :, 1] + state[i, :, 1]) / 2
        material_force = -alpha * (state[i - 1, :, 0] + (2 * damping + a) * vmid)
        for tangent, forcing in (
            (dbase, (df[i - 1] + df[i]) / 2),
            (ddiff, material_force),
        ):
            q, v = tangent[i - 1, :, 0], tangent[i - 1, :, 1]
            dvmid = (v + a * (forcing - q)) / den
            tangent[i, :, 0] = q + 2 * a * dvmid
            tangent[i, :, 1] = 2 * dvmid - v
    return result


def fit(
    cases,
    pairs,
    ridge_response,
    ridge_tangent,
    forcing_width,
    input_penalty=1.0,
    *,
    lambda_j=0.0,
    modes=None,
    dt=None,
):
    if not np.isfinite(lambda_j) or lambda_j < 0:
        raise ValueError("lambda_j must be finite and nonnegative")
    if lambda_j and (modes is None or dt is None):
        raise ValueError(
            "positive lambda_j requires the modal parameters and time step"
        )
    nominal = [c for c in cases.values() if c[0] == 0]
    if not nominal or not pairs:
        raise ValueError(
            "supply a healthy trajectory and at least one paired stiffness perturbation"
        )

    def stack(items):
        return np.vstack([a / np.sqrt(len(a) * len(items)) for a in items])

    nb = nominal[0][2].shape[1] // 3
    w = ridge(
        stack([c[2][:, :nb] for c in nominal]),
        stack([c[3] for c in nominal]),
        ridge_response,
    )
    designs, targets = [], []
    jacobians, jacobian_targets = [], []
    for negative, positive in pairs:
        hm, tm, xm, ym, gm = cases[negative]
        hp, tp, xp, yp, gp = cases[positive]
        if (
            gm != gp
            or not (hm < 0 < hp and abs(hp + hm) < 1e-12)
            or not np.array_equal(tm, tp)
        ):
            raise ValueError(
                f"{negative}/{positive}: pairs must share a group, times and symmetric amplitudes"
            )
        delta = hp - hm
        designs.append((xp[:, nb:] - xm[:, nb:]) / delta)
        targets.append(((yp - ym) - (xp[:, :nb] - xm[:, :nb]) @ w) / delta)
        if lambda_j:
            centers = [c for c in nominal if c[4] == gm and np.array_equal(c[1], tm)]
            if len(centers) != 1:
                raise ValueError(
                    f"{negative}/{positive}: need one matching healthy trajectory"
                )
            # The linear input features already contain (u-center)/scale.
            inputs = slice(1, 1 + (forcing_width - 1) // 2)
            du_scaled = (xp[:, inputs] - xm[:, inputs]) / delta
            jac = healthy_tangent_basis(centers[0][2][:, :nb], du_scaled, modes, dt)
            jacobians.append(jac[:, nb:])
            jacobian_targets.append((yp - ym) / delta - jac[:, :nb] @ w)
    if not np.isfinite(input_penalty) or input_penalty < 1:
        raise ValueError("stiffness input penalty must be finite and at least one")
    # Penalize departures from the common startup response in the weak material signal.
    penalty = np.where(np.arange(2 * nb) % forcing_width == 0, 1.0, input_penalty)
    design, target = stack(designs), stack(targets)
    if lambda_j:
        design = np.vstack((design, np.sqrt(lambda_j) * stack(jacobians)))
        target = np.vstack((target, np.sqrt(lambda_j) * stack(jacobian_targets)))
    wh = ridge(design / penalty, target, ridge_tangent) / penalty[:, None]
    scales = np.ptp(np.vstack([c[3] for c in nominal]), axis=0)
    if np.any(scales <= 0):
        raise ValueError(
            "constant output in healthy calibration data; provide an excited channel"
        )
    return scales, w.T, wh[:nb].T, wh[nb:].T


def prepare_cases(spec_path, executable, *, rotor_schedule=None):
    """Load the calibration specification and align each basis with its native outputs."""
    root = spec_path.resolve().parent
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    if rotor_schedule is not None:
        spec = rotor_spec(spec, rotor_schedule)
    if not spec["outputs"] or len({x["name"] for x in spec["outputs"]}) != len(
        spec["outputs"]
    ):
        raise ValueError("choose distinct native output channels")
    cases = {}
    with tempfile.TemporaryDirectory(prefix="fastfarm-calibrate-") as scratch:
        scratch = Path(scratch)
        template = scratch / "modes.wm"
        with template.open("x") as stream:
            write_model(stream, spec)
        for i, case in enumerate(spec["cases"]):
            name, h = case["id"], float(case["stiffness"])
            if name in cases or not case["group"]:
                raise ValueError("duplicate case id or empty experimental group")
            driver = root / case["drivers"]
            if rotor_schedule is not None:
                if not case.get("rotor"):
                    raise ValueError(f"{name}: rotor scheduling requires a rotor table")
                scheduled = scratch / f"drivers-{i}.tsv"
                drivers_from_diagnostics(
                    driver, root / case["rotor"], scheduled, rotor_schedule
                )
                driver = scheduled
            basis = scratch / f"basis-{i}.tsv"
            subprocess.run(
                [
                    str(executable),
                    "--world-model",
                    "basis",
                    str(template),
                    str(h),
                    str(driver),
                    str(basis),
                ],
                check=True,
            )
            matrix = np.loadtxt(basis, skiprows=1, ndmin=2)
            truth = native_channels(root / case["native"], spec["outputs"])
            if len(matrix) != len(truth) or not np.allclose(
                matrix[:, 0], truth[:, 0], rtol=0, atol=spec["dt"] * 1e-6
            ):
                raise ValueError(
                    f"{name}: drivers and native truth must share the same time grid"
                )
            cases[name] = (h, truth[:, 0], matrix[:, 1:], truth[:, 1:], case["group"])
    return spec, cases


def fit_and_write(spec, cases, output, lambda_j=0.0):
    """Fit one weight from prepared trajectories and publish a complete model."""
    scales, w, wd, wh = fit(
        cases,
        spec["pairs"],
        spec["ridge_response"],
        spec["ridge_tangent"],
        1 + 2 * len(spec["inputs"]),
        spec.get("stiffness_input_penalty", 1.0),
        lambda_j=lambda_j,
        modes=spec["modes"],
        dt=spec["dt"],
    )
    if not all(np.isfinite(a).all() for a in (scales, w, wd, wh)):
        raise ValueError("nonfinite calibrated weights")
    # Link only a complete model into place, without replacing another calibration.
    temp = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="ascii", dir=output.parent, delete=False
        ) as stream:
            temp = Path(stream.name)
            write_model(stream, spec, scales, w, wd, wh)
        os.link(temp, output)
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)


def require_new_output(output):
    if os.path.lexists(output):
        raise FileExistsError(output)


def calibrate(spec_path, executable, output, lambda_j=0.0, *, rotor_schedule=None):
    require_new_output(output)
    spec, cases = prepare_cases(spec_path, executable, rotor_schedule=rotor_schedule)
    fit_and_write(spec, cases, output, lambda_j)


def write_sweep(spec, cases, directory, outputs):
    """Fit every weight before linking the models into the destination directory."""
    parent = directory if directory.is_dir() else directory.parent
    with tempfile.TemporaryDirectory(dir=parent, prefix=".fastfarm-sweep-") as staging:
        staging = Path(staging)
        for output, weight in outputs.items():
            fit_and_write(spec, cases, staging / output.name, weight)

        try:
            directory.mkdir()
        except FileExistsError:
            if not directory.is_dir():
                raise
            created_directory = False
        else:
            created_directory = True
        published = []
        try:
            for output in outputs:
                os.link(staging / output.name, output)
                published.append(output)
        except BaseException:
            for output in published:
                with suppress(FileNotFoundError):
                    if os.path.samestat(output.lstat(), (staging / output.name).stat()):
                        output.unlink()
            if created_directory:
                # A concurrent writer may have populated this directory.
                with suppress(OSError):
                    directory.rmdir()
            raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("spec", type=Path)
    parser.add_argument("fastfarm", type=Path)
    parser.add_argument(
        "output",
        type=Path,
        help="model file for one weight, or a directory for multiple weights "
        "(created if absent). Model names include the weight, e.g. lambda-0.0.wm "
        "and lambda-0.1.wm. All targets must be unused before preparation.",
    )
    weight_option = parser.add_argument(
        "--lambda-j",
        type=float,
        action="extend",
        nargs=1,
        metavar="WEIGHT [WEIGHT ...]",
        help="one or more distinct finite, nonnegative weights for healthy-point "
        "directional derivatives (default: 0). A sweep such as --lambda-j 0 0.1 "
        "prepares the trajectories once.",
    )
    parser.add_argument(
        "--rotor-schedule",
        choices=("azimuth", "rpm"),
        help="use each case's rotor table for sector wind; rpm also fits speed-squared forcing",
    )
    # Reserve the three positional paths even when they follow --lambda-j.
    # A greedy nargs="+" would consume those paths as additional weights.
    args, remaining = parser.parse_known_args(argv)
    if remaining:
        weight_option.nargs = 1 + len(remaining)
        weight_option.metavar = "WEIGHT"
        args = parser.parse_args(argv)

    weights = args.lambda_j or [0.0]
    if len(weights) == 1:
        outputs = {args.output: weights[0]}
    else:
        if os.path.lexists(args.output) and not args.output.is_dir():
            raise FileExistsError(args.output)
        outputs = {
            args.output / f"lambda-{weight or 0.0}.wm": weight for weight in weights
        }
    for output in outputs:
        require_new_output(output)
    if len(outputs) != len(weights):
        raise ValueError("lambda_j values must be distinct")

    spec, cases = prepare_cases(
        args.spec, args.fastfarm.resolve(strict=True), rotor_schedule=args.rotor_schedule
    )
    if len(weights) == 1:
        fit_and_write(spec, cases, args.output, weights[0])
    else:
        write_sweep(spec, cases, args.output, outputs)


if __name__ == "__main__":
    main()
