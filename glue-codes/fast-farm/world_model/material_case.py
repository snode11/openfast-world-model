"""Prepare a FAST.Farm case with one blade's sectional stiffness scaled on a span interval."""

import argparse
import os
from pathlib import Path
import re
import shutil
import tempfile

import numpy as np


TOKEN = re.compile(r""""[^"]*"|'[^']*'|[^\s]+""")


def lines(path):
    return path.read_bytes().decode("latin-1").splitlines(keepends=True)


def scalar(source, label):
    hits = []
    for i, line in enumerate(source):
        fields = list(TOKEN.finditer(line))
        if len(fields) > 1 and fields[1].group().casefold() == label.casefold():
            hits.append((i, fields[0]))
    if len(hits) != 1:
        raise ValueError(f"expected one {label} field, found {len(hits)}")
    return hits[0]


def replace(source, item, text):
    row, match = item
    source[row] = source[row][: match.start()] + text + source[row][match.end() :]


def inside(reference, owner, root):
    value = reference.group().strip("\"'").replace("\\", "/")
    if Path(value).is_absolute() or re.match(r"^[A-Za-z]:", value):
        raise ValueError(
            "the material case requires relative references inside its input tree"
        )
    path = (owner.parent / value).resolve(strict=True)
    path.relative_to(root)
    return path


def material(source, low, high, h):
    if not np.isfinite([low, high, h]).all() or not 0 <= low < high <= 1 or h <= -1:
        raise ValueError("invalid normalized span or stiffness multiplier")
    _, count = scalar(source, "station_total")
    count = int(count.group())
    markers = [
        i for i, line in enumerate(source) if "DISTRIBUTED PROPERTIES" in line.upper()
    ]
    if len(markers) != 1 or count < 2:
        raise ValueError("invalid BeamDyn material station table")
    idx = markers[0] + 1

    def numeric_row(length):
        nonlocal idx
        while idx < len(source):
            row = idx
            idx += 1
            body = source[row].split("!", 1)[0].strip()
            if not body:
                continue
            tokens = body.split()
            if len(tokens) != length:
                raise ValueError(f"invalid property row {row + 1}")
            a = np.array([float(t.replace("D", "E").replace("d", "e")) for t in tokens])
            if not np.isfinite(a).all():
                raise ValueError("nonfinite material property")
            return row, a
        raise ValueError("incomplete material table")

    stations = []
    previously = -1.0
    for _ in range(count):
        _, z = numeric_row(1)
        pos = float(z[0])
        if not previously < pos <= 1 or pos < 0:
            raise ValueError("unordered material stations")
        previously = pos
        rows = [numeric_row(6) for _ in range(6)]
        for _ in range(6):
            numeric_row(6)
        if low <= pos <= high:
            stations.append(pos)
            mat = np.vstack([a for _, a in rows])
            if (
                not np.allclose(mat, mat.T, rtol=1e-10, atol=1e-9)
                or np.linalg.eigvalsh(mat)[0] <= 0
            ):
                raise ValueError(
                    "selected sectional stiffness must be symmetric positive definite"
                )
            if h:
                for k, a in rows:
                    end = source[k][len(source[k].rstrip("\r\n")) :]
                    comment = source[k].partition("!")[2].rstrip("\r\n")
                    source[k] = (
                        " ".join(f"{v:.16e}" for v in a * (1 + h))
                        + (" !" + comment if comment else "")
                        + end
                    )
    if not stations:
        raise ValueError("no material station in the selected span")
    return stations


def prepare(root, farm_relative, dest, turbine, blade, low, high, h):
    root = root.resolve(strict=True)
    dest = dest.resolve()
    farm = (root / farm_relative).resolve(strict=True)
    farm.relative_to(root)
    if dest.is_relative_to(root) or dest.exists() or blade not in (1, 2, 3):
        raise ValueError(
            "use a new case directory outside the source and a blade index from 1 to 3"
        )
    farm_text = lines(farm)
    idx, value = scalar(farm_text, "NumTurbines")
    if not 1 <= turbine <= int(value.group()):
        raise ValueError("turbine index outside FAST.Farm table")
    header = next(
        i
        for i in range(idx + 1, len(farm_text))
        if "WT_FASTInFile" in farm_text[i].split()
    )
    col = farm_text[header].split().index("WT_FASTInFile")
    row = header + 1 + turbine
    field = list(TOKEN.finditer(farm_text[row]))[col]
    fst = inside(field, farm, root)
    fst_text = lines(fst)
    if int(scalar(fst_text, "CompElast")[1].group()) != 2:
        raise ValueError("target OpenFAST turbine must use BeamDyn (CompElast = 2)")
    leaf_ref = scalar(fst_text, f"BDBldFile({blade})")
    bd = inside(leaf_ref[1], fst, root)
    bd_text = lines(bd)
    prop_ref = scalar(bd_text, "BldFile")
    prop = inside(prop_ref[1], bd, root)
    prop_text = lines(prop)
    z = material(prop_text, low, high, h)
    suffix = f"_wm_T{turbine}_B{blade}"

    def copy_name(path):
        return path.with_name(path.stem + suffix + path.suffix)

    def relative(path, parent):
        return '"' + Path(os.path.relpath(path, parent)).as_posix() + '"'

    replace(farm_text, (row, field), relative(copy_name(fst), farm.parent))
    replace(fst_text, leaf_ref, relative(copy_name(bd), fst.parent))
    replace(bd_text, prop_ref, relative(copy_name(prop), bd.parent))
    edits = [
        (copy_name(fst), fst_text),
        (copy_name(bd), bd_text),
        (copy_name(prop), prop_text),
    ]
    for path, _ in edits:
        if path.exists():
            raise FileExistsError(path)
    with tempfile.TemporaryDirectory(
        dir=dest.parent, prefix=".fastfarm-case-"
    ) as temporary:
        stage = Path(temporary) / "case"
        shutil.copytree(root, stage)
        for path, text in [(farm, farm_text), *edits]:
            (stage / path.relative_to(root)).write_bytes(
                "".join(text).encode("latin-1")
            )
        # Reserve the destination atomically before publishing the complete tree.
        dest.mkdir()
        try:
            os.replace(stage, dest)
        except BaseException:
            dest.rmdir()
            raise
    return z


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_root", type=Path)
    parser.add_argument("farm_relative", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--turbine", type=int, required=True)
    parser.add_argument("--blade", type=int, required=True, choices=(1, 2, 3))
    parser.add_argument(
        "--span", nargs=2, type=float, required=True, metavar=("LOW", "HIGH")
    )
    parser.add_argument(
        "--stiffness",
        type=float,
        required=True,
        help="fractional change relative to healthy stiffness",
    )
    args = parser.parse_args()
    select = prepare(
        args.input_root,
        args.farm_relative,
        args.destination,
        args.turbine,
        args.blade,
        *args.span,
        args.stiffness,
    )
    print("Selected BeamDyn material stations", *select)
