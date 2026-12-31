"""Standalone checks of the frozen wind section and its position derivatives."""

from io import StringIO
from itertools import product
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np

from nrel5mw_drivers import cut_wind_section, write_wind_section


DRIVER = """program check_wind
   use FAST_Farm_WorldModel, only: wp
   use FAST_Farm_WorldModel_Wind
   implicit none
   type(WindSection) :: section
   character(1024) :: path, message
   real(wp) :: time, p(3), u(3), jac(3,3), ubar(3), pbar(3)
   integer :: ios
   logical :: before

   call get_command_argument(1,path)
   call read_wind_section(path,section,message)
   if (message/='') then
      print '(a)', 'read: '//trim(message)
      stop
   end if
   before = command_argument_count()==3
   do
      read(*,*,iostat=ios) time, p, ubar
      if (ios/=0) exit
      if (command_argument_count()==1) then
         call sample(section,time,p,u,message,jac)
         if (message=='') call reverse_sample(section,time,p,ubar,pbar,message)
         if (message=='') print '(15(es26.17e3,1x))', u, transpose(jac), pbar
      else
         call sample(section,time,p,u,message,before=before)
         if (message=='') print '(3(es26.17e3,1x))', u
      end if
      if (message/='') print '(a)', 'sample: '//trim(message)
   end do
end program
"""


def compile_driver(directory):
    src = Path(__file__).resolve().parents[1] / "src"
    driver = directory / "driver.f90"
    driver.write_text(DRIVER)
    exe = directory / "wind"
    subprocess.run([
        "gfortran", "-O2", "-fno-fast-math", "-Wall", "-Wextra", "-fcheck=bounds",
        src / "FAST_Farm_WorldModel.f90", src / "FAST_Farm_WorldModel_Wind.f90",
        driver, "-o", exe,
    ], check=True, cwd=directory)
    return exe


def run(exe, path, queries, values_only=False, before=False):
    stream = StringIO()
    np.savetxt(stream, queries, fmt="%.17g")
    cmd = [exe, path] + (["values"] if values_only else []) + (["before"] if before else [])
    return subprocess.run(cmd, cwd=exe.parent, input=stream.getvalue(), text=True,
                          capture_output=True, check=True).stdout


def evaluate(exe, path, t, p, ubar=None, before=False):
    queries = np.column_stack((t, p, np.zeros_like(p) if ubar is None else ubar))
    result = run(exe, path, queries, values_only=ubar is None, before=before)
    assert "read:" not in result and "sample:" not in result, result[:300]
    rows = np.loadtxt(StringIO(result), ndmin=2)
    assert rows.shape == (len(t), 3 if ubar is None else 15)
    assert np.isfinite(rows).all()
    if ubar is None:
        return rows
    return rows[:, :3], rows[:, 3:12].reshape(-1, 3, 3), rows[:, 12:]


def direct(box, time, p, offset, x0=-76.4, dx=4.8, grid_dt=0.1, farm_step=3.0):
    """Sample the full periodic box directly at both native times and both planes."""
    x, y, z = p.T
    clock = np.where(offset & (time < farm_step - 1e-6), time + farm_step, time)
    n = np.floor(clock / grid_dt + 1e-9)
    wt = clock / grid_dt - n
    m, wx = np.divmod((x - x0) / dx, 1)
    j = np.searchsorted(box["y"], y, side="right") - 1
    k = np.searchsorted(box["z"], z, side="right") - 1
    wy = (y - box["y"][j]) / (box["y"][j + 1] - box["y"][j])
    wz = (z - box["z"][k]) / (box["z"][k + 1] - box["z"][k])
    u = box["u"]
    out = np.zeros_like(p)
    for a, b, c, d in product(range(2), repeat=4):
        delay = (x0 + (m + b) * dx) / box["uRef"]
        row = ((n + a) * grid_dt - delay) / box["dt"]
        i = np.floor(row).astype(int)
        f = row - i
        low = u[:, i % u.shape[1], j + c, k + d]
        high = u[:, (i + 1) % u.shape[1], j + c, k + d]
        weight = (wt if a else 1 - wt) * (wx if b else 1 - wx)
        weight *= (wy if c else 1 - wy) * (wz if d else 1 - wz)
        out += (weight * ((1 - f) * low + f * high)).T
    return out


def check_samples(directory, exe, box, rng, offset):
    path = directory / f"section-{offset}"
    section = cut_wind_section(box, 10, (-14, 5.2), first_step_offset=offset)
    assert section.values.shape[1:] == (15, 15, 3) and section.first < 0
    write_wind_section(path, section)
    # Probe both sides of the clock switch and the exact switch and end times.
    time = np.r_[rng.uniform(0, 10, 600), 0, 2.999998, 3 - 1e-6, 2.9999999, 3, 3.000001, 10]
    p = rng.uniform([-14, -70, 20], [5.2, 70, 160], (len(time), 3))
    p[-7:] = [-3.6, 1.5, 99.5]
    bar = rng.normal(size=p.shape)
    wind, jac, pbar = evaluate(exe, path, time, p, bar)
    error = np.linalg.norm(wind - direct(box, time, p, offset), axis=1).max()
    assert error < 1e-12, error
    # The limit from the left differs at the clock switch only, where the box time is still 6 s.
    left = evaluate(exe, path, time, p, before=True)
    switch = (time >= 3 - 1e-6) & (time < 3 + 1e-6)
    assert switch.sum() == 3
    np.testing.assert_array_equal(left[~switch], evaluate(exe, path, time, p)[~switch])
    clock = time[switch] + 3 * offset
    np.testing.assert_allclose(left[switch], direct(box, clock, p[switch], False), rtol=0, atol=1e-12)
    assert not offset or abs(left - wind)[switch].min() > 1e-3

    h = 1e-4
    cells = (p - [-76.4, -70, 20]) / [4.8, 10, 10]
    inside = np.all(abs(cells - np.rint(cells)) * [4.8, 10, 10] > h, axis=1)
    assert inside.sum() > 500
    differences = []
    for step in np.eye(3) * h:
        plus = evaluate(exe, path, time[inside], p[inside] + step)
        minus = evaluate(exe, path, time[inside], p[inside] - step)
        differences.append((plus - minus) / (2 * h))
    fd = abs(np.stack(differences, axis=-1) - jac[inside]).max()
    assert fd < 1e-10, fd
    direction = rng.normal(size=p.shape)
    lhs = np.einsum("ni,nij,nj->n", bar, jac, direction)
    adjoint = abs(lhs - np.sum(pbar * direction, axis=1)).max()
    assert adjoint < 1e-13, adjoint
    print(f"offset={offset} max wind norm={error:.9g} m/s, central difference={fd:.9g}, "
          f"adjoint={adjoint:.9g}")
    return path


def check_boundaries(exe, path, box):
    # At knots, the slope agrees with the cell to the right except at the closed upper edge.
    p = np.array([[-4.4, 0, 90], [-14, -70, 20], [5.2, 70, 160]], float)
    time = np.array([3.0, 0.0, 10.0])
    wind, jac, _ = evaluate(exe, path, time, p, np.ones_like(p))
    np.testing.assert_allclose(wind, direct(box, time, p, True), rtol=0, atol=1e-12)
    h = np.array([[0.01], [0.01], [-0.01]])
    slopes = [(evaluate(exe, path, time, p + h * axis) - wind) / h for axis in np.eye(3)]
    error = abs(jac - np.stack(slopes, axis=-1)).max()
    assert error < 1e-12, error
    print(f"grid-line one-sided difference={error:.9g}")

    # On the lower side of an internal knot the right cell owns the last 1e-9 index units.
    for dim, spacing in enumerate((4.8, 10, 10)):
        near = np.tile(p[0], (3, 1))
        near[:, dim] -= spacing * np.array([0.5e-9, 2e-9, 0.25])
        _, slopes, _ = evaluate(exe, path, np.full(3, time[0]), near, np.ones_like(near))
        np.testing.assert_allclose(slopes[0, :, dim], jac[0, :, dim], rtol=0, atol=1e-13)
        np.testing.assert_allclose(slopes[1, :, dim], slopes[2, :, dim], rtol=0, atol=1e-13)

    points = []
    for dim, ends in enumerate(((0, 10), (-14, 5.2), (-70, 70), (20, 160))):
        for value in (np.nextafter(ends[0], -np.inf), np.nextafter(ends[1], np.inf), np.nan):
            query = [4, 0, 0, 90, 1, 1, 1]
            query[dim] = value
            points.append(query)
    errors = run(exe, path, points).splitlines()
    assert len(errors) == len(points)
    for name, message in zip(np.repeat(["time", "x", "y", "z"], 3), errors):
        assert message.startswith(f"sample: {name} outside"), message


def check_short(directory, exe, box):
    # Distinct native and box intervals, a short run with an offset and exact delayed row knots.
    box = dict(box, dt=0.125, uRef=8.0)
    grid = dict(x0=-8.0, dx=2.0, grid_dt=0.25, farm_step=2.0)
    path = directory / "short"
    section = cut_wind_section(box, 0.5, (-4, 2), lateral=(-10, 10), vertical=(70, 100), **grid)
    write_wind_section(path, section)
    time = np.array([0.0, 0.33, 0.5])
    p = np.array([[-4., -10, 70], [1.6, -3, 89], [2., 10, 100]])
    error = np.linalg.norm(evaluate(exe, path, time, p) - direct(box, time, p, True, **grid), axis=1).max()
    assert error < 1e-12, error
    print(f"short run max wind norm={error:.9g} m/s")
    return path


def check_invalid(directory, exe, path, box):
    for bad in (dict(ID=7), dict(dt=0), dict(uRef=np.nan), dict(y=box["y"][::-1]),
                dict(u=box["u"][:2])):
        try:
            cut_wind_section(dict(box, **bad), 10, (-14, 5.2))
        except ValueError:
            continue
        raise AssertionError("accepted invalid box")

    lines = path.read_text().splitlines()
    malformed = [["wrong", *lines[1:]], lines[:-1], lines + [lines[-1]]]
    for row in range(1, 6):
        malformed.append(lines[:row] + [lines[row].rsplit(" ", 1)[0]] + lines[row + 1:])
        malformed.append(lines[:row] + [lines[row] + " 1"] + lines[row + 1:])
    for row, col, value in [
        (1, 0, "1"), (1, 1, "999999999"), (1, 2, "-2"), (1, 4, "2"),
        (2, 2, "NaN"), (2, 8, "-5"), (3, 1, "1"), (4, 2, "80"),
        (3, 0, "Inf"), (5, 1, "NaN"), (5, 2, "1e999"), (5, 3, "/"), (5, 0, "2*1"),
        *((2, i, "0") for i in (0, 1, 3, 4, 5, 6)),
    ]:
        fields = lines[row].split()
        fields[col] = value
        malformed.append(lines[:row] + [" ".join(fields)] + lines[row + 1:])
    bad = directory / "bad"
    for i, records in enumerate(malformed):
        bad.write_text("\n".join(records) + "\n")
        assert run(exe, bad, []).startswith("read:"), i
    fields = lines[1].split()
    fields[3] = "1000"
    lines[1] = " ".join(fields)
    bad.write_text("\n".join(lines) + "\n")
    assert run(exe, bad, [[0, 0, 0, 90, 0, 0, 0]]).startswith("sample: delayed time outside")
    print(f"range checks and {len(malformed)} malformed files passed")


def main():
    rng = np.random.default_rng(73)
    y, z = np.arange(-80., 81., 10.), np.arange(10., 171., 10.)
    u = rng.normal(size=(3, 17, len(y), len(z)))
    u[0] += 8
    box = dict(ID=8, dt=0.1, uRef=9.25, y=y, z=z, u=u)
    with TemporaryDirectory() as tmp:
        directory = Path(tmp)
        exe = compile_driver(directory)
        check_samples(directory, exe, box, rng, False)
        path = check_samples(directory, exe, box, rng, True)
        check_boundaries(exe, path, box)
        short = check_short(directory, exe, box)
        check_invalid(directory, exe, short, box)
    print("wind section tests passed")


if __name__ == "__main__":
    main()
