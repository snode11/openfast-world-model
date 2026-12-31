"""Standalone BEM reference, tangent and transpose checks. Run with python -B test_aero.py [turbine.fst]."""

import argparse
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np
from scipy.optimize import brentq

from aero_data import aero_lines, aero_values

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
REFERENCE = ROOT / "风电叶片健康项目申报" / "物理主干核验"
if not (REFERENCE / "autonomous_checks.py").is_file():
    raise FileNotFoundError(f"required Python BEM reference missing from {REFERENCE}")
sys.path.insert(0, str(REFERENCE))
from autonomous_checks import BRANCH_EDGE, NodeElement, Rotor, TILT, root_axes
from physics_checks import HUB, RHO, TIP

DRIVER = """
program test_aero
   use iso_fortran_env, only: wp => real64
   use FAST_Farm_WorldModel_Aero
   implicit none
   type(AeroModel) :: m
   type(AeroLinearization) :: lin
   integer, parameter :: n = naero
   integer :: i, j, nf, nk, status
   real(wp) :: vx(n,3), vy(n,3), theta(n,3), flow(3,n,3), shaft(3), blade(3,3)
   real(wp) :: dx(n,3), dy(n,3), dt(n,3), df(3,n,3), seed(3,n,3)
   real(wp) :: load(3,n,3), direct(3,n,3), tangent(3,n,3), chi(3), cosine(3)
   logical :: allowed(n,3), upper(n,3), used(n,3), hold
   character(128) :: msg, label
   read(*,*) label, m%hub, m%tip, m%rho, nf, nk
   if (label /= 'aero') error stop 'bad header'
   do i = 1,n
      read(*,*) m%radius(i), m%chord(i), m%twist(i), m%foil(i), m%offset(:,i)
   end do
   allocate(m%knots(nk),m%coeff(4,3,nk-1,nf))
   read(*,*) m%knots
   do j = 1,nf
      do i = 1,nk-1
         read(*,*) m%coeff(:,:,i,j)
      end do
   end do
   call aero_jvp(lin, vx, vy, theta, flow, tangent, msg)
   if (len_trim(msg) == 0) error stop 'accepted uninitialized linearization'
   do
      read(*,*,iostat=status) hold
      if (status < 0) exit
      if (status /= 0) error stop 'bad case'
      read(*,*) shaft, blade, allowed
      read(*,*) vx, vy, theta, flow
      read(*,*) dx, dy, dt, df, seed
      if (hold) then
         call aero_loads(m, vx, vy, theta, flow, shaft, blade, load, upper, msg, allowed, lin)
      else
         call aero_loads(m, vx, vy, theta, flow, shaft, blade, load, upper, msg, lin=lin)
      end if
      if (len_trim(msg) /= 0) then
         print '(a)', trim(msg)
         call aero_vjp(lin, seed, dx, dy, dt, df, msg)
         if (len_trim(msg) == 0) error stop 'accepted failed linearization'
         cycle
      end if
      call disk_skew(flow, shaft, blade, chi, cosine, msg)
      if (len_trim(msg) /= 0) error stop msg
      call node_loads(m, vx, vy, theta, chi, cosine, direct, used, msg, allowed)
      if (len_trim(msg) /= 0) error stop msg
      if (any(upper .neqv. used) .or. maxval(abs(load-direct)) > 0) error stop 'split interface'
      call aero_jvp(lin, dx, dy, dt, df, tangent, msg)
      if (len_trim(msg) /= 0) error stop msg
      call aero_vjp(lin, seed, dx, dy, dt, df, msg)
      if (len_trim(msg) /= 0) error stop msg
      print '(*(es26.17e3,1x))', chi, cosine, merge(1._wp,0._wp,upper), load, tangent, dx, dy, dt, df
   end do
end program
"""


def turbine(directory, argument):
    if argument:
        return argument.expanduser().resolve(strict=True)
    bundle = HERE / "examples/nrel5mw/reference-data.zip"
    name = "fixed/case/FarmInputs/FFTest_WT1.fst"
    if bundle.is_file():
        with ZipFile(bundle) as archive:
            if name in archive.namelist():
                for member in archive.namelist():
                    if member.startswith("fixed/case/"):
                        archive.extract(member, directory)
                return directory / name
    for path in (ROOT / "reg_tests/r-test").rglob("FFTest_WT1.fst"):
        if (path.parent.parent / "5MW_Baseline").is_dir():
            return path
    raise FileNotFoundError("no bundled FFTest_WT1.fst or r-test case, pass the NREL 5 MW .fst path")


def build(directory, model):
    driver = directory / "driver.f90"
    driver.write_text(DRIVER)
    binary = directory / "driver"
    subprocess.run(["gfortran", "-O2", "-fno-fast-math", "-Wall", "-Wextra", "-fcheck=all",
                    HERE.parent / "src/FAST_Farm_WorldModel_Aero.f90", driver, "-o", binary],
                   cwd=directory, check=True)
    rows = aero_lines(model)
    coeff = np.array([np.fromstring(row, sep=" ") for row in rows[21:]])
    np.testing.assert_array_equal(coeff.reshape(model["coeff"].shape), model["coeff"])
    data = "\n".join(rows) + "\n"

    def run(state, direction, seed, shaft, blade, allowed=None, error=None):
        def values(arrays):
            return " ".join(f"{x:.17g}" for array in arrays for x in array.ravel())

        mask = np.ones((3, 19), bool) if allowed is None else allowed
        lines = [str(allowed is not None), values([shaft, blade]) + " " + " ".join(map(str, mask.ravel())),
                 values(state), values([*direction, seed])]
        result = subprocess.run([binary], input=data + "\n".join(lines) + "\n", text=True,
                                cwd=directory, stdout=subprocess.PIPE, check=True).stdout.strip()
        if error:
            assert error in result, (error, result[:128])
            return
        assert result and result[0] in "-+.0123456789", result
        array = np.fromstring(result, sep=" ")
        assert np.isfinite(array).all()
        skew, branch, load, tangent, adjoint = np.split(array, [6, 63, 234, 405])
        return (skew.reshape(2, 3), branch.reshape(3, 19).astype(bool),
                load.reshape(3, 19, 3), tangent.reshape(3, 19, 3), adjoint)

    return run


def aerodyn(element, i, vx, vy, theta):
    """AeroDyn's induction factors at one node, scalar and independent of the module's formulas.

    Regions in the order of GetSolveRegionOrdering, residual and validity of inductionFactors0, bounds
    of limitInductionFactors. Returns None where AeroDyn has no solution for positive Vy.
    """
    r, chord, side = element.bem.r[i], element.bem.chord[i], 1 if vx > 0 else -1

    def factors(phi):
        s, c = np.sin(phi), np.cos(phi)
        lift = element.polars[element.foil[i:i + 1]](np.rad2deg(np.array([phi - theta])))[0, 0]
        losses = [np.exp(-1.5 * gap / abs(s)) for gap in ((TIP - r) / r, (r - HUB) / HUB)]
        f = max(np.prod([2 / np.pi * np.arccos(x) for x in losses]), 1e-4)
        load = 3 * chord / (2 * np.pi * r) * lift / (4 * f)
        k, kp = load * c / s**2, side * load / c
        if side * phi > 0:
            if k <= 2 / 3:
                a = k / (1 + k)
            else:
                g = 2 * f * k - np.array([10 / 9 - f, (4 / 3 - f) * f, 25 / 9 - 2 * f])
                a = (g[0] - np.sqrt(g[1])) / g[2]
            return s / (1 - a) - vx / vy * c * (1 - kp), a, kp / (1 - kp), k >= -1
        return s * (1 - k) - vx / vy * c * (1 - kp), k / (k - 1), kp / (1 - kp), k > 1

    for ends in ((BRANCH_EDGE, np.pi / 2 - BRANCH_EDGE), (-np.pi / 4, -BRANCH_EDGE)):
        ends = [side * x for x in ends]
        if factors(ends[0])[0] * factors(ends[1])[0] < 0:
            _, a, swirl, valid = factors(brentq(lambda x: factors(x)[0], *ends, xtol=1e-15, rtol=1e-15))
            if valid:
                return np.clip(a, -1, 1.5), np.clip(swirl, -1, 1)
    return None


def check_reverse(folder):
    """Compare both offline solvers and the switch diagnostic with independent scalar roots."""
    from refined_moment import SkewedElement
    from switch_checks import Endpoints

    node = NodeElement(folder)
    rng = np.random.default_rng(3941)
    indices = rng.integers(1, 18, 300)
    vx = rng.uniform(-4, -0.2, len(indices))
    vy = node.bem.r[indices] * rng.uniform(0.8, 1.2, len(indices))
    theta = node.bem.twist[indices] + rng.uniform(-0.1, 0.1, len(indices))
    cases = list(zip(indices, vx, vy, theta))
    # At a cylindrical section the uninduced angle can fall inside the gap around zero.
    slow = zip(rng.uniform(-0.22, -0.2, 5), rng.uniform(65, 70, 5))
    cases.extend((1, x, y, node.bem.twist[1]) for x, y in slow)
    expected = [aerodyn(node, *case) for case in cases]
    assert any(v is None for v in expected)
    for solver in (SkewedElement(folder), node, Endpoints(folder)):
        errors = []
        missing = 0
        for (i, x, y, t), ref in zip(cases, expected):
            args = [np.array([v]) for v in (x, y, t)]
            if ref is None:
                with np.testing.assert_raises_regex(ValueError, "no inflow solution"):
                    solver.solve(i, *args)
                missing += 1
                continue
            a, swirl, _ = solver.solve(i, *args)
            errors.append(abs(np.array([a[0], swirl[0]]) - ref))
        print(type(solver).__name__, "reverse solutions", len(errors), "no root", missing, "max errors", np.max(errors, 0))
        assert np.max(errors) < 1.e-10
    # A vectorized solve must choose the orientation independently in every column.
    i = node.inner
    x = np.where(i % 2, -2., 8.)
    y, t = node.bem.r[i], node.bem.twist[i]
    ref = [aerodyn(node, *case) for case in zip(i, x, y, t)]
    for solver in (node, Endpoints(folder)):
        a, swirl, used = solver.solve(i, x, y, t)
        np.testing.assert_allclose(np.column_stack((a, swirl)), ref, atol=1.e-10, rtol=0)
        if isinstance(solver, Endpoints):
            np.testing.assert_array_equal(solver.used_sample, used)


def relative(x, y):
    return np.linalg.norm(x-y) / np.linalg.norm(y)


def check(fst, directory):
    model = aero_values(fst)
    run = build(directory, model)
    folder = fst.parent.parent / "5MW_Baseline"
    check_reverse(folder)
    element = NodeElement(folder, fixed_skew=False)
    rotor = SimpleNamespace(element=element)
    assert (model["hub"], model["tip"], model["rho"]) == (HUB, TIP, RHO)
    expected_geometry = dict(radius=element.bem.r, twist=element.bem.twist, chord=element.bem.chord,
                             foil=element.bem.foil+1, offset=Rotor.offsets(folder))
    for key, value in expected_geometry.items():
        np.testing.assert_array_equal(model[key], value)

    rng = np.random.default_rng(3941)
    shaft = np.array([np.cos(TILT), 0., -np.sin(TILT)])
    shape = (3, 19)
    steps = (1.e-4, 3.e-5, 1.e-5)
    fd, inner, errors, pointwise, skew_errors = [], [], [], [], []
    counts = np.zeros(2, int)
    high = 0
    speeds = []

    def verify(state, direction, axis, blade, skew, allowed=None):
        nonlocal high
        seed = rng.normal(size=(*shape, 3))
        computed, branch, load, tangent, adjoint = run(state, direction, seed, axis, blade, allowed)
        np.testing.assert_allclose(computed, skew, rtol=0, atol=2.e-14)
        skew_errors.append(np.max(abs(computed-skew)))
        expected, used = element(*state[:3], skew, allowed)
        expected = np.moveaxis(expected, 0, -1)
        np.testing.assert_array_equal(branch, used)
        np.testing.assert_allclose(load, expected, rtol=1.e-10, atol=1.e-10)
        # Both end nodes carry load. The root section is a cylinder, which has drag only.
        assert np.all(np.linalg.norm(load[:, -1], axis=1) > 0)
        assert np.all(load[:, 0, 1] < 0) and not load[:, 0, ::2].any()
        for k in range(3):
            mask = expected[..., k] != 0
            assert np.all(load[..., k][~mask] == 0)
        errors.append([relative(load[..., k], expected[..., k]) for k in range(3)])
        pointwise.append(abs(np.divide(load-expected, expected, out=np.zeros_like(load),
                                       where=expected != 0)).max((0, 1)))
        axial, _, upper = element.solve(element.inner, *(v[:, 1:-1] for v in state[:3]), used[:, 1:-1])
        counts[:] += [(~upper).sum(), upper.sum()]
        high += np.count_nonzero(upper & (axial > 0.4))
        speeds.append(np.hypot(*state[:2])[:, 1:-1].min())
        lhs = np.vdot(tangent, seed)
        rhs = np.vdot(np.concatenate([x.ravel() for x in direction]), adjoint)
        inner.append(abs(lhs-rhs)/max(abs(lhs), abs(rhs)))
        assert inner[-1] <= 1.e-12, (lhs, rhs)
        row = []
        for h in steps:
            pair = []
            for sign in (1, -1):
                perturbed = [v+sign*h*dv for v, dv in zip(state, direction)]
                _, current, value, _, _ = run(perturbed, direction, seed, axis, blade, allowed)
                np.testing.assert_array_equal(current, branch)
                pair.append(value)
            row.append(relative((pair[0]-pair[1])/(2*h), tangent))
        fd.append(row)
        assert max(row) < 1.e-6 and min(row) < 1.e-8, row
        return branch, tangent

    for j in range(16):
        vx = rng.uniform(1.6, 12, shape)
        vx[0, 17] = 1.6
        vy = model["radius"]*rng.uniform(0.8, 1.2, shape)
        theta = model["twist"]+rng.uniform(-0.018, 0.018, shape)
        if j == 0:
            vx[2, 4], vy[2, 4] = 0.96, 1.28
        azimuth = rng.uniform(0, 2*np.pi)+2*np.pi*np.arange(3)/3
        frame = root_axes(azimuth)
        blade = frame[:, 2]
        local = np.stack([vx, vy, rng.normal(size=shape)], -1)
        flow = np.einsum("rba,rnb->rna", frame, local)
        skew = np.array(Rotor.skew(rotor, local, frame, azimuth))
        assert np.all(skew[0] > 0)
        state = [vx, vy, theta, flow]
        direction = [rng.normal(size=v.shape) for v in state]
        direction[2] *= 0.03
        verify(state, direction, shaft, blade, skew)

    # Hold a node on the lower branch where both solutions exist.
    vx = np.full(shape, 8.)
    vy = np.tile(model["radius"], (3, 1))
    theta = np.tile(model["twist"], (3, 1))
    state = [vx, vy, theta, flow]
    allowed = np.ones(shape, bool)
    allowed[1, 17] = False
    regular, _ = verify(state, direction, shaft, blade, skew)
    held, _ = verify(state, direction, shaft, blade, skew, allowed)
    assert regular[1, 17] and not held[1, 17]
    for k in range(3):
        isolated = [np.zeros_like(v) for v in state]
        isolated[k] = direction[k]
        verify(state, isolated, shaft, blade, skew)

    # Only one ground-frame vector changes, including at exact forward alignment.
    isolated = [np.zeros_like(v) for v in state]
    isolated[3][0, 0] = [0., 17., 29.]
    _, coupled = verify(state, isolated, shaft, blade, skew)
    assert np.all(np.linalg.norm(coupled[:, 1:-1], axis=(1, 2)) > 0)
    assert not coupled[:, [0, -1]].any()
    axis = np.array([1., 0., 0.])
    axial = np.full_like(flow, 0.)
    axial[..., 0] = 8
    for y in (0., 1.e-12):
        axial[..., 1] = y
        radial = blade.copy()
        radial[:, 0] = 0
        cosine = radial[:, 1]/np.linalg.norm(radial, axis=1) if y else np.zeros(3)
        aligned = np.array([np.full(3, np.arctan2(y, 8)), cosine])
        verify([vx, vy, theta, axial], isolated, axis, blade, aligned)

    seed = np.ones_like(flow)
    zero = np.zeros_like(flow)
    skew0, _, zero_load, zero_jvp, _ = run([vx, vy, theta, zero], isolated, seed, axis, blade)
    assert not skew0.any() and not zero_jvp.any()
    expected, _ = element(vx, vy, theta, np.zeros((2, 3)))
    np.testing.assert_allclose(zero_load, np.moveaxis(expected, 0, -1), rtol=1.e-9, atol=1.e-9)
    # A held node without a solution on the lower branch takes the upper one.
    missing = allowed.copy()
    missing[2, 1] = False
    assert run(state, direction, seed, shaft, blade, missing)[1][2, 1]

    # Slow and reversed inflow against AeroDyn's equations, with a large skew that reaches its bounds.
    bounded, reverse, gaps = 0, 0, 0
    for tilted in (0.09, 0.9):
        for _ in range(4):
            vx, theta = rng.uniform(-4, 4, shape), model["twist"] + rng.uniform(-0.1, 0.1, shape)
            vy = model["radius"] * rng.uniform(0.8, 1.2, shape)
            flow = np.broadcast_to(np.cos(tilted) * axis + np.sin(tilted) * np.array([0., 0., 1.]), (*shape, 3)).copy()
            state = [vx, vy, theta, 8 * flow]
            _, _, load, tangent, _ = run(state, direction, seed, axis, blade)
            cosine = (blade * [0, 0, 1]).sum(1) / np.linalg.norm(blade * [0, 1, 1], axis=1)
            for b, i in np.ndindex(3, 17):
                i += 1
                found = aerodyn(element, i, vx[b, i], vy[b, i], theta[b, i])
                if found is None:
                    gaps += 1
                    continue
                chi = (0.6 * found[0] + 1) * tilted
                a = found[0] * (1 + 15 * np.pi / 32 * min(np.tan(chi / 2), 1.) * element.bem.r[i] / element.bem.r[-1] * cosine[b])
                x, y = vx[b, i] * (1 - a), vy[b, i] * (1 + found[1])
                phi, q = np.arctan2(x, y), 0.5 * RHO * (x * x + y * y) * element.bem.chord[i]
                cl, cd, cm = element.polars[element.foil[i:i + 1]](np.rad2deg(np.array([phi - theta[b, i]])))[0]
                normal, thrust = cl * np.cos(phi) + cd * np.sin(phi), cl * np.sin(phi) - cd * np.cos(phi)
                expected = q * np.array([normal, thrust, element.bem.chord[i] * cm])
                np.testing.assert_allclose(load[b, i], expected, rtol=1.e-8, atol=1.e-7)
                bounded += found[0] in (-1, 1.5) or chi > np.pi / 2
                reverse += vx[b, i] < 0
            h, pair = 1.e-7, []
            for sign in (1, -1):
                pair.append(run([v + sign * h * dv for v, dv in zip(state, direction)], direction, seed, axis, blade)[2])
            miss = abs((pair[0] - pair[1]) / (2 * h) - tangent)
            assert np.mean(miss > 1.e-5 * abs(tangent).max()) < 0.02
    assert min(bounded, reverse) > 20
    # The root closer to zero than AeroDyn's regions, and equal loads on both sides of zero inflow.
    vx, vy, theta = np.full(shape, 8.), np.tile(model["radius"], (3, 1)), np.tile(model["twist"], (3, 1))
    vx[0, 17], vy[0, 17], theta[0, 17] = 0.77188, 55.47283, 0.0642
    assert aerodyn(element, 17, 0.77188, 55.47283, 0.0642) is None
    assert np.isfinite(run([vx, vy, theta, 8 * flow], direction, seed, axis, blade)[2]).all()
    sides = []
    for x in (1.e-7, -1.e-7):
        vx[0, 17] = x
        sides.append(run([vx, vy, theta, 8 * flow], direction, seed, axis, blade)[2][0, 17])
    print("slow inflow: bounded nodes", bounded, "reversed", reverse, "without an AeroDyn root", gaps,
          "load change across zero inflow", abs(sides[0] - sides[1]) / abs(sides[0]).max())
    # A section without lift has a solution at zero axial inflow as well.
    vx[0, 17] = 8.
    sides = []
    for x in (1.e-6, 1.e-12, 0., -1.e-12, -1.e-6):
        vx[1, 1] = x
        sides.append(run([vx, vy, theta, 8 * flow], direction, seed, axis, blade)[2:4])
    for values in zip(*sides):
        values = np.array(values)[:, 1, 1]
        assert values[2].any()
        np.testing.assert_allclose(values, np.broadcast_to(values[2], values.shape), rtol=1.e-5, atol=1.e-5)
    vx[1, 1] = 8.
    vy[0, 17] = -1.
    run([vx, vy, theta, 8 * flow], direction, seed, shaft, blade, None, "node 18: tangential inflow must be positive")
    run(state, direction, seed, np.zeros(3), blade, error="invalid shaft")
    run(state, direction, seed, axis, np.tile(axis, (3, 1)), error="invalid projected blade")
    for x, y, t, error in [(8., 0., 0., "tangential inflow must be positive"), (1.e10, 1., 0., "inflow angle not converged"),
                            (np.nan, 1., 0., "invalid aerodynamic input")]:
        invalid = [v.copy() for v in state]
        for a, value in zip(invalid, [x, y, t]):
            a[1, 4] = value
        run(invalid, direction, seed, shaft, blade, error="blade 2, node 5: " + error)

    with np.testing.assert_raises_regex(ValueError, "inflow angle not converged"):
        element.solve(4, np.array([1.e10]), np.ones(1), np.zeros(1))

    assert min(speeds) == 1.6 and min(counts) > 0 and high > 0
    print(f"{len(fd)} derivative cases, min relative speed {min(speeds)} m/s, lower/upper {counts}, high induction (upper) {high}")
    print("branch mismatches 0, max absolute skew angle/cosine error", max(skew_errors))
    print("max relative L2 (normal, tangential, moment)", np.max(errors, axis=0))
    print("max pointwise relative (nonzero reference)", np.max(pointwise, axis=0))
    print("max relative JVP error at", steps, np.max(fd, axis=0))
    print("max relative adjoint error", max(inner))
    print("PASS: reference, split interface, branch hold, derivatives, axial alignment, error cases")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fst", nargs="?", type=Path)
    args = parser.parse_args()
    with TemporaryDirectory() as work:
        check(turbine(Path(work), args.fst), Path(work))
