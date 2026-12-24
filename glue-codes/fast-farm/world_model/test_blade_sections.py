"""Run with python -B test_blade_sections.py path/to/baseline-inputs/FarmInputs/FFTest_WT1.fst."""

import argparse
from collections import defaultdict
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from blade_data import blade_lines, blade_values

HERE = Path(__file__).resolve().parent
REFERENCE = HERE.parents[2] / "风电叶片健康项目申报" / "物理主干核验"
SOURCE = HERE.parent / "src/FAST_Farm_WorldModel_Blade.f90"
STATIONS = (3, 49)
NODES = (3, 19)
BENT = (3, 3, 49)
INPUT = {
    "motion": dict(q=5, v=5, dv=5, omega=(), accel=(), pitch=(), pitch_rate=()),
    "nodes": dict(position=STATIONS, velocity=STATIONS, bent=BENT, angle=49, pitch=(), azimuth=(), omega=(),
                  pitch_rate=(), wind=NODES),
    "loads": dict(position=STATIONS, acceleration=STATIONS, bent=BENT, angle=49, pitch=(), azimuth=(), h=(), load=NODES),
}
OUTPUT = {
    "motion": dict(position=STATIONS, velocity=STATIONS, acceleration=STATIONS, bent=BENT),
    "nodes": dict(position=NODES, velocity=NODES, relative=NODES, vx=19, vy=19, theta=19),
    "loads": dict(modal=5, torque=(), rigid_torque=(), moments=STATIONS, angle=49, myl=(), physical=()),
}


def driver():
    """Each request reads an input, a direction and an output cotangent."""
    blocks = []
    for name, kind in zip(INPUT, ("Motion", "Node", "Load")):
        model = "" if name == "motion" else "m,"
        index = "station," if name == "loads" else ""
        blocks.append(f"""
   case ('{name}')
      block
         type({kind}Input) :: x, dx, bar
         type({kind}Output) :: y, dy, seed
         type({kind}Linearization) :: lin
         read(*,*) x
         read(*,*) dx
         read(*,*) seed
         call {name}(m,x,{index}y,message,lin)
         if (message=='') call {name}_jvp({model}lin,dx,dy,message)
         if (message=='') call {name}_vjp({model}lin,seed,bar,message)
         if (message=='') write(*,*) y, dy, bar
      end block""")
    return """
program probe
   use FAST_Farm_WorldModel_Blade
   implicit none
   type(BladeModel) :: m
   character(128) :: message, op
   integer :: unit, station, status
   real(kind(1d0)) :: attitude(3), spin(5,5), values(sum(blade_sizes))
   open(newunit=unit,file='model',status='old',action='read')
   read(unit,*) attitude, spin
   read(unit,*,iostat=status) values
   close(unit)
   if (status==0) then
      call make_blade(values,attitude(1),attitude(2),attitude(3),spin,m,message)
   else
      call make_blade(values(2:),attitude(1),attitude(2),attitude(3),spin,m,message)
   end if
   if (message=='') then
      read(*,*) op, station
      select case(op)
""" + "\n".join(blocks) + """
      end select
   end if
   if (message/='') write(*,'(a)') 'ERROR '//trim(message)
end program
"""


def pack(fields, values):
    assert values.keys() == fields.keys()
    return np.concatenate([np.reshape(values[k], size, order="F").ravel(order="F") for k, size in fields.items()])


def unpack(fields, values):
    row = {}
    for name, shape in fields.items():
        n = int(np.prod(shape))
        row[name], values = values[:n].reshape(shape, order="F"), values[n:]
    return row, values


class Probe:
    def __init__(self, folder, data):
        self.folder = folder
        self.load(data)
        (folder / "probe.f90").write_text(driver())
        subprocess.run(["gfortran", "-std=f2008", "-O2", "-fno-fast-math", "-Wall", "-Wextra", "-fcheck=all",
                        str(SOURCE), "probe.f90", "-o", "probe"], cwd=folder, check=True)

    def load(self, data):
        rows = [f"{data['tilt']:.17g} {data['cone']:.17g} {data['gravity']:.17g}"]
        rows.append(" ".join(f"{x:.17g}" for x in np.ravel(data["spin"], order="F")))
        (self.folder / "model").write_text("\n".join(rows + blade_lines(data)) + "\n")

    def run(self, op, x, direction=None, seed=None, station=25, error=None):
        a, b = INPUT[op], OUTPUT[op]
        rows = [pack(a, x), pack(a, direction or zeros(a)), pack(b, seed or zeros(b))]
        request = f"{op} {station}\n" + "".join(" ".join(map(str, row)) + "\n" for row in rows)
        result = subprocess.run(["./probe"], cwd=self.folder, input=request, text=True, stdout=subprocess.PIPE, check=True)
        if error:
            assert result.stdout.startswith("ERROR ") and error in result.stdout, result.stdout[:200]
            return
        assert "ERROR" not in result.stdout, result.stdout
        y, tail = unpack(b, np.fromstring(result.stdout, sep=" "))
        dy, tail = unpack(b, tail)
        bar, tail = unpack(a, tail)
        assert not len(tail)
        return y, dy, bar

    def __call__(self, op, x, **kwargs):
        return self.run(op, x, **kwargs)[0]


def zeros(fields):
    return {k: np.zeros(shape) for k, shape in fields.items()}


def inputs(motion, x, azimuth, angle, wind, load, h):
    """Inputs of `nodes` and `loads` for the output of `motion` at x."""
    common = dict(position=motion["position"], bent=motion["bent"], angle=angle, pitch=x["pitch"], azimuth=azimuth)
    return (dict(common, velocity=motion["velocity"], omega=x["omega"], pitch_rate=x["pitch_rate"], wind=wind),
            dict(common, acceleration=motion["acceleration"], h=h, load=load))


def compare(errors, name, actual, expected):
    # Normalize separately for each physical field, with a unit floor for small fields.
    expected = np.asarray(expected)
    residual = np.max(np.abs(actual - expected)) / max(1., np.max(np.abs(expected)))
    assert residual <= 1e-12, (name, residual)
    errors[name] = max(errors[name], residual)


def reference(probe, fst, rng):
    import autonomous_checks as ref
    import refined_moment

    with patch("openfast_toolbox.io.TurbSimFile", return_value=None):
        rotor = ref.Rotor(fst.parents[2], None, 5, "nodes")
    errors = defaultdict(float)
    saved = {}
    # Inject wind at box_wind and densities at NodeElement, retaining Rotor's two
    # interpolation maps, projection, offset moments, load balance and static solve.
    for h in (-0.017, 0., 0.013):
        state = SimpleNamespace(q=rng.normal(size=(1, 3, 5))*[55, 12, 6, 2, 4],
                                v=rng.normal(size=(1, 3, 5))*12, rate=rng.normal(size=(1, 3, 5))*80,
                                omega=rng.uniform(.6, 1.4, 1), accel=rng.normal(size=1)*.1,
                                psi=rng.uniform(-np.pi, np.pi, 1), h=np.array([h]), time=np.zeros(1))
        state.gravity = rotor.gravity(state.psi)[0]
        angle = rng.normal(size=(3, 49))*.02
        wind = [9, 0, 0] + rng.normal(size=(3, 19, 3))
        load = (rng.normal(size=(3, 19, 3)) + [2, 1, 0])*[600, 200, 150]
        capture = {}

        def sample(box, time, place, offset):
            capture["position"] = place
            return wind

        def element(self, vx, vy, theta, skew, branch):
            capture.update(vx=vx, vy=vy, theta=theta)
            return load.transpose(2, 0, 1), None

        with patch.object(refined_moment, "box_wind", sample), patch.object(ref.NodeElement, "__call__", element):
            out = rotor.aerodynamics(state, angle)
        _, pos, vel, acc, turning = rotor.kinematics(state)
        bent = rotor.bent_axes(turning)
        for b in range(3):
            azimuth = state.psi[0]+2*np.pi*b/3
            x = dict(q=state.q[0, b], v=state.v[0, b], dv=state.rate[0, b], omega=state.omega[0],
                     accel=state.accel[0], pitch=0., pitch_rate=0.)
            motion = probe("motion", x)
            for key, value in zip(motion, (pos[b].T, vel[b].T, acc[b].T, bent[b].transpose(1, 2, 0))):
                compare(errors, key, motion[key], value)
            node, loads = inputs(motion, x, azimuth, angle[b], wind[b].T, load[b].T, h if b == 0 else 0.)
            nodes = probe("nodes", node)
            for key, value in capture.items():
                compare(errors, "node_"+key, nodes[key], value[b].T)
            centers = np.einsum("jab,jb->ja", out.axes[b], rotor.offset)
            velocity = vel[b] + state.omega[0]*np.cross(rotor.axis, centers)
            velocity = rotor.inward @ velocity @ ref.root_axes(np.array([azimuth]))[0]
            compare(errors, "node_velocity", nodes["velocity"], velocity.T)
            compare(errors, "relative", nodes["relative"], (wind[b]-velocity).T)
            station = (25, 1, 37)[b]
            result = probe("loads", loads, station=station)
            # Rotor.settle reports this projection of the converged local moments.
            j = station-1
            twist = rotor.sections.twist[j]
            nodal = rotor.beam.moments(*(v[[b]] for v in out.density))[0, j]
            chosen = out.axes[b, j] @ [np.sin(twist), np.cos(twist), 0]
            myl, physical = nodal @ chosen, out.moments[b, j] @ chosen
            assert station == 1 or abs(myl/physical-1) > 1e-3
            for key, value in dict(modal=out.modal[0, b], torque=out.torque[0, b], moments=out.moments[b].T,
                                   angle=out.angle[b], myl=myl, physical=physical).items():
                compare(errors, key, result[key], value)
            assert np.all(result["moments"][:, -1] == 0) and result["angle"][0] == 0
            if b == 0:
                saved = dict(motion=x, nodes=node, loads=loads)
    print("Zero pitch, 9 blades, max scaled errors", " ".join(f"{k}={v:.3e}" for k, v in errors.items()))
    return saved


def rotation(beta):
    c, s = np.cos(beta), np.sin(beta)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def turned_back(data, beta):
    """The blade whose pre-twist contains the pitch: the same body in axes that do not pitch."""
    back = rotation(-beta)
    out = dict(data, twist=data["twist"] + beta, principal=data["principal"] + beta)
    for name in ("shape", "rotation"):
        out[name] = np.einsum("ab,b...->a...", back, data[name])
    out["slope"] = np.einsum("ab,b...->a...", back[:2, :2], data["slope"])
    out["offset"] = back @ data["offset"]
    return out


def check_center_velocity(probe, bent, rigid, psi, angle, wind):
    """Velocity of the nodes against the change of their positions, for rotations of the whole blade.

    A deflected blade turns with the rotor and a straight one also pitches. In both cases the sections
    keep their orientation in the root axes, whose rate is the part that the node velocity contains.
    """
    dt, largest = 1e-5, 0.
    for x, turned in ((dict(bent, v=0*bent["v"]), angle), (dict(rigid), 0*angle)):
        def nodes(t):
            state = dict(x, pitch=x["pitch"]+t*x["pitch_rate"], omega=x["omega"]+t*x["accel"])
            azimuth = psi+t*x["omega"]+.5*t*t*x["accel"]
            return probe("nodes", inputs(probe("motion", state), state, azimuth, turned, wind, wind, 0.)[0])

        measured = (nodes(dt)["position"]-nodes(-dt)["position"])/(2*dt)
        largest = max(largest, np.max(abs(measured-nodes(0.)["velocity"])))
    assert largest < 2e-7, largest
    print(f"Node velocity against the change of position, max absolute={largest:.3e}")


def pitched(probe, data, cases):
    from refined_moment import root_axes

    errors = defaultdict(float)
    beta, rate, psi = .37, -.14, cases["nodes"]["azimuth"]
    f = root_axes(np.array([psi]))[0]
    rot = rotation(beta)
    axis = rot @ np.array([np.cos(data["cone"]), 0, np.sin(data["cone"])])
    rigid = dict(zeros(INPUT["motion"]), pitch=beta, pitch_rate=rate, omega=1.2, accel=.08)
    motion = probe("motion", rigid)
    radius = data["hub"]+data["span"]
    station = np.outer(data["s"]+data["hub"], [0., 0., 1.])
    around = np.cross(axis, station)
    compare(errors, "rigid position", motion["position"], station.T)
    compare(errors, "rigid velocity", motion["velocity"], rigid["omega"]*around.T)
    compare(errors, "rigid acceleration", motion["acceleration"],
            (rigid["accel"]*around+rigid["omega"]**2*np.cross(axis, around)).T)
    load = cases["loads"]["load"]
    wind = cases["nodes"]["wind"]
    node, loads = inputs(motion, rigid, psi, np.zeros(49), wind, load, .015)
    nodes = probe("nodes", node)
    # The nodes are the aerodynamic centers beside the straight blade axis.
    ground, spin = f.T @ rot.T, rigid["omega"]*axis-[0, 0, rate]
    centers = data["inward"] @ data["offset"].T
    aside = ground @ np.cross(spin, centers).T
    vel = np.outer(f[1], -rigid["omega"]*np.cos(data["cone"])*radius) + aside
    compare(errors, "ground position", nodes["position"],
            data["apex"][:, None]+np.outer(f[2], radius)+ground @ centers.T)
    compare(errors, "ground velocity", nodes["velocity"], vel)
    compare(errors, "flow", np.stack([nodes["vx"], nodes["vy"]]), f[:2] @ (wind-vel))
    compare(errors, "theta", nodes["theta"], data["twist"]+beta)

    result = probe("loads", loads)
    density = data["outward"] @ load.T
    force = (density*[1, -1, 0]) @ rot.T
    couple = np.cross(data["offset"].T, force) + density[:, 2:]*[0, 0, 1]
    modal = sum(np.einsum("j,ja,aij->i", data["weight"], field, data[key])
                for field, key in ((force, "shape"), (couple, "rotation")))
    compare(errors, "modal", result["modal"], modal)
    compare(errors, "straight torque", result["torque"], result["rigid_torque"])
    # Rigid velocity of the blade axis is linear in radius. The transpose of the load interpolation
    # gives the quadrature weights and first moments conjugate to node densities.
    lever = ((data["s"]+data["hub"])*data["weight"]) @ data["outward"]
    power = (lever/radius*load[1]) @ (-f[1] @ (nodes["velocity"]-aside))
    power += rigid["omega"]*data["weight"] @ (couple @ axis)
    compare(errors, "shaft power", result["torque"]*rigid["omega"], power)
    # Change the root basis while keeping physical positions, section axes,
    # ground loads and gravity fixed. Components of every moment rotate together.
    baseline = probe("loads", dict(loads, pitch=0., acceleration=rot.T @ loads["acceleration"]))
    turned = probe("loads", dict(loads, angle=np.full(49, beta)))
    compare(errors, "rotated moments", turned["moments"], rot @ baseline["moments"])
    compare(errors, "rotated torque", turned["torque"], baseline["torque"])
    for key in ("myl", "physical"):
        compare(errors, "rotated "+key, turned[key], baseline[key])

    x = dict(cases["motion"], pitch=beta, pitch_rate=rate)
    motion = probe("motion", x)
    node, loads = inputs(motion, x, psi, cases["nodes"]["angle"], wind, load, .015)
    bent = probe("loads", loads)
    assert abs(bent["torque"]-bent["rigid_torque"]) > 1
    # The same deformed blade in coned axes, with the pitch as part of its pre-twist. The slope of the
    # tangent and the section angle are measured in these axes at any pitch.
    pitched_nodes = probe("nodes", node)
    probe.load(turned_back(data, beta))
    coned = dict(position=rot.T @ motion["position"], pitch=0.,
                 bent=np.einsum("ab,bcj,cd->adj", rot.T, motion["bent"], rot))
    unpitched = probe("nodes", dict(node, **coned, velocity=rot.T @ motion["velocity"]))
    base = probe("loads", dict(loads, **coned, acceleration=rot.T @ motion["acceleration"]))
    probe.load(data)
    for key, value in pitched_nodes.items():
        compare(errors, "coned "+key, value, unpitched[key])
    compare(errors, "coned moments", bent["moments"], rot @ base["moments"])
    for key in ("modal", "torque", "angle", "myl", "physical"):
        compare(errors, "coned "+key, bent[key], base[key])
    check_center_velocity(probe, dict(x, pitch_rate=0.), rigid, psi, node["angle"], wind)
    # Differentiate ground position and velocity along a physical trajectory.
    dq = x["v"]+rate*data["spin"] @ x["q"]
    ddq = x["dv"]+rate*data["spin"] @ dq

    def trajectory(t):
        pitch = beta+rate*t
        azimuth = psi+t*x["omega"]+.5*t*t*x["accel"]
        state = dict(x, pitch=pitch, omega=x["omega"]+t*x["accel"], q=x["q"]+t*dq+.5*t*t*ddq,
                     v=x["v"]+t*x["dv"])
        values = probe("motion", state)
        ground = root_axes(np.array([azimuth]))[0].T @ rotation(-pitch)
        return np.stack([ground @ values[k] for k in ("position", "velocity", "acceleration")])

    dt = 1e-5
    measured = (trajectory(dt)[:2]-trajectory(-dt)[:2])/(2*dt)
    truth = trajectory(0)[1:]
    np.testing.assert_allclose(measured, truth, atol=2e-8, rtol=2e-7)
    print(f"Pitched invariants max scaled={max(errors.values()):.3e}, "
          f"ground trajectory max absolute={np.max(abs(measured-truth)):.3e}")
    return dict(motion=x, nodes=node, loads=loads)


def derivatives(probe, cases, rng):
    for op, x in cases.items():
        errors = defaultdict(float)
        adjoint = 0.
        fields = OUTPUT[op]
        for trial in range(5):
            direction = {k: rng.normal(size=np.shape(v))*max(1., np.max(abs(v))) for k, v in x.items()}
            if op == "motion":
                direction["q"] = rng.normal(size=5)*[50, 12, 6, 2, 4]
            if op == "loads" and trial == 3:
                direction = dict(zeros(INPUT[op]), h=1.)
            if op != "motion" and trial == 4:
                direction = dict(zeros(INPUT[op]), angle=direction["angle"])
            seed = {k: rng.normal(size=shape) for k, shape in fields.items()}
            if op == "loads":
                for k in ("moments", "myl", "physical", "torque", "rigid_torque"):
                    seed[k] *= 1e-6
                seed["modal"] *= .001
            _, tangent, bar = probe.run(op, x, direction, seed)
            lhs = pack(fields, tangent) @ pack(fields, seed)
            rhs = pack(INPUT[op], direction) @ pack(INPUT[op], bar)
            gap = abs(lhs-rhs)/max(abs(lhs), abs(rhs), np.finfo(float).tiny)
            assert gap <= 1e-12, (op, trial, lhs, rhs, gap)
            adjoint = max(adjoint, gap)
            # Angle-only load changes are small relative to the inertial moments.
            # Resolve them above subtraction noise. Mixed changes need smaller
            # steps to resolve curvature of the torsion response.
            isolated = op == "loads" and trial == 4
            steps = (1e-4, 8e-5, 6e-5) if isolated else (3e-5, 1e-5, 3e-6)
            for step in steps:
                plus, minus = [probe(op, {k: v+sign*step*direction[k] for k, v in x.items()}) for sign in (1, -1)]
                for k, exact in tangent.items():
                    fd = (plus[k]-minus[k])/(2*step)
                    scale = max(1., np.max(abs(exact)))
                    errors[step] = max(errors[step], np.max(abs(fd-exact))/scale)
                    np.testing.assert_allclose(fd/scale, exact/scale, rtol=2e-7, atol=2e-8,
                                               err_msg=f"{op} {k} trial={trial} step={step}")
        print(f"{op} JVP max scaled " + " ".join(f"{s:g}={e:.3e}" for s, e in errors.items())
              + f", adjoint max relative={adjoint:.3e}")


def failures(probe, cases, data):
    x, node, loads = (cases[k] for k in INPUT)
    probe.run("motion", dict(x, q=np.full(5, 1e6)), error="tangent")
    probe.run("motion", dict(x, pitch_rate=np.nan), error="motion")
    probe.run("nodes", dict(node, wind=np.full(NODES, np.inf)), error="node")
    probe.run("nodes", dict(node, bent=np.zeros(BENT)), error="section")
    probe.run("loads", loads, station=0, error="load")
    probe.run("loads", loads, station=50, error="load")
    probe.run("loads", dict(loads, h=-1.), error="load")
    probe.run("loads", dict(loads, h=np.nan), error="load")
    probe.run("loads", dict(loads, bent=np.zeros(BENT)), error="section")
    probe.load(dict(data, stiffness=np.zeros((5, 5))))
    probe.run("loads", dict(loads, h=0.), error="singular")
    for bad in (dict(twist=data["twist"][1:]), dict(mass=-data["mass"]), dict(s=0 * data["s"]), dict(zone=data["zone"] + 0.5)):
        probe.load(dict(data, **bad))
        probe.run("motion", x, error="blade data")
    print("Error cases passed")


def main():
    if not (REFERENCE / "autonomous_checks.py").is_file():
        raise FileNotFoundError(f"Python blade reference required in {REFERENCE}")
    sys.path.insert(0, str(REFERENCE))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fst", type=Path)
    fst = parser.parse_args().fst.expanduser().resolve(strict=True)
    # SciPy's barycentric interpolators in the reference permute the abscissae.
    np.random.seed(714)
    data = blade_values(fst, REFERENCE.parent / "模态核验数据/停机模态复算.zip")
    rng = np.random.default_rng(714)
    with TemporaryDirectory() as folder:
        probe = Probe(Path(folder), data)
        cases = reference(probe, fst, rng)
        cases = pitched(probe, data, cases)
        derivatives(probe, cases, rng)
        failures(probe, cases, data)


if __name__ == "__main__":
    main()
