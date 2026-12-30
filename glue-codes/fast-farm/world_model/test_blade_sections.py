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
from build_physics import Blade, Turbine

HERE = Path(__file__).resolve().parent
REFERENCE = HERE.parents[2] / "风电叶片健康项目申报" / "物理主干核验"
SOURCE = HERE.parent / "src/FAST_Farm_WorldModel_Blade.f90"
STATIONS = (3, 49)
NODES = (3, 19)
BENT = (3, 3, 49)
INPUT = {
    "motion": dict(q=5, v=5, dv=5, omega=(), accel=(), pitch=(), pitch_rate=(), azimuth=(), rate_y=(), acc_y=()),
    "nodes": dict(position=STATIONS, velocity=STATIONS, bent=BENT, angle=49, pitch=(), azimuth=(), omega=(),
                  pitch_rate=(), wind=NODES, yaw=(), rate_y=()),
    "loads": dict(position=STATIONS, acceleration=STATIONS, bent=BENT, angle=49, pitch=(), azimuth=(), h=(), load=NODES,
                  q=5, omega=(), accel=(), pitch_rate=(), rate_y=(), acc_y=()),
}
OUTPUT = {
    "motion": dict(position=STATIONS, velocity=STATIONS, acceleration=STATIONS, bent=BENT),
    "nodes": dict(position=NODES, velocity=NODES, relative=NODES, vx=19, vy=19, theta=19),
    "loads": dict(modal=5, torque=(), rigid_torque=(), moments=STATIONS, angle=49, myl=(), physical=(), vertical=()),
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
      case ('shortening')
         block
            real(kind(1d0)) :: x(19), r(6), jac(6,19)
            read(*,*) x
            call shortening_terms(m,x(:5),x(6:10),x(11:15),x(16),x(17),x(18),x(19),r,jac)
            write(*,*) r,jac
         end block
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
    return (dict(common, velocity=motion["velocity"], omega=x["omega"], pitch_rate=x["pitch_rate"], wind=wind,
                 yaw=0., rate_y=x["rate_y"]),
            dict(common, acceleration=motion["acceleration"], h=h, load=load, rate_y=x["rate_y"], acc_y=x["acc_y"],
                 **{k: x[k] for k in ("q", "omega", "accel", "pitch_rate")}))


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
                     accel=state.accel[0], pitch=0., pitch_rate=0., azimuth=azimuth, rate_y=0., acc_y=0.)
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
            twist = rotor.principal[j]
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
    for name in ("slope", "turning"):
        out[name] = np.einsum("ab,b...->a...", back[:2, :2], data[name])
    out["offset"] = back @ data["offset"]
    for name in ("rotary", "bending"):
        turn = back[: len(data[name]), : len(data[name])]
        out[name] = np.einsum("ab,bcj,dc->adj", turn, data[name], turn)
    return out


def section_loads(data, x):
    """Section axes, their spin about the tangent and air force per length of a `loads` input, station first.

    The axes and the force are along the pitched root axes.
    """
    rot = rotation(x["pitch"])
    normal, tangential, _ = x["load"] @ data["outward"].T
    axes, spins, force = [], [], []
    for j, bent in enumerate(np.moveaxis(x["bent"], -1, 0)):
        # Find the turn about the tangent that gives the section angle by Newton's method on the angle itself.
        spin = 0.
        for _ in range(50):
            level = rot.T @ bent @ rotation(spin) @ rot
            gap = x["angle"][j] - np.arctan2(-level[0, 1], level[1, 1])
            spin += gap
            if abs(gap) < 1e-15:
                break
        assert abs(gap) < 1e-14, gap
        spins.append(spin)
        axes.append(bent @ rotation(spin))
        along = rot.T @ axes[-1][:, 2]
        slope = np.arctan2(along[0], along[2])
        force.append(rot @ [normal[j] * np.cos(slope), -tangential[j], -normal[j] * np.sin(slope)])
    return np.array(axes), np.array(spins), np.array(force)


def outboard(density, s):
    steps = (density[1:] + density[:-1]) / 2 * np.diff(s)[:, None]
    return np.vstack([np.cumsum(steps[::-1], 0)[::-1], 0 * steps[:1]])


def check_tables(data, fst, archive):
    """Rotary inertia, bending stiffness and extension-twist against the matrices of BeamDyn and the material table."""
    turbine = Turbine(fst)
    blade, sections = Blade(turbine, archive), turbine.section_stiffness
    # The section y axis projects both moments. Rotate the material compliance independently of EI and GJ.
    angle = data["principal"]
    axes = np.stack([rotation(-a) for a in angle])
    fitted = blade.turn[:, 3:, 3:]
    compliance = (axes / data["rigidity"].T[:, None, :]) @ axes.transpose(0, 2, 1)
    direct = np.linalg.inv(fitted @ sections[:, 3:, 3:] @ fitted.transpose(0, 2, 1))
    error = np.max(abs(compliance-direct), axis=(1, 2)) / np.max(abs(direct), axis=(1, 2))
    print("Max principal angle error (deg)", np.rad2deg(abs(angle-np.arctan2(fitted[:, 0, 1], fitted[:, 0, 0]))).max(),
          "max relative compliance error", error.max())
    np.testing.assert_allclose(axes[:, :, 1], fitted[:, :, 1], atol=1e-14, rtol=0)
    assert error.max() < 1e-13
    rest = sections.copy()
    rest[:, 3:5, 3:5] = 0
    # `bending` belongs to the change of the tangent, which is a quarter turn from that of the rotations.
    quarter = np.array([[0, -1], [1, 0]])
    bending = np.einsum("ab,bcj,dc->adj", quarter, data["bending"], quarter)
    gaps = {}
    for name, table, shape, native in (("rotary", data["rotary"], blade.shape, blade.mass),
                                       ("bending", bending, blade.slope, blade.stiffness-blade.assemble(rest))):
        ours = np.einsum("j,ja,jb,cdj->acbd", data["weight"], shape, shape, table)
        part = slice(3, 3+len(table))
        native = native.reshape(6, 6, 6, 6)[:, part, :, part]
        gaps[name] = np.max(abs(ours-native))/np.max(abs(native))
    stretch = (sections[:, 3, 3]+sections[:, 4, 4])/sections[:, 2, 2]
    gaps["stretch"] = np.max(abs(data["stretch"]/stretch-1))
    assert max(gaps.values()) < 1e-6, gaps
    print("Station tables against BeamDyn, max relative " + " ".join(f"{k}={v:.3e}" for k, v in gaps.items()))


def check_couplings(probe, data, x):
    """Rotary inertia, extension-twist, axial air load and turned bending stiffness against their definitions."""
    from refined_moment import root_axes

    axes, spin, air = section_loads(data, x)
    full = probe("loads", x)
    s, w, gain = data["s"], data["weight"], 1 + x["h"]*data["zone"]
    rot, frame = rotation(x["pitch"]), root_axes(np.array([x["azimuth"]]))[0]

    # The modal force is the gradient of the work of the air load and of the bending energy, by the complex step.
    # The curvature is the change of the tangent along the section axes of the bent blade.
    def energy(q, bent=True):
        slope, turning = (np.einsum("aij,i->ja", data[k], q) for k in ("slope", "turning"))
        about = np.einsum("aij,i->ja", data["rotation"], q)
        a, b = about[:, 1], -about[:, 0]
        c = np.sqrt(1 - a*a - b*b)
        change = np.column_stack((turning, -(a*turning[:, 0] + b*turning[:, 1])/c))
        first = np.column_stack((1 - a*a/(1+c), -a*b/(1+c), -a))
        second = np.column_stack((-a*b/(1+c), 1 - b*b/(1+c), -b))
        exact = np.column_stack(((first*change).sum(1), (second*change).sum(1)))
        # The section keeps its stiffness along its own axes, which have turned about the tangent.
        along = np.column_stack((np.cos(spin)*exact[:, 0] + np.sin(spin)*exact[:, 1],
                                 np.cos(spin)*exact[:, 1] - np.sin(spin)*exact[:, 0]))
        bending = [np.einsum("ja,abj,jb->j", k, data["bending"], k) for k in (along, turning)]
        return w @ (outboard(air, s)[:, 2]*(slope**2).sum(1) + gain*(bending[0]-bending[1]))/2

    straight = probe("loads", dict(x, q=np.zeros(5)))
    force = -np.array([energy(x["q"] + 1e-30j*e).imag for e in np.eye(5)])/1e-30
    gaps = dict(modal=np.max(abs(full["modal"]-straight["modal"]-force))/np.max(abs(force)))

    # Without its rotary inertia the blade misses the moments of the rate of change of the angular momentum.
    probe.load(dict(data, rotary=0*data["rotary"]))
    light = probe("loads", x)
    probe.load(data)

    def momentum(t):
        pitch, omega = x["pitch"]+t*x["pitch_rate"], x["omega"]+t*x["accel"]
        azimuth = x["azimuth"]+t*x["omega"]+.5*t*t*x["accel"]
        ground = root_axes(np.array([azimuth]))[0].T @ rotation(-pitch)
        cone = data["cone"]
        spin = omega*rotation(pitch) @ [np.cos(cone), 0, np.sin(cone)] - [0, 0, x["pitch_rate"]]
        return np.einsum("ab,jbc,cdj,jed,e->ja", ground, axes, data["rotary"], axes, spin)

    dt = 1e-4
    couple = -(momentum(dt)-momentum(-dt))/(2*dt) @ frame.T @ rot.T
    expected = outboard(couple, s)
    gaps["rotary"] = np.max(abs((full["moments"]-light["moments"]).T-expected))/np.max(abs(expected))

    # The torsion displacement with the added stiffness of the axial force minus the one without.
    probe.load(dict(data, stretch=1e-30*data["stretch"]))
    plain = probe("loads", x)
    probe.load(data)
    total = air+data["mass"][:, None]*(-data["gravity"]*rot @ frame[:, 2]-x["acceleration"].T)
    axial = np.einsum("ja,ja->j", outboard(total, s), axes[:, :, 2])
    twisting = np.einsum("aj,ja->j", full["moments"], axes[:, :, 2])
    g = data["gradient"]
    stiffness = data["stiffness"]+x["h"]*data["dk"]
    added = g.T @ (g*(w*data["stretch"]*axial)[:, None])
    turned = [data["nodal"][:, 1:] @ np.linalg.solve(k, g.T @ (w*twisting)) for k in (stiffness+added, stiffness)]
    expected = turned[0]-turned[1]
    gaps["twist"] = np.max(abs(full["angle"]-plain["angle"]-expected))/np.max(abs(expected))
    assert min(np.max(abs(force)), np.max(abs(couple))) > 1 and np.max(abs(expected)) > 1e-5
    print("Couplings against their definitions, max relative " + " ".join(f"{k}={v:.3e}" for k, v in gaps.items()))
    assert gaps["modal"] < 1e-11 and gaps["rotary"] < 1e-7 and gaps["twist"] < 1e-9, gaps


def check_spin(probe, data, node, x):
    """What a section angle changes on a fixed bent blade: it turns the sections, but not their tangents."""
    change = 0.01*np.sin(np.linspace(0, 3, 49))

    def difference(op, state, **values):
        probe.load(dict(data, **values))
        first, second = (probe(op, dict(state, angle=state["angle"]+turn)) for turn in (0, change))
        probe.load(data)
        return {k: np.max(abs(second[k]-first[k]))/np.max(abs(first[k])) for k in first}

    # Without parts beside the axis the sections turn in place, so neither the load directions nor the
    # nodes move. The forces of the bent stiffness are the only ones left that see the turn.
    plain = dict(offset=0*data["offset"], rotary=0*data["rotary"])
    even = np.eye(2)[..., None]*data["bending"][0, 0]
    still, alike = difference("loads", x, **plain), difference("loads", x, **plain, bending=even)
    placed = difference("nodes", node, offset=plain["offset"])
    gaps = dict(moments=still["moments"], torque=still["torque"], position=placed["position"], velocity=placed["velocity"],
                vx=placed["vx"], modal_of_even_stiffness=alike["modal"])
    assert max(gaps.values()) <= 1e-12 and still["modal"] > 1e-6, (gaps, still["modal"])
    print("Section angle on a fixed tangent, max relative " + " ".join(f"{k}={v:.3e}" for k, v in gaps.items()))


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


def shortening_energy(data, q, v, omega, pitch, yaw_spin=None):
    """Direct kinetic integral in pitching axes. Also accepts complex perturbations."""
    def integral(x):
        return np.r_[0, np.cumsum((x[:-1] + x[1:]) * np.diff(data["s"]) / 2)]

    slope, speed = (np.einsum("ais,i->as", data["slope"], u) for u in (q, v))
    sigma = integral((slope**2).sum(0) / 2)
    rate = integral((slope * speed).sum(0))
    wx, wy = omega * np.cos(data["cone"]) * np.array([np.cos(pitch), np.sin(pitch)])
    if yaw_spin is not None:
        wx, wy = np.array([wx, wy]) + yaw_spin[:2]
    (x, y), (dx, dy) = (np.einsum("ais,i->as", data["shape"][:2], u) for u in (q, v))
    return (data["mass"] * data["weight"]) @ (sigma * (wx * dy - wy * dx) - rate * (wx * y - wy * x))


def check_shortening(probe, data, fst):
    """Euler-Lagrange residual from complex-step energy gradients along a prescribed trajectory."""
    from autonomous_checks import Rotor

    with patch("openfast_toolbox.io.TurbSimFile", return_value=None):
        rotor = Rotor(fst.parents[2], None, 5, "nodes")

    def evaluate(x):
        request = "shortening 25\n" + " ".join(map(str, x)) + "\n"
        result = subprocess.run(["./probe"], cwd=probe.folder, input=request, text=True, stdout=subprocess.PIPE, check=True)
        values = np.fromstring(result.stdout, sep=" ")
        return values[:6], values[6:].reshape(6, 19, order="F")

    rng = np.random.default_rng(513)
    worst = np.zeros(3)
    for omega, alpha, rate in [(1.2, 0., 0.), (1.1, -.25, .18), (0., .4, -.1)]:
        q, v, acc = rng.normal(size=(3, 5)) * [[100, 30, 8, 4, 5], [70]*5, [150]*5]
        beta = .23
        x = np.r_[q, v, acc, omega, alpha, beta, rate]
        r, jac = evaluate(x)

        def gradient(t):
            z = np.r_[q + t*v + .5*t*t*acc, v + t*acc, omega + t*alpha]
            return np.array([shortening_energy(data, u[:5], u[5:10], u[10], beta + rate*t).imag / 1e-20
                             for u in z + 1j*1e-20*np.eye(11)])

        dt = 5e-4
        dp = (gradient(-2*dt) - 8*gradient(-dt) + 8*gradient(dt) - gradient(2*dt)) / (12*dt)
        expected = dp[5:] - np.r_[gradient(0)[:5], 0.]
        np.testing.assert_allclose(r, expected, atol=2e-10, rtol=2e-10)
        np.testing.assert_allclose(jac[:5, 16], jac[5, 10:15], atol=1e-14, rtol=1e-14)
        cross, force, torque = rotor.shortening(q[None, None], v[None, None], np.array([omega]), beta, rate)
        offline = np.r_[alpha*cross.ravel() - force.ravel(), cross.ravel() @ acc - torque[0]]
        np.testing.assert_allclose(r, offline, atol=1e-12, rtol=1e-12)
        direction = rng.normal(size=19) * np.maximum(1, abs(x))
        fd = (evaluate(x + 1e-5*direction)[0] - evaluate(x - 1e-5*direction)[0]) / 2e-5
        np.testing.assert_allclose(jac @ direction, fd, atol=2e-8, rtol=2e-7)
        worst = np.maximum(worst, [max(abs(r - expected)), max(abs(r - offline)), max(abs(jac @ direction - fd))])
    print("Shortening max absolute errors (energy, offline, Jacobian)", worst)


def derivatives(probe, cases, rng):
    for op, x in cases.items():
        errors = defaultdict(float)
        adjoint = 0.
        fields = OUTPUT[op]
        for trial in range(5):
            direction = {k: rng.normal(size=np.shape(v))*max(1., np.max(abs(v))) for k, v in x.items()}
            if op != "nodes":
                direction["q"] = rng.normal(size=5)*[50, 12, 6, 2, 4]
            if op == "loads" and trial == 3:
                direction = dict(zeros(INPUT[op]), h=1.)
            if op != "motion" and trial == 4:
                direction = dict(zeros(INPUT[op]), angle=direction["angle"])
            seed = {k: rng.normal(size=shape) for k, shape in fields.items()}
            if op == "loads":
                for k in ("moments", "myl", "physical", "torque", "rigid_torque", "vertical"):
                    seed[k] *= 1e-6
                seed["modal"] *= .001
            _, tangent, bar = probe.run(op, x, direction, seed)
            lhs = pack(fields, tangent) @ pack(fields, seed)
            rhs = pack(INPUT[op], direction) @ pack(INPUT[op], bar)
            gap = abs(lhs-rhs)/max(abs(lhs), abs(rhs), np.finfo(float).tiny)
            assert gap <= 1e-12, (op, trial, lhs, rhs, gap)
            adjoint = max(adjoint, gap)
            # Angle-only load changes are small relative to the inertial moments, because the section turns
            # about its tangent. Resolve them above subtraction noise with larger steps, whose error of
            # second order the difference over the double step removes. Mixed changes need smaller
            # steps to resolve curvature of the torsion response.
            isolated = op == "loads" and trial == 4
            steps = (3e-4, 2.4e-4, 1.8e-4) if isolated else (3e-5, 1e-5, 3e-6)
            for step in steps:
                def difference(size):
                    ends = [probe(op, {k: v+sign*size*direction[k] for k, v in x.items()}) for sign in (1, -1)]
                    return {k: (ends[0][k]-ends[1][k])/(2*size) for k in tangent}

                near = difference(step)
                far = difference(2*step) if isolated else near
                for k, exact in tangent.items():
                    fd = near[k]+(near[k]-far[k])/3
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
    probe.run("loads", dict(loads, q=np.full(5, 1e6)), error="tangent")
    probe.run("loads", dict(loads, omega=np.nan), error="load")
    # Without any force along the blade nothing adds to the torsional stiffness.
    probe.load(dict(data, stiffness=np.zeros((5, 5)), gravity=0.))
    probe.run("loads", dict(loads, h=0., load=np.zeros(NODES), acceleration=np.zeros(STATIONS)), error="singular")
    lopsided = data["rotary"] + np.array([[0, 1, 0], [0, 0, 0], [0, 0, 0]])[..., None]
    for bad in (dict(twist=data["twist"][1:]), dict(mass=-data["mass"]), dict(s=0 * data["s"]), dict(zone=data["zone"] + 0.5),
                dict(stretch=0 * data["stretch"]), dict(rotary=-data["rotary"]), dict(rotary=lopsided),
                dict(bending=-data["bending"])):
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
    archive = REFERENCE.parent / "模态核验数据/停机模态复算.zip"
    data = blade_values(fst, archive)
    check_tables(data, fst, archive)
    rng = np.random.default_rng(714)
    with TemporaryDirectory() as folder:
        probe = Probe(Path(folder), data)
        check_shortening(probe, data, fst)
        cases = reference(probe, fst, rng)
        cases = pitched(probe, data, cases)
        check_couplings(probe, data, cases["loads"])
        check_spin(probe, data, cases["nodes"], cases["loads"])
        derivatives(probe, cases, rng)
        failures(probe, cases, data)


if __name__ == "__main__":
    main()
