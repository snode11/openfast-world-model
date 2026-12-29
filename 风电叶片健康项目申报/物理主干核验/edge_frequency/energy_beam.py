"""Independent check of the edge frequency: Reissner beam from its potential energy.

Shares only the input files and the parked matrices with beam.py. The tangent stiffness is the
Hessian of the energy at static equilibrium, by automatic differentiation. Scaling the axial
stiffness separates the axial mode from the static stretch. Needs torch. Writes energy_beam.json.
"""
import json
from pathlib import Path
import sys
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "glue-codes/fast-farm/world_model"))
from build_physics import Blade, Turbine, lines, scalar

torch.set_default_dtype(torch.float64)
tensor = torch.tensor
ARCHIVE = HERE.parents[1] / "模态核验数据/停机模态复算.zip"
INPUTS = HERE / "case/FarmInputs"
TURBINE = Turbine(INPUTS / "FFTest_WT1.fst")
BLADE = Blade(TURBINE, ARCHIVE)
PITCH = np.deg2rad(float(scalar(lines(INPUTS / "NRELOffshrBsline5MW_Onshore_ElastoDyn_8mps.dat"), "BlPitch(1)")[1].group()))
CONE, TILT = np.deg2rad([TURBINE.cone, TURBINE.tilt])
OMEGA = TURBINE.speed * 2 * np.pi / 60
COUNT = len(BLADE.nodes)
FREE = 6 * COUNT - 6
SHAPE, SLOPE, WEIGHT, S, MU = (tensor(np.array(x)) for x in (BLADE.shape, BLADE.slope, BLADE.weight, BLADE.s, BLADE.line_mass))
STIFFNESS = tensor(np.array([np.diag(x) for x in TURBINE.section_stiffness]))
ROTARY = tensor(np.array([np.diag(x)[3:] for x in TURBINE.section_mass]))
TWIST = tensor(np.array(BLADE.turn[:, :3, :3]))
UP = tensor([0.0, 0.0, 1.0])


def skew(v):
    zero = torch.zeros_like(v[..., 0])
    rows = (zero, -v[..., 2], v[..., 1], v[..., 2], zero, -v[..., 0], -v[..., 1], v[..., 0], zero)
    return torch.stack(rows, -1).reshape(*v.shape[:-1], 3, 3)


def axial(m):
    return torch.stack([m[..., 2, 1], m[..., 0, 2], m[..., 1, 0]], -1)


def rotation(c):
    """Rotation of the Wiener-Milenkovic parameter 4 tan(angle / 4), through its quaternion."""
    q = c / 4
    square = (q * q).sum(-1)
    x = skew(2 * q / (1 + square)[..., None])
    return torch.eye(3) + 2 * ((1 - square) / (1 + square))[..., None, None] * x + 2 * x @ x


def pitched(v):
    c, s = np.cos(PITCH), np.sin(PITCH)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]) @ v


AXIS = pitched(np.array([np.cos(CONE), 0, np.sin(CONE)]))


def gravity(azimuth):
    side = np.array([-np.sin(CONE) * np.cos(azimuth), np.sin(azimuth), np.cos(CONE) * np.cos(azimuth)])
    return -TURBINE.gravity * (np.sin(TILT) * AXIS + np.cos(TILT) * pitched(side))


def energy(q, omega, g, axial_scale):
    nodal = torch.cat([torch.zeros(6), q]).reshape(COUNT, 6)
    u, du = SHAPE @ nodal[:, :3], SLOPE @ nodal[:, :3]
    turn, rate = torch.func.jvp(rotation, (SHAPE @ nodal[:, 3:],), (SLOPE @ nodal[:, 3:],))
    frame = turn @ TWIST
    strain = torch.einsum("jia,ji->ja", frame, du + UP) - UP
    curvature = torch.einsum("jia,ji->ja", frame, axial(rate @ turn.transpose(1, 2)))
    force = STIFFNESS[:, :3] * tensor([1.0, 1.0, axial_scale])
    density = 0.5 * (force * strain**2 + STIFFNESS[:, 3:] * curvature**2).sum(-1)
    density = density + 0.5 * (STIFFNESS[:, 3] + STIFFNESS[:, 4]) * strain[:, 2] * curvature[:, 2] ** 2
    place = u + (S + TURBINE.hub)[:, None] * UP
    a = tensor(AXIS)
    density = density - 0.5 * omega**2 * MU * ((place**2).sum(-1) - (place @ a) ** 2) - MU * (place @ tensor(g))
    density = density - 0.5 * omega**2 * (ROTARY * torch.einsum("jia,i->ja", frame, a) ** 2).sum(-1)
    return (WEIGHT * density).sum()


def matrices(omega, g, axial_scale=1.0):
    """Mass, Coriolis, damping and tangent stiffness for small motions about the static equilibrium."""
    f = lambda x: energy(x, omega, g, axial_scale)
    q = torch.zeros(FREE)
    for _ in range(12):
        step = torch.linalg.solve(torch.func.hessian(f)(q), torch.func.grad(f)(q))
        q = q - step
        if abs(step).max() < 1e-13:
            break
    else:
        raise ArithmeticError("no static equilibrium")
    basis = np.eye(FREE)  # nodal small rotations instead of rotation parameters
    for j, c in enumerate(q.reshape(-1, 6)[:, 3:]):
        columns = [axial(torch.func.jvp(rotation, (c,), (e,))[1] @ rotation(c).T) for e in torch.eye(3)]
        i = 6 * j + 3
        basis[i : i + 3, i : i + 3] = np.linalg.inv(torch.stack(columns, -1).numpy())
    stiffness = basis.T @ torch.func.hessian(f)(q).numpy() @ basis
    mass = BLADE.mass[6:, 6:]
    block = np.zeros((6, 6))
    block[:3, :3] = 2 * omega * skew(tensor(AXIS)).numpy()
    coriolis = np.kron(mass[::6, ::6], block)
    damping = BLADE.assemble(TURBINE.damping[:, None] * TURBINE.section_stiffness)[6:, 6:]
    return mass, coriolis, damping, stiffness, q.numpy()


def edge(mass, rate, stiffness):
    """Damped edge frequency (Hz) by Newton iteration on the scaled quadratic eigenproblem."""
    scale = 1 / np.sqrt(np.diag(stiffness))
    m, c, k = (scale[:, None] * x * scale for x in (mass, rate, stiffness))
    root, x = 2j * np.pi * 1.0967 - 0.032, np.ones(FREE, complex)
    for _ in range(5):
        x = np.linalg.solve(root**2 * m + root * c + k, m @ x)
        x /= np.linalg.norm(x)
    for _ in range(20):
        y = np.linalg.solve(root**2 * m + root * c + k, (2 * root * m + c) @ x)
        step = (x.conj() @ x) / (x.conj() @ y)
        x = y / np.linalg.norm(y)
        root -= step
        if abs(step) < 1e-13:
            return root.imag / (2 * np.pi)
    raise ArithmeticError("edge root did not converge")


def main():
    still = np.zeros(3)
    m, g, c, k, q = matrices(OMEGA, still)
    base = edge(m, g + c, k)
    result = dict(no_gravity_hz=base, tip_m=q[-6:-3].tolist())
    angles = 2 * np.pi * np.arange(11) / 11
    phases = [edge(m, g + c, k) for m, g, c, k, _ in (matrices(OMEGA, gravity(a)) for a in angles)]
    result |= dict(azimuth_deg=np.rad2deg(angles).tolist(), static_azimuth_hz=phases, static_azimuth_mean_hz=float(np.mean(phases)))

    def variants(m, g, c, k):
        cut = g.copy()
        cut[2::6] = cut[:, 2::6] = 0  # no Coriolis exchange with axial motion
        return np.array([edge(m, x + c, k) for x in (g, cut, 0 * g)])

    start = variants(m, g, c, k)
    result["axial_stiffness"] = []
    for factor in (2.0, 10.0):
        change = 1000 * (variants(*matrices(OMEGA, still, factor)[:4]) - start) / (1 - 1 / factor)
        names = ("mode_and_stretch_mHz", "stretch_only_mHz", "no_coriolis_mHz")
        result["axial_stiffness"].append(dict(factor=factor, **dict(zip(names, change.tolist()))))
    reference = json.loads((HERE / "results.json").read_text())["budget"]["controls"]
    result["minus_beam_py_mHz"] = dict(
        no_gravity=1000 * (base - reference["no_g"]["fd_hz"]),
        largest_static_azimuth=1000 * float(max(abs(np.array(phases) - reference["static_phase_fd_hz"]))),
        static_azimuth_mean=1000 * float(np.mean(phases) - np.mean(reference["static_phase_fd_hz"])),
    )
    (HERE / "energy_beam.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
