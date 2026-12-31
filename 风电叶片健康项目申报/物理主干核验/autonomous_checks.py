"""Check the rotor and blade equations under their own aerodynamic loads, without native loads.

The loads of all three blades follow from the wind box and the computed motion by the blade element
model of refined_moment.py. Torsion is the static balance of the computed loads and of the rotary
inertia of the sections, with the stiffening by the axial force. With computed loads the blade
equations also contain the work of the axial air load and the exact bending curvature.
The Coriolis term of bending shortening couples the modal and shaft accelerations. The only
native time series read by the model is the generator torque, which the controller supplies; the
pitch is zero in these runs. The rotor either turns freely or, to separate its errors from those of
the blades, follows the native azimuth and speed. The native motion, loads, moments and shaft torque
serve for comparison only.

The same integrator with the native loads on the linear beam is compared with the compiled model, and
shows what a second edgewise mode changes. Nothing is fitted. Writes JSON to stdout.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from multiprocessing import get_context
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace

import numpy as np

from fortran_checks import DRIVERS, NMODE, PERTURBATIONS, Backend, drivers, gate, start_checks
from moment_budget import SPANS
from moment_checks import DT, STATION, error, rms
from physics_checks import RPM
from refined_moment import EDGE as BRANCH_EDGE, FARM_STEP, TILT, Model, SkewedElement, root_axes, section_angle
from structure_checks import (
    MATRICES, SUBSTEPS, Blade, Case, Structure, Turbine, compare, half_difference, native_seen, seen, shaft, simulate,
)
from build_physics import pick_modes, structure

LAST = 400  # last compared sample, 10 s
SEEDS = {"diagnostics": 73}  # folder of the seed 73 runs; the others are named after their seed
SPEED_TOLERANCE = 1e-7  # modal speed; about 3e-9 m/s at the tip
HOLD = 10  # iterations after which a node that reaches the lower inflow branch stays on it


def sample_clock(time):
    """Times at which samples read the wind.

    The native inflow of a sample at the end of the first farm step still belongs to that step. The box
    clock jumps there only, so all other samples keep their time.
    """
    return np.where(abs(time - FARM_STEP) < 1e-6, time - 2e-6, time)


class NodeElement(SkewedElement):
    """The blade element model of refined_moment.py for all nodes at once, with AeroDyn's skewed wake.

    AeroDyn measures the skew angle and its direction from the relative flow averaged over the nodes
    of all blades, does not correct the tip node, whose induction is fixed, and bounds the induction
    factors and the skew correction. With `fixed_skew` the angle is the shaft tilt, the direction is
    vertical, the tip node is corrected and nothing is bounded, as in refined_moment.py.
    """

    def __init__(self, folder, fixed_skew=False):
        super().__init__(folder)
        self.fixed_skew = fixed_skew
        # All polar splines on the union of their breakpoints, where they keep the same polynomials.
        knots = np.unique(np.concatenate([x.x for x in self.polars]))
        width = np.diff(knots)
        parts = []
        for spline in self.polars:
            start = [spline(knots[:-1], order) for order in range(4)]
            parts.append(np.stack([start[0], start[1], start[2] / 2, start[3] / 6]))
        table = np.stack(parts, 2)  # (power, interval, foil, coefficient)
        self.inner = np.arange(1, 18)

        class Columns:
            """Polars of several nodes, picked by the foil number of every column."""

            def __getitem__(self, foils):
                def value(alpha):
                    at = np.clip(np.searchsorted(knots, alpha, "right") - 1, 0, len(width) - 1)
                    a, b, c, d = table[:, at, np.broadcast_to(foils, alpha.shape)]
                    x = (alpha - knots[at])[..., None]
                    return a + x * (b + x * (c + x * d))

                return value

        self.polars, self.foil = Columns(), self.bem.foil

    def solve(self, i, vx, vy, theta, allowed=None):
        """AeroDyn's choice of the inflow branch, except that nodes outside `allowed` take the lower one.

        The load jumps where the upper branch ends, so a time step across that point may have no
        solution that satisfies the choice. The lower branch exists on both sides.
        """
        first, last = self.upper_residuals(i, vx, vy, theta)
        upper = first * last < 0
        return super().solve(i, vx, vy, theta, upper if allowed is None else upper & allowed)

    def __call__(self, vx, vy, theta, skew, branch=None):
        """`skew` holds the skew angle and the cosine between blade and skew direction of every row."""
        load, used, i = np.zeros((3, *vx.shape)), np.ones(vx.shape, bool), self.inner
        axial, swirl = np.ones_like(vx), np.zeros_like(vx)
        axial[:, i], swirl[:, i], used[:, i] = self.solve(
            i, vx[:, i], vy[:, i], theta[:, i], None if branch is None else branch[:, i]
        )
        if not self.fixed_skew:
            axial, swirl = np.clip(axial, -1, 1.5), np.clip(swirl, -1, 1)
        chi = (0.6 * axial + 1) * skew[0][:, None]
        if not self.fixed_skew:
            chi = np.minimum(chi, np.pi / 2)
        lean = np.tan(chi / 2) * self.bem.r / self.bem.r[-1] * skew[1][:, None]
        lean[:, 0] = 0
        lean[:, -1] *= self.fixed_skew
        axial = axial * (1 + 15 * np.pi / 32 * lean)
        ux, uy = vx * (1 - axial), vy * (1 + swirl)
        phi, chord = np.arctan2(ux, uy), self.bem.chord
        cl, cd, cm = np.moveaxis(self.polars[self.foil](np.rad2deg(phi - theta)), -1, 0)
        pressure = 0.5 * 1.225 * (ux**2 + uy**2) * chord
        load[0] = pressure * (cl * np.cos(phi) + cd * np.sin(phi))
        load[1] = pressure * (cl * np.sin(phi) - cd * np.cos(phi))
        load[2] = pressure * chord * cm
        return load, used


def mode_shapes(blade, count):
    """First count mass-normalized shapes in the physics model's mode order."""
    chosen = pick_modes(blade)[1][:, :count]
    return chosen.reshape(len(blade.nodes), 6, -1)


def outer_integral(density, s):
    """Integral of a sectional density (row, station, 3) from every station to the tip."""
    step = (density[:, 1:] + density[:, :-1]) / 2 * np.diff(s)[:, None]
    out = np.zeros_like(density)
    out[:, :-1] = np.cumsum(step[:, ::-1], 1)[:, ::-1]
    return out


def rotation_matrices(turbine, beam):
    """Station data of the rotations: rotary inertia, bending stiffness and gain of torsional stiffness.

    The matrices are along the section axes without pre-twist. The gain is per unit of axial force.
    """
    turn, stiffness = beam.turn[:, :3, :3], turbine.section_stiffness
    rotary, bending = (turn @ x[:, 3:, 3:] @ turn.swapaxes(1, 2) for x in (turbine.section_mass, stiffness))
    return rotary, bending[:, :2, :2], (stiffness[:, 3, 3] + stiffness[:, 4, 4]) / stiffness[:, 2, 2]


def rotary_couple(rotary, axes, speed, change):
    """Couple per length (row, station, 3) of sections that turn at `speed` (row, 3) with its rate `change`."""
    inertia = axes @ rotary @ axes.swapaxes(-1, -2)
    spun, driven = (np.einsum("rjab,rb->rja", inertia, x) for x in (speed, change))
    return -driven - np.cross(speed[:, None], spun)


def turned_section(bent, angle, turn=None):
    """Section axes with the given section angle, and the turn that a bent section makes to get them.

    The section turns about its own tangent, which therefore stays. The turn, its spin, differs from the
    section angle by the turning of the y axis in bending. `turn` holds the pitch rotations (row, 3, 3)
    if the axes are along root axes that pitch; the section angle is that in axes that do not.
    """
    level = bent if turn is None else np.einsum("rba,rjbc,rcd->rjad", turn, bent, turn)
    cos, sin = np.cos(angle), np.sin(angle)
    x, y = (cos * level[..., 0, k] + sin * level[..., 1, k] for k in (0, 1))
    spin = np.arctan2(y, x)
    cos, sin, zero = np.cos(spin), np.sin(spin), 0 * spin
    about = np.stack([cos, -sin, zero, sin, cos, zero, zero, zero, zero + 1], -1).reshape(*spin.shape, 3, 3)
    return bent @ about, spin


class BeamElement:
    """Section moments as BeamDyn forms them, with the fifth-order element that spans the blade.

    The loads per length become forces and couples at the six nodes of the element. Their moments
    about each node are summed from the tip and interpolated to the stations with the shape functions.
    """

    def __init__(self, s, order=5):
        inner = np.polynomial.legendre.Legendre.basis(order).deriv().roots()
        self.s, self.nodes = s, (np.concatenate([[-1], np.sort(inner.real), [1]]) + 1) / 2 * s[-1]
        n = self.nodes
        self.shape = np.stack([
            np.prod([(s - n[j]) / (n[i] - n[j]) for j in range(order + 1) if j != i], 0) for i in range(order + 1)
        ])
        self.weight = np.zeros(len(s))
        self.weight[1:] += np.diff(s) / 2
        self.weight[:-1] += np.diff(s) / 2
        self.fit = np.linalg.pinv(self.shape.T)  # nodal values of a quintic given at the stations

    def moments(self, force, couple, place):
        """Moments (row, station, 3) of loads per length; all arguments have this shape."""
        f, m = (np.einsum("ij,j,rjc->ric", self.shape, self.weight, x) for x in (force, couple))
        r = np.einsum("ik,rkc->ric", self.fit, place)
        nodal = [(np.cross(r[:, i:] - r[:, [i]], f[:, i:]) + m[:, i:]).sum(1) for i in range(len(self.nodes))]
        return np.einsum("ij,irc->rjc", self.shape, np.array(nodal))


def radial_weights(radii, count):
    """Map nodal wind to equal-width band means and interpolate the means back to the nodes.

    Each component is piecewise linear between the aerodynamic nodes. The end bands supply
    constant values outside the range of the band centers, as in Model.nodal_wind.
    """
    edges = np.linspace(radii[0], radii[-1], count + 1)
    centers = (edges[:-1] + edges[1:]) / 2
    basis = np.eye(len(radii))
    means = []
    for left, right in zip(edges, edges[1:]):
        points = np.r_[left, radii[(left < radii) & (radii < right)], right]
        values = np.stack([np.interp(points, radii, row) for row in basis], 1)
        means.append(np.diff(points) @ ((values[:-1] + values[1:]) / 2) / (right - left))
    back = np.stack([np.interp(radii, centers, row) for row in np.eye(count)], 1)
    return back @ np.array(means)


class Rotor:
    """Equations of the rotor, the shaft and three blades for many runs at once (run, blade, ...)."""

    def __init__(self, archive, wind, modes, bands, fixed_skew=False, azimuth_count=0):
        from openfast_toolbox.io import TurbSimFile

        inputs = archive / "baseline-inputs"
        self.turbine = t = Turbine(inputs / "FarmInputs/FFTest_WT1.fst")
        beam = Blade(t, MATRICES)
        shapes = mode_shapes(beam, modes)
        self.model = m = Structure(t, beam, shapes)
        self.rotary, self.bending, self.stretch = rotation_matrices(t, beam)
        self.curving = np.einsum("jk,kai->jai", beam.slope, shapes[:, 3:5])  # derivative of the bending rotations
        self.static = Model(archive, TurbSimFile(str(wind)))  # wind box and static torsion data
        self.element, self.bands = NodeElement(self.static.folder, fixed_skew), bands
        if azimuth_count and bands == "nodes":
            raise ValueError("a fixed azimuth grid requires undeformed sampling positions")
        self.azimuth_count = azimuth_count
        if isinstance(bands, int):
            self.radial = radial_weights(self.element.bem.r, bands)
        self.sections = self.static.blade
        self.principal = beam.principal
        s, span = self.sections.s, self.element.span
        self.beam = BeamElement(s)
        self.outward = np.stack([np.interp(s, span, x) for x in np.eye(19)], 1)
        self.inward = np.stack([np.interp(span, s, x) for x in np.eye(49)], 1)
        self.axis = shaft(t)
        self.spin_k, self.spin_c, self.pull = m.inertia(1.0)
        self.lever, self.big = m.coupling(0.0)[:2]
        self.inertia = structure(t, MATRICES)["rotor_inertia"]
        self.generator = t.generator_inertia * t.gear**2
        self.offset = np.stack(
            [np.interp(s, span, x) for x in np.array(self.offsets(self.static.folder)).T], -1
        )

    @staticmethod
    def offsets(folder):
        """Aerodynamic center offsets of the 19 nodes."""
        rows = [x.split() for x in (folder / "NRELOffshrBsline5MW_AeroDyn_blade.dat").open()]
        return [[float(x[1]), float(x[2]), 0.0] for x in rows if len(x) == 10 and x[0][0].isdigit()][:19]

    # Equations of motion. q and v have the shape (run, blade, mode).

    def gravity(self, psi):
        """Gravity along the root axes of every blade and its derivative in the azimuth."""
        angles = psi[:, None] + 2 * np.pi * np.arange(3) / 3

        def pull(angle):
            return -self.turbine.gravity * root_axes(angle.ravel())[:, :, 2].reshape(*angle.shape, 3)

        # The axial and radial parts turn with the azimuth, so a quarter turn gives the derivative.
        return pull(angles), (pull(angles + np.pi / 2) - pull(angles - np.pi / 2)) / 2

    def blade_matrices(self, h, omega, g):
        m, w = self.model, omega[:, None, None, None]
        change = np.zeros((len(omega), 3, 1, 1))
        change[:, 0, 0, 0] = h
        damping = m.c + change * m.dc + w * self.spin_c
        stiffness = m.k + change * m.dk + w**2 * self.spin_k + g[..., 2, None, None] * m.weight_tension
        return damping, stiffness

    def rotor_terms(self, omega, q, v, g, dg, torque):
        """Mass and load of the rotor equation, without the shaft torque and the modal accelerations."""
        m = self.model
        soft, kw = q @ self.spin_k, q @ m.weight_tension
        mass = self.inertia + (2 * q @ self.pull - (soft * q).sum(-1)).sum(1)
        load = torque.sum(1) - 2 * omega * (v @ self.pull - (soft * v).sum(-1)).sum(1)
        load += (dg * (q @ m.part.T)).sum((1, 2)) - (dg[..., 2] * (kw * q).sum(-1)).sum(1) / 2
        return mass, load

    def shortening(self, q, v, omega, pitch=0., pitch_rate=0.):
        """Cross inertia, blade force and shaft torque excluding the acceleration terms.

        v is q' in root axes. The rollout uses zero pitch; the other arguments allow evaluation
        at a pitching instant. The gradient and rate of sigma use the same trapezoids as kinematics.
        """
        m, blade = self.model, self.model.blade
        slope = np.einsum("sai,...i->...sa", m.slopes, q)
        velocity = np.einsum("sai,...i->...sa", m.slopes, v)

        def integral(x):
            step = (x[..., 1:] + x[..., :-1]) * (np.diff(blade.s) / 2)
            return np.concatenate([np.zeros_like(x[..., :1]), step.cumsum(-1)], -1)

        grad = integral(np.einsum("...sa,sai->...is", slope, m.slopes))
        sigma = integral((slope**2).sum(-1)) / 2
        rate = integral((slope * velocity).sum(-1))
        quadratic = integral((velocity**2).sum(-1))
        x, y = m.shape[:, 0], m.shape[:, 1]
        cos, sin = (fun(pitch)[..., None, None] * self.axis[0] for fun in (np.cos, np.sin))
        c = cos * y - sin * x
        dc = -np.asarray(pitch_rate)[..., None, None] * (sin * y + cos * x)
        mass = blade.weight * blade.line_mass

        def coefficient(phi):
            return (np.einsum("...s,...si->...i", mass * sigma, phi)
                    - np.einsum("...s,...is->...i", mass * (phi @ q[..., None])[..., 0], grad))

        cross = coefficient(c)
        turning = coefficient(dc)
        cq, cv = ((c @ u[..., None])[..., 0] for u in (q, v))
        force = 2 * (np.einsum("...s,...is->...i", mass * cv, grad)
                     - np.einsum("...s,...si->...i", mass * rate, c))
        torque = (mass * quadratic * cq).sum(-1) - (turning * v).sum(-1)
        return cross, omega[:, None, None] * (force - turning), torque.sum(1)

    def step(self, x, h, dt, middle, loads, guess):
        """Implicit midpoint of one structural step. `loads` maps a midpoint to forces and torques."""
        n, runs, half = len(self.model.k), len(h), dt / 2
        free = ~middle.prescribed
        t = self.turbine
        ks, cs = t.shaft_stiffness, t.shaft_damping
        back = cs + half * ks
        scale = 1 + back * half / self.generator
        brake = t.gear * middle.generator
        speed, accel, force, torque = guess
        size = 3 * n + 1
        for count in range(60):
            omega = np.where(free, x.omega + half * accel, middle.omega)
            psi = np.where(free, x.psi + half * omega, middle.psi)
            q = x.q + half * speed
            g, dg = self.gravity(psi)
            damping, stiffness = self.blade_matrices(h, omega, g)
            push = omega[:, None, None] ** 2 * self.pull + g @ self.model.part
            reach = self.lever + q @ self.big.T
            mass, load = self.rotor_terms(omega, q, speed, g, dg, torque)
            if middle.computed:
                cross, extra, reaction = self.shortening(q, speed, omega)
                reach += cross
                push += extra
                load += reaction
            # Shaft torque = held + back / scale * midpoint rotor speed.
            held = (ks * x.twist - back * (x.gen - half * brake / self.generator)) / scale
            left, right = np.zeros((runs, size, size)), np.zeros((runs, size))
            for b in range(3):
                at = slice(n * b, n * b + n)
                left[:, at, at] = np.eye(n) / half + damping[:, b] + half * stiffness[:, b]
                left[:, at, -1] = left[:, -1, at] = reach[:, b]
                left[:, -1, at] /= half
                right[:, at] = force[:, b] + push[:, b] + x.v[:, b] / half
                right[:, at] -= np.einsum("rij,rj->ri", stiffness[:, b], x.q[:, b])
            left[:, -1, -1] = mass + half * back / scale
            right[:, -1] = load - held - back / scale * x.omega + (reach * x.v).sum((1, 2)) / half
            left[~free, -1], right[~free, -1] = np.eye(size)[-1], middle.accel[~free]
            out = np.linalg.solve(left, right[..., None])[..., 0]
            new, faster = out[:, :-1].reshape(runs, 3, n), out[:, -1]
            moved = max(abs(new - speed).max(), abs(faster - accel).max())
            speed, accel = new, faster
            state = SimpleNamespace(
                time=middle.time, h=h, psi=psi, omega=omega, q=x.q + half * speed, v=speed,
                rate=(speed - x.v) / half, accel=accel, gravity=g,
            )
            force, torque, settled = loads(state, count)
            if moved < SPEED_TOLERANCE and settled:
                break
        else:
            raise ValueError(f"midpoint not converged at {middle.time[0]:.4f} s: {moved:.1e}")
        omega = np.where(free, x.omega + half * accel, middle.omega)
        twisting = (held + back / scale * omega - ks * x.twist) / back
        shaft_torque = held + back / scale * omega
        end = SimpleNamespace(
            q=x.q + dt * speed, v=2 * speed - x.v,
            omega=x.omega + dt * accel, psi=x.psi + dt * (x.omega + half * accel),
            twist=x.twist + dt * twisting, gen=x.gen + dt * (shaft_torque - brake) / self.generator,
        )
        return end, (speed, accel, force, torque), count + 1

    # Aerodynamic loads of the computed motion. Rows are the blades of all runs.

    def kinematics(self, state):
        """Position, velocity and acceleration of the 49 stations along the root axes, and the slopes."""
        m, n = self.model, len(self.model.k)
        q, v, rate = (x.reshape(-1, n) for x in (state.q, state.v, state.rate))
        move, moving, faster = (np.einsum("jai,ri->rja", m.shape, x) for x in (q, v, rate))
        a, b, c = (np.einsum("jai,ri->rja", m.slopes, x) for x in (q, v, rate))
        for out, density in (
            (move, (a**2).sum(-1) / 2), (moving, (a * b).sum(-1)), (faster, (b**2 + a * c).sum(-1)),
        ):
            out[:, 1:, 2] -= np.cumsum((density[:, 1:] + density[:, :-1]) / 2 * np.diff(self.sections.s), 1)
        place = move + (self.sections.s + self.turbine.hub)[:, None] * np.array([0, 0, 1.0])
        omega, accel = (np.repeat(x, 3)[:, None, None] for x in (state.omega, state.accel))
        around = np.cross(self.axis, place)
        velocity = moving + omega * around
        acceleration = faster + 2 * omega * np.cross(self.axis, moving) + accel * around
        acceleration += omega**2 * np.cross(self.axis, around)
        return move, place, velocity, acceleration, np.einsum("jai,ri->rja", m.turning, q)

    @staticmethod
    def bent_axes(turning):
        """Section axes (columns) after bending alone: the shortest turn of z onto the local tangent."""
        x, y = turning[..., 1], -turning[..., 0]
        z = np.sqrt(1 - x**2 - y**2)
        k = 1 / (1 + z)
        rows = [1 - k * x**2, -k * x * y, x, -k * x * y, 1 - k * y**2, y, -x, -y, z]
        return np.stack(rows, -1).reshape(*x.shape, 3, 3)

    def bending_forces(self, q, force, h, spin):
        """Modal forces of the axial air load and of the exact bending curvature, (row, mode).

        The spanwise component of the air loads outboard of a station is a tension on the slope there.
        An inextensible blade with the bending rotation a = (x, y) has the curvature a' + e, where
        e = g (a . a') a and g = 1 / (z + z^2) with z^2 = 1 - |a|^2. The linear stiffness contains the
        energy of a' alone, for sections that do not twist. The bending stiffness turns with the spin of
        the sections, which is fixed in the derivative of the energy.
        """
        m, w = self.model, self.model.blade.weight
        gain = np.where(self.sections.zone, 1 + h[:, None], 1.0)
        turned, change, slope = (np.einsum("jai,ri->rja", x, q) for x in (m.turning[:, :2], self.curving, m.slopes))
        z = np.sqrt(1 - (turned**2).sum(-1))
        g, both = 1 / (z + z**2), (turned * change).sum(-1)
        extra = (g * both)[..., None] * turned
        c, s = np.cos(spin), np.sin(spin)
        about = np.stack([c, -s, s, c], -1).reshape(*spin.shape, 2, 2)
        stiffness = about @ self.bending @ about.swapaxes(-1, -2)
        moment = gain[..., None] * np.einsum("rjab,rjb->rja", stiffness, change + extra)
        added = moment - gain[..., None] * np.einsum("jab,rjb->rja", self.bending, change)
        along = (moment * turned).sum(-1)
        on_change = added + (g * along)[..., None] * turned
        on_turned = (g * both)[..., None] * moment + (g * along)[..., None] * change
        on_turned += (g**2 * (1 + 2 * z) / z * along * both)[..., None] * turned
        tension = outer_integral(force, self.sections.s)[..., 2]
        out = np.einsum("j,rj,rja,jai->ri", w, tension, slope, m.slopes)
        out += np.einsum("j,rja,jai->ri", w, on_change, self.curving)
        return -out - np.einsum("j,rja,jai->ri", w, on_turned, m.turning[:, :2])

    def torsion(self, moments, axes, h, force):
        """Static section angle for given root-axis moments and axial forces at the stations.

        As in refined_moment.py, with the torsional stiffness that a section gains under axial force.
        """
        b, rig = self.sections, self.static
        gain = np.where(b.zone, 1 + h[:, None], 1.0)
        local = np.einsum("rjba,rjb->rja", axes, moments)
        cos, sin = np.cos(self.principal), np.sin(self.principal)
        kx = (cos * local[..., 0] - sin * local[..., 1]) / (b.ei_x * gain)
        ky = (sin * local[..., 0] + cos * local[..., 1]) / (b.ei_y * gain)
        curvature = np.stack([cos * kx + sin * ky, -sin * kx + cos * ky, local[..., 2] / (b.gj * gain)], -1)
        steps = (curvature[:, :-1] + curvature[:, 1:]) / 2 * np.diff(b.s)[:, None]
        x, y, z = np.moveaxis(steps, -1, 0)
        zero = 0 * x
        skew = np.stack([zero, -z, y, z, zero, -x, -y, x, zero], -1).reshape(*x.shape, 3, 3)
        turns = np.eye(3) + skew + skew @ skew / 2
        frame, frames = np.broadcast_to(np.eye(3), (len(h), 3, 3)), []
        for j in range(turns.shape[1]):
            frame = frame @ turns[:, j]
            frames.append(frame)
        angle = np.zeros(local.shape[:2])
        angle[:, 1:] = section_angle(np.stack(frames, 1)) - np.cumsum(z, 1)
        drive = (local[..., 2] * rig.weight) @ rig.slope
        stiffness = rig.torsion_k + h[:, None, None] * rig.torsion_dk
        gained = rig.weight * self.stretch * (axes[..., 2] * force).sum(-1)
        stiffness = stiffness + np.einsum("rj,ja,jb->rab", gained, rig.slope, rig.slope)
        return np.linalg.solve(stiffness, drive[..., None])[..., 0] @ rig.shape.T + angle

    def skew(self, flow, frame, azimuth):
        """Angle from the shaft to the mean relative flow; cosine from its in-plane part to every blade."""
        if self.element.fixed_skew:
            return np.full(len(azimuth), TILT), np.cos(azimuth)
        axis = np.array([np.cos(TILT), 0, -np.sin(TILT)])
        mean = np.einsum("rba,rnb->rna", frame, flow).mean(1).reshape(-1, 3, 3).mean(1).repeat(3, 0)
        along, radial = mean @ axis, frame[:, 2]
        flat = mean - along[:, None] * axis
        radial = radial - (radial @ axis)[:, None] * axis
        size = np.linalg.norm(flat, axis=1)
        return np.arctan2(size, along), (radial * flat).sum(1) / np.linalg.norm(radial, axis=1) / size

    def sample_wind(self, azimuth, time, move):
        """Ground-frame vectors at the computed azimuth, directly or from adjacent grid rays."""
        if self.azimuth_count:
            step = 2 * np.pi / self.azimuth_count
            index, fraction = np.divmod(azimuth / step, 1)
            azimuth = step * ((index[:, None] + [0, 1]) % self.azimuth_count).ravel()
            time = np.repeat(time, 2)
        sampling = SimpleNamespace(azimuth=azimuth, time=time, motion=move)
        if isinstance(self.bands, int) or self.bands == "undeformed nodes":
            sampling.motion = np.zeros((len(time), *move.shape[1:]))
            wind = self.static.nodal_wind(sampling, "nodes")
            if isinstance(self.bands, int):
                wind = self.radial @ wind
        else:
            wind = self.static.nodal_wind(sampling, self.bands)
        if self.azimuth_count:
            f = fraction[:, None, None]
            wind = (1 - f) * wind[::2] + f * wind[1::2]
        return wind

    def aerodynamics(self, state, angle, branch=None):
        """Loads for a given section angle, and the section angle that these loads produce.

        `modal` is the force in the blade equations, `air` its part that is the projection of the air loads.
        """
        runs, s, span = len(state.h), self.sections.s, self.element.span
        move, place, velocity, acceleration, turning = self.kinematics(state)
        azimuth = (state.psi[:, None] + 2 * np.pi * np.arange(3) / 3).ravel()
        frame, time = root_axes(azimuth), np.repeat(state.time, 3)
        axes, turned = turned_section(self.bent_axes(turning), angle)
        # AeroDyn's nodes are the aerodynamic centers. The velocity there leaves out the elastic rotation rates.
        center = np.einsum("rjab,jb->rja", axes, self.offset)
        velocity = velocity + np.repeat(state.omega, 3)[:, None, None] * np.cross(self.axis, center)
        wind = self.sample_wind(azimuth, time, move + center)
        flow = np.einsum("rab,rjb->rja", frame, wind) - np.einsum("nj,rja->rna", self.inward, velocity)
        slope = np.arctan2(axes[..., 0, 2], axes[..., 2, 2])
        tilt = slope @ self.inward.T
        vx = flow[..., 0] * np.cos(tilt) - flow[..., 2] * np.sin(tilt)
        theta = self.element.bem.twist - angle @ self.inward.T
        load, used = self.element(vx, flow[..., 1], theta, self.skew(flow, frame, azimuth), branch)
        normal, tangential, pitching = load @ self.outward.T
        cos, sin = np.cos(slope), np.sin(slope)
        force = np.stack([normal * cos, -tangential, -normal * sin], -1)
        couple = np.cross(center, force) + pitching[..., None] * np.stack([sin, 0 * sin, cos], -1)
        h = np.zeros(3 * runs)
        h[::3] = state.h
        air = self.model.generalized(force, couple)
        modal = air + self.bending_forces(state.q.reshape(air.shape), force, h, turned)
        weight = self.model.blade.weight
        torque = ((np.cross(place, force) + couple) @ self.axis @ weight).reshape(runs, 3)
        # Moments at every station from the loads, weight and inertia outboard of it. The couple of the rotary
        # inertia belongs to the rotation of the root axes. It enters here only, because the modal masses and
        # the rotor inertia already contain the rotary inertia.
        total = force + self.sections.mass[:, None] * (state.gravity.reshape(-1, 1, 3) - acceleration)
        spin = (np.repeat(x, 3)[:, None] * self.axis for x in (state.omega, state.accel))
        couple = couple + rotary_couple(self.rotary, axes, *spin)
        outward = outer_integral(total, s)
        moments = outer_integral(np.cross(place, total) + couple, s) - np.cross(place, outward)
        return SimpleNamespace(
            modal=modal.reshape(runs, 3, -1), air=air.reshape(runs, 3, -1), torque=torque, moments=moments,
            axes=axes, used=used, vx=vx, angle=self.torsion(moments, axes, h, outward), density=(total, couple, place),
        )

    def coupled_loads(self, memory):
        """Loads for `step`, iterated together with the static torsion; `memory` keeps the last angle."""

        def loads(state, count):
            if count == 0:
                memory.branch = None
            out = self.aerodynamics(state, memory.angle, memory.branch)
            if count >= HOLD:
                upper = memory.used if memory.branch is None else memory.branch
                memory.branch = out.used & upper
                memory.held += np.count_nonzero(memory.branch != upper)
            change, memory.angle, memory.used = abs(out.angle - memory.angle).max(), out.angle, out.used
            return out.modal, out.torque, change < 1e-9

        return loads

    def start(self, h, psi, omega):
        """Static blades under weight and centrifugal force, without aerodynamic loads."""
        g = self.gravity(psi)[0]
        _, stiffness = self.blade_matrices(h, omega, g)
        push = omega[:, None, None] ** 2 * self.pull + g @ self.model.part
        q = np.linalg.solve(stiffness, push[..., None])[..., 0]
        return SimpleNamespace(q=q, v=0 * q, psi=psi, omega=omega, twist=0 * omega, gen=omega)

    def run(self, cases, given=None, substeps=SUBSTEPS, last=LAST):
        """States at the samples (time, run, ...). `cases` lists (native case, h, prescribed rotor).

        `given` holds modal loads (time, run, 3, mode) and torques (time, run, 3) that replace the
        blade element loads.
        """
        h = np.array([x[1] for x in cases])
        prescribed = np.array([x[2] for x in cases])
        azimuth, speed = (np.stack([getattr(x[0], k)[: last + 1] for x in cases], 1) for k in ("azimuth", "speed"))
        generator = np.stack([x[0].data["GenTq"][: last + 1] * 1e3 for x in cases], 1)
        x = self.start(h, np.full(len(h), np.deg2rad(self.turbine.azimuth)), np.full(len(h), self.turbine.speed * RPM))
        if abs(azimuth[0] - x.psi).max() > 1e-6 or abs(speed[0] - x.omega).max() > 1e-6:
            raise ValueError("the native runs do not start from the azimuth and speed of the input file")
        if any(x[0].data[f"BlPitch{b}"][: last + 1].any() for x in cases for b in (1, 2, 3)):
            raise ValueError("these equations assume zero pitch")
        # A free rotor must not read the native motion after the start.
        azimuth[1:, ~prescribed] = speed[1:, ~prescribed] = np.nan
        n = len(self.model.k)
        guess = (0 * x.v, 0 * h, np.zeros((len(h), 3, n)), np.zeros((len(h), 3)))
        memory = SimpleNamespace(angle=np.zeros((3 * len(h), 49)), branch=None, used=None, held=0)
        samples, counts, dt, past = [x], [], DT / substeps, []
        for i in range(last):
            for j in range(substeps):
                share = (j + 0.5) / substeps

                def at(values):
                    return (1 - share) * values[i] + share * values[i + 1]

                middle = SimpleNamespace(
                    computed=given is None, time=np.full(len(h), (i + share) * DT), prescribed=prescribed, psi=at(azimuth), omega=at(speed),
                    accel=(speed[i + 1] - speed[i]) / DT, generator=at(generator),
                )
                if given is None:
                    loads = self.coupled_loads(memory)
                else:
                    now = at(given[0]), at(given[1])
                    guess = (*guess[:2], *now)

                    def loads(state, count, now=now):
                        return *now, True

                x, guess, count = self.step(x, h, dt, middle, loads, guess)
                counts.append(count)
                # Start the next step from the quadratic extrapolation of the last three midpoints.
                past = [*past[-2:], (*guess, memory.angle)]
                if len(past) == 3:
                    *guess, memory.angle = (3 * c - 3 * b + a for a, b, c in zip(*past))
            x.psi, x.omega = (np.where(prescribed, a[i + 1], b) for a, b in ((azimuth, x.psi), (speed, x.omega)))
            samples.append(x)
        out = SimpleNamespace(**{k: np.stack([getattr(s, k) for s in samples]) for k in vars(x)})
        if not all(np.isfinite(x).all() for x in vars(out).values()):
            raise ValueError("the computed states are not finite")
        out.h, out.prescribed, out.generator, out.azimuth, out.speed = h, prescribed, generator, azimuth, speed
        out.iterations, out.held = np.mean(counts), memory.held
        return out

    def settle(self, states, runs):
        """Loads, accelerations and moments at the samples of the chosen runs, from the continuous equations.

        `station_25_moment` is formed as BeamDyn forms the native channel, `station_25_physical_moment`
        is the integral of the loads outboard of the station. `modal` is the projection of the air loads.
        """
        t, times = self.turbine, len(states.psi)

        def flat(x):
            return x[:, runs].reshape(times * len(runs), *x.shape[2:])

        q, v, psi, omega, twist, gen = (flat(getattr(states, k)) for k in ("q", "v", "psi", "omega", "twist", "gen"))
        h, prescribed = (np.tile(x[runs], times) for x in (states.h, states.prescribed))
        change = flat(np.gradient(states.speed, DT, axis=0, edge_order=2))
        g, dg = self.gravity(psi)
        damping, stiffness = self.blade_matrices(h, omega, g)
        own = omega[:, None, None] ** 2 * self.pull + g @ self.model.part
        own = own - np.einsum("rbij,rbj->rbi", damping, v) - np.einsum("rbij,rbj->rbi", stiffness, q)
        cross, extra, reaction = self.shortening(q, v, omega)
        reach = self.lever + q @ self.big.T + cross
        own += extra
        state = SimpleNamespace(
            time=sample_clock(np.repeat(DT * np.arange(times), len(runs))), h=h, psi=psi, omega=omega,
            q=q, v=v, rate=0 * q, accel=0 * omega, gravity=g,
        )
        brake = t.shaft_stiffness * twist + t.shaft_damping * (omega - gen)
        angle, branch, used = np.zeros((3 * len(h), 49)), None, None
        for count in range(60):
            out = self.aerodynamics(state, angle, branch)
            if count == HOLD:
                branch = out.used & used
            elif count > HOLD:
                branch &= out.used
            push = out.modal + own
            mass, load = self.rotor_terms(omega, q, v, g, dg, out.torque)
            accel = (load + reaction - brake - (reach * push).sum((1, 2))) / (mass - (reach**2).sum((1, 2)))
            state.accel = np.where(prescribed, change, accel)
            state.rate = push - state.accel[:, None, None] * reach
            moved, angle, used = abs(out.angle - angle).max(), out.angle, out.used
            if moved < 1e-9:
                break
        else:
            raise ValueError(f"sampled loads not converged: {moved:.1e} rad")
        first = slice(0, None, 3)  # blade 1
        axes, moments, twist = out.axes[first, STATION], out.moments[first], self.principal[STATION]
        nodal = self.beam.moments(*(x[first] for x in out.density))

        def runwise(x):
            return x.reshape(times, len(runs), *x.shape[1:])

        def flapwise(moments):
            x, y, _ = np.einsum("rba,rb->ar", axes, moments[:, STATION])
            return runwise(np.sin(twist) * x + np.cos(twist) * y)

        return dict(
            station_25_moment=flapwise(nodal), station_25_physical_moment=flapwise(moments),
            root_moment=runwise(moments[:, 0, 1]), modal=runwise(out.air[:, 0]), torque=runwise(out.torque),
            torsion=runwise(angle[first]), vx=runwise(out.vx[first]),
        )


def window_errors(values, truth):
    """RMSE, mean difference and native standard deviation by window."""
    out = {}
    for w, span in SPANS.items():
        gap, std = (values - truth)[span], truth[span].std()
        out[w] = dict(rmse=rms(gap), bias=float(gap.mean()), rmse_over_native_std=rms(gap) / float(std))
    return out


def rotor_series(rotor, states, run):
    """Rotor and generator outputs of one run in the units of the native channels."""
    t, omega, gen = rotor.turbine, states.omega[:, run], states.gen[:, run]
    torque = t.shaft_stiffness * states.twist[:, run] + t.shaft_damping * (omega - gen)
    return dict(
        RotSpeed=omega / RPM, GenSpeed=gen * t.gear / RPM, LSShftMxa=torque / 1e3,
        GenPwr=t.efficiency * states.generator[:, run] * gen * t.gear / 1e3,
    )


def rotor_errors(rotor, states, run, case):
    n = LAST + 1
    out = {k: window_errors(v, case.data[k][:n]) for k, v in rotor_series(rotor, states, run).items()}
    drift = np.rad2deg(states.psi[:, run] - case.azimuth[:n])
    return out | dict(azimuth_error_at_10_s_deg=float(drift[-1]), largest_azimuth_error_deg=float(abs(drift).max()))


def responses(rotor, states, first):
    """Blade 1 outputs of the five runs that start at column `first`."""
    return {
        k: seen(rotor.model, states.q[:, first + i, 0], states.v[:, first + i, 0]) for i, k in enumerate(PERTURBATIONS)
    }


def main_peak(values, low=2.4, high=4.6):
    """Frequency of the largest spectral peak of a signal between two frequencies, 1-10 s."""
    part = values[SPANS["1-10 s"]]
    size = 1 << 14
    power = abs(np.fft.rfft((part - part.mean()) * np.hanning(len(part)), size))
    hz = np.fft.rfftfreq(size, DT)
    keep = (hz > low) & (hz < high)
    return float(hz[keep][power[keep].argmax()])


def drivetrain_modes(rotor, model):
    """Coupled frequencies of rotor, shaft and equal blade deflections at 9 rpm, 1.2-4.6 Hz."""
    n, t = len(model.k), rotor.turbine
    extra, gyro, _ = model.inertia(9 * RPM)
    lever = model.coupling(0.0)[0]
    mass, damping, stiffness = np.zeros((3, n + 2, n + 2))
    mass[0, 0], mass[1, 1], mass[0, 2:], mass[2:, 0], mass[2:, 2:] = (
        rotor.inertia, rotor.generator, 3 * lever, lever, model.mass,
    )
    pair = np.array([[1.0, -1], [-1, 1]])
    damping[:2, :2], stiffness[:2, :2] = t.shaft_damping * pair, t.shaft_stiffness * pair
    damping[2:, 2:], stiffness[2:, 2:] = model.c + gyro, model.k + extra
    lower = -np.linalg.solve(mass, np.hstack([stiffness, damping]))
    roots = np.linalg.eigvals(np.vstack([np.eye(n + 2, 2 * n + 4, n + 2), lower]))
    hz = np.sort(roots.imag[roots.imag > 1]) / 2 / np.pi
    return hz[(hz > 1.2) & (hz < 4.6)]


def given_load_checks(rotor, cases, executable):
    """Native loads of blade 1 on every blade: agreement with the compiled model and effect of the mode set."""
    base, m, n = cases["base"], rotor.model, LAST + 1
    modal = m.generalized(base.force, base.moment)[:n]
    torque = base.data["RtAeroPwr"][:n] / base.speed[:n] / 3
    given = (
        np.broadcast_to(modal[:, None, None], (n, 2, 3, modal.shape[1])),
        np.broadcast_to(torque[:, None, None], (n, 2, 3)),
    )
    states = rotor.run([(base, 0.0, True), (base, 0.0, False)], given)
    blades = Structure(rotor.turbine, m.blade, full_shapes(m.blade))
    ours = rotor_series(rotor, states, 1)
    out = dict(
        coupled_frequencies_hz=dict(
            this_model=drivetrain_modes(rotor, m), all_beam_modes=drivetrain_modes(rotor, blades)
        ),
        shaft_torque_peak_2_4_to_4_6_hz=dict(
            native=main_peak(base.data["LSShftMxa"][:n]), free_rotor=main_peak(ours["LSShftMxa"])
        ),
        free_rotor=rotor_errors(rotor, states, 1, base),
    )
    if modal.shape[1] == NMODE:
        offline = simulate(m, m.generalized(base.force, base.moment), base.speed, base.azimuth)[0][:n]
        out["largest_difference_from_structure_checks_m"] = abs((states.q[:, 0, 0] - offline) @ m.shape[-1, :2].T).max()
        np.random.seed(0)  # as in fortran_checks.py
        rows = drivers(base, m.generalized(base.force, base.moment))[:n]
        with tempfile.TemporaryDirectory(prefix="physics-autonomous-") as folder:
            backend = Backend(executable, folder, rotor.turbine, structure(rotor.turbine, MATRICES))
            y = backend.series("rollout", 0.0, backend.table(rows[:, :-2], DRIVERS[:-2]))
        gaps = {k: abs(ours[k] - y[:, backend.names.index(k)]).max() for k in ("RotSpeed", "GenSpeed", "GenPwr")}
        tip = states.q[:, 1, 0] @ m.shape[-1, 0]
        out["largest_difference_from_compiled_free_rotor"] = gaps | {
            "tip_flap_m": abs(tip - y[:, backend.names.index("B1N049_TDxr")]).max()
        }
    return out


def full_shapes(blade):
    free = blade.mass.shape[0] - 6
    return np.vstack([np.zeros((6, free)), np.eye(free)]).reshape(len(blade.nodes), 6, -1)


def element_checks(rotor):
    """The solver for all nodes at once against refined_moment.py, node by node, with the same skew rule."""
    rng, folder = np.random.default_rng(3), rotor.static.folder
    r = rotor.element.bem.r
    vx = rng.uniform(2, 14, (200, 19))
    vy, theta = 9 * RPM * r * rng.uniform(0.9, 1.1, (200, 19)), rotor.element.bem.twist + rng.normal(0, 0.03, (200, 19))
    azimuth = rng.uniform(0, 2 * np.pi, 200)
    ours = NodeElement(folder, True)(vx, vy, theta, (np.full(200, TILT), np.cos(azimuth)))[0]
    truth = SkewedElement(folder)(vx, vy, theta, azimuth)[0]
    return abs(ours - truth).max() / abs(truth).max()


def native_inflow_checks(rotor, case):
    """Loads of blade 1 at the native nodal inflow, 1-10 s, for both skew rules.

    The disk mean comes from the wind box. The other two blades take the deflection of blade 1.
    """
    n, late = LAST + 1, SPANS["1-10 s"]

    def nodal(name):
        return np.column_stack([case.data[f"AB1N{j:03d}{name}"][:n] for j in range(1, 20)])

    azimuth = (case.azimuth[:n, None] + 2 * np.pi * np.arange(3) / 3).ravel()
    time = sample_clock(np.repeat(DT * np.arange(n), 3))
    motion, frame = np.repeat(case.d.motion[:n], 3, 0), root_axes(azimuth)
    wind = rotor.static.nodal_wind(SimpleNamespace(azimuth=azimuth, time=time, motion=motion), "nodes")
    flow = np.einsum("rab,rjb->rja", frame, wind)
    out, r = {}, rotor.element.bem.r
    for name, fixed in (("disk mean flow", False), ("shaft tilt", True)):
        element = NodeElement(rotor.static.folder, fixed)
        chooser = SimpleNamespace(element=element)
        skew = [x[::3] for x in Rotor.skew(chooser, flow, frame, azimuth)]
        load = element(nodal("Vx"), nodal("Vy"), np.deg2rad(nodal("Theta")), skew)[0]
        gap, native = load[0] - nodal("Fx"), nodal("Fx")
        lever = r * np.gradient(r)
        out[name] = dict(
            normal=error(load[0][late], native[late]), tangential=error(load[1][late], nodal("Fy")[late]),
            largest_root_moment_gap_over_native_mean=abs(gap @ lever)[late].max() / (native @ lever)[late].mean(),
            mean_skew_angle_deg=np.rad2deg(skew[0][late].mean()),
        )
    return out


def moment_errors(loads, cases):
    """Moments recovered from the computed loads and motion against the native ones, blade 1."""
    n, late = LAST + 1, SPANS["1-10 s"]
    ours = {k: loads["station_25_moment"][:, i] for i, k in enumerate(PERTURBATIONS)}
    native = {k: c.d.my[:n] for k, c in cases.items()}
    halves = {}
    for p in (1, 2):
        a, b = ((x[f"plus{p}"] - x[f"minus{p}"]) / 2 for x in (ours, native))
        halves[f"+-{p}%"] = {w: error(a[span], b[span]) for w, span in SPANS.items()}
    root, truth = loads["root_moment"][:, 0], cases["base"].data["B1RootMyr"][:n]
    share = float((root - truth)[late].mean() / truth[late].mean())
    return dict(
        station_25_moment=dict(healthy=window_errors(ours["base"], native["base"]), half_difference_error=halves),
        root_flapwise_moment=window_errors(root, truth) | dict(mean_gap_over_native_mean_1_10s=share),
    )


def load_errors(rotor, loads, base):
    """Loads of the healthy run against the native ones, 1-10 s."""
    n, late = LAST + 1, SPANS["1-10 s"]
    modal, ours = rotor.model.generalized(base.force, base.moment)[:n], loads["modal"][:, 0]
    inflow = np.column_stack([base.data[f"AB1N{j:03d}Vx"][:n] for j in range(1, 20)])
    twist = loads["torsion"][:, 0, -1] - section_angle(base.d.axes)[:n, -1]
    torque = base.data["RtAeroPwr"][:n] / base.speed[:n]
    return dict(
        modal_error=[error(ours[late, i], modal[late, i]) for i in range(modal.shape[1])],
        rotor_torque=window_errors(loads["torque"][:, 0].sum(-1), torque)["1-10 s"],
        nodal_inflow_rmse_mps=rms((loads["vx"][:, 0] - inflow)[late, 1:]),
        tip_torsion_rmse_deg=np.rad2deg(rms(twist[late])),
    )


def check(
    archive, folder, wind, modes, bands, substeps, rotors, fixed_skew, executable=None, *, azimuth_count=0,
    rotor_type=Rotor,
):
    """One seed and one model variant. `rotor_type` can replace the wind sampling of Rotor."""
    rotor = rotor_type(archive, wind, modes, bands, fixed_skew, azimuth_count)
    cases = {
        k: Case(folder / k / "FarmInputs/Case.T1.out", rotor.sections, rotor.static.folder, rotor.turbine)
        for k in PERTURBATIONS
    }
    base = cases["base"]
    truth = {k: {x: v[: LAST + 1] for x, v in native_seen(c).items()} for k, c in cases.items()}
    states = rotor.run(
        [(cases[k], h, x == PRESCRIBED) for x in rotors for k, h in PERTURBATIONS.items()], substeps=substeps
    )
    out = {}
    for place, name in enumerate(rotors):
        first = len(PERTURBATIONS) * place
        ours = responses(rotor, states, first)
        out[name] = dict(series=ours, truth=truth, rotor=rotor_series(rotor, states, first))
        out[name]["native_rotor"] = {k: base.data[k][: LAST + 1] for k in out[name]["rotor"]}
        if substeps != SUBSTEPS:
            continue
        entry = compare(ours, truth)
        loads = rotor.settle(states, list(range(first, first + len(PERTURBATIONS))))
        out[name] |= dict(
            thresholds=gate(entry), initial_state=start_checks(ours, truth), response=entry,
            rotor_errors=rotor_errors(rotor, states, first, base), **moment_errors(loads, cases),
            aerodynamic_loads_1_10s=load_errors(rotor, loads, base),
        )
    out |= dict(
        mean_iterations_per_step=states.iterations, node_steps_held_on_the_lower_inflow_branch=states.held
    )
    if executable:
        out["given_native_loads"] = given_load_checks(rotor, cases, executable)
        out["blade_element_largest_relative_difference"] = element_checks(rotor)
        out["load_error_at_native_inflow_1_10s"] = native_inflow_checks(rotor, base)
    return out


def step_series(archive, folder, wind):
    """Change of the 4-mode tip flap at every halving of the step, free rotor, first 4 s."""
    rotor, last = Rotor(archive, wind, 4, "nodes"), 160
    names = {k: PERTURBATIONS[k] for k in ("base", "plus1", "minus1")}
    cases = [
        (Case(folder / k / "FarmInputs/Case.T1.out", rotor.sections, rotor.static.folder, rotor.turbine), h, False)
        for k, h in names.items()
    ]
    native = np.stack([c.d.motion[: last + 1, -1, 0] for c, _, _ in cases], 1)

    def split(tip):
        return tip[:, 0], (tip[:, 1] - tip[:, 2]) / 2

    counts = [SUBSTEPS * n for n in (1, 2, 4)]
    runs = {n: split(rotor.run(cases, substeps=n, last=last).q[:, :, 0] @ rotor.model.shape[-1, 0]) for n in counts}
    out = {}
    for w, span in {"0.05-1 s": SPANS["0.05-1 s"], "1-4 s": slice(41, last + 1)}.items():
        signal = rms(split(native)[1][span])
        out[w] = {
            f"{a} to {b} steps per sample": dict(
                healthy_m=rms((runs[a][0] - runs[b][0])[span]),
                derivative_over_native_signal=rms((runs[a][1] - runs[b][1])[span]) / signal,
            )
            for a, b in zip(counts, counts[1:])
        }
    return out


FREE, PRESCRIBED = "free rotor", "native rotor motion"
VARIANTS = {
    # name: (modes, wind sampling, structural steps per sample, rotor motion, fixed skew angle)
    "4 modes": (4, "nodes", SUBSTEPS, (FREE, PRESCRIBED), False),
    "4 modes + edge 2": (5, "nodes", SUBSTEPS, (FREE, PRESCRIBED), False),
    "4 modes, skew angle from the shaft tilt": (4, "nodes", SUBSTEPS, (FREE,), True),
    "4 modes, two wind bands": (4, "two bands", SUBSTEPS, (FREE,), False),
    "4 modes, half step": (4, "nodes", 2 * SUBSTEPS, (FREE,), False),
    "4 modes + edge 2, half step": (5, "nodes", 2 * SUBSTEPS, (FREE,), False),
}
NATIVE_LOADS = ("4 modes", "4 modes + edge 2")  # variants also run with the native loads


def step_ratios(coarse, fine):
    """Change after halving the step over the error to the native run; the limit is 1/10."""
    a, b, c = coarse["series"], fine["series"], coarse["truth"]
    sets = {"healthy": (a["base"], b["base"], c["base"])}
    for p in (1, 2):
        sets[f"half difference +-{p}%"] = [half_difference(x, p) for x in (a, b, c)]
    sets["rotor"] = coarse["rotor"], fine["rotor"], coarse["native_rotor"]
    signal = {w: {} for w in SPANS}
    for w, span in SPANS.items():
        for p in (1, 2):
            x, y, z = (part["tip_flap"][span] for part in sets[f"half difference +-{p}%"])
            signal[w][f"+-{p}%"] = rms(x - y) / rms(z)
    out = {
        w: {
            name: {k: rms((x[k] - y[k])[span]) / rms((x[k] - z[k])[span]) for k in x}
            for name, (x, y, z) in sets.items()
        }
        for w, span in SPANS.items()
    }
    return out | dict(tip_flap_derivative_change_over_native_signal=signal)


def summary(done, series):
    """One seed: drop the series after comparing the steps."""
    steps = {k: step_ratios(done[k][FREE], done[f"{k}, half step"][FREE]) for k in NATIVE_LOADS}
    kept = {k: v for k, v in done.items() if not k.endswith("half step")}
    for variant in kept.values():
        for rotor in (FREE, PRESCRIBED):
            for name in ("series", "truth", "rotor", "native_rotor"):
                variant.get(rotor, {}).pop(name, None)
    return kept | {"change after halving the step over the native error": steps, "step series, 4 modes": series}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("executable", type=Path, help="FAST.Farm with the physics world model")
    parser.add_argument("native_pairs", type=Path)
    parser.add_argument("runs", nargs="+", help="folder of the native runs of one seed and its TurbSim box: folder=box")
    args = parser.parse_args()
    executable, archive, runs = args.executable.resolve(strict=True), args.native_pairs, {}
    for item in args.runs:
        folder, wind = (Path(x) for x in item.split("=", 1))
        agreement = json.loads((folder / "agreement.json").read_text())
        if any(x["largest_relative_difference"] for x in agreement.values()):
            raise ValueError("diagnostic runs differ from the reference trajectories")
        runs[f"seed {SEEDS.get(folder.name) or int(folder.name.lstrip('s'))}"] = folder, wind
    with ProcessPoolExecutor(min(15, os.cpu_count() - 2), mp_context=get_context("spawn")) as pool:
        # The halved steps take longest, so they start first.
        order = sorted(VARIANTS, key=lambda name: -VARIANTS[name][2])
        jobs = {
            (seed, name): pool.submit(
                check, archive, *place, *VARIANTS[name], executable if name in NATIVE_LOADS else None
            )
            for name in order
            for seed, place in runs.items()
        }
        series = {seed: pool.submit(step_series, archive, *place) for seed, place in runs.items()}
        result = {
            seed: summary({name: jobs[seed, name].result() for name in VARIANTS}, series[seed].result())
            for seed in runs
        }
    print(json.dumps(result, ensure_ascii=False, indent=1, default=lambda x: x.tolist()))


if __name__ == "__main__":
    main()
