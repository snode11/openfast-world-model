"""Low-speed shaft impulse budgets and rotor-side replays. No native simulations.

Run all stages or keep a dedicated --work directory between native, model and replay.
The diagnostic program is compiled from the world model sources of the working tree, from which the
executable must be built as well. The executable and archives are inputs only. All transient Fortran
files live in work.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
import json
from multiprocessing import get_context
import os
from pathlib import Path
import subprocess
import tempfile
from time import monotonic, time
from types import SimpleNamespace
from unittest.mock import patch

os.environ.update(OMP_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1")
import numpy as np

import multispeed_checks as ms
import autonomous_checks as autonomous
from multispeed_checks import DT, N, RPM, SUBSTEPS
from openfast_toolbox.io import TurbSimFile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
TARGET = (11, 14)
SPEEDS = TARGET + (5, 8, 18)
STEP = DT / SUBSTEPS
FULL = "0-120"
TERMS = ("g", "aero", "gravity", "elastic", "shaft")
LIMITS = dict(native_each=0.05, native_sum=0.10, algebra=0.001, proxy=0.20, detail=0.20,
              candidate=0.80, complete=0.05, major=0.20, interaction=0.10,
              equivalence=dict(azimuth_deg=0.001, speed_rpm=1e-5, tip_m=1e-6))
# Torque in N m that every tolerance is a fraction of: the constant torque offsets that match the azimuth
# errors of the model of commit ffaff95df. Fixed numbers, so that no tolerance follows the checked model.
SCALE = {5: 281.04666196053, 8: 663.0222223950619, 11: 4595.987842718321, 14: 6668.806756723062, 18: 3113.2134489811324}
SOURCES = "glue-codes/fast-farm/src"
FLAGS = "-ffree-line-length-none -cpp -fstack-reuse=none -fdefault-real-8 -fdefault-double-8 -fopenmp -O2 -fno-fast-math -DNDEBUG"
FAST = ("Aero", "Blade", "Loads")
MID = np.dtype([(k, "f8") for k in "time psi omega accel shaft generator twist gen_speed D upper".split()]
               + [("aero", "3f8"), ("gravity", "f8", (3, 3)), ("elastic", "3f8")]
               + [(k, "f8", (3, 5)) for k in ("q", "p", "a")] + [("pitch", "3f8"), ("rate", "3f8")])
SAMPLE = np.dtype([("time", "f8"), ("rate", "f8"), ("aero", "3f8"), ("gravity", "f8", (3, 3)),
                   ("motion", "f8", (3, 16, 49))])


def windows(speed):
    times = [(0, 120), (0, 20), (20, 120)]
    if speed == 11:
        times += [(0, 87.5), (87.5, 120)]
    return {f"{a}-{b}": slice(round(a / DT), round(b / DT)) for a, b in times}


def stats(values, qa, span):
    mean = values[span].mean()
    return dict(Nm=mean, Nms=mean * DT * len(values[span]), percent=100 * mean / qa[span].mean())


def avg(x):
    return (x[1:] + x[:-1]) / 2


def mid(x):
    return x.reshape(-1, SUBSTEPS).mean(1)


def peak(x):
    return float(np.max(np.abs(x)))


def dump(path, value):
    path.write_text(json.dumps(value, indent=1, allow_nan=False, default=lambda x: x.item()) + "\n")


# Evaluate the unmodified last row again with final loads in a separate Solved object.
RECORD = """
   subroutine record_step(m,half,u,x,e,angle,used)
      type(RotorModel), intent(in) :: m
      real(wp), intent(in) :: half,angle(nstation,nblade)
      logical, intent(in) :: used(naero,nblade)
      type(RotorInput), intent(in) :: u
      type(RotorState), intent(in) :: x
      type(Solved), intent(in) :: e
      type(Solved) :: copy
      type(RotorInput) :: final
      type(MotionInput) :: input
      type(MotionOutput) :: output
      character(512) :: error
      real(wp) :: res(ny),g(3),dg(3),ddg(3),grav(3,3),shaft(3)
      integer :: b
      associate(s=>e%at)
         final=u
         final%torque=e%air%torque
         final%force=e%air%modal
         copy%at=s
         copy%shaft=e%shaft
         call equations(m,half,final,x,copy,res)
         shaft=matmul(e%shaft,[x%twist,x%gen_speed,s%omega,u%generator])
         do b=1,nblade
            call gravity_axes(m,s%psi+2*pi*(b-1)/nblade,s%pitch(b),g,dg,ddg)
            grav(:,b)=dg*matmul(m%part,s%q(:,b))
            grav(3,b)=grav(3,b)-dg(3)*dot_product(s%q(:,b),matmul(m%kw,s%q(:,b)))/2
         end do
         if (half>0) then
            write(imid) u%time,s%psi,s%omega,s%accel,shaft(1),u%generator,x%twist+half*shaft(2), &
               x%gen_speed+half*shaft(3),-raw_row,real(count(used),wp),e%air%torque,grav, &
               reaction+sum(grav,dim=1),s%q,s%p,s%a,s%pitch,s%pitch_rate
         else if (m%prescribed) then
            write(isample) u%time,s%pitch_rate(1),e%air%torque,grav
            do b=1,nblade
               input%q=s%q(:,b)
               input%v=s%p(:,b)-s%pitch_rate(b)*matmul(m%air%spin,s%q(:,b))
               input%dv=s%a(:,b)-s%pitch_rate(b)*matmul(m%air%spin,s%p(:,b))
               input%omega=s%omega
               input%accel=s%accel
               input%pitch=s%pitch(b)
               input%pitch_rate=s%pitch_rate(b)
               call motion(m%air%blade,input,output,error)
               if (error/='') error stop 'sample motion'
               write(isample) output%position,output%velocity,output%bent,angle(:,b)
            end do
         end if
      end associate
   end subroutine

"""
OPEN = """
      if (.not.started) then
         started=.true.
         open(newunit=imid,file='mid.bin',access='stream',form='unformatted',status='replace')
         if (m%prescribed) open(newunit=isample,file='sample.bin',access='stream',form='unformatted',status='replace')
         inquire(file='force.bin',exist=forced)
         if (forced) open(newunit=iforce,file='force.bin',access='stream',form='unformatted',status='old')
      end if
      external_q=0
      if (half>0 .and. forced) read(iforce) external_q
"""


def instrument(code):
    def insert(anchor, extra, after=False):
        nonlocal code
        if code.count(anchor) != 1:
            raise ValueError(f"non-unique Physics anchor: {anchor}")
        code = code.replace(anchor, anchor + extra if after else extra + anchor)

    insert("   use FAST_Farm_WorldModel_Loads", "   use FAST_Farm_WorldModel_Blade, only: MotionInput, MotionOutput, motion\n")
    insert("   integer, parameter :: most = 80", """   real(wp) :: external_q=0,raw_row,reaction(3)
   logical :: forced=.false.,started=.false.
   integer :: imid,isample,iforce
""")
    insert("      e%shaft = shaft_map(m,half)", OPEN)
    insert("         res(ny) = res(ny)+r(nr)", "         reaction(b)=r(nr)\n")
    insert("      if (m%prescribed) then\n         e%left(ny,:) = 0",
           "      raw_row=res(ny)\n      if (half>0 .and. .not.m%prescribed) res(ny)=res(ny)-external_q\n")
    insert("            call air_loads(m%air, u%time, e%at, start%angle, e%air, used, message, allowed, e%lin)",
           "\n            if (message=='') call record_step(m,half,u,x,e,start%angle,used)", True)
    insert("   subroutine advance(m, h, half, u, start, x, e, message)", RECORD)
    return code


def compile_program(work):
    start = monotonic()
    objects = []
    for name in ("", "Wind", "Aero", "Blade", "Loads", "Physics", "IO", "main"):
        if name == "main":
            code = "program report\nuse FAST_Farm_WorldModel_IO\ncall world_model_cli()\nend program\n"
        else:
            source = "FAST_Farm_WorldModel" + ("_" + name if name else "") + ".f90"
            code = (ROOT / SOURCES / source).read_text()
            if name == "Physics":
                code = instrument(code)
        path = work / ((name or "Base") + ".f90")
        path.write_text(code)
        flags = FLAGS.split() + (["-O3"] if name in FAST else [])
        subprocess.run(["gfortran", *flags, "-c", path], cwd=work, check=True)
        objects.append(path.with_suffix(".o"))
    subprocess.run(["gfortran", "-fopenmp", *objects, "-o", "diagnostic"], cwd=work, check=True)
    return monotonic() - start


def native_input(path):
    with path.open(errors="replace") as stream:
        names = next(x for x in stream if x.split()[:1] == ["Time"]).split()
        units = dict(zip(names, next(stream).split(), strict=True))
    required = dict(Time="s", YawVzn="deg/s", RotSpeed="rpm", GenSpeed="rpm", Azimuth="deg", GenTq="kN-m",
                    LSShftMxa="kN-m", GenPwr="kW", RtAeroPwr="W")
    for b in range(1, 4):
        required[f"BlPitch{b}"] = "deg"
        for axis in "xyz":
            for k, unit in (("F", "N"), ("M", "N-m")):
                required[f"B{b}Root{k}{axis}r"] = unit
            for i in range(1, 50):
                fields = dict(TD="m")
                if b == 1:
                    fields.update(RD="-", TV="m/s", TA="m/s^2", RV="deg/s")
                for k, unit in fields.items():
                    required[f"B{b}N{i:03d}_{k}{axis}r"] = unit
    for i in range(1, 20):
        for k, unit in dict(Fx="N/m", Fy="N/m", Mm="N-m/m", Vx="m/s", Vy="m/s", Theta="deg").items():
            required[f"AB1N{i:03d}{k}"] = unit
    for k, unit in required.items():
        if units.get(k) != f"({unit})":
            raise ValueError((k, units.get(k), unit))
    data = ms.read_native(path)
    if any(peak(data[f"BlPitch{b}"] - data["BlPitch1"]) > 1e-9 for b in (2, 3)):
        raise ValueError("expected collective pitch")
    return data, dict(validated=len(required), invalid_ignored=list(units.values()).count("INVALID"),
                      samples=N, dt_s=DT, start_s=data["Time"][0], end_s=data["Time"][-1], finite=True)


def derivative(x, width, speed):
    """Local polynomial differentiation, using only the left window at the 11 m/s split."""
    out = np.empty_like(x)
    start = np.clip(np.arange(N) - width // 2, 0, N - width)
    if speed == 11:
        end = round(87.5 / DT)
        start[:end + 1] = np.minimum(start[:end + 1], end + 1 - width)
        start[end + 1:] = np.maximum(start[end + 1:], end)
    for k in range(width):
        i = np.flatnonzero(np.arange(N) - start == k)
        nodes = np.arange(width) - k
        weights = np.linalg.solve(nodes[None, :] ** np.arange(width)[:, None], np.eye(width)[1]) / DT
        out[i] = sum(v * x[i + j] for v, j in zip(weights, nodes))
    return out


def native_balance(speed, data, t, matrices):
    blade = matrices["blade"]
    mass = blade.line_mass * blade.weight
    r = blade.s + t.hub
    omega, wg = (data[k] * RPM for k in ("RotSpeed", "GenSpeed"))
    az = ms.unwrapped(data["Azimuth"])
    pitch = np.deg2rad(data["BlPitch1"])
    cb, sb = np.cos(pitch), np.sin(pitch)
    axis = ms.pitch_turn(data) @ ms.shaft(t)
    phase = np.deg2rad(az[:, None]) + np.arange(3) * 2 * np.pi / 3
    sn, co = np.sin(phase), np.cos(phase)
    cc, sc = ms.shaft(t)[[0, 2]]
    tilt = np.deg2rad(t.tilt)
    dg = t.gravity * np.cos(tilt) * np.stack([co * sb[:, None] - sc * sn * cb[:, None],
                                             -co * cb[:, None] - sc * sn * sb[:, None], cc * sn], -1)
    root = np.stack([np.stack([data[f"B{b}Root{k}{a}r"] for k in "FM" for a in "xyz"], 1)
                     for b in range(1, 4)], 1)
    reaction = root[..., 3:] + np.cross([0, 0, t.hub], root[..., :3])
    qb = np.einsum("tba,ta->t", reaction, axis)
    u = np.stack([np.stack([data[f"B{b}N{i:03d}_TD{a}r"] for i in range(1, 50) for a in "xyz"], 1)
                  for b in range(1, 4)], 1).reshape(N, 3, 49, 3)
    weighted = np.einsum("tbja,j->tba", u, mass)
    gravity = (weighted * dg).sum(1)
    spin = np.cross(axis[:, None, None], u + r[:, None] * np.eye(3)[2])
    rigid = mass @ ((cc * r)**2)
    change = omega[:, None] * (np.einsum("tbja,tbja,j->tb", spin, spin, mass) - rigid)
    true = np.einsum("tja,tja,j->t", spin[:, 0], ms.beam(data, "TV"), mass) - omega * rigid

    def elastic(width, pitch_rate=True):
        v = derivative(u, width, speed)
        if pitch_rate:
            v -= np.cross([0., 0., 1.], u) * derivative(pitch, width, speed)[:, None, None, None]
        v[0] = 0  # native static start, at rest in the rotating frame
        return change + np.einsum("tbja,tbja,j->tb", spin, v, mass)

    he = elastic(3)
    rot = ms.rotation_matrices(t, blade)[0]
    axes = ms.rotation(ms.beam(data, "RD"))
    rv = np.deg2rad(ms.beam(data, "RV"))
    rotary = np.einsum("ta,tjab,tjb,j->t", axis, axes @ rot @ axes.swapaxes(-1, -2), rv, blade.weight)
    rotary -= omega * np.einsum("a,jab,b,j", ms.shaft(t), rot, ms.shaft(t), blade.weight)
    qa = data["RtAeroPwr"] / omega
    yaw = np.sin(tilt) * np.deg2rad(data["YawVzn"])
    gen = avg(data["GenTq"] * 1000 * t.gear)
    shaft = avg(data["LSShftMxa"] * 1000)
    jr = matrices["rotor_inertia"]
    rotor = jr * np.diff(omega) / DT
    generator = t.gear * t.generator_inertia * np.diff(wg) / DT
    dh = np.diff(he.sum(1)) / DT
    g = avg(qa + gravity.sum(1)) - gen - rotor - generator - dh
    errors = dict(hub=avg(qb) - shaft - t.hub_inertia * np.diff(omega) / DT,
                  generator=shaft - gen - generator, mask_x3=3 * np.diff(he[:, 0] - true) / DT,
                  stencil=np.diff((elastic(5) - he).sum(1)) / DT)
    sources = dict(qa=avg(qa), gravity=avg(gravity.sum(1)), root=avg(qb), shaft=shaft, NTg=gen,
                   Jr_alpha=rotor, NJg_alpha=generator, elastic=dh, g=g,
                   rigid_combined=(jr + t.gear**2 * t.generator_inertia) * np.diff(omega) / DT,
                   relative_gen=t.gear * t.generator_inertia * np.diff(wg - t.gear * omega) / DT,
                   yaw_correction=avg(data["RtAeroPwr"] / (omega + yaw) - qa),
                   rotary_B1=np.diff(rotary) / DT, omit_pitch_rate=np.diff((elastic(3, False) - he).sum(1)) / DT)
    sources.update(zip(("flap", "edge", "axial"), avg(gravity).T))
    offset = json.loads((HERE / "multispeed_checks.json").read_text())["conditions"][f"{speed} m/s"]
    percent = offset[ms.OFFSET_RESULT]["torque"]["offset_from_azimuth_error_percent"]
    scale = SCALE[speed]
    kin = az[0] + np.r_[0., np.cumsum(np.rad2deg(avg(omega)) * DT)] - az
    result = dict(S_Nm=scale, offset_percent=percent, Jr=jr, max_yaw_projection_rad_s=peak(yaw),
                  speed_integral_minus_azimuth_deg=dict(max_abs=peak(kin), end=kin[-1]), windows={})
    for name, span in windows(speed).items():
        means = {k: x[span].mean() for k, x in errors.items()}
        bound = sum(abs(x) for x in means.values())
        ok = peak(list(means.values())) <= LIMITS["native_each"] * scale and bound <= LIMITS["native_sum"] * scale
        result["windows"][name] = dict(native={k: stats(v, sources["qa"], span) for k, v in sources.items()},
                                       reconstruction_Nm=means, conservative_Nm=bound, within_limits=ok,
                                       status=("passed" if ok else "failed") if speed in TARGET else "control",
                                       pitch_max_deg=peak(data["BlPitch1"][span.start:span.stop + 1]))
    cache = dict(qa=sources["qa"], g=g, gravity=gravity, elastic=dh, required=gen + generator, rotor=rotor,
                 mass=mass, r=r, dg=dg, edge=weighted[:, :, 1], phase=phase, az=az, rpm=data["RotSpeed"],
                 shaft=data["LSShftMxa"] * 1000, power=data["GenPwr"], omega=omega)
    return result, cache


def wind(archive, speed):
    return TurbSimFile(str(archive / f"multispeed/wind/seed{ms.CONDITIONS[speed].seed}.bts"))


def prepare(archive, executable, place, speed):
    start = monotonic()
    folder = archive / f"multispeed/u{speed}"
    path = folder / ms.FARM.with_name("Case.T1.out")
    data, units = native_input(path)
    np.random.seed(0)
    turbine = ms.Turbine(folder / ms.FST)
    matrices = ms.structure(turbine, ms.MATRICES)
    result, cache = native_balance(speed, data, turbine, matrices)
    result.update(input=str(path), channels=units, seed=ms.CONDITIONS[speed].seed)
    cache.update({k: data[k] for k in data if k.startswith(("B1N0", "AB1N")) and "_D" not in k
                  or k in ("RotSpeed", "BlPitch1", "Azimuth")})
    np.savez(place / "native.npz", **cache)
    ms.write_wind_section(place / "section", ms.cut_wind_section(wind(archive, speed), ms.DURATION,
                                                               ms.X_RANGE, **ms.native_grid(folder)))
    backend = ms.CoupledBackend(executable, place, turbine, matrices, folder / ms.FST, place / "section")
    given = [data[f"BlPitch{b}"] for b in (1, 2, 3)] + [data["GenTq"]]
    for tag, kind, extra in (("free", ms.FREE, []), ("given", ms.PRESCRIBED, [cache["az"], cache["rpm"]])):
        backend.table(np.column_stack(given + extra), ms.COLUMNS[kind]).rename(place / tag)
    dump(place / "channels.json", backend.names)
    result["preparation_s"] = monotonic() - start
    dump(place / "native.json", result)
    return result["preparation_s"]


def native_stage(work, archive, executable, source):
    start = monotonic()
    for u in SPEEDS:
        (work / str(u)).mkdir(exist_ok=True)
    with ThreadPoolExecutor(1) as thread, ProcessPoolExecutor(5, mp_context=get_context("spawn")) as pool:
        build = thread.submit(compile_program, work)
        jobs = [pool.submit(prepare, archive, executable, work / str(u), u) for u in SPEEDS]
        compile_s = build.result()
        for job in jobs:
            job.result()
    elapsed = monotonic() - start
    if elapsed > 180:
        raise TimeoutError("native verification")
    dump(work / "native.json", dict(**source, archive=str(archive), executable=str(executable),
                                    compile_s=compile_s, native_s=elapsed))


def run(place, name, executable, force=None):
    start = monotonic()
    folder = place / name
    folder.mkdir()
    if force is not None:
        if force.shape != ((N - 1) * SUBSTEPS,) or not np.isfinite(force).all():
            raise ValueError("invalid torque sequence")
        force.astype("f8").tofile(folder / "force.bin")
    drivers = place / ("given" if "given" in name else "free")
    command = [executable, "--world-model", "rollout", place / "model-4.wm", "0", drivers, folder / "series",
               "--wind", place / "section"]
    call = subprocess.run(command, cwd=folder, capture_output=True, text=True, timeout=570)
    if call.returncode:
        raise RuntimeError(f"{folder}: {call.stderr} {call.stdout}")
    values = np.loadtxt(folder / "series", skiprows=1)
    if len(values) != N or peak(values[:, 0] - DT * np.arange(N)) > 1e-6 or not np.isfinite(values).all():
        raise ValueError(f"incomplete rollout: {folder}")
    elapsed = monotonic() - start
    dump(folder / "seconds", elapsed)
    return elapsed


def series(place, name):
    rows = np.loadtxt(place / name / "series", skiprows=1)[:, 1:]
    return dict(zip(json.loads((place / "channels.json").read_text()), rows.T))


def records(place, name, sample=False):
    kind, path, count = (SAMPLE, "sample.bin", N) if sample else (MID, "mid.bin", (N - 1) * SUBSTEPS)
    data = np.fromfile(place / name / path, dtype=kind)
    times = np.maximum(np.arange(N) * DT - 1e-5, 0) if sample else (np.arange(count) + 0.5) * STEP
    if len(data) != count or peak(data["time"] - times) > 1e-8 or not np.isfinite(data.view("f8")).all():
        raise ValueError(f"bad record count, times or values: {place}/{name}/{path}")
    return data


def equivalent(place, kind):
    a, b = (series(place, tag + kind) for tag in ("official_", "diag_"))
    diff = {k: peak(a[k] - b[k]) for k in a}
    gaps = dict(azimuth_deg=peak(ms.unwrapped(a["Azimuth"]) - ms.unwrapped(b["Azimuth"])),
                speed_rpm=diff["RotSpeed"], tip_m=max(x for k, x in diff.items() if "049_TD" in k))
    return dict(max_abs=gaps, passed=all(x <= LIMITS["equivalence"][k] for k, x in gaps.items()))


def baselines(work, executable):
    start = monotonic()
    # Reserve two slots for the first replay and B1 worker while the controls start.
    with ThreadPoolExecutor(13) as pool:
        jobs = {}
        for group in (TARGET, SPEEDS[2:]):
            for kind in ("given", "free"):
                for u in group:
                    for tag, exe in (("diag_", work / "diagnostic"), ("official_", executable)):
                        name = tag + kind
                        jobs[pool.submit(run, work / str(u), name, exe)] = (u, name)
        done = {u: {} for u in SPEEDS}
        for job in as_completed(jobs):
            u, name = jobs[job]
            done[u][name] = job.result()
            if len(done[u]) == 4:
                place = work / str(u)
                checks = {kind: equivalent(place, kind) for kind in ("given", "free")}
                dump(place / "baseline.json", dict(seconds=done[u], equivalence=checks))
                yield u, checks
    dump(work / "baseline_s", monotonic() - start)


def budget(n, m, jr):
    terms = dict(g=n["g"], aero=mid(m["aero"].sum(1)) - n["qa"],
                 gravity=mid(m["gravity"].sum((1, 2))) - avg(n["gravity"].sum(1)),
                 elastic=n["elastic"] - mid(m["elastic"].sum(1)), shaft=n["required"] - mid(m["shaft"]))
    terms["discrete"] = n["rotor"] - jr * mid(m["accel"])
    terms["D"] = mid(m["D"])
    terms["unfilled"] = terms["D"] - sum(terms[k] for k in TERMS + ("discrete",))
    return terms


def model_budget(place, speed):
    result = json.loads((place / "native.json").read_text())
    result.update(json.loads((place / "baseline.json").read_text()))
    if not all(c["passed"] for c in result["equivalence"].values()):
        result.update(model_status="failed equivalence", replay=dict(status="not run"))
        return result
    n = dict(np.load(place / "native.npz"))
    given, free = (records(place, "diag_" + k) for k in ("given", "free"))
    sample = records(place, "diag_given", True)
    s, jr = result["S_Nm"], result["Jr"]
    terms = budget(n, given, jr)
    np.savez(place / "terms.npz", **terms)
    extra = dict(model_aero=mid(given["aero"].sum(1)), model_gravity=mid(given["gravity"].sum((1, 2))),
                 model_elastic=mid(given["elastic"].sum(1)), model_shaft=mid(given["shaft"]),
                 aero_sample_minus_mid=avg(sample["aero"].sum(1)) - mid(given["aero"].sum(1)),
                 gravity_sample_minus_mid=avg(sample["gravity"].sum((1, 2))) - mid(given["gravity"].sum((1, 2))),
                 free_minus_given_aero=mid((free["aero"] - given["aero"]).sum(1)),
                 free_minus_given_gravity=mid((free["gravity"] - given["gravity"]).sum((1, 2))),
                 free_minus_given_elastic_reaction=mid((given["elastic"] - free["elastic"]).sum(1)),
                 free_minus_given_shaft_reaction=mid(given["shaft"] - free["shaft"]),
                 free_minus_given_rigid_reaction=jr * mid(given["accel"] - free["accel"]))
    for i, k in enumerate(("flap", "edge", "axial")):
        extra[k] = mid(given["gravity"][:, :, i].sum(1)) - avg(n["gravity"][:, i])
    position = sample["motion"].reshape(N, 3, -1)[..., :147].reshape(N, 3, 49, 3)
    weighted = np.einsum("tbja,j->tba", position - n["r"][:, None] * np.eye(3)[2], n["mass"])
    geo = (weighted * n["dg"]).sum((1, 2))
    extra["modal_minus_geometric_gravity"] = avg(sample["gravity"].sum((1, 2)) - geo)
    psi = np.rad2deg(given["psi"])
    integrated = np.cumsum(np.rad2deg(given["omega"]) * STEP) + n["az"][0]
    result.update(model_status="passed", midpoints=len(given), max_free_row_Nm=peak(free["D"]),
                  midpoint_angle_gap_deg=peak(integrated - np.rad2deg(given["omega"]) * STEP / 2 - psi),
                  max_interval_unfilled_Nm=peak(terms["unfilled"]))
    for name, span in windows(speed).items():
        w = result["windows"][name]
        w["balance"] = {k: stats(x, n["qa"], span) for k, x in terms.items()}
        w["algebra_passed"] = abs(w["balance"]["unfilled"]["Nm"]) <= LIMITS["algebra"] * s
        w["diagnostics"] = {k: stats(x, n["qa"], span) for k, x in extra.items()}
        rows = slice(span.start, span.stop + 1)
        phase_only = np.zeros(span.stop - span.start + 1)
        shifts = []
        for b in range(3):
            a = n["phase"][rows, b]
            basis = np.stack([np.ones_like(a), np.cos(a), np.sin(a)], 1)
            pair = np.stack([n["edge"][rows, b], weighted[rows, b, 1]], 1)
            coef = np.linalg.lstsq(basis, pair, rcond=None)[0][1:]
            amp = np.linalg.norm(coef, axis=0)
            diff = coef[:, 1] * amp[0] / amp[1] - coef[:, 0]
            delta = np.diff(np.arctan2(coef[1], coef[0]))[0]
            shifts.append(np.rad2deg(np.arctan2(np.sin(delta), np.cos(delta))))
            phase_only += (basis[:, 1:] @ diff) * n["dg"][rows, b, 1]
        w["edge_1P"] = dict(phase_shift_deg=shifts, phase_only_Nm=avg(phase_only).mean())
    row = result["windows"][FULL]
    rank = sorted(TERMS, key=lambda k: -abs(row["balance"][k]["Nm"]))
    result["rank"] = rank
    mean = row["balance"]["D"]["Nm"]
    result["largest_fraction_of_D"] = row["balance"][rank[0]]["Nm"] / mean if mean else None
    result["candidates"] = [k for k in rank if row["balance"][k]["Nm"] * np.sign(mean) >= LIMITS["candidate"] * abs(mean)]
    result["eligible"] = speed in TARGET and row["within_limits"] and row["algebra_passed"]
    return result


def replay(place, speed, result):
    """Test the entire row, then the largest signed-mean term, then the top pair if needed."""
    if not result.get("eligible"):
        return dict(status="not run", reason="control or prerequisite")
    start = monotonic()
    n = dict(np.load(place / "native.npz"))
    terms = dict(np.load(place / "terms.npz"))
    t = ms.Turbine(Path(result["input"]).parent.parent / ms.FST)
    given = records(place, "diag_given")
    marks = [0, 20, 60] + ([87.5] if speed == 11 else []) + [120]
    outputs = {}
    report = dict(status="completed", trials={})

    def evaluate(tag, torque=None):
        if torque is not None:
            run(place, tag, place.parent / "diagnostic", -torque)
        y = series(place, tag)
        shaft = t.shaft_stiffness * y["ShaftTwist_rad"] + t.shaft_damping * RPM * (y["RotSpeed"] - y["GenSpeed"] / t.gear)
        gaps = dict(azimuth_deg=ms.unwrapped(y["Azimuth"]) - n["az"], speed_rpm=y["RotSpeed"] - n["rpm"],
                    shaft_Nm=shaft - n["shaft"], power_kW=y["GenPwr"] - n["power"])
        outputs[tag] = gaps
        base = outputs["diag_free"]
        e, ref = gaps["azimuth_deg"], base["azimuth_deg"]
        end, l2 = abs(e[-1] / ref[-1]), np.linalg.norm(e) / np.linalg.norm(ref)
        m = records(place, tag)
        item = dict(seconds=json.loads((place / tag / "seconds").read_text()), end_ratio=end, l2_ratio=l2,
                    differing_upper_counts=int(np.count_nonzero(m["upper"] != given["upper"])),
                    max_corrected_row_Nm=peak(m["D"] if torque is None else m["D"] - torque),
                    first_external_Nm=0 if torque is None else -torque[0])
        for key, x in gaps.items():
            def summary(v):
                return dict(max_abs=peak(v), rms=ms.rms(v), at_s={str(a): v[round(a / DT)] for a in marks})
            item[key] = dict(error=summary(x), change_from_free=summary(x - base[key]))
        if torque is not None:
            item["passed"] = max(end, l2) <= LIMITS["complete" if tag == "complete" else "major"]
        return item

    trials = report["trials"]
    trials["diag_free"] = evaluate("diag_free")
    trials["complete"] = evaluate("complete", given["D"])
    if not trials["complete"]["passed"]:
        report.update(major_status="not run", reason="complete failed")
    else:
        first, second = result["rank"][:2]
        a, b = (np.repeat(terms[k], SUBSTEPS) for k in (first, second))
        trials[first] = evaluate(first, a)
        selected = [first]
        if not trials[first]["passed"]:
            selected.append(second)
            with ThreadPoolExecutor(2) as pool:
                jobs = {k: pool.submit(evaluate, k, v) for k, v in ((second, b), ("joint", a + b))}
                trials.update({k: job.result() for k, job in jobs.items()})
            interaction = sum(c * outputs[k]["azimuth_deg"] for c, k in
                              [(1, "joint"), (-1, first), (-1, second), (1, "diag_free")])
            report.update(interaction_deg=interaction[-1], max_interaction_deg=peak(interaction),
                          linear_allowed=abs(interaction[-1]) <= LIMITS["interaction"] * abs(outputs["diag_free"]["azimuth_deg"][-1]))
        last = "joint" if len(selected) == 2 else first
        report.update(selected=selected, major_status="passed" if trials[last]["passed"] else "failed")
    report["wall_s"] = monotonic() - start
    dump(place / "replay.json", report)
    return report


def node_data(n, key):
    return np.stack([n[f"AB1N{i:03d}{key}"] for i in range(1, 20)], 1)


def proxy(archive, speed, turbine, box, n, nodes, element):
    """Retain the four sampled B1 series behind the existing late-window means.

    Run in a separate worker. The intercepts only extend the time range, protect the split,
    and collect the quantities that load_sources otherwise averages away.
    """
    call, wind_at = ms.NodeElement.__call__, ms.box_wind
    values, static = [], []
    r = element.bem.r
    truth = node_data(n, "Fy")

    def capture(self, *args):
        loads, used = call(self, *args)
        values.append(np.trapz((loads[1] - truth) * r, r, axis=1))
        return loads, used

    def torsion(*args):
        # Preserve the existing proxy. Express its integrated orientation in the unpitched
        # frame only for the common-path static-angle comparison (Blade:section_angle).
        frames = []

        def capture_angle(axes):
            frames.append(axes)
            return ms.section_angle(axes)

        with patch.object(autonomous, "section_angle", capture_angle):
            angle = original(*args)
        turn = ms.pitch_turn(n)[:, None]
        same_frame = angle.copy()
        same_frame[:, 1:] += (ms.section_angle(turn.swapaxes(-1, -2) @ frames[0] @ turn)
                              - ms.section_angle(frames[0]))
        static.append(same_frame)
        return angle

    def gradient(x, dt):
        out = np.gradient(x, dt)
        if speed == 11:
            out[3500] = (3 * x[3500] - 4 * x[3499] + x[3498]) / (2 * dt)
        return out

    original = ms.Rotor.torsion
    local = SimpleNamespace(**vars(np))
    local.gradient = gradient
    with (patch.dict(ms.SPANS, {ms.LATE: slice(0, N)}), patch.object(ms, "np", local),
          patch.object(ms.NodeElement, "__call__", capture), patch.object(ms.Rotor, "torsion", torsion),
          patch.object(ms, "box_wind", lambda b, t, p: wind_at(b, np.maximum(t, 0), p))):
        ms.load_sources(archive, turbine, box, n, nodes)
    return dict(zip(("native_flow_angle", "model_flow", "static_angle", "both"), values, strict=True)), static[0]


def zturn(angle):
    c, s, zero = np.cos(angle), np.sin(angle), angle * 0
    return np.stack([c, -s, zero, s, c, zero, zero, zero, zero + 1], -1).reshape(*angle.shape, 3, 3)


def mechanism(place, n, turbine, box, element, offsets, static):
    """One common sampled path. Hold all three blades' relative-flow disk skew fixed."""
    sample, given = records(place, "diag_given", True), records(place, "diag_given")
    r, s = element.bem.r, n["r"]
    inward, outward = (np.stack([np.interp(x, y, row) for row in np.eye(len(y))], 1)
                       for x, y in ((r, s), (s, r)))
    offset = outward @ offsets
    beta = np.deg2rad(n["BlPitch1"])
    rate = sample["rate"]
    frames = ms.root_axes(n["phase"].ravel())
    apex = np.array([ms.OVERHANG * np.cos(ms.TILT), 0., ms.HUB_HEIGHT])
    normal_axis = ms.shaft(turbine)
    raw = sample["motion"].reshape(N, 3, -1)

    def model(b):
        a = raw[:, b]
        return (a[:, :147].reshape(N, 49, 3), a[:, 147:294].reshape(N, 49, 3),
                a[:, 294:-49].reshape(N, 49, 3, 3).swapaxes(-1, -2), a[:, -49:])

    def section(bent, turn):
        return ms.section_angle(turn.swapaxes(-1, -2)[:, None] @ bent @ turn[:, None])

    def geometry(state, b=0, pitch=beta, speed=rate):
        pos, vel, bent, angle = state
        turn, frame = zturn(pitch), frames[b::3]
        axes = autonomous.turned_section(bent, angle, turn)[0]
        center = np.einsum("tjab,jb->tja", axes, offset)
        arm = pos + center
        shaft = turn @ normal_axis
        spin = n["omega"][:, None] * shaft - speed[:, None] * np.eye(3)[2]
        velocity = vel + np.cross(spin[:, None], center)
        back = turn.swapaxes(1, 2)
        tangent = np.einsum("tab,tjb->tja", back, axes[..., 2])
        slope = np.arctan2(tangent[..., 0], tangent[..., 2])
        at = np.einsum("tab,nj,tjb->tna", frame.swapaxes(1, 2) @ back, inward, arm, optimize=True)
        flow = np.einsum("tab,tjb->tja", frame, ms.box_wind(box, sample["time"], apex + at))
        flow -= np.einsum("tab,nj,tjb->tna", back, inward, velocity, optimize=True)
        tilt = slope @ inward.T
        vx = flow[..., 0] * np.cos(tilt) - flow[..., 2] * np.sin(tilt)
        theta = pitch[:, None] + element.bem.twist - angle @ inward.T
        return SimpleNamespace(arm=arm, flow=flow, inputs=(vx, flow[..., 1], theta),
                               slope=slope, turn=turn, shaft=shaft)

    base = model(0)
    model_geo = geometry(base)
    flow = np.stack([model_geo.flow, geometry(model(1), 1).flow, geometry(model(2), 2).flow], 1)
    disk = ms.Rotor.skew(SimpleNamespace(element=element), flow.reshape(-1, 19, 3), frames, n["phase"].ravel())
    skew = [v[::3] for v in disk]
    native_axes = ms.rotation(ms.beam(n, "RD"))
    native = (ms.beam(n, "TD") + s[:, None] * np.eye(3)[2], ms.beam(n, "TV"), native_axes,
              section(native_axes, zturn(beta)))
    native_geo = geometry(native)
    truth = np.stack([node_data(n, k) for k in ("Fx", "Fy", "Mm")])

    def integrated(geo, load, nodes=False):
        slope, arm, grid = geo.slope, geo.arm, s
        if nodes:
            slope, arm, grid = slope @ inward.T, np.einsum("nj,tja->tna", inward, arm), r
        else:
            load = load @ outward.T
        co, sn = np.cos(slope), np.sin(slope)
        x, y, z = (geo.turn[:, None, :, k] for k in range(3))
        fn = load[0, ..., None] * (co[..., None] * x - sn[..., None] * z)
        ft = -load[1, ..., None] * y
        mm = load[2, ..., None] * (sn[..., None] * x + co[..., None] * z)

        def axial(v):
            return np.einsum("tja,ta->tj", v, geo.shaft)

        parts = np.stack([np.trapz(axial(v), grid, axis=1) for v in (np.cross(arm, fn), np.cross(arm, ft), mm)])
        if not nodes:
            return parts.sum(0)
        # Consistent Line2 forces on a straight segment, linear arm and force density.
        correction = axial(np.cross(np.diff(arm, axis=1), np.diff(fn + ft, axis=1))) @ np.diff(grid) / 6
        return parts, parts.sum(0) - correction

    def compute(geo, inputs=None):
        loads = element(*(geo.inputs if inputs is None else inputs), skew)[0]
        return integrated(geo, loads)

    def change(*fields):
        return compute(geometry(tuple(base[i] if i in fields else v for i, v in enumerate(native))))

    q0, qm = compute(native_geo), compute(model_geo)
    q19, line = integrated(native_geo, truth, True)
    q49 = integrated(native_geo, truth)
    nominal = np.trapz(truth[1] * r, r, axis=1)
    disp, vel, twist = (v - q0 for v in (change(0, 2), change(1), change(3)))
    vx, vy = (node_data(n, k) for k in ("Vx", "Vy"))
    native_inflow = compute(native_geo, (vx, vy, np.deg2rad(node_data(n, "Theta"))))
    same_theta = compute(native_geo, (vx, vy, native_geo.inputs[2]))
    static_q = compute(geometry((*native[:3], static)))
    actual = sample["aero"][:, 0]
    values = dict(nominal=nominal, normal=q19[0], tangential=q19[1], couple=q19[2],
                  deformed_minus_nominal=q19.sum(0) - nominal, integration49_minus19=q49 - q19.sum(0),
                  line2_minus19=line - q19.sum(0), element_native_inputs=native_inflow - q49,
                  theta_at_native_flow=same_theta - native_inflow, relative_flow=q0 - same_theta,
                  static_minus_native=static_q - q0,
                  displacement_bending=disp, velocity=vel, torsion=twist, all_motion=qm - q0,
                  interaction=qm - q0 - disp - vel - twist, common_minus_actual=qm - actual,
                  rate_center_only=q0 - compute(geometry(native, speed=0 * rate)),
                  half_interval_pitch_shift=compute(geometry(native, pitch=beta - DT * rate / 2)) - q0,
                  native_path_minus_fixed_load=q0 - q49, actual_minus_native_nominal=actual - nominal)
    try:
        values["angle_minus_zero_fixed_state"] = q0 - compute(geometry(native, pitch=0 * beta))
    except ValueError as error:
        if "no inflow solution" not in str(error):
            raise
        # This counterfactual can fall outside the element solver's domain. Never trim the window.
    return {k: avg(v) for k, v in values.items()} | dict(sample_minus_mid=avg(actual) - mid(given["aero"][:, 0]))


def blade_checks(archive, place, speed, result):
    if result["model_status"] != "passed":
        return result
    start = monotonic()
    np.random.seed(0)
    n = dict(np.load(place / "native.npz"))
    folder = archive / f"multispeed/u{speed}"
    turbine = ms.Turbine(folder / ms.FST)
    box = wind(archive, speed)
    element = ms.NodeElement(folder / "5MW_Baseline")
    offsets = np.array(ms.Rotor.offsets(folder / "5MW_Baseline"))
    nodes = ms.native_nodes(n, ms.Sections(folder), element, offsets)
    basic, static = proxy(archive, speed, turbine, box, n, nodes, element)
    row, scale = result["windows"][FULL], result["S_Nm"]
    detail = {}
    if speed in TARGET and row["algebra_passed"] and abs(row["balance"]["aero"]["Nm"]) >= LIMITS["detail"] * scale:
        detail = mechanism(place, n, turbine, box, element, offsets, static)
    if detail and "angle_minus_zero_fixed_state" not in detail:
        result["angle_minus_zero_fixed_state"] = "failed: no inflow solution, effect indeterminate"
    result["B1_detail_status"] = "completed" if detail else "not run"
    with np.load(place / "terms.npz") as terms:
        dm, aero = terms["D"], terms["aero"]
    f = 3 * avg(basic["both"])
    gap = dm - n["g"] - f
    for name, span in windows(speed).items():
        w = result["windows"][name]
        w["B1_proxy_inputs"] = {k: stats(avg(v), n["qa"], span) for k, v in basic.items()}
        if detail:
            w["B1_diagnostics"] = {k: stats(x, n["qa"], span) for k, x in detail.items()}
        extra = gap[span].mean()
        comparable = w["within_limits"] and w["algebra_passed"]
        within = abs(extra) <= LIMITS["proxy"] * scale
        status = "control" if speed not in TARGET else "passed" if within else "failed"
        zero = w["pitch_max_deg"] == 0 and name in (FULL, "0-87.5")
        w["proxy_test"] = dict(f_proxy=stats(f, n["qa"], span), g_plus_f=stats(n["g"] + f, n["qa"], span),
                               extra=stats(gap, n["qa"], span), aero_minus_proxy=stats(aero - f, n["qa"], span),
                               within_20pct_S=within,
                               zero_pitch_status=(status if comparable else "indeterminate") if zero else "not applicable",
                               exceeds_budget_and_reconstruction=abs(extra) >= LIMITS["detail"] * scale
                               and abs(extra) > w["conservative_Nm"])
    result["B1_s"] = monotonic() - start
    dump(place / "model.json", result)
    return result


DEFINITIONS = dict(
    target_mps=TARGET, controls_mps=SPEEDS[2:], samples=N, sample_dt_s=DT, substeps=SUBSTEPS,
    midpoint_dt_s=STEP, first_midpoint_s=STEP / 2, thresholds=LIMITS,
    units="Low-speed shaft Nm, Nms and percent of the window mean native Qa. Positive = excess drive.",
    native="Trapezoidal RtAeroPwr [W] / RotSpeed [rad/s]. Yaw projection reported separately. Endpoint momentum differences.",
    scale="Fixed S. 97000 * abs(offset_from_azimuth_error_percent) * mean(GenTq[800:4801]) / 100 at commit ffaff95df. "
          "offset_percent is the present value of multispeed_checks.json.",
    reconstruction="3-point derivative vs 5-point, one-sided ends, zero initial relative velocity, left at 87.5 s for u11. "
                   "B1 TV check x3. B1 rotary is a sensitivity, outside g. Sum of absolute signed window means.",
    g="Qa_native + QG_native - NTg - Jr*alpha - dHe/dt - NJg*domega_g/dt",
    balance="D = g + aero(model-native) + gravity(model-native) + elastic(dHe/dt-Ie) + shaft(NTg+NJg*domega_g/dt-Ts)"
            " + discrete(Jr*deltaOmega/dt-Jr*mean(alpha_mid)). Unfilled = direct D minus this sum.",
    phase="Fit intercept, cos and sin of native azimuth per blade to mass-weighted edge displacement. "
          "Rotate native harmonic to model phase at fixed native amplitude and apply native gravity derivative.",
    proxy="Three times B1 nominal-radius 19-node torque difference at native motion, multispeed_checks.load_sources "
          "with model flow and static torsion. Original wind-only skew proxy. Other B1 rows are one blade.",
    B1="Sampled motion in pitched root axes. Fixed disk skew from all three model relative flows, same wind times "
       "max(t-1e-5,0). Independent displacement+bend, velocity, torsion with center update. Interaction = all minus singles. "
       "19-node trapezoid vs 49-station interpolation and trapezoid at fixed native loads. Line2 approximates a linear "
       "force and arm on each reference segment. Pitch shifts are partial sensitivities at fixed motion.",
    selection="Descending absolute signed full-window means, ties g/aero/gravity/elastic/shaft. "
              "Candidate if same sign and >=80% of D. Add second only if largest alone fails. No residual top-up.",
    replay="Free row R-Qext, R=-D. Complete Qext=-D_given per midpoint. Components use negative interval means "
           "on all four steps. No sample forcing. Ratios are absolute endpoint and L2 over 4801 unwrapped errors.",
    gates="Individual and summed native errors, algebra, proxy and detail are fractions of S. Replay limits apply "
          "to both ratios. Controls report comparisons only. Interaction is relative to free endpoint error.",
    formulas="Reconstruction hub = shifted roots - shaft - Jhub*alpha, generator = shaft - NTg - NJg*alpha_g. "
             "Mask = 3*(dHe_B1 - dHe_TV), stencil = dHe_5 - dHe_3. Fixed-state pitch probes suppress beta, "
             "suppress the center pitch-rate term, or shift beta by -dt*rate/2. No controller response.",
    limits="Only u11/u14 gated. B2/B3 node velocities, rotations and aerodynamic loads incomplete. "
           "No identification of native transfer or three-blade torsion from B1. DF/DM excluded.",
)


def execute(work, archive, exe, stage):
    def git(*command):
        return subprocess.check_output(["git", *command], cwd=ROOT, text=True).strip()

    changed = git("diff", "--name-only", "HEAD", "--", f"{SOURCES}/FAST_Farm_WorldModel*.f90")
    source = dict(commit=git("rev-parse", "HEAD"), sources_changed_since_commit=[Path(x).name for x in changed.split()])
    if stage in ("native", "all"):
        if any(work.iterdir()):
            raise ValueError("use a fresh, empty work directory")
        native_stage(work, archive, exe, source)
    meta = json.loads((work / "native.json").read_text())
    if (source, archive, exe) != ({k: meta[k] for k in source}, Path(meta["archive"]).resolve(), Path(meta["executable"]).resolve()):
        raise ValueError("changed source commit or inputs")
    if stage == "native":
        return {**meta, "conditions": {u: json.loads((work / str(u) / "native.json").read_text()) for u in SPEEDS}}
    if stage in ("all", "model"):
        with ThreadPoolExecutor(2) as workers, ProcessPoolExecutor(5, mp_context=get_context("spawn")) as blades:
            jobs = []
            for u, _ in baselines(work, exe):
                place = work / str(u)
                result = model_budget(place, u)
                if stage == "all" and result.get("eligible"):
                    jobs.append(workers.submit(replay, place, u, result))
                if result["model_status"] == "passed":
                    jobs.append(blades.submit(blade_checks, archive, place, u, result))
                else:
                    dump(place / "model.json", result)
            for job in jobs:
                job.result()
    conditions = {u: json.loads((work / str(u) / "model.json").read_text()) for u in sorted(SPEEDS)}
    if stage == "replay":
        with ThreadPoolExecutor(2) as pool:
            jobs = [pool.submit(replay, work / str(u), u, conditions[u]) for u in TARGET]
            for job in jobs:
                job.result()
    # Use the extents of the persisted stages so separate invocations have comparable timing.
    native_end = (work / "native.json").stat().st_mtime
    base_end = (work / "baseline_s").stat().st_mtime
    base_s = float((work / "baseline_s").read_text())
    model_end = max((work / str(u) / "model.json").stat().st_mtime for u in SPEEDS)
    ends, starts = [], []
    for u, row in conditions.items():
        for w in row["windows"].values():
            if "balance" not in w:
                continue
            w["reconstruction"] = {k: dict(Nm=x, Nms=x * w["native"]["qa"]["Nms"] / w["native"]["qa"]["Nm"],
                                            percent=100 * x / w["native"]["qa"]["Nm"])
                                   for k, x in w.pop("reconstruction_Nm").items()}
            w["threshold_Nm"] = LIMITS["proxy"] * row["S_Nm"]
        if stage != "model" and row.get("eligible"):
            path = work / str(u) / "replay.json"
            row["replay"] = json.loads(path.read_text())
            if len(row["replay"].get("selected", [])) == 1:
                row["replay"].update(second_and_joint="not run: first passed", interaction="not applicable")
            ends.append(path.stat().st_mtime)
            starts.append(ends[-1] - row["replay"]["wall_s"])
        else:
            row["replay"] = dict(status="not run", reason="control" if u not in TARGET else "stage or prerequisite")
    end = max([model_end, *ends])
    native_s = meta.pop("native_s")
    timing = dict(native_including_build=native_s, build=meta.pop("compile_s"), baselines=base_s,
                  model_including_B1=model_end - base_end + base_s,
                  replay_wall=max(ends) - min(starts) if ends else 0., wall_including_gaps=end - native_end + native_s)
    timing["within_stage_limits"] = (native_s <= 180 and timing["model_including_B1"] <= 600
                                     and timing["replay_wall"] <= 600 and timing["wall_including_gaps"] <= 1380)
    return dict(**meta, compiler=dict(command="gfortran", flags=FLAGS, O3=FAST), definitions=DEFINITIONS,
                seconds=timing, conditions=conditions)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("executable", type=Path)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--work", type=Path, help="dedicated scratch directory to keep between stages")
    parser.add_argument("--stage", choices=("all", "native", "model", "replay", "report"), default="all")
    args = parser.parse_args()
    if args.stage != "all" and not args.work:
        parser.error("--work is needed for separate stages")
    archive, exe = args.archive.resolve(strict=True), args.executable.resolve(strict=True)
    start = monotonic()
    with tempfile.TemporaryDirectory(prefix="drift-") as scratch:
        work = args.work.resolve() if args.work else Path(scratch)
        work.mkdir(exist_ok=True)
        result = execute(work, archive, exe, args.stage)
        if "seconds" in result:
            json.dumps(result, allow_nan=False, default=lambda x: x.item())
            result["seconds"]["cli_through_serialization"] = monotonic() - start
            elapsed = time() - (work / "native.json").stat().st_mtime
            result["seconds"]["wall_through_report_including_gaps"] = elapsed + result["seconds"]["native_including_build"]
            result["invocation"] = args.stage
        print(json.dumps(result, indent=1, allow_nan=False, default=lambda x: x.item()))


if __name__ == "__main__":
    main()
