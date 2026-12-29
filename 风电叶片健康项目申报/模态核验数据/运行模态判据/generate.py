"""Synthetic 12-channel records with physical blade shapes, cyclic pairs and rotor harmonics (extends oma.synthetic)."""
import numpy as np
from scipy.signal import lfilter
from criteria import REFERENCE, HZ9, MODES
FS, N = 40, 24000
LABELS = [f"B{b}N{n}_TD{a}r" for b in (1, 2, 3) for n in ("025", "049") for a in "xy"]
ZETA = dict(flap1=0.15, edge1=0.01, flap2=0.05, edge2=0.025)  # oma.synthetic


def oscillator(rng, f, z):
    """Unit-variance displacement and velocity/omega of a white-forced oscillator, stationary from the start."""
    from scipy.linalg import expm, cholesky
    w = 2 * np.pi * f
    ad = expm(np.array([[0, w], [-w, -2 * z * w]]) / FS)
    eps = rng.normal(size=(N, 2)) @ cholesky(np.eye(2) - ad @ ad.T, lower=True).T
    eps[0] = rng.normal(size=2)
    lam, v = np.linalg.eig(ad)
    u = eps @ np.linalg.inv(v).T
    return (np.stack([lfilter([1], [1, -l], u[:, i]) for i, l in enumerate(lam)], 1) @ v.T).real


def rotor(rng, mean=8.8, sd=0.12, tau=30.0):
    """Closed-loop like speed: first-order noise. Mean and range follow the 30 s native runs (8.55-9.08 rpm)."""
    a = np.exp(-1 / FS / tau)
    x = lfilter([1], [1, -a], np.r_[rng.normal(), rng.normal(size=N - 1) * np.sqrt(1 - a * a)])
    rpm = mean + sd * np.clip(lfilter(*([np.ones(80) / 80, [1]]), x), -2.5, 2.5)
    return np.cumsum(rpm) * 2 * np.pi / 60 / FS


def make(seed, modes=True, locked=1.0, hump=0.0, mean=8.8, split=0.0, tau=15.0, snr=20, sd=0.12):
    """locked: phase-locked harmonics; hump: harmonics with drifting amplitude and phase (rotationally sampled turbulence)."""
    rng = np.random.default_rng(seed)
    t = np.arange(N) / FS
    theta = rotor(rng, mean, sd)
    y = np.zeros((N, 12))
    if modes:
        amp = dict(flap1=1.0, edge1=0.6, flap2=0.15, edge2=0.05)
        poles = [(k, HZ9[k] * (1 + s * split), ZETA[k], g) for k in MODES for g, s in ((1, -0.5), (-1, 0.5))]
        poles += [("flap1", HZ9["flap1"], 0.15, 0), ("flap2", HZ9["flap2"] * 1.01, 0.05, 0), ("edge1", 1.738, 0.021, 0), ("edge1", 2.92, 0.032, 0)]
        for k, f, z, g in poles:
            shape = np.concatenate([REFERENCE[k] * np.exp(2j * np.pi * g * b / 3 + 0.0j) for b in range(3)])
            x = oscillator(rng, f, z)
            hv = shape.imag / np.sqrt(1 - z * z)
            size = amp[k] if f < 1.7 or k != "edge1" else 0.15
            y += size * x @ np.stack([shape.real + z * hv, hv])
    else:  # broadband quasi-static response without any resonance
        a = np.exp(-1 / FS / 3.0)
        for k in ("flap1", "edge1"):
            for b in range(3):
                y[:, 4 * b:4 * b + 4] += np.outer(lfilter([np.sqrt(1 - a * a)], [1, -a], rng.normal(size=N)), REFERENCE[k])
    base = y.std(axis=0)
    noise = rng.normal(size=y.shape) * base * 10 ** (-snr / 20)
    for n in range(1, 29):
        size = 1.5 / n
        flap, edge = REFERENCE["flap1"], REFERENCE["edge1"]
        for b in range(3):
            lag = n * (theta + 2 * np.pi * b / 3)
            p, q = np.random.default_rng([seed, n]).uniform(0, 2 * np.pi, 2)
            if locked:
                y[:, 4 * b:4 * b + 4] += locked * size * (np.outer(np.cos(lag + p), flap) + 0.6 * np.outer(np.cos(lag + q), edge))
            if hump:
                a = np.exp(-1 / FS / tau)
                r = np.random.default_rng([seed, n, 7])
                w = lfilter([1], [1, -a], (r.normal(size=N) + 1j * r.normal(size=N)) * np.sqrt((1 - a * a) / 2))
                y[:, 4 * b:4 * b + 4] += hump * size * (np.outer((w * np.exp(1j * (lag + p))).real, flap) + 0.6 * np.outer((w * np.exp(1j * (lag + q))).real, edge))
    return t, np.rad2deg(theta) % 360, y + noise, LABELS


def held(force, f, z):
    """Displacement in static units of an oscillator under a force held over each sample."""
    from scipy.signal import cont2discrete, ss2tf
    w = 2 * np.pi * f
    s = cont2discrete((np.array([[0, 1], [-w * w, -2 * z * w]]), np.array([[0], [w * w]]), np.array([[1.0, 0]]), np.zeros((1, 1))), 1 / FS)
    b, a = ss2tf(*s[:4])
    return lfilter(b[0], a, force)


def low(rng, n, fc):
    from scipy.signal import butter
    x = lfilter(*butter(1, fc / (FS / 2)), rng.normal(size=n))
    return x / x.std()


def rotor_record(seed, rotational=0.0, mean=8.8, ripple=0.12, white=0.6, noise=1e-4, zeta=ZETA, resonant=True, pair_gap=0.0, mix=0.0):
    """Three blades forced by white, slow and rotationally sampled turbulence plus gravity, with 12 channels.

    The strength of the rotationally sampled part is not calibrated against native output.
    Equal blades: every mode is a cyclic pair plus a collective member. The drivetrain moves the collective edge pole to
    1.738 Hz (archived start-up records). mix adds flap motion in quadrature to the edge motion of each blade, as a share
    of its size; the start-up records show tip ratios of 0.2 to 3.6. pair_gap splits the edge pair by making blade 1 differ.
    """
    rng = np.random.default_rng(seed)
    n = N + 60 * FS
    theta = np.cumsum(mean + ripple * low(rng, n, 0.01)) * np.pi / 30 / FS
    psi = [theta + 2 * np.pi * b / 3 for b in range(3)]
    force = [white * rng.normal(size=n) + low(rng, n, 0.05) for _ in range(3)]
    if rotational:
        for m in range(1, 30):
            p, q = low(rng, n, 0.02), low(rng, n, 0.02)
            for b in range(3):
                force[b] = force[b] + rotational / m**0.8 * (p * np.cos(m * psi[b]) + q * np.sin(m * psi[b]))
    force = np.array(force)
    y = np.zeros((n, 12))
    for k, gain in dict(flap1=0.36, edge1=0.1, flap2=0.036, edge2=0.02).items():
        drive = gain * force + (0.45 * np.cos(psi) if k == "edge1" else 0)
        if not resonant:
            q = drive
        elif k == "edge1":
            stiff = np.diag(HZ9[k] ** 2 * np.array([1 + 3 * pair_gap, 1, 1])) + (1.738**2 - HZ9[k] ** 2) / 3
            lam, v = np.linalg.eigh(stiff)
            q = v @ np.array([held(v[:, j] @ drive, np.sqrt(lam[j]), zeta[k] if j < 2 else 0.021) for j in range(3)])
        else:
            q = np.array([held(drive[b], HZ9[k], zeta[k]) for b in range(3)])
        for b in range(3):
            y[:, 4 * b:4 * b + 4] += np.outer(q[b], REFERENCE[k])
            if k == "edge1" and mix and resonant:
                y[:, 4 * b:4 * b + 4] += np.outer(mix * np.gradient(q[b]) * FS / (2 * np.pi * HZ9[k]), REFERENCE["flap1"])
    y += noise * rng.normal(size=y.shape)
    return np.arange(N) / FS, np.rad2deg(theta[-N:]) % 360, y[-N:], LABELS
