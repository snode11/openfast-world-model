"""Rule for "the healthy closed-loop modes are identified stably", applied to the poles of oma.py.

record() returns the named poles of one 600 s window at one sample rate, accept() the clusters confirmed by two rates,
judge() the verdict over the three selected seeds. verdict.py applies the rule to a returned batch.
"""
import json, sys
from pathlib import Path
import numpy as np
from scipy import stats
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[3] / "wind farm RL/scripts/analysis/blade_world_model"))
import oma

SEEDS = (271828183, 314159269, 161803399, 141421356, 173205081)  # healthy records in registration order
SELECTED = 3  # the first three that pass the stationarity gate
MODES = ("flap1", "edge1", "flap2", "edge2")
HZ9 = dict(flap1=0.714326, edge1=1.085200, flap2=1.979452, edge2=3.752425)  # independent beam, 9 rpm
ORDERS = range(4, 41, 2)
LOW_ORDER = 8
NEAR_ALLOWED = ("edge1",)  # may fall back to poles near a low order, flagged
MAIN = 2  # keep every 2nd sample: 20 Hz
CHECK = dict(flap1=4, edge1=4, flap2=4, edge2=1)  # 10 Hz, for edge 2 the stored 40 Hz
FS_STEPS = sorted({MAIN, *CHECK.values()})
LIMITS = dict(window=0.12, shape=0.85, settings=0.005, mid_weight=4.0, c=2.5, seed_shape=0.90, zeta_abs=0.005, zeta_rel=0.28)
REFERENCE = {k: np.array(v["shape"]) for k, v in json.loads((HERE / "shapes.json").read_text())["5"].items()}


def order_share(columns, reference, bending, weight):
    """Share of the shape (3 blades, components) in the plane of the flap and edge reference shapes of one bending order.

    Closed-loop edge poles carry flap motion of comparable size and other phase, so a single reference shape fails.
    """
    plane = np.linalg.qr((np.array([reference[f"flap{bending}"], reference[f"edge{bending}"]]) * weight).T)[0]
    v = columns * weight
    return float((abs(v @ plane) ** 2).sum() / (abs(v) ** 2).sum())


def pair_mac(a, b, weight):
    """Overlap of the blade-local shapes of two poles or clusters."""
    p, q = ((x * weight).T @ (x * weight).conj() for x in (a, b))
    return float((np.trace(p @ q) / np.sqrt(np.trace(p @ p) * np.trace(q @ q))).real)


def name(fn, columns, reference, hz, weight):
    """Name of the pole, and the name its frequency alone would give.

    The frequency windows do not overlap and separate flap from edge; the shape confirms the bending order.
    """
    for k in MODES:
        if abs(fn / hz[k] - 1) < LIMITS["window"]:
            return k if order_share(columns, reference, k[-1], weight) >= LIMITS["shape"] else "other", k
    return "elsewhere_order1" if order_share(columns, reference, 1, weight) >= LIMITS["shape"] else "other", None


def named(candidates, labels, reference=REFERENCE, hz=HZ9):
    weight = np.ones(len(labels) // 3)
    weight[[i for i, k in enumerate(labels[: len(weight)]) if "N025" in k or "N097" in k]] = LIMITS["mid_weight"]
    out = []
    for c in candidates:
        if c["fn_hz"] is not None:
            v = c["ssi_shape"]["components_re_im"]
            col = np.array([complex(*v[k]) for k in labels]).reshape(3, -1)
            mode, by_frequency = name(c["fn_hz"], col, reference, hz, weight)
            out.append(dict(mode=mode, by_frequency=by_frequency, fn=c["fn_hz"], zeta=c["zeta"], ok=c["usable"],
                            reasons=c["reasons"], near=c["near_orders"], columns=col, weight=weight))
    return out


def record(t, azimuth, y, labels, harmonics=None, reference=REFERENCE, hz=HZ9, orders=ORDERS, rows=32, step=4):
    """Rotor orders are removed at the stored 40 Hz, then every `step`-th sample is kept."""
    found = oma.analyse(t, azimuth, y, labels, harmonics=harmonics, rows=rows, orders=orders, decimation=step)["candidates"]
    return named(found, labels, reference, hz)


def merge(rec, mode, near_low=False, shape=True):
    """One cluster per name (cyclic pairs, collective member included if it carries the name).

    Poles within 2/T of a rotor order up to LOW_ORDER are left out unless near_low. The cluster needs a usable pole; poles
    that only lack their own FDD peak then count too. Its frequency is the mean, because the sum over a pair is what is stable.
    shape=False names poles by frequency alone, for the boundary report only.
    """
    m = [c for c in rec if c["mode" if shape else "by_frequency"] == mode and (near_low or not any(n <= LOW_ORDER for n in c["near"]))
         and (c["ok"] or c["reasons"] == ["no_matching_fdd_peak"])]
    if not any(c["ok"] for c in m):
        return None
    return dict(fn=float(np.mean([c["fn"] for c in m])), zeta=float(np.mean([c["zeta"] for c in m])), size=len(m), near_low=near_low,
                near=sorted({n for c in m for n in c["near"]}), columns=np.vstack([c["columns"] for c in m]), weight=m[0]["weight"])


def accept(runs, near_low=True, shape=True):
    """{mode: cluster or None} of one healthy record from {step: named poles}: main setting, confirmed by the check setting.

    near_low=False refuses the edge 1 fallback to poles near a low order.
    """
    out = {}
    for k in MODES:
        out[k] = None
        for low in (False, True)[: 1 + (near_low and k in NEAR_ALLOWED)]:
            a, b = merge(runs[MAIN], k, low, shape), merge(runs[CHECK[k]], k, low, shape)
            if a and b and abs(a["fn"] / b["fn"] - 1) <= LIMITS["settings"]:
                out[k] = a
                break
    return out


def seed_result(*record_args, **options):
    return accept({step: record(*record_args, step=step, **options) for step in FS_STEPS})


def judge(seeds, damping=True):
    """seeds: accept() of the three selected healthy records. damping=False lifts the damping limit, for the boundary report only."""
    if len(seeds) != SELECTED:
        raise ValueError(f"the verdict needs {SELECTED} qualified seeds")
    modes = {}
    for k in MODES:
        found = [s[k] for s in seeds if s[k]]
        row = modes[k] = dict(seeds=len(found), grade="unusable", why=[])
        if len(found) < 2:
            row["why"].append("fewer_than_two_seeds")
            continue
        f, z = (np.array([x[q] for x in found]) for q in ("fn", "zeta"))
        dof = len(f) - 1
        row.update(fn=float(f.mean()), zeta=float(z.mean()), sd=float(f.std(ddof=1)), zeta_range=float(np.ptp(z)), sizes=[x["size"] for x in found],
                   near_low=sum(x["near_low"] for x in found), near=sorted({n for x in found for n in x["near"]}))
        row["c"] = float(row["sd"] / f.mean() / oma.relative_sd_c1(f.mean(), z.mean(), 600))
        row["c_95"] = [float(row["c"] * np.sqrt(dof / stats.chi2.ppf(q, dof))) for q in (0.975, 0.025)]
        row["mac"] = min(pair_mac(a["columns"], b["columns"], a["weight"]) for i, a in enumerate(found) for b in found[:i])
        if row["c"] > LIMITS["c"]:
            row["why"].append("frequency_scatter")
        if damping and np.ptp(z) > max(2 * LIMITS["zeta_abs"], 2 * LIMITS["zeta_rel"] * z.mean()):
            row["why"].append("damping_scatter")
        if row["mac"] < LIMITS["seed_shape"]:
            row["why"].append("shape_differs")
        if not row["why"]:
            row["grade"] = "stable" if len(found) == SELECTED else "intermittent"
    core = [modes[k]["grade"] for k in ("edge1", "edge2")]
    verdict = ("stable" if core == ["stable"] * 2 else "partial_A" if "unusable" not in core
               else "unstable" if core == ["unusable"] * 2 else "partial_B")
    return dict(verdict=verdict, modes=modes)


def boundary(runs):
    """Modes whose grade is lower only because of the shape share or only because of the damping range. Never changes the verdict."""
    rank = ("unusable", "intermittent", "stable").index
    seeds = [accept(r) for r in runs]
    base = judge(seeds)["modes"]
    lifted = dict(shape_share=judge([accept(r, shape=False) for r in runs])["modes"], damping_range=judge(seeds, damping=False)["modes"])
    return {k: {limit: m[k]["grade"] for limit, m in lifted.items() if rank(m[k]["grade"]) > rank(base[k]["grade"])} for k in MODES}
