"""Stationarity gate of the two archived 8 m/s native runs (120 s) and names of the archived 30 s start-up poles.

python archived.py WORK, the folder with heldout/ and multispeed/. Output kept in archived.txt.
"""
import json, sys
from pathlib import Path
import numpy as np
from criteria import HERE, named
import operating_pilot as pilot
NAMES = ["Time", "RotSpeed", "BlPitch1", "BlPitch2", "BlPitch3", "B1TipTDxr", "B2TipTDxr", "B3TipTDxr"]
for seed, f in ((5008, "heldout/u8/base"), (4008, "multispeed/u8")):
    rows = [line.split() for line in (Path(sys.argv[1]) / f / "FarmInputs/Case.T1.out").read_text(errors="replace").splitlines()]
    i = next(n for n, r in enumerate(rows) if r[:1] == ["Time"])
    x = np.array([[float(r[rows[i].index(n)]) for n in NAMES] for r in rows[i + 2:] if r])
    step = round(30 / (x[1, 0] - x[0, 0]))
    r = np.ptp(x[step:4 * step, 1:].reshape(3, step, -1).mean(axis=1), axis=0)
    limit = pilot.STABILITY
    print("seed", seed, "30-120 s, range of 30 s means: rpm %.3f (limit %.1f), pitch %.3f (%.1f), tip flap %s (%.2f)" % (r[0], limit["RotSpeed"], r[1:4].max(), limit["BlPitch"], np.round(r[4:], 3), limit["tip_TDxr"]))
d = json.loads((HERE.parents[3] / "wind farm RL/docs/development/blade-world-model/evidence/operating-pilot/pilot_oma.json").read_text())
for k, r in d["records"].items():
    print(k, [(c["mode"], round(c["fn"], 4), round(c["zeta"], 4)) for c in named(r["candidates"], r["labels"])])
from criteria import MODES, REFERENCE, order_share
print("share in the plane of bending order 1 and 2")
for k, r in d["records"].items():
    for c in named(r["candidates"], r["labels"]):
        print(k, round(c["fn"], 4), c["mode"], *(round(order_share(c["columns"], REFERENCE, n, c["weight"]), 3) for n in (1, 2)))
rng = np.random.default_rng(0)
x = [order_share(rng.normal(size=(3, 4)) + 1j * rng.normal(size=(3, 4)), REFERENCE, 1, np.array([4, 4, 1, 1.0])) for _ in range(20000)]
print("20000 random shapes: median, 99 %, largest", np.round(np.quantile(x, [0.5, 0.99, 1]), 3))
