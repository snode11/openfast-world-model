"""Rule against the rotor-speed spread of the archived native 8 m/s runs, with and without the low-order refusal.

python speed.py RECORDS. Speeds (mean, sd in rpm): 8.8/0.12 start-up trials, 9.13/0.19 seed 5008, 9.10/0.50 seed 4008. Writes speed.json.
"""
import json, sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import criteria
from criteria import CHECK, HERE, HZ9, MAIN, MODES, merge, record
from generate import rotor_record
CASES = [(m, s, r, res) for m, s in ((8.8, .12), (9.13, .19), (9.10, .50)) for r, res in ((.3, True), (1., True), (1., False))]
def one(a):
    seed, (mean, ripple, rot, res) = a
    d = rotor_record(seed, rotational=rot, mean=mean, ripple=ripple, resonant=res)
    runs = {s: record(*d, step=s) for s in {MAIN, *CHECK.values()}}
    out = {}
    for low in (8, 0):
        criteria.LOW_ORDER = low
        for k in MODES:
            a, b = merge(runs[MAIN], k), merge(runs[CHECK[k]], k)
            out[low, k] = a["fn"] if a and b and abs(a["fn"] / b["fn"] - 1) <= criteria.LIMITS["settings"] else np.nan
    return out
if __name__ == "__main__":
    n, out = int(sys.argv[1]), []
    with ProcessPoolExecutor(8) as pool:
        for c in CASES:
            rows = list(pool.map(one, [(s, c) for s in range(7001, 7001 + n)], chunksize=3))
            for low in (8, 0):
                line = []
                for k in MODES:
                    f = np.array([r[low, k] for r in rows]); f = f[np.isfinite(f)]; e = 100 * (f / HZ9[k] - 1)
                    q = dict(rpm_mean=c[0], rpm_sd=c[1], rotational=c[2], resonant=c[3], refuse_up_to_order=low, mode=k, accepted=len(f), of=n,
                             error_max_pct=float(abs(e).max()) if len(e) else None, over_half_pct=int((abs(e) > .5).sum()))
                    out.append(q); line.append(f"{k} {len(f)}/{n} max {q['error_max_pct'] or 0:.2f}% >0.5%: {q['over_half_pct']}")
                print(c, "refuse<=", low, " | ".join(line), flush=True)
    (HERE / "speed.json").write_text(json.dumps(out, indent=1) + "\n")
