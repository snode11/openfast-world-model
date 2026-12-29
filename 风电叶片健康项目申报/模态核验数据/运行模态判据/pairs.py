"""Shift of the edge cluster between paired records (same forcing), blade 1 softened. Writes pairs.json."""
import json
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from criteria import HERE, HZ9, merge, record, seed_result
from generate import rotor_record
F = HZ9["edge1"]
# 9 rpm native target-segment shifts of the isolated blade: -1.192 mHz per -1 % (plan), scaled linearly to -5 %.
GAP = {h: ((F - 1.192e-3 * h) ** 2 / F**2 - 1) / 3 for h in (1, 5)}
def pair_mean(gap):
    lam = np.linalg.eigvalsh(np.diag(F**2 * np.array([1 + 3 * gap, 1, 1])) + (1.738**2 - F**2) / 3)
    return np.sqrt(lam[:2]).mean()
def one(a):
    seed, rot = a
    x = [seed_result(*rotor_record(seed, rotational=rot, pair_gap=g))["edge1"] for g in (0.0, GAP[1], GAP[5])]
    return [(c["fn"], c["size"]) if c else (np.nan, 0) for c in x]
if __name__ == "__main__":
    out = {}
    with ProcessPoolExecutor(8) as pool:
        for rot in (0.0, 0.3, 1.0):
            r = np.array(list(pool.map(one, [(s, rot) for s in range(6001, 6025)])))
            for i, h in ((1, 1), (2, 5)):
                ok = (r[:, 0, 1] == 2) & (r[:, i, 1] == 2)
                d = 1e3 * (r[ok, i, 0] - r[ok, 0, 0])
                out[f"rotational {rot}, -{h} %"] = dict(true_mhz=1e3 * (pair_mean(GAP[h]) - pair_mean(0)), n=int(ok.sum()), of=len(r), mean_mhz=float(d.mean()), sd_mhz=float(d.std(ddof=1)))
                print(rot, h, out[f"rotational {rot}, -{h} %"])
    (HERE / "pairs.json").write_text(json.dumps(out, indent=1) + "\n")
