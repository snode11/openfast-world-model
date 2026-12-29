"""Synthetic check of the rule with seeds not used to choose it: python validate.py PART. Writes validate_PART.json."""
import collections, json, sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from criteria import HERE, HZ9, MODES, judge, oma, seed_result
from generate import make, rotor_record
R = rotor_record
T = lambda mean, sd, rot, **k: (R, dict(mean=mean, ripple=sd, rotational=rot, **k))  # rotor speed mean and sd in rpm
CASES = dict(
    modes={f"{m}/{s} rpm, rotational {r}": T(m, s, r) for m, s in ((8.6, .12), (8.8, .12)) for r in (0., .3, 1.)},
    native_speed={f"{m}/{s} rpm, rotational {r}": T(m, s, r) for m, s in ((9.13, .19), (9.10, .50)) for r in (0., .3, 1.)},
    mixed={f"{m}/{s} rpm, rotational 0.3, flap share {x}": T(m, s, .3, mix=x) for m, s in ((8.8, .12), (9.13, .19)) for x in (1., 2.5)},
    crossing={f"9.3/0.12 rpm, rotational {r}": T(9.3, .12, r) for r in (0., .3, 1.)},
    empty={**{f"no resonance, rotational 1, {m}/{s} rpm": T(m, s, 1., resonant=False) for m, s in ((8.8, .12), (9.13, .19), (9.10, .50), (9.3, .12))},
           "locked harmonics and noise": (make, dict(modes=False)), "noise": (make, dict(modes=False, locked=0))},
    archive={"oma.synthetic, 7P clear": (None, False), "oma.synthetic, 7P crossing": (None, True)})


def one(job):
    seed, (source, kw) = job
    if source is None:
        d = oma.synthetic(seed, kw, fs=40)
        ref = {k: (d[6][:3, i] / abs(d[6][:3, i]).max()).real for i, k in enumerate(MODES)}
        r = seed_result(*d[:4], harmonics=oma.SYNTHETIC_ORDERS, reference=ref, hz=dict(zip(MODES, d[4])))
    else:
        r = seed_result(*source(seed, **kw))
    return {k: v and {q: v[q] for q in ("fn", "zeta", "size", "near", "near_low", "columns", "weight")} for k, v in r.items()}


if __name__ == "__main__":
    part, n, first, result = sys.argv[1], 45, 12001, {}
    with ProcessPoolExecutor(8) as pool:
        for case, source in CASES[part].items():
            rows = list(pool.map(one, [(s, source) for s in range(first, first + n)], chunksize=3))
            truth = dict(zip(MODES, (.68, 1.08, 1.95, 3.75))) if part == "archive" else HZ9
            trios = [judge(rows[i:i + 3]) for i in range(0, n, 3)]
            r = result[case] = dict(records=n, trios=len(trios), verdicts=dict(collections.Counter(t["verdict"] for t in trios)), modes={})
            strict = [judge([{k: v and (None if v["near_low"] else v) for k, v in x.items()} for x in rows[i:i + 3]]) for i in range(0, n, 3)]
            r["verdicts_if_near_low_refused"] = dict(collections.Counter(t["verdict"] for t in strict))
            r["both_edges_in_two_or_three_seeds"] = sum(all(t["modes"][k]["grade"] != "unusable" for k in ("edge1", "edge2")) for t in trios)
            r["one_seed_shifted_caught"] = {}
            for k in ("edge1", "edge2"):
                full = [rows[i:i + 3] for i, t in zip(range(0, n, 3), trios) if t["modes"][k]["grade"] == "stable"]
                for pct in (0.5, 1, 2):
                    r["one_seed_shifted_caught"][f"{k} {pct} %"] = [sum(judge([{**x[0], k: {**x[0][k], "fn": x[0][k]["fn"] * (1 + pct / 100)}}, *x[1:]])["modes"][k]["grade"] == "unusable" for x in full), len(full)]
            print("\n" + case, r["verdicts"], "near-low refused:", r["verdicts_if_near_low_refused"], "2-3 seeds:", r["both_edges_in_two_or_three_seeds"], r["one_seed_shifted_caught"])
            for k in MODES:
                f = np.array([x[k]["fn"] for x in rows if x[k]])
                e = 100 * (f / truth[k] - 1)
                m = r["modes"][k] = dict(accepted=len(f), error_max_pct=float(abs(e).max()) if len(e) else None, error_mean_pct=float(e.mean()) if len(e) else None,
                                         error_sd_pct=float(e.std(ddof=1)) if len(e) > 1 else None, over_half_pct=int((abs(e) > .5).sum()), over_1_pct=int((abs(e) > 1).sum()),
                                         size=dict(collections.Counter(x[k]["size"] for x in rows if x[k])), near_low=sum(x[k]["near_low"] for x in rows if x[k]), near_high=sum(any(q > 8 for q in x[k]["near"]) for x in rows if x[k]),
                                         grades=dict(collections.Counter(t["modes"][k]["grade"] for t in trios)), why=dict(collections.Counter(w for t in trios for w in t["modes"][k]["why"])))
                if len(f): print("  ", k, {a: (round(b, 2) if isinstance(b, float) else b) for a, b in m.items()})
    (HERE / f"validate_{part}.json").write_text(json.dumps(result, indent=1) + "\n")
