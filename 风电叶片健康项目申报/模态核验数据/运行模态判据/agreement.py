"""Cluster errors per SSI setting (stored rate in Hz / block rows) and agreement between two settings. Output kept in agreement.txt."""
import sys, itertools
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from criteria import HZ9, MODES, record
from generate import rotor_record
S = {"40/32, orders<=26": dict(step=1, orders=range(4, 27, 2)), "40/32": dict(step=1), "20/32": dict(step=2), "10/32": {}, "10/48": dict(rows=48)}
LOW = 8
def cluster(rec, k):
    m = [c for c in rec if c["mode"] == k and not any(n <= LOW for n in c["near"]) and (c["ok"] or c["reasons"] == ["no_matching_fdd_peak"])]
    if not any(c["ok"] for c in m): return np.nan, 0, 0
    return np.mean([c["fn"] for c in m]), len(m), min((n for c in m for n in c["near"]), default=0)
def one(a):
    seed, kw = a; d = rotor_record(seed, **kw)
    return [[cluster(r, k) for k in MODES] for r in (record(*d, **q) for q in S.values())]
if __name__ == "__main__":
    n = int(sys.argv[1]); truth = np.array([HZ9[k] for k in MODES])
    with ProcessPoolExecutor(8) as pool:
        for tag, kw in {"0": {}, "0.3": dict(rotational=.3), "1": dict(rotational=1.), "1 @8.6": dict(rotational=1., mean=8.6)}.items():
            x = np.array(list(pool.map(one, [(s, kw) for s in range(1, n + 1)])))  # seed, setting, mode, (f, size, near)
            e = 100 * (x[..., 0] / truth - 1)
            print("\n== rotational", tag)
            for i, s in enumerate(S):
                print(f" {s}", " | ".join(f"{k} n{np.isfinite(e[:, i, j]).sum()} near{int(((x[:, i, j, 2] > 0)).sum())} |e| {np.nanmedian(abs(e[:, i, j])) if np.isfinite(e[:, i, j]).any() else np.nan:.2f}/{np.nanmax(abs(e[:, i, j])) if np.isfinite(e[:, i, j]).any() else np.nan:.2f}% bias {np.nanmean(e[:, i, j]) if np.isfinite(e[:, i, j]).any() else np.nan:+.2f} sd {np.nanstd(e[:, i, j]) if np.isfinite(e[:, i, j]).any() else np.nan:.2f} size {x[:, i, j, 1][x[:, i, j, 1] > 0].mean() if (x[:, i, j, 1] > 0).any() else 0:.1f}" for j, k in ((1, "edge1"), (3, "edge2"), (0, "flap1"))))
            for a, b in itertools.combinations(range(len(S)), 2):
                line = []
                for j, k in ((1, "edge1"), (3, "edge2")):
                    d = abs(e[:, a, j] - e[:, b, j]); ok = d <= .5
                    w = abs(e[ok, b, j])
                    line.append(f"{k} both {np.isfinite(d).sum()} agree {ok.sum()} then |e| max {w.max() if len(w) else np.nan:.2f}%")
                print("   ", list(S)[a], "vs", list(S)[b], " | ".join(line))
