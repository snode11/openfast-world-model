"""Totals over the validate_*.json files. Writes summary.json."""
import json
from criteria import HERE
r = {p: json.loads((HERE / f"validate_{p}.json").read_text()) for p in ("modes", "native_speed", "mixed", "crossing", "empty", "archive")}
out = {}
for p, cases in r.items():
    q = out[p] = dict(records=sum(c["records"] for c in cases.values()), trios=sum(c["trios"] for c in cases.values()))
    for key in ("verdicts", "verdicts_if_near_low_refused"):
        q[key] = {v: sum(c[key].get(v, 0) for c in cases.values()) for v in ("stable", "partial_A", "partial_B", "unstable")}
    q["both_edges_in_two_or_three_seeds"] = sum(c["both_edges_in_two_or_three_seeds"] for c in cases.values())
    for k in ("flap1", "edge1", "flap2", "edge2"):
        m = [c["modes"][k] for c in cases.values()]
        q[k] = dict(accepted=sum(x["accepted"] for x in m), over_half_pct=sum(x["over_half_pct"] for x in m), over_1_pct=sum(x["over_1_pct"] for x in m), max_pct=max((x["error_max_pct"] or 0) for x in m), near_low=sum(x["near_low"] for x in m))
    s = [c["one_seed_shifted_caught"] for c in cases.values()]
    q["one_seed_shifted_caught"] = {k: [sum(x[k][i] for x in s) for i in (0, 1)] for k in s[0]}
(HERE / "summary.json").write_text(json.dumps(out, indent=1) + "\n")
for p, q in out.items(): print(p, q)
