"""Apply the rule of 判据.md to a returned 5th-order batch: python verdict.py RESULTS/analysis.json.

Seeds are selected by the stationarity gate alone, in registration order. Writes stability_verdict.json next to the input.
"""
import json, sys
from pathlib import Path
from criteria import CHECK, MAIN, MODES, ORDERS, SEEDS, SELECTED, accept, boundary, judge, named
import operating_pilot as pilot

EXTENSION = {"stable": True, "partial_A": True, "partial_B": False, "unstable": False}  # nine 11th-order records


def select(rows):
    """First three registered seeds whose healthy record passes the gate. A missing or damaged record is not a failed gate."""
    healthy = {r["seed"]: r for r in rows if r["case"] == "healthy"}
    if absent := [s for s in SEEDS if s not in healthy or "window" not in healthy[s]]:
        raise ValueError(f"healthy records missing or invalid, run them first: {absent}")
    if short := [s for s in SEEDS if healthy[s]["window"]["reason"] not in (None, "stationarity_gate_failed")]:
        raise ValueError(f"healthy records without the full 600 s window: {short}")
    passed = [s for s in SEEDS if healthy[s]["window"]["usable"]]
    return passed, [healthy[s] for s in passed[:SELECTED]]


def poles(row):
    """{step: named poles} from the stored candidates of the three sample rates."""
    settings = {MAIN: row["oma"], **{step: row["oma_checks"][str(pilot.FS // step)] for step in set(CHECK.values())}}
    for step, r in settings.items():
        p = r["parameters"]
        if (p.get("decimation", 1), p["ssi_rows"], p["ssi_orders"]) != (step, 32, list(ORDERS)):
            raise ValueError(f"{row['id']}: sample rate, block rows or model orders differ from the rule")
    return {step: named(r["candidates"], r["labels"]) for step, r in settings.items()}


def apply(result):
    if result["order"] != 5 or result["purpose"] != "operating":
        raise ValueError("the rule applies to the 5th-order operating batch")
    passed, rows = select(result["records"])
    out = dict(registered_seeds=list(SEEDS), passed_gate=passed, selected_seeds=[r["seed"] for r in rows])
    if len(rows) < SELECTED:
        return dict(out, verdict="insufficient_qualified_seeds", run_perturbed_cases=False, run_order_11=False)
    runs = [poles(r) for r in rows]
    main, strict = judge([accept(r) for r in runs]), judge([accept(r, near_low=False) for r in runs])
    return dict(out, verdict=main["verdict"], run_perturbed_cases=True, run_order_11=EXTENSION[main["verdict"]], modes=main["modes"],
                near_low_refused=strict, boundary=boundary(runs))


if __name__ == "__main__":
    path = Path(sys.argv[1])
    out = apply(json.loads(path.read_text(encoding="utf-8")))
    path.with_name("stability_verdict.json").write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items() if k not in ("modes", "near_low_refused")}, indent=1))
    if "modes" in out:
        print("near-low poles refused:", out["near_low_refused"]["verdict"])
        for k in MODES:
            print(k, {q: v for q, v in out["modes"][k].items() if q in ("seeds", "grade", "why", "fn", "c", "c_95", "near_low")})
