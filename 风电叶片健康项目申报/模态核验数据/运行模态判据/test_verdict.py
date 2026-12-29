"""Seed selection, both verdicts and the boundary report on synthetic batches: python test_verdict.py"""
import copy
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import criteria
from criteria import CHECK, FS_STEPS, MODES, SEEDS, accept, boundary, judge, record
from generate import rotor_record
import operating_analysis as analysis, operating_pilot as pilot
import verdict


def native_like(seed):
    """One healthy row as operating_analysis.py stores it, and the same record through criteria.record."""
    d = rotor_record(seed, rotational=0.3)
    hz = {step: analysis.analyse_setting(*d, pilot.FS // step) for step in FS_STEPS}
    row = dict(oma=hz[criteria.MAIN], oma_checks={str(pilot.FS // s): hz[s] for s in FS_STEPS if s != criteria.MAIN})
    return row, accept({step: record(*d, step=step) for step in FS_STEPS})


def batch(rows, usable):
    records = [dict(copy.deepcopy(r), id=f"s{s}", seed=s, case="healthy", window=dict(usable=u, reason=None if u else "stationarity_gate_failed"))
               for s, r, u in zip(SEEDS, rows, usable)]
    for r in records:
        if not r["window"]["usable"]:
            r["oma"] = None
            r.pop("oma_checks")
    return dict(order=5, purpose="operating", records=records)


def fails(f, *a):
    try:
        f(*a)
    except ValueError:
        return True
    return False


def cluster(fn, zeta, near_low=False):
    return dict(fn=fn, zeta=zeta, size=2, near_low=near_low, near=[], columns=np.eye(3, 4, dtype=complex), weight=np.ones(4))


if __name__ == "__main__":
    with ProcessPoolExecutor(5) as pool:
        made = list(pool.map(native_like, range(8001, 8006)))
    rows = [r for r, _ in made]
    # Stored production candidates give the clusters of criteria.record.
    for row, direct in made:
        stored = accept(verdict.poles(dict(row, id="x")))
        assert {k: v and (v["fn"], v["zeta"], v["size"]) for k, v in stored.items()} == {k: v and (v["fn"], v["zeta"], v["size"]) for k, v in direct.items()}
    # Only the first three qualified seeds count, whatever the later ones hold.
    out = verdict.apply(batch(rows, [True, False, True, True, True]))
    assert out["selected_seeds"] == [SEEDS[0], SEEDS[2], SEEDS[3]] and out["passed_gate"] == [SEEDS[i] for i in (0, 2, 3, 4)]
    assert out["verdict"] == judge([made[i][1] for i in (0, 2, 3)])["verdict"] and out["run_perturbed_cases"]
    assert out["run_order_11"] == (out["verdict"] in ("stable", "partial_A"))
    assert out["verdict"] == verdict.apply(batch(rows[:4] + [rows[0]], [True, False, True, True, True]))["verdict"]
    # Two qualified seeds stop the batch. A missing or damaged healthy record blocks the selection.
    out = verdict.apply(batch(rows, [True, False, False, False, True]))
    assert out["verdict"] == "insufficient_qualified_seeds" and not out["run_perturbed_cases"] and not out["run_order_11"]
    b = batch(rows, [True] * 5)
    b["records"][4].pop("window")
    assert fails(verdict.apply, b) and fails(verdict.apply, batch(rows[:3], [True] * 3))
    assert fails(verdict.apply, dict(batch(rows, [True] * 5), order=11))
    b = batch(rows, [True] * 5)
    b["records"][0]["oma"]["parameters"]["ssi_rows"] = 48
    assert fails(verdict.apply, b)
    # Verdicts from the grades of the two edge modes; flap never counts.
    good = {k: cluster(criteria.HZ9[k], 0.01) for k in MODES}
    no = lambda *names: {k: None if k in names else v for k, v in good.items()}
    assert judge([good] * 3)["verdict"] == judge([no("flap1", "flap2")] * 3)["verdict"] == "stable"
    assert judge([good, good, no("edge1")])["verdict"] == "partial_A"
    assert judge([good, no("edge1"), no("edge1")])["verdict"] == "partial_B"
    assert judge([no("edge1", "edge2")] * 3)["verdict"] == "unstable"
    assert fails(judge, [good] * 2)
    # The boundary report names the single limit that lowers a grade and leaves the verdict alone.
    pole = lambda k, zeta=0.01, share_ok=True: dict(mode=k if share_ok else "other", by_frequency=k, fn=criteria.HZ9[k], zeta=zeta, ok=True, reasons=[], near=[],
                                                    columns=np.eye(3, 4, dtype=complex), weight=np.ones(4))
    run = lambda **edit: {step: [pole(k, **edit.get(k, {})) for k in MODES] for step in FS_STEPS}
    scatter = [run(), run(), run(edge1=dict(zeta=0.03))]
    assert boundary(scatter)["edge1"] == {"damping_range": "stable"} and judge([accept(r) for r in scatter])["verdict"] == "partial_B"
    shape = [run(edge2=dict(share_ok=False))] * 3
    assert boundary(shape)["edge2"] == {"shape_share": "stable"} and judge([accept(r) for r in shape])["verdict"] == "partial_B"
    both = [run(edge1=dict(share_ok=False)), run(edge1=dict(share_ok=False)), run(edge1=dict(share_ok=False, zeta=0.03))]
    assert boundary(both)["edge1"] == {} and all(not v for v in boundary([run()] * 3).values())
    # Refusing low orders is reported separately.
    near = [dict(good, edge1=cluster(criteria.HZ9["edge1"], 0.01, near_low=True))] * 3
    assert judge(near)["modes"]["edge1"]["near_low"] == 3
    low = {step: [dict(p, near=[7] if p["mode"] == "edge1" else []) for p in ps] for step, ps in run().items()}
    assert accept(low)["edge1"]["near_low"] and accept(low, near_low=False)["edge1"] is None
    print("all checks passed")
