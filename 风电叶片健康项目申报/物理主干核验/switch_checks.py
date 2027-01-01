"""Check inflow switching in the free five-mode rotor at healthy drivers.

All compiled rollouts and tangents lock nacelle yaw to match the offline rotor used for the
switching interventions. Write JSON to stdout.
"""

import argparse
import json
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import tempfile
from time import perf_counter
from types import SimpleNamespace

import numpy as np

from autonomous_checks import BRANCH_EDGE, HOLD, NodeElement, Rotor, SkewedElement
from coupled_checks import COLUMNS, FREE, LAST, MOMENT, X_RANGE, CoupledBackend, driver_rows
from fortran_checks import PERTURBATIONS
from moment_budget import SPANS
from moment_checks import DT, STATION, rms
from structure_checks import MATRICES, Case, half_difference, native_seen
from tangent_checks import SEEDS, SHOWN
from build_physics import air_records, model_values, structure, write_physics
from nrel5mw_drivers import cut_wind_section, write_wind_section

EPS = 1e-4
NATURAL = PERTURBATIONS


class Endpoints(NodeElement):
    """Retain both upper bracket residuals and distinguish hold from imposed lower nodes."""

    forced = None

    def solve(self, i, vx, vy, theta, allowed=None):
        if np.any(vx == 0) or np.min(vy) <= 0:
            raise ValueError("nonzero axial and positive tangential inflow required for the offline bracket")
        first, last = self.upper_residuals(i, vx, vy, theta)
        self.ends = np.stack((first, last), -1)
        upper = first * last < 0
        if self.forced is not None:
            upper &= ~self.forced
        if allowed is not None:
            self.blocked |= upper & ~allowed
            upper &= allowed
        self.used_sample = upper
        return SkewedElement.solve(self, i, vx, vy, theta, upper)


class Trace(Rotor):
    """Trace converged midpoint branches separately from the algebraic output samples."""

    def coupled_loads(self, memory):
        self.memory = memory
        self.element.blocked = np.zeros((len(memory.angle), 17), bool)
        self.element.forced = None if self.mask is None else self.mask[self.index].reshape(-1, 17)
        return super().coupled_loads(memory)

    def step(self, x, h, dt, middle, loads, guess):
        # The first load evaluation uses the previous acceleration within each interval.
        half = dt / 2
        if self.index % self.n == 0:
            self.rate, self.accel, self.angle = x.v * 0, x.omega * 0, self.memory.angle * 0
        v, omega = x.v + half * self.rate, x.omega + half * self.accel
        psi = x.psi + half * omega
        state = SimpleNamespace(time=middle.time, h=h, psi=psi, omega=omega, q=x.q + half*v,
                                v=v, rate=self.rate, accel=self.accel, gravity=self.gravity(psi)[0])
        self.memory.angle = self.angle
        force, torque, _ = loads(state, 0)
        guess = v, self.accel, force, torque

        def load(state, count):
            if count + 2 == HOLD:
                f, t, settled = loads(state, count + 1)
                self.memory.branch = self.memory.used.copy()
                return f, t, settled
            return loads(state, count + 1)
        result = super().step(x, h, dt, middle, load, guess)
        self.rate = (result[1][0] - x.v) / (dt / 2)
        self.accel, self.angle = result[1][1], self.memory.angle
        self.low[self.index] = ~self.memory.used[:, 1:-1].reshape(-1, 3, 17)
        self.held[self.index] = self.element.blocked.reshape(-1, 3, 17)
        if self.g is not None:
            self.g[self.index] = self.element.ends.reshape(-1, 3, 17, 2)
        self.index += 1
        return result

    def measure(self, case, changes, n, last, mask=None, sample_mask=None, residuals=False):
        start = perf_counter()
        self.n = n
        shape = (last * n, len(changes), 3, 17)
        self.low, self.held = np.empty(shape, bool), np.empty(shape, bool)
        self.index, self.mask, self.g = 0, mask, np.empty((*shape, 2)) if residuals else None
        states = self.run([(case, h, False) for h in changes.values()], substeps=n, last=last)
        moments = np.empty((last + 1, len(changes)))
        sample = np.empty((last + 1, len(changes), 3, 17), bool)
        for j in range(0, len(changes), 4):
            group = list(range(j, min(j + 4, len(changes))))
            self.element.forced = None if sample_mask is None else sample_mask[:, group].reshape(-1, 17)
            self.element.blocked = np.zeros((3 * (last + 1) * len(group), 17), bool)
            moments[:, group] = self.settle(states, group)[MOMENT]
            sample[:, group] = ~self.element.used_sample.reshape(last + 1, len(group), 3, 17)
        if changes is NATURAL:
            # Fix only the sample solves while preserving the natural paths of the internal states.
            self.sample_only = {}
            for p in (1, 2):
                group = [list(changes).index(k) for k in ("base", f"plus{p}", f"minus{p}")]
                common = sample[:, group].any(axis=1)
                self.element.forced = np.repeat(common[:, None], 2, 1).reshape(-1, 17)
                self.element.blocked = np.zeros_like(self.element.forced)
                pair = self.settle(states, group[1:])[MOMENT]
                if not np.array_equal(~self.element.used_sample, self.element.forced):
                    raise ValueError("sample-only union not reproduced")
                self.sample_only[p] = (pair[:, 0] - pair[:, 1])/2
        tip = states.q[:, :, 0] @ self.model.shape[-1, 0]
        return {k: dict(y=np.stack([tip[:, j], moments[:, j]], 1), low=self.low[:, j],
                        held=self.held[:, j], g=None if self.g is None else self.g[:, j], samples=sample[:, j])
                for j, k in enumerate(changes)}, perf_counter() - start


def inputs(archive, seed):
    np.random.seed(0)
    folder, name = SEEDS[seed]
    src = archive / folder
    if any(x["largest_relative_difference"] for x in json.loads((src / "agreement.json").read_text()).values()):
        raise ValueError("diagnostics differ from native")
    wind = src / "base/FarmInputs" / name
    rotor = Trace(archive, wind, 5, "nodes")
    rotor.element = Endpoints(rotor.static.folder)
    cases = {k: Case(src / k / "FarmInputs/Case.T1.out", rotor.sections, rotor.static.folder, rotor.turbine)
             for k in PERTURBATIONS}
    return rotor, cases, wind


def compiled(args, rotor, case, wind, n, last):
    from openfast_toolbox.io import TurbSimFile

    fst = args.native_pairs / "baseline-inputs/FarmInputs/FFTest_WT1.fst"
    t = rotor.turbine
    mats = structure(t, MATRICES)
    with tempfile.TemporaryDirectory(prefix="physics-switch-") as directory:
        path = Path(directory)
        write_wind_section(path / "wind", cut_wind_section(TurbSimFile(str(wind)), LAST * DT, X_RANGE))
        backend = CoupledBackend(args.executable, path, t, mats, fst, path / "wind", lock_yaw=True)
        if n not in backend.models:
            backend.models[n] = path / f"model-{n}.wm"
            write_physics(backend.models[n], model_values(t, mats, DT, n, lock_yaw=True), backend.channels,
                          air_records(fst, MATRICES, STATION + 1))
        rows = driver_rows(case, FREE)[:last + 1]
        table, zero = (backend.table(x, COLUMNS[FREE]) for x in (rows, np.zeros_like(rows)))
        both = backend.series("tangent", 0., table, 1., zero, substeps=n)

        def take(raw, offset=0):
            signals = backend.signals(raw, offset)
            return np.column_stack([signals[x] for x in SHOWN])

        return dict(base=take(both), tangent=take(both, len(backend.names)),
                    **{k: take(backend.series("rollout", h, table, substeps=n))
                       for k, h in PERTURBATIONS.items() if h})


def half(y, p):
    return (y[f"plus{p}"] - y[f"minus{p}"]) / 2


def agreement(raw, runs):
    off = {k: v["y"] for k, v in runs.items()}
    gaps = {k: off[k] - raw[k] for k in PERTURBATIONS}
    gaps.update({f"half_{p}": half(off, p) - half(raw, p) for p in (1, 2)})
    return {k: dict(zip(SHOWN, np.max(abs(v), axis=0))) for k, v in gaps.items()}


def inventory(run, dt):
    low, g, held = (run[x] for x in ("low", "g", "held"))
    events = []
    for i, b, j in np.argwhere(low[1:] != low[:-1]):
        k = int(i + 1)
        before, after = g[i, b, j], g[k, b, j]
        crossing = np.flatnonzero(before * after <= 0)
        events.append(dict(step=k, time_s=(k + .5) * dt, blade=int(b + 1), node=int(j + 2),
                           direction="down" if low[k, b, j] else "up",
                           hold_triggered=bool(held[k, b, j]), previous_hold=bool(held[i, b, j]),
                           endpoints_before=before.tolist(), endpoints_after=after.tolist(),
                           crossing=["edge", "pi/2-edge"][crossing[0]] if len(crossing) == 1 else None))
    return events


def start(args, seed, n):
    clock = perf_counter()
    rotor, cases, wind = inputs(args.native_pairs, seed)
    base = cases["base"]
    raw = compiled(args, rotor, base, wind, n, args.last)
    elapsed = perf_counter() - clock
    print(seed, n, "compiled", round(elapsed, 2), file=sys.stderr, flush=True)
    runs, seconds = rotor.measure(base, NATURAL, n, args.last, residuals=True)
    out = dict(compiled_and_setup_s=elapsed, natural_s=seconds, max_abs=agreement(raw, runs),
               events={k: inventory(runs[k], DT/n) for k in PERTURBATIONS})
    print(seed, n, "offline", round(seconds, 2), out["max_abs"]["half_1"], file=sys.stderr, flush=True)
    return rotor, cases, raw, runs, out


def key(e):
    return e["blade"], e["node"], e["direction"]


def position(e):
    return e["step"], e["blade"] - 1, e["node"] - 2


def match(events, dt):
    """Only a unique event of the same blade, node and direction in every run is paired."""
    pairs, unmatched = [], []
    for label in sorted({key(e) for row in events.values() for e in row}):
        group = {k: [e["step"] for e in row if key(e) == label] for k, row in events.items()}
        if not all(len(v) == 1 for v in group.values()):
            unmatched.append(dict(key=label, steps=group))
            continue
        times = {k: (v[0] - group["base"][0]) * dt for k, v in group.items()}
        pairs.append(dict(key=label, steps=group, observed_shift_s=times,
                          observed_half_shift_s={p: half(times, p) for p in (1, 2)}))
    return pairs, unmatched


def predict(e, probes, dt):
    """One-sided time slope and stiffness difference before the switch, on the healthy history."""
    k, b, j = position(e)
    if e["hold_triggered"]:
        return dict(excluded="hold")
    if e["crossing"] is None:
        return dict(excluded="release without crossing" if e["previous_hold"] else "no unique crossing")
    if k < 2 or probes["base"]["low"][k-2, b, j] != probes["base"]["low"][k-1, b, j]:
        return dict(excluded="insufficient same-branch history")
    ix = 0 if e["crossing"] == "edge" else 1
    g = probes["base"]["g"][:, b, j, ix]
    gt = (g[k-1] - g[k-2]) / dt
    if gt == 0 or g[k-1] * gt > 0:
        return dict(excluded="no approach to zero", dg_dt=gt)
    pr = stiffness_partial(e, probes, ix, g[k-2:k], gt)
    if "excluded" not in pr:
        pr.update(endpoint=e["crossing"], dt_dh=-pr["dg_dh"]/gt, extrapolated_root_offset_s=-g[k-1]/gt)
    return pr


def stiffness_partial(e, probes, ix, g, gt):
    k, b, j = position(e)
    for pos, neg in (("small", "negative"), ("tiny", "opposite")):
        if pos not in probes:
            continue
        if any(np.any(probes[x]["low"][:k] != probes["base"]["low"][:k]) for x in (pos, neg)):
            continue
        h = EPS if pos == "small" else EPS / 10
        values = [probes[x]["g"][k-1, b, j, ix] for x in (pos, neg)]
        gh = (values[0] - values[1]) / (2*h)
        return dict(h=h, g_before=g.tolist(), g_plus_minus=values, dg_dt=gt, dg_dh=gh)
    return dict(excluded="perturbed history differs")


def locations(delta):
    return [[int(k), int(b+1), int(j+2)] for k, b, j in np.argwhere(delta)]


def shared(rotor, case, runs, n, last):
    """Iterate independent lower unions for the two amplitudes, including output solves."""
    masks, history, result = {}, {1: [], 2: []}, {}
    for p in history:
        group = [runs[k] for k in ("base", f"plus{p}", f"minus{p}")]
        masks[p] = {x: np.logical_or.reduce([v[x] for v in group]) for x in ("low", "samples")}
    elapsed = []
    for _ in range(5):
        changes = {}
        for p in masks:
            for h in (0., .01*p, -.01*p, EPS, -EPS, EPS/2, -EPS/2, EPS*2, -EPS*2):
                changes[p, h] = h
        low, samples = (np.stack([masks[p][x] for p, h in changes], 1) for x in ("low", "samples"))
        batch, seconds = rotor.measure(case, changes, n, last, low, samples)
        elapsed.append(seconds)
        for p in list(masks):
            group = {h: v for (q, h), v in batch.items() if q == p}
            diff = {}
            for x, mask in masks[p].items():
                union = np.logical_or.reduce([group[h][x] for h in (0., .01*p, -.01*p)])
                diff[x] = locations(union & ~mask)
                mask |= union
            history[p].append(diff)
            if not any(diff.values()):
                result[p] = group
                del masks[p]
        if not masks:
            break
    status = {}
    for p in history:
        status[p] = dict(rounds=history[p], converged=p in result)
        if p in result:
            group = result[p]
            status[p]["probe_mismatch"] = {
                str(h): {x: locations(row[x] != group[0.][x]) for x in ("low", "samples")}
                for h, row in group.items() if 0 < abs(h) <= 2*EPS}
            status[p]["equal_main"] = all(np.array_equal(group[0.][x], group[h][x])
                                          for x in ("low", "samples") for h in (.01*p, -.01*p))
    return result, status, elapsed


def shifted(rotor, case, runs, events, n, last):
    """Extend a lower interval by one step, leaving every other branch choice unchanged."""
    base = runs["base"]
    changes = dict(control=0., small=EPS, negative=-EPS, tiny=EPS/10, opposite=-EPS/10)
    slots = {}
    for e in events:
        k, b, j = position(e)
        slot = (k - int(e["direction"] == "down"), b, j)
        assert not base["low"][slot]
        slots.setdefault(slot, len(slots))
        changes[slots[slot]] = 0.
        e["shift_run"] = slots[slot]
        e["move_steps"] = -1 if e["direction"] == "down" else 1
    mask, samples = (np.repeat(base[x][:, None], len(changes), 1) for x in ("low", "samples"))
    for (k, b, j), run in slots.items():
        mask[k, list(changes).index(run), b, j] = True
    batch, seconds = rotor.measure(case, changes, n, last, mask, samples, residuals=True)
    batch["base"] = base
    out = {}
    for i, name in enumerate(changes):
        row = batch[name]
        out[name] = dict(extra_steps=locations(mask[:, i] != row["low"]),
                         extra_samples=locations(samples[:, i] != row["samples"]))
    return batch, out, seconds


def check(args, seed, n):
    clock = perf_counter()
    rotor, cases, raw, runs, out = start(args, seed, n)
    dt, last = DT/n, args.last
    out["pairs"], out["unmatched"] = match(out["events"], dt)
    out["sample_differences"] = {k: locations(v["samples"] != runs["base"]["samples"]) for k, v in runs.items()}
    out["dt_s"] = dt
    common = {}
    if n == 32:
        common, out["common"], out["common_s"] = shared(rotor, cases["base"], runs, n, last)
        print(seed, n, "common", out["common_s"], file=sys.stderr, flush=True)
    events = out["events"]["base"]
    batch, audit, out["shift_s"] = shifted(rotor, cases["base"], runs, events, n, last)
    out["shift_audit"] = audit
    out["shift_batch_size"] = len(audit)
    out["shift_response_delta"] = {i: v["y"] - batch["control"]["y"] for i, v in batch.items()
                                    if isinstance(i, int)}
    for e in events:
        e["prediction"] = predict(e, batch, dt)
    out["metrics"] = comparison(out, cases, raw, runs, common, batch, last, rotor.sample_only)
    out["healthy_event_summary"] = dict(total=len(events), by_condition=dict(Counter(
        e["prediction"].get("excluded", "crossing") for e in events)),
        at_edge=sum(e["crossing"] == "edge" for e in events),
        at_far_end=sum(e["crossing"] == "pi/2-edge" for e in events))
    print(seed, n, "done", round(perf_counter()-clock, 2), file=sys.stderr, flush=True)
    out["wall_s"] = perf_counter() - clock
    return out


def spans(last):
    return {w.replace("-10 s", f"-{last*DT:g} s"): slice(s.start, min(s.stop, last+1))
            for w, s in SPANS.items() if s.start <= last}


def response(out, batch, last):
    dt = out["dt_s"]
    control = batch["control"]["y"]
    zero = np.zeros_like(control)
    correction, variance, bound = zero.copy(), zero.copy(), zero.copy()
    strict = zero.copy()
    observed = {p: dict(regular=zero.copy(), excluded=zero.copy()) for p in (1, 2)}
    pairs = {tuple(v["key"]): v for v in out["pairs"]}
    out["control_max_abs"] = dict(zip(SHOWN, abs(control - batch["base"]["y"]).max(0)))
    out["applied"] = 0
    for e in out["events"]["base"]:
        idx = e["shift_run"]
        pr = e["prediction"]
        pair = pairs.get(key(e))
        if "dt_dh" in pr and pair is not None:
            pair["predicted_shift_s"] = {k: h * pr["dt_dh"] for k, h in PERTURBATIONS.items()}
        audit = out["shift_audit"]
        reference = "control"
        if any(audit[idx].values()):
            k, b, j = position(e)
            target = batch[idx]["low"].copy()
            target[k - int(e["direction"] == "down"), b, j] = False
            reference = next((name for name, row in batch.items() if isinstance(name, int)
                              and np.array_equal(row["low"], target)
                              and np.array_equal(row["samples"], batch[idx]["samples"])), None)
        e["reference"] = reference
        if any(audit["control"].values()) or reference is None:
            e["response"] = "not isolated"
            continue
        delta = locations(batch[idx]["low"] != batch[reference]["low"])
        k, b, j = position(e)
        assert delta == [[k - int(e["direction"] == "down"), b + 1, j + 2]]
        assert np.array_equal(batch[idx]["samples"], batch[reference]["samples"])
        e["isolated_difference"] = delta
        deriv = (batch[idx]["y"] - batch[reference]["y"]) / (e["move_steps"]*dt)
        e["dy_dt_rms"] = {w: {x: rms(deriv[span, i]) for i, x in enumerate(SHOWN)}
                          for w, span in spans(last).items()}
        e["one_step_rms"] = {w: {x: v*dt for x, v in row.items()} for w, row in e["dy_dt_rms"].items()}
        if "dt_dh" in pr:
            if reference == "control":
                strict += deriv * pr["dt_dh"]
            correction += deriv * pr["dt_dh"]
            variance += (deriv*dt)**2 / 24
            bound += abs(deriv*dt)/2
            out["applied"] += 1
        if pair is not None:
            label = "regular" if "dt_dh" in pr else "excluded"
            for p in observed:
                observed[p][label] += deriv * pair["observed_half_shift_s"][p]
    return correction, np.sqrt(variance), bound, observed, strict


def upper_zero(e, base):
    """Signed distance into the switching interval, from the adjacent upper midpoint."""
    k, b, j = position(e)
    down = e["direction"] == "down"
    start = k-2 if down else k
    if start < 0 or start+1 >= len(base["low"]) or base["low"][start:start+2, b, j].any():
        return dict(unavailable="insufficient adjacent upper steps")
    a, z = base["g"][start:start+2, b, j, 0]
    if z == a:
        return dict(g=[a, z], unavailable="zero upper slope")
    distance = (-z if down else a) / (z-a)
    return dict(g=[a, z], distance_steps=distance, within_step=bool(0 <= distance <= 1))


def edge_partial(e, batch, dt):
    """Use the pre-event branch, including the lower-state approximation for upward events."""
    k, b, j = position(e)
    base = batch["base"]
    if k < 2 or base["low"][k-2, b, j] != base["low"][k-1, b, j]:
        return dict(excluded="insufficient same-branch history")
    g = base["g"][k-2:k, b, j, 0]
    gt = (g[1] - g[0]) / dt
    if gt == 0:
        return dict(excluded="zero time slope", g_before=g)
    return stiffness_partial(e, batch, 0, g, gt)


def prior_term(earlier, e, batch, dt):
    """Match only midpoint histories through k-1. Output solves do not feed the states."""
    k, b, j = position(e)
    i, a, c = position(earlier)
    slot = (i - int(earlier["direction"] == "down"), a, c)
    idx = earlier["shift_run"]
    target = batch[idx]["low"][:k].copy()
    target[slot] = False
    reference = "control"
    if not np.array_equal(batch[reference]["low"][:k], target):
        reference = next((r for r, row in batch.items() if isinstance(r, int)
                          and np.array_equal(row["low"][:k], target)), None)
    if reference is None:
        return None
    g = [batch[r]["g"][k-1, b, j, 0] for r in (idx, reference)]
    return dict(source=idx, reference=reference, g_shift_reference=g,
                dg_dt_event=(g[0]-g[1]) / (earlier["move_steps"]*dt))


def edge_response(out, batch):
    """Predict only from healthy switches and small fixed-history probes."""
    events, dt = out["events"]["base"], out["dt_s"]
    counts = Counter(map(key, events))
    repeated = {(b, j) for (b, j, _), count in counts.items() if count > 1}
    info = out["edge_analysis"] = dict(
        repeated=[dict(blade=b, node=j, steps=[e["step"] for e in events if key(e)[:2] == (b, j)])
                  for b, j in sorted(repeated)], omitted=[], applied=0)
    correction, independent, variance, bound = (np.zeros_like(batch["control"]["y"]) for _ in range(4))
    prior = []
    for e in events:
        e["upper_zero"] = upper_zero(e, batch["base"])
        if key(e)[:2] in repeated:
            e["edge_timing"] = dict(excluded="repeated switching")
            continue
        timing = e["edge_timing"] = edge_partial(e, batch, dt)
        if "excluded" in timing:
            continue
        timing["independent_dt_dh"] = -timing["dg_dh"] / timing["dg_dt"]
        terms = timing["prior_terms"] = []
        total = timing["dg_dh"]
        for source in prior:
            if source["step"] >= e["step"]:
                continue
            term = prior_term(source, e, batch, dt)
            if term is None:
                info["omitted"].append(dict(source=source["shift_run"], target=e["shift_run"],
                                            reason="no matching collateral history"))
                continue
            terms.append(term)
            total += term["dg_dt_event"] * source["edge_timing"]["dt_dh"]
        timing["dt_dh"] = -total / timing["dg_dt"]
        prior.append(e)
        if "isolated_difference" not in e:
            timing["response_excluded"] = "not isolated"
            continue
        delta = batch[e["shift_run"]]["y"] - batch[e["reference"]]["y"]
        deriv = delta / (e["move_steps"]*dt)
        correction += deriv * timing["dt_dh"]
        independent += deriv * timing["independent_dt_dh"]
        variance += (deriv*dt)**2 / 24
        bound += abs(deriv*dt)/2
        info["applied"] += 1

    # Five-run pairing is descriptive only and never enters the prediction.
    paired = {tuple(v["key"]) for v in out["pairs"]}
    excluded = [e for e in events if "excluded" in e["prediction"]]
    info["upper_zero"] = {}
    for name, group in (("all", events), ("original_excluded", excluded),
                        ("paired_excluded", [e for e in excluded if key(e) in paired])):
        info["upper_zero"][name] = dict(total=len(group),
                                        available=sum("distance_steps" in e["upper_zero"] for e in group),
                                        within_step=sum(e["upper_zero"].get("within_step", False) for e in group))
    return correction, independent, np.sqrt(variance), bound


def lower_attribution(out, runs, batch, p):
    """Sum signed one-step lower extensions, allowing multiple changes at a node."""
    plus, minus = (runs[f"{sign}{p}"]["low"] for sign in ("plus", "minus"))
    isolated = [e for e in out["events"]["base"] if "isolated_difference" in e]
    effect = np.zeros_like(batch["control"]["y"])
    records = out.setdefault("lower_differences", {})[p] = []
    for k, b, j in np.argwhere(plus != minus):
        candidates = [e for e in isolated if key(e)[:2] == (b+1, j+2)]
        weight = .5 if plus[k, b, j] else -.5
        entry = dict(step=int(k), blade=int(b+1), node=int(j+2), weight=weight)
        records.append(entry)
        if not candidates:
            entry["excluded"] = "no isolated healthy event"
            continue
        e = min(candidates, key=lambda event: abs(event["step"]-k))
        entry["event_step"] = e["step"]
        effect += weight * (batch[e["shift_run"]]["y"] - batch[e["reference"]]["y"])
    return effect


def sufficiency(ratio, remaining, quant):
    return "pass" if ratio <= .25 else "undetermined" if remaining <= quant else "fail"


def comparison(out, cases, raw, runs, common, batch, last, sample_only):
    correction, quant, bound, post, strict = response(out, batch, last)
    edge, independent, edge_quant, edge_bound = edge_response(out, batch)
    truth = {k: {x: y[:last+1] for x, y in (native_seen(c) | {MOMENT: c.d.my}).items() if x in SHOWN}
             for k, c in cases.items()}
    out["series"] = dict(tangent=raw["tangent"], correction=correction, direct_only=strict,
                         quantization=quant, rounding_envelope=bound)
    metrics = {}
    for p in (1, 2):
        h = p*.01
        native = half_difference(truth, p)
        fd, tangent = half(raw, p), raw["tangent"]*h
        corrected = tangent + correction*h
        original, remaining = fd - tangent, fd - corrected
        sample_effect = np.zeros_like(fd)
        sample_effect[:, 1] = half({k: v["y"] for k,v in runs.items()}, p)[:, 1] - sample_only[p]
        lower = lower_attribution(out, runs, batch, p)
        edge_values = dict(corrected=fd-(tangent+edge*h), correction=edge*h,
                           independent_remaining=fd-(tangent+independent*h),
                           quantization=edge_quant, rounding_envelope=edge_bound)
        values = dict(original=original, corrected=remaining, correction=correction*h,
                      attribution_remaining=original-(lower+sample_effect),
                      direct_only_remaining=original-strict*h, output_branch_effect=sample_effect,
                      after_unifying_samples=original-sample_effect,
                      posthoc_after_nonformula=remaining-post[p]["excluded"]-sample_effect,
                      quantization=quant, rounding_envelope=bound,
                      posthoc_matched_nonformula=post[p]["excluded"],
                      posthoc_matched_formula=post[p]["regular"],
                      posthoc_unexplained=original-post[p]["excluded"]-post[p]["regular"])
        if p in common:
            group = common[p]
            fixed = (group[h]["y"] - group[-h]["y"]) / 2
            values.update(common=fixed-tangent, removed=fd-fixed, internal_branch_effect=fd-fixed-sample_effect)
            status = out["common"][p]
            if not any(any(v.values()) for v in status["probe_mismatch"].values()):
                def scaled(d):
                    return (group[d]["y"] - group[-d]["y"]) * (h / (2*d))

                small = scaled(EPS)
                values.update(common_minus_small=fixed-small, small_minus_tangent=small-tangent,
                              small_vs_half_eps=small-scaled(EPS/2), small_vs_double_eps=small-scaled(2*EPS))
        out["series"][p] = dict(native=np.column_stack([native[x] for x in SHOWN]), finite=fd,
                                **{k: v for k,v in values.items() if k in (
                                    "output_branch_effect", "posthoc_matched_nonformula", "posthoc_matched_formula")})
        if p in common:
            out["series"][p]["common"] = fixed
            if "common_minus_small" in values:
                out["series"][p]["common_small"] = small
        for w, s in spans(last).items():
            for i, x in enumerate(SHOWN):
                ref = native[x][s]
                denom = rms(ref)
                m = {k: rms(v[s, i])/denom for k, v in values.items()}
                m["native_half_rms"] = denom
                m["native_before"] = rms(tangent[s, i]-ref)/denom
                m["native_after"] = rms(corrected[s, i]-ref)/denom
                m["native_fd"] = rms(fd[s, i]-ref)/denom
                m["corrected_ratio"] = m["corrected"] / m["original"]
                if "common" in m:
                    m["common_ratio"] = m["common"] / m["original"]
                em = m["edge"] = {k: rms(v[s, i])/denom for k, v in edge_values.items()}
                em["corrected_ratio"] = em["corrected"] / m["original"]
                em["independent_ratio"] = em["independent_remaining"] / m["original"]
                target = x == MOMENT and p == 1 and s.stop == LAST+1
                if target:
                    if "common" in out:
                        m["necessity"] = ("undetermined" if "common_ratio" not in m else
                                          "pass" if m["common_ratio"] <= .10 else "fail")
                    for test in (m, em):
                        test["sufficiency"] = sufficiency(
                            test["corrected_ratio"], test["corrected"], test["quantization"])
                metrics.setdefault(p, {}).setdefault(w, {})[x] = m
    return metrics


def needs_refinement(result):
    return any(test.get("sufficiency") == "undetermined" for row in result["metrics"][1].values()
               for test in (row[MOMENT], row[MOMENT]["edge"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("executable", type=Path)
    parser.add_argument("native_pairs", type=Path)
    parser.add_argument("--workers", type=int, default=6, choices=range(1, 7))
    parser.add_argument("--last", type=int, default=LAST, choices=(60, LAST), help="last sample index")
    args = parser.parse_args()
    np.random.seed(0)
    clock = perf_counter()
    result = dict(until_s=args.last*DT, workers=args.workers, pilot=args.last != LAST,
                  interval_s=DT, columns=SHOWN, steps={}, h=PERTURBATIONS, eps=EPS, hold=HOLD, edge=float(BRANCH_EDGE),
                  units={MOMENT: "N m", "tip_flap": "m"},
                  method=dict(step="zero-based, first midpoint on the new branch, blade and node one-based",
                              hold_triggered="hold blocked an otherwise available upper branch during the step",
                              endpoints="residual at signed edge and signed (pi/2-edge), before and after the event",
                              pairing="unique blade, node and direction in all five runs",
                              common="lower union per amplitude, for midpoints and output samples separately",
                              timing="pre-event backward time difference, centered stiffness difference, fixed history",
                              series="rows at sample intervals. Tangent and correction per unit h, amplitude groups in half-difference units",
                              shift_response_delta="response minus healthy control for each shifted run, unscaled",
                              shift="advance down or delay up, always extending lower by one internal step",
                              reference="control is healthy. A numeric reference has identical collateral changes, with just the target step removed",
                              direct_only_remaining="exclude responses requiring a common collateral change",
                              output_branch_effect="natural half difference minus half difference after lower union only at samples",
                              internal_branch_effect="half difference with common samples minus fully shared half difference",
                              scale="RMS divided by native half-difference RMS at the same amplitude and window",
                              quantization="independent uniform rounding of both times, dt/sqrt(24) per half shift",
                              rounding_envelope="sum of absolute contributions using dt/2 per half shift",
                              posthoc="observed paired half shifts times isolated responses, excluded from prediction",
                              edge_analysis="post hoc on the same development seeds. Exclude healthy blade/nodes "
                                            "with either direction repeated. Applied counts isolated events",
                              upper_zero="report only. Upper edge pair k-2,k-1 (down) or k,k+1 (up). Distance "
                                         "forward from k-1 or backward from k in steps, inclusive [0,1]. "
                                         "Exclusions refer to original prediction, paired uses all five runs",
                              edge_timing="pre-switch edge partials at k-1, backward slope, lower-state approximation "
                                          "for up. independent_dt_dh ignores earlier switches",
                              prior_terms="source shift_run, prefix-matched reference and edge values at k-1. "
                                          "Add dg_dt_event times source dt_dh to dg_dh, then divide by -dg_dt",
                              omitted="source and target shift_run for missing collateral controls through k-1",
                              edge="same scale and decision as original sufficiency with recursive timing. "
                                   "Independent remaining and ratio omit timing interactions. "
                                   "Both use isolated edge events for rounding",
                              lower_differences="natural lower steps exclusive to plus (+0.5) or minus (-0.5), "
                                                "nearest isolated event on same blade/node by step, earlier on ties",
                              attribution_remaining="post hoc only. Original gap minus weighted lower extensions "
                                                    "and output_branch_effect. No timing prediction",
                              necessity_limit=.10, sufficiency_limit=.25))
    with ProcessPoolExecutor(args.workers) as pool:
        jobs = {(n, s): pool.submit(check, args, s, n) for n in (32, 16) for s in SEEDS}
        for (n, s), job in jobs.items():
            result["steps"].setdefault(n, {})[s] = job.result()
        refine = [s for s in SEEDS if needs_refinement(result["steps"][32][s])]
        result["refine_seeds"] = refine
        if refine:
            jobs = {s: pool.submit(check, args, s, 64) for s in refine}
            result["steps"][64] = {s: job.result() for s, job in jobs.items()}
    result["maximum_absolute_difference"] = {
        k: {x: max(v["max_abs"][k][x] for step in result["steps"].values() for v in step.values())
            for x in SHOWN} for k in ("base", "half_1", "half_2")}
    result["wall_s"] = perf_counter() - clock
    if result["pilot"]:
        result["estimated_full_minutes"] = result["wall_s"] * LAST / args.last / 60
    print(json.dumps(result, indent=1, allow_nan=False, default=lambda x: np.asarray(x).tolist()))


if __name__ == "__main__":
    main()
