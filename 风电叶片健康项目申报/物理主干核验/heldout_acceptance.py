"""Judge the five-speed held-out runs from the JSON output of heldout_checks.py.

Uses four steps per interval. Every wind speed must meet every limit, without averaging. A model run
that stops fails the wind speed. The other values of the input are reported only.
"""

import argparse
import json
import math
from pathlib import Path

ROTORS = {"free rotor": "自由", "native rotor motion": "给定原生运动"}
STEPS = "4 steps per interval"
SHORT, LONG = ("0.05-10 s", "1-10 s"), "20-120 s"
FLAP, EDGE, MOMENT = "tip_flap", "tip_edge", "station_25_moment"
HEALTHY = {"free rotor": 0.20, "native rotor motion": 0.10}  # RMSE over native standard deviation, 20-120 s
DERIVATIVE = 0.20  # relative L2 error of the +-1% half difference
DERIVATIVE_WINDOWS = {"free rotor": SHORT, "native rotor motion": (*SHORT, LONG)}


def judged(entry, rotor):
    """Errors and limits by name; an error is infinite if a stop leaves it without a value."""
    def value(*keys):
        x = entry
        for key in keys:
            x = x.get(key, {})
        return math.inf if x == {} else x

    out = {
        ("healthy", LONG, k): (value("response", LONG, k, "rmse_over_native_std"), HEALTHY[rotor])
        for k in (FLAP, EDGE, MOMENT)
    }
    for w in DERIVATIVE_WINDOWS[rotor]:
        for k in (FLAP, MOMENT):
            out["derivative", w, k] = value("half_difference_error", w, k), DERIVATIVE
    if not all(x >= 0 for x, _ in out.values()):
        raise ValueError("invalid error")
    return out


def verdict(passed):
    return "通过" if passed else "未通过"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path, help="output of heldout_checks.py")
    conditions = json.loads(parser.parse_args().results.read_text())["conditions"]
    if list(conditions) != [f"{u} m/s" for u in (5, 8, 11, 14, 18)]:
        raise ValueError("expected the five wind speeds")
    columns = [("healthy", LONG, k) for k in (FLAP, EDGE, MOMENT)]
    columns += [("derivative", w, k) for k in (FLAP, MOMENT) for w in (*SHORT, LONG)]
    print("| 风速（m/s） | 种子 | 转子 | 健康挥舞 | 健康摆振 | 健康弯矩 | 挥舞导数 0.05–10 s | 1–10 s | 20–120 s "
          "| 弯矩导数 0.05–10 s | 1–10 s | 20–120 s | 判定 |")
    print("|---:|---:|---|" + "---:|" * len(columns) + "---|")
    results, count, met = {}, 0, 0
    for speed, data in conditions.items():
        for rotor, name in ROTORS.items():
            entry = data[rotor][STEPS]
            checks = judged(entry, rotor)
            passed = {k: x <= limit for k, (x, limit) in checks.items()}
            count, met = count + len(passed), met + sum(passed.values())
            ok = all(passed.values()) and not entry["stopped"]
            results.setdefault(speed, []).append(ok)
            cells = [
                "—" if k not in checks else f"{100 * checks[k][0]:.2f}" if passed[k] else f"**{100 * checks[k][0]:.2f}**"
                for k in columns
            ]
            print("| " + " | ".join([speed.split()[0], str(data["seed"]), name, *cells, verdict(ok)]) + " |")
    print("\n" + "，".join(f"{u} {verdict(all(x))}" for u, x in results.items()) +
          f"。{count} 项中 {met} 项达标。**总判定为{verdict(all(map(all, results.values())))}。**")


if __name__ == "__main__":
    main()
