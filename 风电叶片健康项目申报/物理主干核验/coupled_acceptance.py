"""Report the blade 1 response from coupled_checks.py without using its pass flags."""

import argparse
import json
import math
from pathlib import Path

ROTORS = {"free rotor": "自由", "native rotor motion": "给定原生运动"}
WINDOWS = ("0.05-10 s", "1-10 s")
FLAP, EDGE, MOMENT = "tip_flap", "tip_edge", "station_25_moment"


def response_errors(response):
    healthy = response["healthy"]
    half = response["half_difference_error"]
    return [
        *(healthy[x]["rmse"] / healthy[x]["native_std"] for x in (FLAP, EDGE)),
        *(half[p][x] for x in (FLAP, MOMENT) for p in ("+-1%", "+-2%")),
    ]


def initial_errors(state):
    def relative(x, field, unit):
        key = f"{field}_{unit}"
        native = f"native_{key}" if field == "half_difference_1pct" else f"native_{unit}"
        return abs(state[x][key] / state[x][native] - 1)

    return [
        relative(FLAP, "healthy", "m"), relative(EDGE, "healthy", "m"),
        relative(FLAP, "half_difference_1pct", "m"), relative(MOMENT, "healthy", "nm"),
        relative(MOMENT, "half_difference_1pct", "nm"),
    ]


def verdict(passed):
    return "通过" if passed else "未通过"


def row(labels, errors, limits):
    if not all(math.isfinite(x) and x >= 0 for x in errors):
        raise ValueError(f"Invalid error in {labels}")
    passed = [x <= limit for x, limit in zip(errors, limits, strict=True)]
    cells = [f"{100*x:.2f}" if ok else f"**{100*x:.2f}**" for x, ok in zip(errors, passed)]
    return "| " + " | ".join([*labels, *cells, verdict(all(passed))]) + " |", all(passed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seeds", type=int, nargs="+", help="seeds with a coupled_s<seed>.json next to this script")
    seeds = parser.parse_args().seeds
    windows, initial, results = [], [], {}
    for seed in seeds:
        data = json.loads(Path(__file__).with_name(f"coupled_s{seed}.json").read_text())
        checks = []
        for rotor, name in ROTORS.items():
            entry = data[rotor]
            labels = [str(seed), name]
            for window in WINDOWS:
                errors = response_errors(entry["response"][window])
                line, ok = row(labels + [window.replace("-", "–")], errors, [0.10] * 2 + [0.20] * 4)
                windows.append(line)
                checks.append(ok)
            line, ok = row(labels, initial_errors(entry["initial_state"]), [0.05] * 5)
            initial.append(line)
            checks.append(ok)
        results[seed] = all(checks)

    print("| 种子 | 转子 | 时间窗 | 健康挥舞 | 健康摆振 | 挥舞 ±1% | 挥舞 ±2% | 弯矩 ±1% | 弯矩 ±2% | 窗口判定 |")
    print("|---|---|---|---:|---:|---:|---:|---:|---:|---|")
    print(*windows, sep="\n")
    print("\n| 种子 | 转子 | 健康挥舞 | 健康摆振 | 挥舞 ±1% | 健康弯矩 | 弯矩 ±1% | 初态判定 |")
    print("|---|---|---:|---:|---:|---:|---:|---|")
    print(*initial, sep="\n")
    print("\n" + "，".join(f"种子 {s} {verdict(ok)}" for s, ok in results.items()) +
          f"。**总判定为{verdict(all(results.values()))}。**")


if __name__ == "__main__":
    main()
