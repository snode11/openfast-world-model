"""Compare the healthy flapwise error of the response to given loads between the native seeds.

Splits the tip error in 1-10 s into its mean and its oscillation, and repeats the offline solution of
structure_checks.py with every element coordinate and with a sudden load jump at t = 3 s, when the
native inflow jumps between two recorded samples. A diagnostic without thresholds. Writes JSON.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from moment_budget import SPANS
from moment_checks import DT, rms
from moment_checks import Blade as Sections
from structure_checks import MATRICES, Blade, Case, Turbine, make, simulate

SPAN = SPANS["1-10 s"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("native_pairs", type=Path)
    parser.add_argument("diagnostics", type=Path, nargs="+", help="folders of native_diagnostics.py, one per seed")
    args = parser.parse_args()
    inputs = args.native_pairs / "baseline-inputs"
    turbine, sections = Turbine(inputs / "FarmInputs/FFTest_WT1.fst"), Sections(inputs)
    blade = Blade(turbine, MATRICES)
    four, full = make(turbine, blade, False), make(turbine, blade, True)
    result = {}
    for folder in args.diagnostics:
        case = Case(folder / "base/FarmInputs/Case.T1.out", sections, inputs / "5MW_Baseline", turbine)
        native, entry = case.d.motion[:, -1, 0], {}
        for name, model, held in (
            ("four modes", four, ()),
            ("all element coordinates", full, ()),
            ("four modes, sudden jump", four, (round(3 / DT),)),
        ):
            load = model.generalized(case.force, case.moment)
            q, _ = simulate(model, load, case.speed, case.azimuth, held=held)
            miss = (q @ model.shape[-1, 0] - native)[SPAN]
            entry[name] = dict(
                rmse_m=rms(miss), mean_m=miss.mean(), oscillation_m=miss.std(),
                rmse_over_native_std=rms(miss) / native[SPAN].std(),
                rmse_over_native_mean=rms(miss) / native[SPAN].mean(),
            )
        result[folder.name] = dict(
            native_mean_m=native[SPAN].mean(), native_std_m=native[SPAN].std(), tip_flap_error=entry
        )
    print(json.dumps(result, indent=2, ensure_ascii=False, default=float))


if __name__ == "__main__":
    main()
