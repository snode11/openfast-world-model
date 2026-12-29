"""Frequencies and tip edge stiffness derivative errors of the saved trajectories.

The half difference is (+1 % minus -1 %) / 2 of the tip edge displacement over 20-120 s. A constant
frequency shift applied to the edge band estimates the effect of the corrections in results.json.
It post-processes trajectories and does not change the model. Writes half_difference.json.
"""
import json
from pathlib import Path
import numpy as np
from fit import DT, fit, rms

HERE = Path(__file__).resolve().parent
AIR = dict(A=1.225, B=1.225e-6)  # kg/m3
CASES = ("base", "plus1", "minus1")


def edge_band(y):
    """Analytic signal of the edge band."""
    f = np.fft.fftfreq(len(y), DT)
    window = np.where((f > 0.85) & (f < 1.35), 1, 0.0) * np.exp(-(((f - 1.09) / 0.12) ** 4))
    return np.fft.ifft(2 * np.fft.fft(y) * window)


def main():
    schur = json.loads((HERE / "results.json").read_text())["budget"]["controls"]["schur"]
    shifts = dict(none=0.0, axial_mode=schur["shift_mHz"], axial_mode_and_preload=schur["with_preload_terms_mHz"])
    with np.load(HERE / "tip_edge.npz") as data:
        tip = {k: data[k] for k in data}
    t = DT * np.arange(4801)
    late = slice(800, None)
    out = dict(shift_mHz=shifts)
    for group, air in AIR.items():
        row = out[group] = dict(air_density_kg_m3=air, half_difference_error_pct={})
        if group == "B":  # free decay only without air loads
            row["frequency"] = {}
            for origin in ("native", "4", "8", "16"):
                fits = {c: fit(tip[f"B_{origin}_{c}"], slice(None)) for c in CASES}
                slope = 10 * (fits["plus1"]["f_hz"] - fits["minus1"]["f_hz"]) / 0.02
                row["frequency"][origin] = dict(f_hz=fits["base"]["f_hz"], zeta=fits["base"]["zeta"], mHz_per_pct_stiffness=slope)
        half = lambda y: (y["plus1"] - y["minus1"])[late] / 2
        native = half({c: tip[f"{group}_native_{c}"] for c in CASES})
        for steps in ("4", "8", "16"):
            errors = row["half_difference_error_pct"][steps] = {}
            for name, shift in shifts.items():
                turn = np.exp(2j * np.pi * 1e-3 * shift * t) - 1
                moved = {c: tip[f"{group}_{steps}_{c}"] + (edge_band(tip[f"{group}_{steps}_{c}"]) * turn).real for c in CASES}
                errors[name] = 100 * rms(half(moved) - native) / rms(native)
    (HERE / "half_difference.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
