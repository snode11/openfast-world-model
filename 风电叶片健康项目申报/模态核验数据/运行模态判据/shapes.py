"""Blade-local reference shapes (mid flap, mid edge, tip flap, tip edge) of the parked blade, 5th and 11th order.

Eigenvectors of the archived BeamDyn matrices, read at the two stations stored by the `oma` output scope.
"""
import json, sys
from pathlib import Path
from zipfile import ZipFile
import numpy as np
from scipy.interpolate import BarycentricInterpolator
from scipy.linalg import eigh
from scipy.special import roots_jacobi
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "glue-codes/fast-farm/world_model"))
from build_physics import full_matrix
ARCHIVE = ROOT / "风电叶片健康项目申报/模态核验数据/停机模态复算.zip"
MID = 0.49106  # 运行模态识别与计算成本.md, span of N025 (order 5) and N097 (order 11)
NAMES = ("flap1", "edge1", "flap2", "edge2")
out = {}
for order in (5, 11):
    with ZipFile(ARCHIVE) as z:
        text = z.read(f"single/{order}/healthy.sum.yaml").decode()
    k, m = full_matrix(text, "K_BD"), full_matrix(text, "M_BD")
    w, v = eigh(k[6:, 6:], m[6:, 6:])
    x = np.r_[-1, roots_jacobi(order - 1, 1, 1)[0], 1]
    at = BarycentricInterpolator(x, np.eye(order + 1))(np.array([2 * MID - 1, 1.0]))
    rows = {}
    for i, name in enumerate(NAMES):
        nodal = np.r_[np.zeros(6), v[:, i]].reshape(-1, 6)[:, :2]
        s = (at @ nodal).ravel()
        s /= s[np.argmax(abs(s))]
        rows[name] = dict(parked_hz=float(np.sqrt(w[i]) / 2 / np.pi), shape=[round(float(a), 5) for a in s])
    out[str(order)] = rows
(HERE / "shapes.json").write_text(json.dumps(out, indent=1) + "\n")
print(json.dumps(out, indent=1))
