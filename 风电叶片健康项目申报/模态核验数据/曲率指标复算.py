"""按方案的几何曲率平方占比，比较停机单叶原生模态的目标区段与相邻区段。"""
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from numpy.polynomial.legendre import Legendre
from scipy.linalg import eigh
from scipy.special import roots_jacobi

ARCHIVE = Path(__file__).with_name("停机模态复算.zip")
SECTIONS = ((0.15, 0.35), (0.35, 0.55), (0.55, 0.75))
TRANSVERSE_AXES = (0, 1, 0, 1)


def constrained_matrix(lines, name):
    index = next(i for i, line in enumerate(lines) if line.startswith(name + ":"))
    rows = []
    for line in lines[index + 1:]:
        if not line.lstrip().startswith("- ["):
            break
        values = line.split("[", 1)[1].split("]", 1)[0]
        rows.append(np.fromstring(values, sep=","))
    return np.stack(rows)[6:, 6:]


def curvature_fractions(archive, order, case):
    lines = archive.read(f"single/{order}/{case}.sum.yaml").decode().splitlines()
    stiffness = constrained_matrix(lines, "K_BD")
    mass = constrained_matrix(lines, "M_BD")
    _, free = eigh(stiffness, mass, subset_by_index=[0, 3])
    shapes = np.vstack((np.zeros((6, 4)), free)).reshape(order + 1, 6, 4)

    # 直参考轴的归一化展向与谱单元坐标线性对应。归一化使二阶导数的常数尺度在占比中抵消。
    nodes = np.r_[-1.0, roots_jacobi(order - 1, 1, 1)[0], 1.0]
    fractions = []
    for mode, axis in enumerate(TRANSVERSE_AXES):
        shape = Legendre.fit(nodes, shapes[:, axis, mode], order, domain=[-1, 1])
        curvature = shape.deriv(2)
        integral = (curvature * curvature).integ()
        total = integral(1) - integral(-1)
        fractions.append([
            (integral(2 * end - 1) - integral(2 * start - 1)) / total
            for start, end in SECTIONS
        ])
    return np.array(fractions)


if __name__ == "__main__":
    print("目标区段软化 1%，理想全展向几何振型；变化量为 100 × (β−1)")
    print("网格阶数,模态,内邻段(%),目标段(%),外邻段(%)")
    with ZipFile(ARCHIVE) as archive:
        for order in (5, 7, 9, 11):
            healthy = curvature_fractions(archive, order, "healthy")
            softened = curvature_fractions(archive, order, "target-minus")
            for mode, values in enumerate(100 * (softened / healthy - 1), start=1):
                print(f"{order},{mode}," + ",".join(f"{v:.5f}" for v in values))
