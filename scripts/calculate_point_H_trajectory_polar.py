#!/usr/bin/env python3
"""Calculate H's trajectory from the link lengths and loop geometry."""

from __future__ import annotations

import csv
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parent
CSV_PATH = ROOT / "point_H_trajectory_polar.csv"
PLOT_PATH = ROOT / "point_H_trajectory_polar.png"

# Dimensions and fixed XZ coordinates from the CAD model, in millimetres.
O = np.array([-27.0, 0.0])
A = np.array([-40.0, -12.0])
B = np.array([-27.0, 15.0])
R_OF = 5.0
L_AE = 20.6
L_FE = 20.0
L_CD = 19.2
L_DB = 30.0
OFFSET_A = 53.65
OFFSET_B = 17.93
E_CAD = np.array([-51.32, 5.18])
D_CAD = np.array([-55.98, 22.76])
ANGLE_STEP_DEG = 1.0


def unit(angle: float) -> np.ndarray:
    return np.array([math.cos(angle), math.sin(angle)])


def f_position(theta: float) -> np.ndarray:
    """Crank point F, with theta positive clockwise from the CAD pose."""
    return O + np.array([-R_OF * math.cos(theta), R_OF * math.sin(theta)])


def circle_intersections(p, rp, q, rq):
    """Return the two intersections of circles (p, rp) and (q, rq)."""
    pq = q - p
    distance = float(np.linalg.norm(pq))
    if distance == 0 or distance > rp + rq or distance < abs(rp - rq):
        raise ValueError("The two link circles do not intersect")

    axis = pq / distance
    along = (rp**2 - rq**2 + distance**2) / (2 * distance)
    height_sq = rp**2 - along**2
    height = math.sqrt(max(0.0, height_sq))
    base = p + along * axis
    normal = np.array([-axis[1], axis[0]])
    return base + height * normal, base - height * normal


def nearest_branch(candidates, reference):
    """Continue the same geometric branch from the previous crank position."""
    return min(candidates, key=lambda point: float(np.linalg.norm(point - reference)))


def calculate():
    rows = []
    previous_e = E_CAD.copy()
    previous_d = D_CAD.copy()
    max_error = 0.0
    steps = round(360.0 / ANGLE_STEP_DEG)

    for index in range(steps + 1):
        theta_deg = index * ANGLE_STEP_DEG
        theta = math.radians(theta_deg)
        point_f = f_position(theta)

        # E is constrained by the two links AE and FE.
        point_e = nearest_branch(
            circle_intersections(A, L_AE, point_f, L_FE), previous_e
        )

        # E is the midpoint of CF, hence C = 2E - F.
        point_c = 2.0 * point_e - point_f

        # D is constrained by the two links CD and BD.
        point_d = nearest_branch(
            circle_intersections(point_c, L_CD, B, L_DB), previous_d
        )

        angle_cd = math.atan2(
            point_d[1] - point_c[1], point_d[0] - point_c[0]
        )
        unit_cd = unit(angle_cd)
        normal_cd = np.array([-unit_cd[1], unit_cd[0]])
        point_h = point_c - OFFSET_A * unit_cd - OFFSET_B * normal_cd

        errors = (
            abs(float(np.linalg.norm(point_e - A)) - L_AE),
            abs(float(np.linalg.norm(point_e - point_f)) - L_FE),
            abs(float(np.linalg.norm(point_d - point_c)) - L_CD),
            abs(float(np.linalg.norm(point_d - B)) - L_DB),
        )
        max_error = max(max_error, *errors)

        rows.append((theta_deg, *point_f, *point_e, *point_c, *point_d, *point_h))
        previous_e = point_e
        previous_d = point_d

    headers = [
        "theta_deg", "X_F_mm", "Z_F_mm", "X_E_mm", "Z_E_mm",
        "X_C_mm", "Z_C_mm", "X_D_mm", "Z_D_mm", "X_H_mm", "Z_H_mm",
    ]
    with CSV_PATH.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(headers)
        writer.writerows(rows)

    values = np.asarray(rows, dtype=float)
    xh, zh = values[:, 9], values[:, 10]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(xh, zh, color="#1464a5", linewidth=2)
    ax.set_title("Траектория точки H в плоскости XZ")
    ax.set_xlabel("X, мм")
    ax.set_ylabel("Z, мм")
    ax.set_aspect("equal", adjustable="datalim")
    ax.grid(True, alpha=0.35)
    fig.tight_layout()
    fig.savefig(PLOT_PATH, dpi=180)
    plt.close(fig)

    print(f"Положений: {len(rows)}")
    print(f"Начальная точка H: X={xh[0]:.3f} мм, Z={zh[0]:.3f} мм")
    print(f"Конечная точка H: X={xh[-1]:.3f} мм, Z={zh[-1]:.3f} мм")
    print(f"X_H,min={xh.min():.3f} мм; X_H,max={xh.max():.3f} мм")
    print(f"Горизонтальный размах={xh.max() - xh.min():.3f} мм")
    print(f"Максимальная ошибка длины звена={max_error:.9f} мм")
    print(f"CSV: {CSV_PATH}")
    print(f"График: {PLOT_PATH}")


if __name__ == "__main__":
    calculate()
