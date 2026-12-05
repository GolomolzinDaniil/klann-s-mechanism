#!/usr/bin/env python3
"""Integrate the X/Z projections of the linkage points' velocities and accelerations."""

from __future__ import annotations

import csv
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parent
CSV_PATH = ROOT / "point_H_trajectory.csv"
PLOT_PATH = ROOT / "point_H_trajectory.png"

# CAD XZ coordinates and link lengths in millimetres.
A = np.array([-40.0, -12.0])
B = np.array([-27.0, 15.0])
O = np.array([-27.0, 0.0])
R_OF = 5.0
L_AE = 20.6
L_FE = 20.0
L_CD = 19.2
L_DB = 30.0
OFFSET_U = 53.65
OFFSET_V = 17.93
E_CAD = np.array([-51.32, 5.18])
D_CAD = np.array([-55.98, 22.76])
ANGLE_STEP_DEG = 1.0


def rotate_90(vector: np.ndarray) -> np.ndarray:
    return np.array([-vector[1], vector[0]])


def input_crank(theta: float) -> np.ndarray:
    return O + np.array([-R_OF * math.cos(theta), R_OF * math.sin(theta)])


def input_crank_first(theta: float) -> np.ndarray:
    return np.array([R_OF * math.sin(theta), R_OF * math.cos(theta)])


def input_crank_second(theta: float) -> np.ndarray:
    return np.array([R_OF * math.cos(theta), -R_OF * math.sin(theta)])


def circle_intersection_near(p, rp, q, rq, reference):
    pq = q - p
    distance = float(np.linalg.norm(pq))
    axis = pq / distance
    along = (rp**2 - rq**2 + distance**2) / (2 * distance)
    height = math.sqrt(max(0.0, rp**2 - along**2))
    base = p + along * axis
    normal = rotate_90(axis)
    candidates = (base + height * normal, base - height * normal)
    return min(candidates, key=lambda point: np.linalg.norm(point - reference))


def initial_positions():
    f = input_crank(0.0)
    e = circle_intersection_near(A, L_AE, f, L_FE, E_CAD)
    c = 2 * e - f
    d = circle_intersection_near(c, L_CD, B, L_DB, D_CAD)
    return e, d


def point_e_derivatives(f, e, f_first, f_second):
    relative_a = e - A
    relative_f = e - f
    system = np.vstack((relative_a, relative_f))
    e_first = np.linalg.solve(system, np.array([0.0, relative_f @ f_first]))
    e_second_rhs = np.array([
        -(e_first @ e_first),
        relative_f @ f_second - (e_first - f_first) @ (e_first - f_first),
    ])
    e_second = np.linalg.solve(system, e_second_rhs)
    return e_first, e_second


def point_d_derivatives(c, d, c_first, c_second):
    relative_c = d - c
    relative_b = d - B
    system = np.vstack((relative_c, relative_b))
    d_first = np.linalg.solve(system, np.array([relative_c @ c_first, 0.0]))
    d_second_rhs = np.array([
        relative_c @ c_second - (d_first - c_first) @ (d_first - c_first),
        -(d_first @ d_first),
    ])
    d_second = np.linalg.solve(system, d_second_rhs)
    return d_first, d_second


def point_positions(theta, f, e, d):
    c = 2 * e - f
    unit_cd = (d - c) / np.linalg.norm(d - c)
    h = c - OFFSET_U * unit_cd - OFFSET_V * rotate_90(unit_cd)
    return c, h


def length_error(f, e, c, d):
    return max(
        abs(float(np.linalg.norm(e - A)) - L_AE),
        abs(float(np.linalg.norm(e - f)) - L_FE),
        abs(float(np.linalg.norm(d - c)) - L_CD),
        abs(float(np.linalg.norm(d - B)) - L_DB),
    )


def calculate():
    rows = []
    e, d = initial_positions()
    theta = 0.0
    step = math.radians(ANGLE_STEP_DEG)
    n_steps = round(360.0 / ANGLE_STEP_DEG)
    max_error = 0.0

    for index in range(n_steps + 1):
        f = input_crank(theta)
        c, h = point_positions(theta, f, e, d)
        max_error = max(max_error, length_error(f, e, c, d))
        row = {"theta_deg": math.degrees(theta)}
        for label, point in (("f", f), ("e", e), ("c", c), ("d", d), ("h", h)):
            row[f"x_{label}_mm"], row[f"z_{label}_mm"] = map(float, point)
        rows.append(row)

        if index < n_steps:
            f1, f2 = input_crank_first(theta), input_crank_second(theta)
            e1, e2 = point_e_derivatives(f, e, f1, f2)
            c1, c2 = 2 * e1 - f1, 2 * e2 - f2
            d1, d2 = point_d_derivatives(c, d, c1, c2)
            e = e + e1 * step + 0.5 * e2 * step**2
            d = d + d1 * step + 0.5 * d2 * step**2
            theta += step

    return rows, max_error


def save_csv(rows):
    with CSV_PATH.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), delimiter=";")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: f"{value:.6f}" for key, value in row.items()})


def save_plot(rows):
    x = np.asarray([row["x_h_mm"] for row in rows])
    z = np.asarray([row["z_h_mm"] for row in rows])
    fig, ax = plt.subplots(figsize=(8.5, 5.0), dpi=180)
    ax.plot(x, z, color="#1769aa", linewidth=2.0, label="Траектория точки H")
    for angle in (0, 90, 180, 270):
        index = int(round(angle / ANGLE_STEP_DEG))
        ax.scatter(x[index], z[index], color="#e64b35", s=35, zorder=3)
        ax.annotate(f"{angle}°", (x[index], z[index]), xytext=(5, 6),
                    textcoords="offset points", fontsize=8)
    ax.set_xlabel("X, мм")
    ax.set_ylabel("Z, мм")
    ax.set_title("Траектория точки H: пошаговый расчёт по ускорениям")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(PLOT_PATH, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    trajectory, max_error = calculate()
    save_csv(trajectory)
    save_plot(trajectory)
    x = [row["x_h_mm"] for row in trajectory]
    z = [row["z_h_mm"] for row in trajectory]
    print(f"Положений: {len(trajectory)}; шаг: {ANGLE_STEP_DEG:g}°")
    for row in trajectory[::90]:
        print(f"theta={row['theta_deg']:3.0f}°: H=({row['x_h_mm']:.3f}; {row['z_h_mm']:.3f}) мм")
    print(f"X_H: {min(x):.3f}..{max(x):.3f} мм")
    print(f"Z_H: {min(z):.3f}..{max(z):.3f} мм")
    print(f"Максимальная невязка длин: {max_error:.6f} мм")
