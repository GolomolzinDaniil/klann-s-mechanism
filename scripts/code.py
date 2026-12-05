import csv
import math
import re
from itertools import groupby
from pathlib import Path

import cv2
import numpy as np


# Координаты и длины звеньев в миллиметрах.
O = np.array([-27.0, 0.0])
A = np.array([-40.0, -12.0])
B = np.array([-27.0, 15.0])
R_OF = 5.0
L_AE = 20.6
L_FE = 20.0
L_CD = 19.2
L_DB = 30.0
a = 53.65
b = 17.93

# Начальные положения для выбора ветви, соответствующей CAD-сборке.
E_previous = np.array([-51.32, 5.18])
D_previous = np.array([-55.98, 22.76])


def intersection(p, rp, q, rq, previous):
    """Пересечение двух окружностей, ближайшее к предыдущему положению."""
    direction = q - p
    distance = np.linalg.norm(direction)
    unit = direction / distance
    along = (rp**2 - rq**2 + distance**2) / (2 * distance)
    height = math.sqrt(max(0.0, rp**2 - along**2))
    base = p + along * unit
    normal = np.array([-unit[1], unit[0]])
    candidates = (base + height * normal, base - height * normal)
    return min(candidates, key=lambda point: np.linalg.norm(point - previous))


X_H = []
Z_H = []

for angle_deg in range(361):
    theta = math.radians(angle_deg)

    # Положение кривошипной точки F; theta растёт по часовой стрелке.
    F = O + np.array([-R_OF * math.cos(theta), R_OF * math.sin(theta)])

    # Точки E и D находятся как пересечения окружностей звеньев.
    E = intersection(A, L_AE, F, L_FE, E_previous)
    C = 2 * E - F  # E — середина CF.
    D = intersection(C, L_CD, B, L_DB, D_previous)

    # Координаты точки H на продолжении звена CD.
    direction_CD = (D - C) / L_CD
    normal_CD = np.array([-direction_CD[1], direction_CD[0]])
    H = C - a * direction_CD - b * normal_CD

    X_H.append(H[0])
    Z_H.append(H[1])
    E_previous, D_previous = E, D

# Горизонтальный размах траектории за один оборот.
L_step = max(X_H) - min(X_H)





# CSV с треугольниками XZ-проекций, экспортированный из FreeCAD.
TRIANGLES_FILE = (
    Path(__file__).resolve().parent
    / "crab_orig"
    / "00_Модель"
    / "Актуальная"
    / "projections_points.csv"
)

X_MIN, X_MAX = -110.0, 90.0
Z_MIN, Z_MAX = -45.0, 45.0
PIXELS_PER_MM = 40
UNIQUE_OBJECTS = {"Body", "Body001", "Body002", "Body003", "Body004", "Body005"}


def keep_one_side(object_name, label):
    """Оставляет один комплект деталей, видимый в проекции XZ."""
    number = int(object_name[4:]) if object_name.startswith("Body") and object_name != "Body" else 0
    return (
        object_name in UNIQUE_OBJECTS
        or "право" in label
        or 18 <= number <= 37
    )


def group_name(label):
    """Связывает имя CAD-детали с группой из таблицы проекций."""
    fixed = {
        "половина 1": "Корпус, половина 1",
        "мотор": "Мотор",
        "шестерня мотора 1": "Шестерня мотора, ступень 1",
        "шестерня мотора 2": "Шестерня мотора, ступень 2",
        "штырь кручения": "Ось механизма",
        "батарейка": "Батарейка",
        "половина 2": "Корпус, половина 2",
    }
    if label in fixed:
        return fixed[label]
    if "крут шестерня" in label:
        return "Шестерня привода, типовая"
    if "шестерня " in label and ("право 1" in label or label == "шестерня лево"):
        return "Шестерня передачи, типовая"
    if "стенка право внешняя" in label or "стенка лево внешняя" in label:
        return "Стенка боковая наружная"
    match = re.search(r"[12]\.(1|2|3|4)", label)
    if "нога " in label and match:
        return f"Звено ноги тип 1.{match.group(1)}"
    if "стенка право внутреняя" in label or "стенка лево внутреняя" in label:
        return "Стенка боковая внутренняя"
    if "втулка ноги" in label and match:
        return f"Втулка ноги тип 1.{match.group(1)}"
    return label


def projection_pixels(vertices):
    """Преобразует координаты XZ в индексы пикселей расчётной сетки."""
    pixels = np.column_stack((
        (vertices[:, 0] - X_MIN) * PIXELS_PER_MM,
        (Z_MAX - vertices[:, 1]) * PIXELS_PER_MM,
    ))
    return np.rint(pixels).astype(np.int32)


def calculate_projection_center():
    """Рассчитывает площади проекций деталей и общий центр с учётом перекрытий."""
    width = round((X_MAX - X_MIN) * PIXELS_PER_MM) + 1
    height = round((Z_MAX - Z_MIN) * PIXELS_PER_MM) + 1
    overlap_count = np.zeros((height, width), dtype=np.uint8)
    components = []
    area_sum = 0.0
    moment_x_sum = 0.0
    moment_z_sum = 0.0

    with TRIANGLES_FILE.open(newline="", encoding="utf-8-sig") as source:
        rows = csv.reader(source)
        next(rows)
        for (object_name, label), triangles in groupby(rows, key=lambda row: (row[0], row[1])):
            if not keep_one_side(object_name, label):
                continue

            part = np.zeros((height, width), dtype=np.uint8)
            for row in triangles:
                vertices = np.asarray(row[2:], dtype=float).reshape(3, 2)
                cv2.fillConvexPoly(part, projection_pixels(vertices), 1)

            moments = cv2.moments(part, binaryImage=True)
            area = moments["m00"] / PIXELS_PER_MM**2
            x_center = X_MIN + (moments["m10"] / moments["m00"] + 0.5) / PIXELS_PER_MM
            z_center = Z_MAX - (moments["m01"] / moments["m00"] + 0.5) / PIXELS_PER_MM
            components.append((object_name, label, area, x_center, z_center))

            area_sum += area
            moment_x_sum += area * x_center
            moment_z_sum += area * z_center
            overlap_count[part > 0] += 1

    excess = np.maximum(overlap_count.astype(np.int16) - 1, 0).astype(np.uint8)
    overlap_moments = cv2.moments(excess, binaryImage=False)
    overlap_area = overlap_moments["m00"] / PIXELS_PER_MM**2
    overlap_x = X_MIN + (overlap_moments["m10"] / overlap_moments["m00"] + 0.5) / PIXELS_PER_MM
    overlap_z = Z_MAX - (overlap_moments["m01"] / overlap_moments["m00"] + 0.5) / PIXELS_PER_MM

    total_area = area_sum - overlap_area
    x_center = (moment_x_sum - overlap_area * overlap_x) / total_area
    z_center = (moment_z_sum - overlap_area * overlap_z) / total_area

    group_sums = {}
    for _, label, area, x, z in components:
        name = group_name(label)
        values = group_sums.setdefault(name, [0.0, 0, 0.0, 0.0])
        values[0] += area
        values[1] += 1
        values[2] += area * x
        values[3] += area * z
    groups = {
        name: {
            "A": area,
            "n": count,
            "X": moment_x / area,
            "Z": moment_z / area,
        }
        for name, (area, count, moment_x, moment_z) in group_sums.items()
    }
    return components, groups, total_area, x_center, z_center


projection_components, projection_groups, A_projection, X_projection, Z_projection = (
    calculate_projection_center()
)


