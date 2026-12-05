#!/usr/bin/env python3
"""Calibrate an image from CAD points A-G and find the dashed-line intersection.

Usage:
    python3 center_from_points.py center_xz_raw.png

In the first window click A, B, C, D, E, F, G in that order. In the second,
click two points on the nearly vertical dashed line, then two points on the
other dashed line. The script maps the pixel intersection to CAD X,Z in mm.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

ORDER = ("A", "B", "C", "D", "E", "F", "G")
HERE = Path(__file__).resolve().parent
DEFAULT_POINTS = HERE / "crab_projection_points.csv"
AREA_CENTROID = (-8.044, 1.931)  # CAD 2D projection area centroid, not 3D COM


def read_reference_points(csv_path: Path) -> np.ndarray:
    coords = {}
    with csv_path.open(newline="", encoding="utf-8-sig") as stream:
        rows = csv.DictReader(stream, delimiter=";")
        for row in rows:
            name = row.get("Точка", "").strip()
            if name in ORDER:
                x = float(row["X, мм"].replace(",", "."))
                z = float(row["Z, мм"].replace(",", "."))
                coords[name] = (x, z)
    missing = [name for name in ORDER if name not in coords]
    if missing:
        raise ValueError(f"В {csv_path} нет точек: {', '.join(missing)}")
    return np.asarray([coords[name] for name in ORDER], dtype=np.float32)


def click_points(image: np.ndarray, count: int, title: str, labels: list[str]) -> np.ndarray:
    fig, ax = plt.subplots(figsize=(9, 10))
    ax.imshow(image)
    ax.set_title(title, fontsize=11)
    ax.axis("off")
    fig.tight_layout()
    print(title)
    result = plt.ginput(count, timeout=0, show_clicks=True)
    plt.close(fig)
    if len(result) != count:
        raise RuntimeError(f"Ожидалось {count} щелчков, получено {len(result)}.")
    return np.asarray(result, dtype=np.float32)


def intersect_lines(line1: np.ndarray, line2: np.ndarray) -> np.ndarray:
    def homogeneous_line(points):
        p1 = np.array([points[0, 0], points[0, 1], 1.0])
        p2 = np.array([points[1, 0], points[1, 1], 1.0])
        return np.cross(p1, p2)

    p = np.cross(homogeneous_line(line1), homogeneous_line(line2))
    if abs(p[2]) < 1e-10:
        raise ValueError("Выбранные пунктирные прямые параллельны или почти параллельны.")
    return (p[:2] / p[2]).astype(np.float32)


def map_pixels_to_xz(homography: np.ndarray, pixels: np.ndarray) -> np.ndarray:
    points = np.asarray(pixels, dtype=np.float32).reshape(-1, 1, 2)
    return cv2.perspectiveTransform(points, homography).reshape(-1, 2)


def map_xz_to_pixels(inverse: np.ndarray, points: np.ndarray) -> np.ndarray:
    points = np.asarray(points, dtype=np.float32).reshape(-1, 1, 2)
    return cv2.perspectiveTransform(points, inverse).reshape(-1, 2)


def draw_grid(ax, homography: np.ndarray, image_shape):
    h, w = image_shape[:2]
    corners_px = np.asarray([[0, 0], [w-1, 0], [w-1, h-1], [0, h-1]], dtype=np.float32)
    corners_xz = map_pixels_to_xz(homography, corners_px)
    xmin, zmin = corners_xz.min(axis=0)
    xmax, zmax = corners_xz.max(axis=0)
    inverse = np.linalg.inv(homography)

    def nice_step(span):
        raw = max(span / 10, 1e-6)
        power = 10 ** np.floor(np.log10(raw))
        for factor in (1, 2, 5, 10):
            if factor * power >= raw:
                return factor * power
        return 10 * power

    sx, sz = nice_step(xmax - xmin), nice_step(zmax - zmin)
    for x in np.arange(np.ceil(xmin/sx)*sx, xmax + sx*0.1, sx):
        z = np.linspace(zmin, zmax, 160)
        pix = map_xz_to_pixels(inverse, np.column_stack((np.full_like(z, x), z)))
        ax.plot(pix[:, 0], pix[:, 1], color="#666666", alpha=0.35, linewidth=0.7)
        if abs(x / sx - round(x / sx)) % 2 < 1e-5:
            valid = pix[(pix[:, 0] >= 0) & (pix[:, 0] < w) & (pix[:, 1] >= 0) & (pix[:, 1] < h)]
            if len(valid):
                q = valid[np.argmax(valid[:, 1])]
                ax.text(q[0]+3, q[1]-3, f"{x:g}", color="#555555", fontsize=7,
                        bbox=dict(facecolor="white", alpha=0.55, edgecolor="none", pad=1))
    for z in np.arange(np.ceil(zmin/sz)*sz, zmax + sz*0.1, sz):
        x = np.linspace(xmin, xmax, 160)
        pix = map_xz_to_pixels(inverse, np.column_stack((x, np.full_like(x, z))))
        ax.plot(pix[:, 0], pix[:, 1], color="#666666", alpha=0.35, linewidth=0.7)
        if abs(z / sz - round(z / sz)) % 2 < 1e-5:
            valid = pix[(pix[:, 0] >= 0) & (pix[:, 0] < w) & (pix[:, 1] >= 0) & (pix[:, 1] < h)]
            if len(valid):
                q = valid[np.argmin(valid[:, 0])]
                ax.text(q[0]+3, q[1]-3, f"{z:g}", color="#555555", fontsize=7,
                        bbox=dict(facecolor="white", alpha=0.55, edgecolor="none", pad=1))
    if xmin <= 0 <= xmax:
        z = np.linspace(zmin, zmax, 160)
        pix = map_xz_to_pixels(inverse, np.column_stack((np.zeros_like(z), z)))
        ax.plot(pix[:, 0], pix[:, 1], color="#444444", alpha=0.65, linewidth=1.0)
    if zmin <= 0 <= zmax:
        x = np.linspace(xmin, xmax, 160)
        pix = map_xz_to_pixels(inverse, np.column_stack((x, np.zeros_like(x))))
        ax.plot(pix[:, 0], pix[:, 1], color="#444444", alpha=0.65, linewidth=1.0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path, help="изображение для калибровки")
    parser.add_argument("--points", type=Path, default=DEFAULT_POINTS,
                        help="CSV с CAD-координатами A-G (по умолчанию crab_projection_points.csv)")
    parser.add_argument("--output", type=Path, default=None,
                        help="путь для размеченного изображения")
    args = parser.parse_args()
    if not args.image.exists():
        raise FileNotFoundError(args.image)

    image = np.asarray(Image.open(args.image).convert("RGB"))
    world = read_reference_points(args.points)
    print("Координаты точек в CSV, порядок щелчков:")
    for name, (x, z) in zip(ORDER, world):
        print(f"  {name}: X={x:.2f} мм, Z={z:.2f} мм")

    control_px = click_points(
        image, len(ORDER),
        "Щёлкните центры A, B, C, D, E, F, G в этом порядке",
        list(ORDER),
    )
    line_points = click_points(
        image, 4,
        "Щёлкните 2 точки на почти вертикальной пунктирной линии, затем 2 на наклонной",
        ["V1", "V2", "D1", "D2"],
    )
    center_px = intersect_lines(line_points[:2], line_points[2:])

    H, _ = cv2.findHomography(control_px, world, method=0)
    if H is None or abs(np.linalg.det(H)) < 1e-12:
        raise ValueError("Калибровка не построилась: проверьте, что точки A-G выбраны и не лежат на одной прямой.")
    fitted = map_pixels_to_xz(H, control_px)
    residuals = np.linalg.norm(fitted - world, axis=1)
    rms = float(np.sqrt(np.mean(residuals ** 2)))
    center_xz = map_pixels_to_xz(H, [center_px])[0]
    dx = float(center_xz[0] - AREA_CENTROID[0])
    dz = float(center_xz[1] - AREA_CENTROID[1])
    total = float(np.hypot(dx, dz))

    output = args.output or args.image.with_name(args.image.stem + "_calibrated.png")
    fig, ax = plt.subplots(figsize=(9, 10), dpi=150)
    ax.imshow(image)
    draw_grid(ax, H, image.shape)
    ax.scatter(control_px[:, 0], control_px[:, 1], s=25, facecolor="#dddddd",
               edgecolor="#333333", linewidth=0.8, zorder=5)
    for name, (u, v) in zip(ORDER, control_px):
        ax.text(u+5, v-5, name, color="#333333", fontsize=8,
                bbox=dict(facecolor="white", alpha=0.65, edgecolor="none", pad=1), zorder=6)
    for pair in (line_points[:2], line_points[2:]):
        ax.plot(pair[:, 0], pair[:, 1], color="#666666", linewidth=1.2, linestyle="--", zorder=7)
    ax.scatter([center_px[0]], [center_px[1]], marker="*", s=260, facecolor="white",
               edgecolor="#222222", linewidth=1.2, zorder=10)
    ax.text(center_px[0]+10, center_px[1]-10,
            f"C=({center_xz[0]:.2f}, {center_xz[1]:.2f}) mm",
            color="#222222", fontsize=9,
            bbox=dict(facecolor="white", alpha=0.8, edgecolor="#777777", pad=2), zorder=11)
    ax.set_xlim(0, image.shape[1]); ax.set_ylim(image.shape[0], 0); ax.axis("off")
    fig.tight_layout(pad=0)
    fig.savefig(output, bbox_inches="tight", pad_inches=0)
    plt.close(fig)

    result = {
        "image": str(args.image),
        "control_order": list(ORDER),
        "control_pixels": control_px.tolist(),
        "control_XZ_mm": world.tolist(),
        "calibration_rms_mm": rms,
        "intersection_pixel_uv": center_px.tolist(),
        "intersection_XZ_mm": center_xz.tolist(),
        "difference_from_CAD_projection_area_center_mm": {
            "delta_X": dx, "delta_Z": dz, "total": total,
        },
        "note": "Difference is against 2D CAD projected-area centroid, not 3D physical center of mass.",
        "homography_pixel_to_XZ": H.tolist(),
    }
    json_path = output.with_suffix(".json")
    json_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"Пересечение линий: пиксели u={center_px[0]:.1f}, v={center_px[1]:.1f}")
    print(f"Координаты центра: X={center_xz[0]:.2f} мм, Z={center_xz[1]:.2f} мм")
    print(f"СКО калибровочных точек: {rms:.2f} мм")
    print(f"Разница с центром площади CAD-проекции: ΔX={dx:.2f} мм, ΔZ={dz:.2f} мм, Δ={total:.2f} мм")
    print("Это геометрическое расхождение, не ошибка между двумя физическими центрами тяжести.")
    print(f"Сохранены: {output} и {json_path}")


if __name__ == "__main__":
    main()
