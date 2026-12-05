#!/usr/bin/env python3
"""Calculate and annotate the one-side XZ silhouette from the CAD mesh.

Run from the project root after exporting projected triangles from FreeCAD:
    python3 calculate_projection_centroid_half.py

The selected 34 CAD objects are one representative of every pair whose XZ
projections coincide, plus unpaired central components. The resulting outline
is an area projection, not the 3D centre of mass.
"""

from __future__ import annotations

import csv
import os
from collections import defaultdict
from itertools import groupby
from pathlib import Path

import cv2
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-cache")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import BoundaryNorm, ListedColormap
from PIL import Image

from scripts.calculate_projection_centroid import spec_group


ROOT = Path(__file__).resolve().parent
TRIANGLES = ROOT / "crab_orig" / "00_Модель" / "Актуальная" / "projections_points.csv"
INPUT_IMAGE = ROOT / "crab_cprojection_input1.png"
XMIN, XMAX = -110.0, 90.0
ZMIN, ZMAX = -45.0, 45.0
CALC_SCALE = 40
VIEW_SCALE = 10

AREAS_CSV = ROOT / "crab_projection_component_areas_half.csv"
UNION_IMAGE = ROOT / "crab_projection_union_mask_half.png"
OVERLAP_IMAGE = ROOT / "crab_projection_overlap_map_half.png"
ANNOTATED_IMAGE = ROOT / "crab_cprojection_input1_annotated.png"

# Body and central components that have no opposite-side duplicate.
UNIQUE_OBJECTS = {"Body", "Body001", "Body002", "Body003", "Body004", "Body005"}

# Calibration of crab_cprojection_input1.png from the CAD joint coordinates
# A--G. Pixel coordinates are illustrative; all calculations use CAD XZ data.
PIXELS_PER_X_MM = 6.35476356
PIXEL_X0 = 696.06226493
PIXELS_PER_Z_MM = -6.37857792
PIXEL_Z0 = 356.91021175


def object_number(object_name: str) -> int:
    return int(object_name[4:]) if object_name.startswith("Body") and object_name != "Body" else 0


def keep_one_projected_side(object_name: str, label: str) -> bool:
    """Keep central singles and one representative of duplicated XZ parts."""
    number = object_number(object_name)
    return (
        object_name in UNIQUE_OBJECTS
        or "право" in label
        or 18 <= number <= 37  # right-side bushings; their names omit «право»
    )


def pixels_to_xy(points: np.ndarray, scale: int) -> np.ndarray:
    return np.rint(np.column_stack(
        ((points[:, 0] - XMIN) * scale,
         (ZMAX - points[:, 1]) * scale)
    )).astype(np.int32)


def calculate(scale: int, make_outputs: bool = False) -> dict:
    width = round((XMAX - XMIN) * scale) + 1
    height = round((ZMAX - ZMIN) * scale) + 1
    union = np.zeros((height, width), dtype=np.uint8)
    overlap_count = np.zeros((height, width), dtype=np.uint8)
    details = []
    group_area = defaultdict(float)
    group_count = defaultdict(int)
    group_moment_x = defaultdict(float)
    group_moment_z = defaultdict(float)
    visual_group_masks = {}
    visual_overlap_count = None
    if make_outputs:
        view_width = round((XMAX - XMIN) * VIEW_SCALE) + 1
        view_height = round((ZMAX - ZMIN) * VIEW_SCALE) + 1
        visual_overlap_count = np.zeros((view_height, view_width), dtype=np.uint8)

    total_area = 0.0
    total_moment_x = 0.0
    total_moment_z = 0.0

    with TRIANGLES.open(newline="", encoding="utf-8") as stream:
        rows = csv.reader(stream)
        next(rows)
        groups = groupby(rows, key=lambda row: (row[0], row[1]))
        for (object_name, label), triangles in groups:
            selected = keep_one_projected_side(object_name, label)
            if not selected:
                continue

            part = np.zeros((height, width), dtype=np.uint8)
            if make_outputs:
                part_view = np.zeros((view_height, view_width), dtype=np.uint8)
            triangle_count = 0
            for row in triangles:
                vertices = np.asarray([float(value) for value in row[2:]], dtype=np.float64).reshape(3, 2)
                cv2.fillConvexPoly(part, pixels_to_xy(vertices, scale), 255)
                if make_outputs:
                    cv2.fillConvexPoly(part_view, pixels_to_xy(vertices, VIEW_SCALE), 255)
                triangle_count += 1

            moments = cv2.moments(part, binaryImage=True)
            pixel_count = int(moments["m00"])
            area = pixel_count / scale**2
            x_centroid = XMIN + (moments["m10"] / moments["m00"] + 0.5) / scale
            z_centroid = ZMAX - (moments["m01"] / moments["m00"] + 0.5) / scale
            spec = spec_group(label)
            details.append((object_name, label, spec, area, x_centroid, z_centroid, triangle_count))
            group_area[spec] += area
            group_count[spec] += 1
            group_moment_x[spec] += area * x_centroid
            group_moment_z[spec] += area * z_centroid
            total_area += area
            total_moment_x += area * x_centroid
            total_moment_z += area * z_centroid
            cv2.bitwise_or(union, part, dst=union)
            overlap_count[part > 0] += 1

            if make_outputs:
                if spec not in visual_group_masks:
                    visual_group_masks[spec] = np.zeros_like(part_view)
                cv2.bitwise_or(visual_group_masks[spec], part_view, dst=visual_group_masks[spec])
                visual_overlap_count[part_view > 0] += 1

    union_moments = cv2.moments(union, binaryImage=True)
    union_area_mask = union_moments["m00"] / scale**2

    # At a pixel covered by m component masks, m-1 copies are excluded from
    # the union. Their weighted centroid gives the overlap correction directly.
    excess = np.maximum(overlap_count.astype(np.int16) - 1, 0).astype(np.uint8)
    excess_moments = cv2.moments(excess, binaryImage=False)
    overlap_area = excess_moments["m00"] / scale**2
    overlap_x = XMIN + (excess_moments["m10"] / excess_moments["m00"] + 0.5) / scale
    overlap_z = ZMAX - (excess_moments["m01"] / excess_moments["m00"] + 0.5) / scale

    union_area = total_area - overlap_area
    x_union = (total_moment_x - overlap_area * overlap_x) / union_area
    z_union = (total_moment_z - overlap_area * overlap_z) / union_area

    result = {
        "details": details,
        "group_area": group_area,
        "group_count": group_count,
        "group_moment_x": group_moment_x,
        "group_moment_z": group_moment_z,
        "total_area": total_area,
        "total_moment_x": total_moment_x,
        "total_moment_z": total_moment_z,
        "union_area": union_area,
        "union_area_mask": union_area_mask,
        "x_union": x_union,
        "z_union": z_union,
        "overlap_area": overlap_area,
        "overlap_x": overlap_x,
        "overlap_z": overlap_z,
    }

    if make_outputs:
        result["union"] = union
        result["overlap_count"] = overlap_count
        result["visual_group_masks"] = visual_group_masks
        result["visual_overlap_count"] = visual_overlap_count
        save_outputs(result, scale)
    return result


def cad_to_input_matrix(scale: int) -> np.ndarray:
    """Map a source mask pixel centre in CAD XZ to the input-image pixel."""
    return np.array([
        [PIXELS_PER_X_MM / scale, 0,
         PIXELS_PER_X_MM * (XMIN + 0.5 / scale) + PIXEL_X0],
        [0, -PIXELS_PER_Z_MM / scale,
         PIXELS_PER_Z_MM * (ZMAX - 0.5 / scale) + PIXEL_Z0],
    ], dtype=np.float32)


def save_outputs(result: dict, scale: int) -> None:
    with AREAS_CSV.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.writer(stream, delimiter=";")
        writer.writerow([
            "Обозначение детали", "CAD-объект", "Наименование", "Позиция", "Площадь проекции, мм²",
            "X центра площади, мм", "Z центра площади, мм", "Треугольников сетки",
        ])
        for index, row in enumerate(result["details"], start=1):
            writer.writerow([
                f"D_{index}", row[0], row[1], row[2], f"{row[3]:.6f}",
                f"{row[4]:.6f}", f"{row[5]:.6f}", row[6],
            ])
        writer.writerow([])
        writer.writerow([
            "Группа проекций A_i", "Число видимых компонентов n_i",
            "Суммарная площадь A_i, мм²", "X_i группы, мм", "Z_i группы, мм",
        ])
        for index, key in enumerate(sorted(result["group_area"]), start=1):
            area = result["group_area"][key]
            writer.writerow([
                f"A_{index}", key, result["group_count"][key], f"{area:.6f}",
                f"{result['group_moment_x'][key] / area:.6f}",
                f"{result['group_moment_z'][key] / area:.6f}",
            ])
    osave_union_image(result["union"], scale)
    osave_overlap_image(result["visual_overlap_count"])
    osave_annotated_image(result, scale)


def osave_union_image(union: np.ndarray, scale: int) -> None:
    fig, ax = plt.subplots(figsize=(12, 5.4), dpi=180)
    ax.imshow(
        np.flipud(union), extent=(XMIN, XMAX, ZMIN, ZMAX), origin="lower",
        cmap="Reds", vmin=0, vmax=255, interpolation="nearest", aspect="equal",
    )
    ax.set_xlabel("X, мм")
    ax.set_ylabel("Z, мм")
    ax.set_xticks(np.arange(XMIN, XMAX + 1, 10))
    ax.set_yticks(np.arange(ZMIN, ZMAX + 1, 10))
    ax.grid(color="0.5", alpha=0.35, linewidth=0.45)
    ax.axhline(0, color="0.2", linewidth=0.8)
    ax.axvline(0, color="0.2", linewidth=0.8)
    ax.set_title(f"Объединённая XZ-проекция одного комплекта, {scale} пикс/мм")
    fig.tight_layout()
    fig.savefig(UNION_IMAGE, bbox_inches="tight")
    plt.close(fig)


def osave_overlap_image(count: np.ndarray) -> None:
    classes = np.where(count == 0, 0, np.where(count == 1, 1, np.where(count == 2, 2, 3)))
    cmap = ListedColormap(["white", "#84c6e8", "#ffc857", "#e76f51"])
    norm = BoundaryNorm([-0.5, 0.5, 1.5, 2.5, 100], cmap.N)
    fig, ax = plt.subplots(figsize=(12, 5.4), dpi=180)
    ax.imshow(
        np.flipud(classes), extent=(XMIN, XMAX, ZMIN, ZMAX), origin="lower",
        cmap=cmap, norm=norm, interpolation="nearest", aspect="equal",
    )
    bar = fig.colorbar(ax.images[0], ax=ax, ticks=[0, 1, 2, 3], fraction=0.035, pad=0.02)
    bar.ax.set_yticklabels(["нет проекции", "1 деталь", "2 детали", "3 и более"])
    ax.set_xlabel("X, мм")
    ax.set_ylabel("Z, мм")
    ax.set_xticks(np.arange(XMIN, XMAX + 1, 10))
    ax.set_yticks(np.arange(ZMIN, ZMAX + 1, 10))
    ax.grid(color="0.35", alpha=0.25, linewidth=0.4)
    ax.set_title("Наложения проекций выбранных деталей")
    fig.tight_layout()
    fig.savefig(OVERLAP_IMAGE, bbox_inches="tight")
    plt.close(fig)


def osave_annotated_image(result: dict, scale: int) -> None:
    raw = np.asarray(Image.open(INPUT_IMAGE).convert("RGB"))
    height, width = raw.shape[:2]
    transform = cad_to_input_matrix(VIEW_SCALE)
    palette = plt.get_cmap("tab20").colors
    color_sum = np.zeros((height, width, 3), dtype=np.float32)
    color_count = np.zeros((height, width), dtype=np.uint8)
    keys = sorted(result["visual_group_masks"])

    for i, key in enumerate(keys):
        mask = cv2.warpAffine(
            result["visual_group_masks"][key], transform, (width, height),
            flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0,
        ) > 0
        color = np.asarray(palette[i][:3]) * 255
        color_sum[mask] += color
        color_count[mask] += 1

    has_area = color_count > 0
    average_color = np.zeros_like(color_sum)
    average_color[has_area] = color_sum[has_area] / color_count[has_area, None]
    composited = raw.astype(np.float32)
    composited[has_area] = 0.84 * composited[has_area] + 0.16 * average_color[has_area]
    composited = np.clip(composited, 0, 255).astype(np.uint8)

    side_margin = 270
    vertical_margin = 60
    full_width = width + 2 * side_margin
    full_height = height + 2 * vertical_margin
    figure_width = 6.5
    fig = plt.figure(figsize=(figure_width, figure_width * full_height / full_width), dpi=300)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.imshow(composited,
              extent=(side_margin, side_margin + width,
                      height + vertical_margin, vertical_margin),
              origin="upper", interpolation="nearest")
    ax.set_xlim(0, full_width)
    ax.set_ylim(full_height, 0)
    ax.set_aspect("equal")
    ax.set_axis_off()

    def xy_pixel(x: float, z: float) -> tuple[float, float]:
        return (side_margin + PIXELS_PER_X_MM * x + PIXEL_X0,
                vertical_margin + PIXELS_PER_Z_MM * z + PIXEL_Z0)

    def label_slots(labels: list[str], top: float = 110.0) -> np.ndarray:
        heights = [24 * (label.count("\n") + 1) + 4 for label in labels]
        gap = 4.0
        total = sum(heights) + gap * (len(heights) - 1)
        available = full_height - top - 18.0
        start = top + max(0.0, (available - total) / 2)
        slots = []
        current = start
        for item_height in heights:
            slots.append(current + item_height / 2)
            current += item_height + gap
        return np.asarray(slots)

    # Mark each selected CAD component's own projected-area centroid. Do not
    # use the grouped A_i centroid here: for groups of four legs that point can
    # lie in empty space between the separate components.
    key_number = {key: i for i, key in enumerate(keys, start=1)}
    center_clusters = defaultdict(list)
    for detail in result["details"]:
        object_name, label, key, area, x, z, triangle_count = detail
        center_clusters[(round(x, 3), round(z, 3))].append(
            (key_number[key], key, x, z)
        )

    # Coincident component centroids share one marker.
    for cluster in center_clusters.values():
        i, _, x, z = cluster[0]
        cx, cy = xy_pixel(x, z)
        color = palette[i - 1]
        ax.scatter([cx], [cy], marker="x", s=78, linewidths=3.4,
                   color="white", zorder=8)
        ax.scatter([cx], [cy], marker="x", s=55, linewidths=2.0,
                   color=color, zorder=9)

    # Label the 16 visible projection groups. Individual component centers
    # remain marked separately above and are listed in the component CSV.
    representative = {}
    for detail in result["details"]:
        representative.setdefault(detail[2], (detail[4], detail[5]))
    group_entries = [
        (index, key, xy_pixel(*representative[key]))
        for index, key in enumerate(keys, start=1)
    ]
    by_x = sorted(group_entries, key=lambda entry: entry[2][0])
    split = len(by_x) // 2
    callout_sets = ((by_x[:split], "left"), (by_x[split:], "right"))

    for entries, side in callout_sets:
        ordered = sorted(entries, key=lambda entry: entry[2][1])
        labels = [rf"$A_{{{index}}}$" for index, _, _ in ordered]
        slots = label_slots(labels)
        label_x = (side_margin * 0.5 if side == "left"
                   else side_margin + width + side_margin * 0.5)
        for slot_y, (index, key, (tx, ty)), label in zip(slots, ordered, labels):
            color = palette[index - 1]
            ax.annotate(
                label, xy=(tx, ty), xycoords="data",
                xytext=(label_x, slot_y), textcoords="data",
                ha="center", va="center", fontsize=7.2, color="black",
                bbox={"boxstyle": "round,pad=0.2", "facecolor": "white",
                      "alpha": 0.99, "edgecolor": color, "linewidth": 1.0},
                arrowprops={"arrowstyle": "-", "color": color, "lw": 0.65,
                            "alpha": 0.82, "shrinkA": 2, "shrinkB": 4},
                annotation_clip=False, zorder=10,
            )

    # Distinguish the centroid of the complete union from the individual
    # component-centroid crosses.
    total_x, total_y = xy_pixel(result["x_union"], result["z_union"])
    ax.scatter([total_x], [total_y], marker="*", s=210, color="white",
               linewidths=2.0, zorder=11)
    ax.scatter([total_x], [total_y], marker="*", s=145, color="#ffe044",
               edgecolors="black", linewidths=1.0, zorder=12)

    legend_x = full_width * 0.5
    ax.text(
        legend_x, vertical_margin * 0.5,
        "$\\times$ — центр детали     $A_i$ — группа проекций     "
        r"$\star\, A_{\mathrm{общ}}$ — общий центр",
        ha="center", va="center", fontsize=7.0,
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "white",
              "edgecolor": "0.3", "linewidth": 0.8},
        zorder=13,
    )

    fig.savefig(ANNOTATED_IMAGE, facecolor="white")
    plt.close(fig)


def print_result(result: dict, scale: int) -> None:
    print(f"Разрешение: {scale} пикс/мм; выбранных CAD-деталей: {len(result['details'])}")
    print(f"Сумма площадей деталей: {result['total_area']:.9f} мм²")
    print(f"Суммы A_i X_i, A_i Z_i: {result['total_moment_x']:.9f}, {result['total_moment_z']:.9f} мм³")
    print(f"Площадь объединённой проекции: {result['union_area']:.9f} мм²")
    print(f"Поправка на наложение: {result['overlap_area']:.9f} мм²")
    print(f"Центр поправки: ({result['overlap_x']:.9f}; {result['overlap_z']:.9f}) мм")
    print(f"Центр проекции: ({result['x_union']:.9f}; {result['z_union']:.9f}) мм")


if __name__ == "__main__":
    if not TRIANGLES.is_file():
        raise FileNotFoundError(f"Нет файла экспорта FreeCAD: {TRIANGLES}")
    if not INPUT_IMAGE.is_file():
        raise FileNotFoundError(f"Нет исходного рисунка: {INPUT_IMAGE}")
    print_result(calculate(20), 20)
    final = calculate(CALC_SCALE, make_outputs=True)
    print_result(final, CALC_SCALE)
    print(f"Таблица: {AREAS_CSV}")
    print(f"Аннотированная проекция: {ANNOTATED_IMAGE}")
    print(f"Карта наложений: {OVERLAP_IMAGE}")
