#!/usr/bin/env python3
"""Calculate component projection areas and the union silhouette centroid.

First open crab_orig/00_Модель/Актуальная/crab.FCStd in FreeCAD and run
export_projection_triangles.FCMacro. Then run this script from the project root:
    python3 calculate_projection_centroid.py

Requires NumPy, OpenCV, and Matplotlib. All areas are rasterized in the CAD
X-Z coordinate plane; the script reports the union silhouette, not the 3D COM.
"""

from __future__ import annotations

import csv
import os
import re
from collections import defaultdict
from itertools import groupby
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
TRIANGLES = ROOT / 'crab_orig' / '00_Модель' / 'Актуальная' / 'projections_points.csv'
MASK_IMAGE = ROOT / 'crab_projection_union_mask.png'
AREAS_CSV = ROOT / 'crab_projection_component_areas.csv'

# Bounds of the current CAD assembly, with a margin for the coordinate axes.
XMIN, XMAX = -110.0, 90.0
ZMIN, ZMAX = -45.0, 45.0
SCALES = (20, 40)


def spec_group(label: str) -> str:
    fixed = {
        'половина 1': '001 Корпус, половина 1',
        'мотор': '002 Мотор',
        'шестерня мотора 1': '003 Шестерня мотора, ступень 1',
        'шестерня мотора 2': '004 Шестерня мотора, ступень 2',
        'штырь кручения': '005 Ось механизма',
        'батарейка': '006 Батарейка',
        'половина 2': '007 Корпус, половина 2',
    }
    if label in fixed:
        return fixed[label]
    if 'крут шестерня' in label:
        return '008 Шестерня привода, типовая'
    if 'шестерня ' in label and ('право 1' in label or label == 'шестерня лево'):
        return '009 Шестерня передачи, типовая'
    if 'стенка право внешняя' in label or 'стенка лево внешняя' in label:
        return '010 Стенка боковая наружная'
    match = re.search(r'[12]\.(1|2|3|4)', label)
    if 'нога ' in label and match:
        position = 10 + int(match.group(1))
        return f'{position:03d} Звено ноги тип 1.{match.group(1)}'
    if 'стенка право внутреняя' in label or 'стенка лево внутреняя' in label:
        return '015 Стенка боковая внутренняя'
    if 'втулка ноги' in label and match:
        position = '016' if match.group(1) == '1' else '017'
        return f'{position} Втулка ноги тип 1.{match.group(1)}'
    raise ValueError(f'Unmapped CAD component: {label}')


def calculate(scale: int, save_outputs: bool = False):
    if not TRIANGLES.is_file():
        raise FileNotFoundError(
            f'{TRIANGLES} is missing. Run export_projection_triangles.FCMacro in FreeCAD first.'
        )

    width = round((XMAX - XMIN) * scale) + 1
    height = round((ZMAX - ZMIN) * scale) + 1
    union = np.zeros((height, width), dtype=np.uint8)
    details = []
    group_area = defaultdict(float)
    group_count = defaultdict(int)
    group_moment_x = defaultdict(float)
    group_moment_z = defaultdict(float)
    total_component_area = 0.0

    with TRIANGLES.open(newline='', encoding='utf-8') as stream:
        rows = csv.reader(stream)
        next(rows)
        groups = groupby(rows, key=lambda row: (row[0], row[1]))
        for (object_name, label), triangles in groups:
            part = np.zeros((height, width), dtype=np.uint8)
            triangle_count = 0
            for row in triangles:
                vertices = np.asarray([float(value) for value in row[2:]], dtype=np.float64).reshape(3, 2)
                points = np.column_stack(
                    ((vertices[:, 0] - XMIN) * scale,
                     (ZMAX - vertices[:, 1]) * scale)
                )
                polygon = np.rint(points).astype(np.int32)
                cv2.fillConvexPoly(part, polygon, 255)
                triangle_count += 1

            moments = cv2.moments(part, binaryImage=True)
            pixel_count = int(moments['m00'])
            area = pixel_count / scale**2
            x_centroid = XMIN + (moments['m10'] / moments['m00'] + 0.5) / scale
            z_centroid = ZMAX - (moments['m01'] / moments['m00'] + 0.5) / scale
            spec = spec_group(label)
            details.append((object_name, label, spec, area, x_centroid, z_centroid, triangle_count))
            group_area[spec] += area
            group_count[spec] += 1
            group_moment_x[spec] += area * x_centroid
            group_moment_z[spec] += area * z_centroid
            total_component_area += area
            cv2.bitwise_or(union, part, dst=union)

    moments = cv2.moments(union, binaryImage=True)
    area_union = moments['m00'] / scale**2
    x_union = XMIN + (moments['m10'] / moments['m00'] + 0.5) / scale
    z_union = ZMAX - (moments['m01'] / moments['m00'] + 0.5) / scale
    overlap_correction = total_component_area - area_union
    component_moment_x = sum(group_moment_x.values())
    component_moment_z = sum(group_moment_z.values())
    overlap_x = (component_moment_x - area_union * x_union) / overlap_correction
    overlap_z = (component_moment_z - area_union * z_union) / overlap_correction

    if save_outputs:
        with AREAS_CSV.open('w', newline='', encoding='utf-8-sig') as stream:
            writer = csv.writer(stream, delimiter=';')
            writer.writerow([
                'Объект CAD', 'Наименование', 'Позиция спецификации',
                'Площадь проекции, мм²', 'X центра площади, мм',
                'Z центра площади, мм', 'Треугольников сетки',
            ])
            for row in details:
                writer.writerow([
                    row[0], row[1], row[2], f'{row[3]:.3f}',
                    f'{row[4]:.3f}', f'{row[5]:.3f}', row[6],
                ])
            writer.writerow([])
            writer.writerow([
                'Позиция спецификации', 'Число экземпляров',
                'Сумма площадей проекций, мм²', 'X центра площади, мм',
                'Z центра площади, мм',
            ])
            for spec in sorted(group_area):
                writer.writerow([
                    spec, group_count[spec], f'{group_area[spec]:.3f}',
                    f'{group_moment_x[spec] / group_area[spec]:.3f}',
                    f'{group_moment_z[spec] / group_area[spec]:.3f}',
                ])

        os.environ.setdefault('MPLCONFIGDIR', '/tmp/matplotlib-cache')
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(12, 5.4), dpi=180)
        ax.imshow(
            np.flipud(union), extent=(XMIN, XMAX, ZMIN, ZMAX),
            origin='lower', cmap='Reds', vmin=0, vmax=255,
            interpolation='nearest', aspect='equal',
        )
        ax.set_xlabel('X, мм')
        ax.set_ylabel('Z, мм')
        ax.set_xticks(np.arange(XMIN, XMAX + 1, 10))
        ax.set_yticks(np.arange(ZMIN, ZMAX + 1, 10))
        ax.grid(color='0.5', alpha=0.35, linewidth=0.45)
        ax.axhline(0, color='0.2', linewidth=0.8)
        ax.axvline(0, color='0.2', linewidth=0.8)
        ax.set_title('Объединённая XZ-проекция CAD-сборки')
        fig.tight_layout()
        fig.savefig(MASK_IMAGE, bbox_inches='tight')
        plt.close(fig)

    print(f'Разрешение: {scale} пикс/мм; деталей CAD: {len(details)}')
    print(f'Сумма площадей проекций деталей: {total_component_area:.6f} мм²')
    print(f'Чистая поправка на наложение: {overlap_correction:.6f} мм²')
    print(f'Суммы A_n X_n, A_n Z_n: {component_moment_x:.6f}, {component_moment_z:.6f} мм³')
    print(f'Площадь объединённой проекции: {area_union:.6f} мм²; пикселей={int(moments["m00"])}')
    print(f'Центр поправки наложения: X={overlap_x:.6f} мм; Z={overlap_z:.6f} мм')
    print(f'Центроид объединённой проекции: X={x_union:.6f} мм; Z={z_union:.6f} мм')
    if save_outputs:
        print(f'Маска: {MASK_IMAGE}')
        print(f'Таблица площадей: {AREAS_CSV}')
    return total_component_area, area_union, x_union, z_union


if __name__ == '__main__':
    calculate(SCALES[0])
    calculate(SCALES[1], save_outputs=True)
