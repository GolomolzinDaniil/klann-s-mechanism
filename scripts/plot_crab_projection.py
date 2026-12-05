#!/usr/bin/env python3
"""Наложить CAD-координаты одной ноги на растровую проекцию краба.

Запуск:
    python plot_crab_projection.py путь/к/проекции.png

Скрипт откроет изображение и по очереди попросит щёлкнуть центры шарниров
A, B, C, D, E, F, G на одной и той же ноге. Координаты шарниров берутся из
crab_orig/04_Кинематика/Кинематические_параметры.csv (значения перенесены сюда).

Результат:
    crab_projection_calibrated.png — исходная проекция с сеткой, точками и звеньями;
    crab_projection_points.csv — координаты шарниров в миллиметрах.
"""

from pathlib import Path
import csv
import sys

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image


HERE = Path(__file__).resolve().parent
DEFAULT_IMAGE = HERE / "crab_projection_input.png"

# CAD-проекция сбоку: координаты центров шарниров (X, Z), мм.
POINTS = {
    "A": (-40.00, -12.00),
    "B": (-27.00,  15.00),
    "C": (-70.64,  10.35),
    "D": (-55.98,  22.76),
    "E": (-51.32,   5.18),
    "F": (-32.00,   0.00),
    "G": (-10.00,   0.00),
}

# Межосевые соединения одной ноги; FG — центры шестерён.
LINKS = [
    ("A", "B", "AB = 30,0 мм (рама)"),
    ("A", "E", "AE = 20,6 мм"),
    ("C", "E", "CE = 20,0 мм"),
    ("E", "F", "EF = 20,0 мм"),
    ("C", "D", "CD = 19,2 мм"),
    ("D", "B", "DB = 30,0 мм"),
    ("F", "G", "FG = 22,0 мм (оси шестерён)"),
]


def get_anchor_pixels(image):
    """Интерактивно собрать пиксельные координаты центров A-G."""
    fig, ax = plt.subplots(figsize=(13, 7))
    ax.imshow(image)
    ax.set_axis_off()
    pixels = {}

    for name in POINTS:
        ax.set_title(
            f"Щёлкните центр шарнира {name} на одной выбранной ноге "
            "(координаты CAD: {POINTS[name]} мм)"
        )
        fig.canvas.draw_idle()
        click = plt.ginput(1, timeout=0)
        if not click:
            plt.close(fig)
            raise RuntimeError("Калибровка прервана: не получен щелчок.")
        px, py = click[0]
        pixels[name] = (px, py)
        ax.plot(px, py, "ro", markersize=5)
        ax.annotate(name, (px, py), xytext=(5, 5), textcoords="offset points",
                    color="red", weight="bold")
        fig.canvas.draw_idle()

    plt.close(fig)
    return pixels


def fit_pixel_to_model(pixels):
    """Подобрать X = sx*u + tx, Z = sz*v + tz методом наименьших квадратов."""
    u = np.array([pixels[k][0] for k in POINTS], dtype=float)
    v = np.array([pixels[k][1] for k in POINTS], dtype=float)
    x = np.array([POINTS[k][0] for k in POINTS], dtype=float)
    z = np.array([POINTS[k][1] for k in POINTS], dtype=float)

    sx, tx = np.polyfit(u, x, 1)
    sz, tz = np.polyfit(v, z, 1)
    x_fit = sx * u + tx
    z_fit = sz * v + tz
    residual = np.sqrt((x_fit - x) ** 2 + (z_fit - z) ** 2)
    rms = float(np.sqrt(np.mean(residual**2)))
    return sx, tx, sz, tz, rms, residual


def main():
    image_path = Path(sys.argv[1]).expanduser() if len(sys.argv) > 1 else DEFAULT_IMAGE
    if not image_path.is_file():
        raise FileNotFoundError(
            f"Не найден файл изображения: {image_path}\n"
            "Сохраните приложенную проекцию как crab_projection_input.png "
            "рядом со скриптом или передайте путь аргументом."
        )

    image = np.asarray(Image.open(image_path).convert("RGB"))
    height, width = image.shape[:2]

    print("Калибровка выполняется по центрам шарниров одной и той же ноги.")
    print("Нажмите Esc в окне изображения, чтобы прервать выбор.")
    pixels = get_anchor_pixels(image)
    sx, tx, sz, tz, rms, residual = fit_pixel_to_model(pixels)

    mm_per_pixel_x = 1.0 / abs(sx)
    mm_per_pixel_z = 1.0 / abs(sz)
    scale_difference = abs(mm_per_pixel_x - mm_per_pixel_z) / (
        (mm_per_pixel_x + mm_per_pixel_z) / 2
    )
    print(f"Масштаб X: {mm_per_pixel_x:.4f} мм/пиксель")
    print(f"Масштаб Z: {mm_per_pixel_z:.4f} мм/пиксель")
    print(f"СКО калибровки по точкам A-G: {rms:.3f} мм")
    if scale_difference > 0.03:
        print(
            "ПРЕДУПРЕЖДЕНИЕ: масштабы X и Z различаются более чем на 3 %. "
            "Проверьте выбор точек или используйте ортогональный CAD-чертёж."
        )

    # Координаты границ растра в миллиметрах.
    x_left, x_right = tx, sx * (width - 1) + tx
    z_top, z_bottom = tz, sz * (height - 1) + tz
    extent = (x_left, x_right, z_bottom, z_top)

    fig, ax = plt.subplots(figsize=(12, 8))
    ax.imshow(image, extent=extent, origin="upper", interpolation="nearest")

    for p1, p2, label in LINKS:
        x1, z1 = POINTS[p1]
        x2, z2 = POINTS[p2]
        style = "--" if (p1, p2) == ("F", "G") else "-"
        ax.plot([x1, x2], [z1, z2], color="cyan", linewidth=1.5,
                linestyle=style, alpha=0.9)
        ax.text((x1 + x2) / 2, (z1 + z2) / 2, label, color="navy",
                fontsize=7, bbox={"facecolor": "white", "alpha": 0.75,
                                  "edgecolor": "none", "pad": 1})

    for name, (x, z) in POINTS.items():
        ax.scatter(x, z, s=35, c="red", edgecolors="white", linewidths=0.7,
                   zorder=5)
        ax.annotate(name, (x, z), xytext=(5, 5), textcoords="offset points",
                    color="red", weight="bold", zorder=6)

    ax.axhline(0, color="black", linewidth=0.8)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel("X, мм")
    ax.set_ylabel("Z, мм")
    ax.set_title(
        "Проекция краба, откалиброванная по CAD-координатам осей A-G\n"
        f"СКО калибровки = {rms:.2f} мм"
    )
    ax.set_aspect("equal", adjustable="box")
    ax.grid(True, color="gray", alpha=0.25)
    fig.tight_layout()

    output_image = HERE / "crab_projection_calibrated.png"
    fig.savefig(output_image, dpi=220, bbox_inches="tight")
    plt.close(fig)

    output_csv = HERE / "crab_projection_points.csv"
    with output_csv.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f, delimiter=";")
        writer.writerow(["Точка", "X, мм", "Z, мм", "Остаток калибровки, мм"])
        for name, error in zip(POINTS, residual):
            x, z = POINTS[name]
            writer.writerow([name, f"{x:.2f}", f"{z:.2f}", f"{error:.3f}"])

    print(f"Сохранено изображение: {output_image}")
    print(f"Сохранена таблица координат: {output_csv}")
    print(
        "Оси и звенья имеют размеры в миллиметрах. Для расчёта центра масс "
        "проекцией отдельно задайте массы или допущение об однородной плоской детали."
    )


if __name__ == "__main__":
    main()
