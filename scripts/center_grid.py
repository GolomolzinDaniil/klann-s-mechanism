#!/usr/bin/env python3
"""Calibrate the suspension photos to CAD XZ coordinates and plot the centers.

Run from this folder:
    python3 center_grid.py --preview   # quiet gray pixel grids
    python3 center_grid.py             # click CAD landmarks; make mm grids/results

Interactive mode asks for 4 or more stationary, non-collinear points visible
in each photo. For every point, enter its CAD X,Z coordinates in millimetres.
The white star is transferred from the user's earlier hand-marked photos; it
can be re-picked interactively if needed.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import cv2
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-cache")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent
RAW_X = ROOT / "center_x_raw.png"       # source view used to measure X
RAW_Z = ROOT / "center_z_raw.png"       # source view used to measure Z
OUT_X = ROOT / "center_x.png"
OUT_Z = ROOT / "center_z.png"
OUT_XZ = ROOT / "center_xz.png"
REPORT = ROOT / "center.md"
CALIBRATION_JSON = ROOT / "center_calibration.json"

# White-star positions transferred from the user's annotated thumbnails to
# these raw photos by matching the image features. Coordinates are (u, v) px.
CENTER_PIXEL = {
    "X": (434.7, 810.8),
    "Z": (504.6, 836.7),
}
# Existing result from the project. This is the geometric centroid of the CAD
# silhouette in XZ, not the physical center of mass of the 3D assembly.
REFERENCE_XZ = (-8.044, 1.931)
REFERENCE_LABEL = "центр площади CAD-проекции XZ"


def ru(value: float, digits: int = 3) -> str:
    """Format a decimal with a comma for Russian prose."""
    return f"{value:.{digits}f}".replace(".", ",")


def math_num(value: float, digits: int = 3) -> str:
    """Format a decimal with a comma for LaTeX math."""
    return f"{value:.{digits}f}".replace(".", "{,}")


def font(size: int):
    for candidate in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf",
    ):
        if Path(candidate).exists():
            return ImageFont.truetype(candidate, size)
    return ImageFont.load_default()


def draw_star(draw: ImageDraw.ImageDraw, x: float, y: float, radius: int = 18):
    points = []
    for i in range(10):
        angle = -np.pi / 2 + i * np.pi / 5
        r = radius if i % 2 == 0 else radius * 0.44
        points.append((x + r * np.cos(angle), y + r * np.sin(angle)))
    draw.polygon(points, fill=(255, 255, 255, 255), outline=(45, 45, 45, 255), width=2)


def pixel_preview(image_path: Path, output_path: Path, center, label: str):
    """Draw a low-contrast pixel grid and a white star before CAD calibration."""
    image = Image.open(image_path).convert("RGBA")
    w, h = image.size
    left, top = 54, 38
    canvas = Image.new("RGBA", (w + left + 8, h + top + 30), (250, 250, 250, 255))
    canvas.alpha_composite(image, (left, top))
    d = ImageDraw.Draw(canvas, "RGBA")
    tick_font = font(13)
    label_font = font(15)

    # Thin, neutral gray lines. Major divisions are every 200 image pixels.
    for u in range(0, w + 1, 100):
        major = u % 200 == 0
        x = left + u
        d.line((x, top, x, top + h), fill=(85, 85, 85, 38 if not major else 75), width=1)
        if major:
            t = str(u); box = d.textbbox((0, 0), t, font=tick_font)
            tw = box[2] - box[0]
            d.text((x - tw / 2, 8), t, font=tick_font, fill=(75, 75, 75, 210))
    for v in range(0, h + 1, 100):
        major = v % 200 == 0
        y = top + v
        d.line((left, y, left + w, y), fill=(85, 85, 85, 38 if not major else 75), width=1)
        if major:
            d.text((7, y - 8), str(v), font=tick_font, fill=(75, 75, 75, 210))

    d.text((left + 8, 20), "u, px →", font=label_font, fill=(75, 75, 75, 220))
    d.text((5, top + 5), "v↓", font=label_font, fill=(75, 75, 75, 220))
    u, v = center
    cx, cy = left + u, top + v
    draw_star(d, cx, cy)
    d.text((cx + 20, cy - 21), f"{label} ({u:.0f},{v:.0f}) px", font=label_font,
           fill=(55, 55, 55, 240), stroke_width=2, stroke_fill=(255, 255, 255, 220))
    d.text((left, top + h + 6), "Предварительная сетка: пиксели исходного фото",
           font=tick_font, fill=(85, 85, 85, 220))
    canvas.convert("RGB").save(output_path)


def nice_step(span: float, target_lines: int = 9) -> float:
    raw = max(span / target_lines, 1e-6)
    power = 10 ** np.floor(np.log10(raw))
    for factor in (1, 2, 5, 10):
        value = factor * power
        if value >= raw:
            return float(value)
    return float(10 * power)


def world_from_pixels(homography, pixels):
    pts = np.asarray(pixels, dtype=np.float32).reshape(-1, 1, 2)
    return cv2.perspectiveTransform(pts, homography).reshape(-1, 2)


def pixels_from_world(inverse_h, points):
    pts = np.asarray(points, dtype=np.float32).reshape(-1, 1, 2)
    return cv2.perspectiveTransform(pts, inverse_h).reshape(-1, 2)


def choose_clicks(image_path: Path, title: str, count: int):
    image = np.asarray(Image.open(image_path).convert("RGB"))
    fig, ax = plt.subplots(figsize=(9, 9))
    ax.imshow(image)
    ax.set_title(title)
    ax.axis("off")
    fig.tight_layout()
    print(title)
    print("Щёлкайте левой кнопкой в указанном порядке; завершите все точки.")
    clicks = plt.ginput(count, timeout=0, show_clicks=True)
    plt.close(fig)
    if len(clicks) != count:
        raise RuntimeError(f"Нужно выбрать {count} точек, выбрано {len(clicks)}.")
    return np.asarray(clicks, dtype=np.float32)


def ask_xz(label: str):
    while True:
        raw = input(f"CAD-координаты точки {label}, X Z в мм (например, -10.5 20): ").strip()
        try:
            values = [float(v.replace(",", ".")) for v in raw.split()]
            if len(values) == 2:
                return values
        except ValueError:
            pass
        print("Введите два числа через пробел: X Z.")


def calibrate_view(image_path: Path, axis_name: str):
    n = int(input(f"Сколько контрольных точек выбрать на фото {axis_name}? (не меньше 4): "))
    if n < 4:
        raise ValueError("Для перспективной калибровки нужны минимум 4 точки.")
    pixels = choose_clicks(
        image_path,
        f"Фото {axis_name}: выберите {n} неподвижных точек с известными координатами CAD",
        n,
    )
    world = []
    names = []
    for i in range(n):
        name = input(f"Название контрольной точки {i+1} (для отчёта): ").strip() or str(i + 1)
        names.append(name)
        world.append(ask_xz(name))
    world = np.asarray(world, dtype=np.float32)
    H, _ = cv2.findHomography(pixels, world, method=0)
    if H is None or abs(np.linalg.det(H)) < 1e-12:
        raise ValueError("Не удалось построить преобразование. Проверьте точки: нужны 4+ точки, не лежащие на одной прямой.")
    predicted = world_from_pixels(H, pixels)
    residuals = np.linalg.norm(predicted - world, axis=1)
    rms = float(np.sqrt(np.mean(residuals ** 2)))
    if rms > 2.0:
        print(f"Предупреждение: СКО калибровочных точек {rms:.2f} мм; проверьте соответствия.")
    center = np.asarray(CENTER_PIXEL[axis_name], dtype=np.float32)
    use_default = input(
        f"Оставить перенесённую звёздочку центра {axis_name} в {tuple(center.round(1))} px? [Y/n]: "
    ).strip().lower()
    if use_default in ("n", "no", "н", "нет"):
        center = choose_clicks(image_path, f"Фото {axis_name}: щёлкните измеренную точку центра", 1)[0]
    center_xz = world_from_pixels(H, [center])[0]
    return {
        "H": H,
        "pixel_landmarks": pixels,
        "world_landmarks": world,
        "landmark_names": names,
        "center_pixel": center,
        "center_xz": center_xz,
        "rms_mm": rms,
        "residuals_mm": residuals,
    }


def clip_segment(p1, p2, width, height):
    x1, y1 = map(float, p1); x2, y2 = map(float, p2)
    dx, dy = x2 - x1, y2 - y1
    lo, hi = 0.0, 1.0
    for p, q in ((-dx, x1), (dx, width - 1 - x1), (-dy, y1), (dy, height - 1 - y1)):
        if abs(p) < 1e-12:
            if q < 0: return None
        else:
            t = q / p
            if p < 0: lo = max(lo, t)
            else: hi = min(hi, t)
            if lo > hi: return None
    return ((int(round(x1 + lo * dx)), int(round(y1 + lo * dy))),
            (int(round(x1 + hi * dx)), int(round(y1 + hi * dy))))


def put_soft_label(image, text, position):
    x, y = position
    h, w = image.shape[:2]
    x = int(np.clip(x, 4, w - 50)); y = int(np.clip(y, 14, h - 4))
    font_face = cv2.FONT_HERSHEY_SIMPLEX
    scale, thickness = 0.42, 1
    (tw, th), baseline = cv2.getTextSize(text, font_face, scale, thickness)
    x2, y1 = min(w - 1, x + tw + 6), max(0, y - th - 4)
    patch = image.copy()
    cv2.rectangle(patch, (x - 3, y1), (x2, y + baseline + 2), (245, 245, 245), -1)
    cv2.addWeighted(patch, 0.68, image, 0.32, 0, dst=image)
    cv2.putText(image, text, (x, y), font_face, scale, (65, 65, 65), thickness, cv2.LINE_AA)


def calibrated_photo(image_path: Path, output_path: Path, result, axis_name: str):
    image = cv2.cvtColor(np.asarray(Image.open(image_path).convert("RGB")), cv2.COLOR_RGB2BGR)
    h, w = image.shape[:2]
    H = result["H"].astype(np.float64)
    Hinv = np.linalg.inv(H)
    corners_px = np.array([[0, 0], [w-1, 0], [w-1, h-1], [0, h-1]], dtype=np.float32)
    corners_xz = world_from_pixels(H, corners_px)
    xmin, zmin = corners_xz.min(axis=0)
    xmax, zmax = corners_xz.max(axis=0)
    sx, sz = nice_step(xmax-xmin), nice_step(zmax-zmin)
    overlay = image.copy()

    def draw_world_line(points, color, width=1):
        pix = pixels_from_world(Hinv, points)
        poly = np.rint(pix).astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(overlay, [poly], False, color, width, cv2.LINE_AA)

    xs = np.arange(np.ceil(xmin/sx)*sx, xmax + sx*0.1, sx)
    for x in xs:
        major = abs((x/sx) - round(x/sx)) % 2 < 1e-5
        draw_world_line(np.column_stack((np.full(160, x), np.linspace(zmin, zmax, 160))),
                        (95, 95, 95) if major else (145, 145, 145), 1)
    zs = np.arange(np.ceil(zmin/sz)*sz, zmax + sz*0.1, sz)
    for z in zs:
        major = abs((z/sz) - round(z/sz)) % 2 < 1e-5
        draw_world_line(np.column_stack((np.linspace(xmin, xmax, 160), np.full(160, z))),
                        (95, 95, 95) if major else (145, 145, 145), 1)
    # Coordinate axes are thin dark gray, not saturated colors.
    if xmin <= 0 <= xmax:
        draw_world_line([[0, zmin], [0, zmax]], (55, 55, 55), 2)
    if zmin <= 0 <= zmax:
        draw_world_line([[xmin, 0], [xmax, 0]], (55, 55, 55), 2)

    # Keep the grid subdued by blending it with the original photograph.
    image = cv2.addWeighted(overlay, 0.34, image, 0.66, 0)
    # Labels at clipped ends of the major grid lines, in low-contrast gray.
    for x in xs:
        if abs((x/sx) - round(x/sx)) % 2 > 1e-5: continue
        segment = clip_segment(*pixels_from_world(Hinv, [[x, zmin], [x, zmax]]), w, h)
        if segment:
            p = max(segment, key=lambda q: q[1])
            put_soft_label(image, f"X={x:g}", (p[0]+3, p[1]-3))
    for z in zs:
        if abs((z/sz) - round(z/sz)) % 2 > 1e-5: continue
        segment = clip_segment(*pixels_from_world(Hinv, [[xmin, z], [xmax, z]]), w, h)
        if segment:
            p = min(segment, key=lambda q: q[0])
            put_soft_label(image, f"Z={z:g}", (p[0]+3, p[1]-3))

    # White star, dark outline: visible on both the red mechanism and gray grid.
    u, v = result["center_pixel"]
    star = []
    for i in range(10):
        a = -np.pi/2 + i*np.pi/5
        r = 17 if i % 2 == 0 else 7.5
        star.append((int(round(u+r*np.cos(a))), int(round(v+r*np.sin(a)))))
    star = np.asarray(star, dtype=np.int32)
    cv2.fillPoly(image, [star], (255, 255, 255), cv2.LINE_AA)
    cv2.polylines(image, [star], True, (35, 35, 35), 2, cv2.LINE_AA)
    Xc, Zc = result["center_xz"]
    put_soft_label(image, f"C_{axis_name}: X={Xc:.2f}, Z={Zc:.2f} mm", (int(u)+22, int(v)-18))
    cv2.imwrite(str(output_path), image)


def coordinate_plot(output_path: Path, x_exp: float, z_exp: float, reference=REFERENCE_XZ):
    fig, ax = plt.subplots(figsize=(7.5, 6.2), dpi=160)
    ax.set_facecolor("white")
    span = max(abs(x_exp-reference[0]), abs(z_exp-reference[1]), 10.0) + 8
    ax.set_xlim(min(x_exp, reference[0])-span*0.5, max(x_exp, reference[0])+span*0.5)
    ax.set_ylim(min(z_exp, reference[1])-span*0.5, max(z_exp, reference[1])+span*0.5)
    ax.set_aspect("equal", adjustable="box")
    ax.grid(True, color="#999999", alpha=0.35, linewidth=0.6)
    ax.axhline(0, color="#555555", linewidth=0.8)
    ax.axvline(0, color="#555555", linewidth=0.8)
    ax.plot(*reference, marker="x", color="#666666", markersize=9,
            markeredgewidth=1.5, label="Центр площади CAD-проекции")
    ax.plot(x_exp, z_exp, marker="*", markersize=19, markerfacecolor="white",
            markeredgecolor="#222222", markeredgewidth=1.1, linestyle="none",
            label="Экспериментальный центр")
    ax.set_xlabel("X, мм", color="#555555")
    ax.set_ylabel("Z, мм", color="#555555")
    ax.tick_params(colors="#666666", labelsize=9)
    ax.legend(frameon=True, facecolor="white", edgecolor="#cccccc", fontsize=8)
    ax.set_title("Центр в плоскости XZ", color="#444444", fontsize=12)
    fig.tight_layout()
    fig.savefig(output_path, facecolor="white")
    plt.close(fig)


def write_report(x_result=None, z_result=None, x_exp=None, z_exp=None, deltas=None):
    lines = [
        "# Эмпирическое определение центра по подвешиванию",
        "",
        "Сетка на фотографиях строится по контрольным точкам, соответствующим неподвижным элементам механизма с известными координатами CAD. Контрольные точки выбираются вручную в `center_grid.py`; белая звезда показывает центр, отмеченный на исходных фотографиях.",
        "",
        "- [center_x_raw.png](center_x_raw.png) — исходное фото для координаты X.",
        "- [center_z_raw.png](center_z_raw.png) — исходное фото для координаты Z.",
        "- [center_x.png](center_x.png), [center_z.png](center_z.png) — фото с сеткой и белой звездой. До интерактивной калибровки сетка дана в пикселях; после запуска — в миллиметрах.",
        "- [center_xz.png](center_xz.png) — координатная диаграмма; после запуска скрипта на ней будет экспериментальная точка.",
        "",
        "Положения звёзд перенесены с прежних размеченных кадров на исходники сопоставлением изображения: для фото X — примерно $(u,v)=(435,811)$ px, для фото Z — $(u,v)=(505,837)$ px. При запуске можно подтвердить их или выбрать заново.",
        "",
        "## Принятый расчётный ориентир",
        "",
        f"В проекте вычислен геометрический центр площади CAD-проекции: $X_C={math_num(REFERENCE_XZ[0])}$ мм, $Z_C={math_num(REFERENCE_XZ[1])}$ мм. Он не является центром масс 3D-сборки. Поэтому скрипт называет разность с ним геометрическим расхождением, а не физической погрешностью определения центра тяжести.",
        "",
    ]
    if x_result and z_result:
        Xp, Zp = x_result["center_xz"]
        Xq, Zq = z_result["center_xz"]
        lines += [
            "## Калибровка по фото",
            "",
            f"СКО контрольных точек на фото X: {ru(x_result['rms_mm'])} мм; на фото Z: {ru(z_result['rms_mm'])} мм.",
            f"Отметка белой звезды с фото X преобразована в $X={math_num(Xp)}$ мм, $Z={math_num(Zp)}$ мм. Отметка с фото Z преобразована в $X={math_num(Xq)}$ мм, $Z={math_num(Zq)}$ мм.",
            "",
            "Для объединённой оценки взята координата X с фото `center_x` и координата Z с фото `center_z`:",
            "",
            f"$X_{{\\text{{эксп}}}}={math_num(x_exp)}$ мм, $Z_{{\\text{{эксп}}}}={math_num(z_exp)}$ мм.",
            "",
        ]
    if deltas:
        dx, dz, total = deltas
        lines += [
            "## Отклонения от центра площади CAD-проекции",
            "",
            f"$\\Delta X=X_{{\\text{{эксп}}}}-X_C={math_num(x_exp)}-({math_num(REFERENCE_XZ[0])})={math_num(dx)}$ мм.",
            f"$\\Delta Z=Z_{{\\text{{эксп}}}}-Z_C={math_num(z_exp)}-{math_num(REFERENCE_XZ[1])}={math_num(dz)}$ мм.",
            f"$\\Delta=\\sqrt{{(\\Delta X)^2+(\\Delta Z)^2}}={math_num(total)}$ мм.",
            "",
            "Это расхождение между физическим опытом и центром площади проекции. Оно не является погрешностью одного и того же физического центра; для такой погрешности нужен расчёт центра масс 3D-сборки.",
            "",
        ]
    else:
        lines += [
            "## Формулы отклонения",
            "",
            "$\\Delta X=X_{\\text{эксп}}-X_C,\\qquad \\Delta Z=Z_{\\text{эксп}}-Z_C,\\qquad \\Delta=\\sqrt{(\\Delta X)^2+(\\Delta Z)^2}.$",
            "",
            "Численные отклонения появятся после запуска `python3 center_grid.py` и ввода калибровочных точек. Для физической погрешности сравнивать нужно с CAD-центром масс 3D-сборки, а не с центром площади проекции.",
            "",
        ]
    lines += [
        "## Что важно при выборе контрольных точек",
        "",
        "Выбирайте не менее четырёх хорошо различимых неподвижных точек, не лежащих на одной прямой, и вводите их координаты именно в порядке кликов. Для оценки качества калибровки лучше выбрать 6–8 точек: при четырёх преобразование проходит точно через них. Точки должны лежать примерно в одной плоскости и быть видны в CAD. Не используйте подвижные шарниры, если их положение на фото отличается от CAD-положения.",
        "",
        "Положение перенесённой белой звезды можно заменить повторным щелчком при запуске. Точность маркировки звезды и перспективные искажения остаются источниками экспериментальной неопределённости.",
    ]
    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")


def make_preview():
    if not RAW_X.exists() or not RAW_Z.exists():
        raise FileNotFoundError("Нужны center_x_raw.png и center_z_raw.png рядом со скриптом.")
    pixel_preview(RAW_X, OUT_X, CENTER_PIXEL["X"], "C_X")
    pixel_preview(RAW_Z, OUT_Z, CENTER_PIXEL["Z"], "C_Z")
    # This preview marks the known CAD projection-area centroid; interactive
    # mode replaces it with the measured XZ point plus the reference marker.
    fig, ax = plt.subplots(figsize=(7.5, 6.2), dpi=160)
    ax.set_facecolor("white")
    ax.set_xlim(-40, 25); ax.set_ylim(-25, 30); ax.set_aspect("equal", adjustable="box")
    ax.set_xticks(np.arange(-40, 26, 5)); ax.set_yticks(np.arange(-25, 31, 5))
    ax.grid(True, color="#999999", alpha=0.35, linewidth=0.6)
    ax.axhline(0, color="#555555", linewidth=0.8); ax.axvline(0, color="#555555", linewidth=0.8)
    ax.plot(*REFERENCE_XZ, marker="*", markersize=19, markerfacecolor="white",
            markeredgecolor="#222222", markeredgewidth=1.1, linestyle="none",
            label="CAD: центр площади проекции")
    ax.set_xlabel("X, мм", color="#555555"); ax.set_ylabel("Z, мм", color="#555555")
    ax.tick_params(colors="#666666", labelsize=8)
    ax.set_title("Предварительный ориентир; экспериментальная точка появится после калибровки",
                 color="#555555", fontsize=10)
    ax.legend(frameon=True, edgecolor="#cccccc", fontsize=8)
    fig.tight_layout(); fig.savefig(OUT_XZ, facecolor="white"); plt.close(fig)
    write_report()
    print("Созданы предварительные файлы с серой пиксельной сеткой. Для сетки в миллиметрах запустите скрипт без --preview.")


def interactive_run():
    if not RAW_X.exists() or not RAW_Z.exists():
        raise FileNotFoundError("Нужны center_x_raw.png и center_z_raw.png рядом со скриптом.")
    print("Для калибровки используйте неподвижные детали в одной плоскости, координаты которых известны в CAD.")
    print("Минимум — 4 точки; лучше выбрать 6–8, чтобы проверить остаток калибровки.")
    x_result = calibrate_view(RAW_X, "X")
    z_result = calibrate_view(RAW_Z, "Z")
    # Each orientation contributes the coordinate named for that view.
    X_exp = float(x_result["center_xz"][0])
    Z_exp = float(z_result["center_xz"][1])
    dx = X_exp - REFERENCE_XZ[0]
    dz = Z_exp - REFERENCE_XZ[1]
    total = float(np.hypot(dx, dz))
    calibrated_photo(RAW_X, OUT_X, x_result, "X")
    calibrated_photo(RAW_Z, OUT_Z, z_result, "Z")
    coordinate_plot(OUT_XZ, X_exp, Z_exp)
    write_report(x_result, z_result, X_exp, Z_exp, (dx, dz, total))
    payload = {
        "reference": {"X_mm": REFERENCE_XZ[0], "Z_mm": REFERENCE_XZ[1], "kind": REFERENCE_LABEL},
        "center_X_photo": {
            "pixel": x_result["center_pixel"].tolist(),
            "X_mm": float(x_result["center_xz"][0]), "Z_mm": float(x_result["center_xz"][1]),
            "rms_mm": x_result["rms_mm"], "homography_pixel_to_XZ": x_result["H"].tolist(),
            "landmarks": [
                {"name": name, "pixel": px.tolist(), "X_mm": float(xz[0]), "Z_mm": float(xz[1])}
                for name, px, xz in zip(x_result["landmark_names"], x_result["pixel_landmarks"], x_result["world_landmarks"])
            ],
        },
        "center_Z_photo": {
            "pixel": z_result["center_pixel"].tolist(),
            "X_mm": float(z_result["center_xz"][0]), "Z_mm": float(z_result["center_xz"][1]),
            "rms_mm": z_result["rms_mm"], "homography_pixel_to_XZ": z_result["H"].tolist(),
            "landmarks": [
                {"name": name, "pixel": px.tolist(), "X_mm": float(xz[0]), "Z_mm": float(xz[1])}
                for name, px, xz in zip(z_result["landmark_names"], z_result["pixel_landmarks"], z_result["world_landmarks"])
            ],
        },
        "combined": {"X_mm": X_exp, "Z_mm": Z_exp, "delta_X_mm": dx, "delta_Z_mm": dz, "delta_total_mm": total},
    }
    CALIBRATION_JSON.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Экспериментальная оценка: X={X_exp:.3f} мм, Z={Z_exp:.3f} мм")
    print(f"Расхождение с центром площади проекции: ΔX={dx:.3f} мм, ΔZ={dz:.3f} мм, Δ={total:.3f} мм")
    print("Это не физическая погрешность центра тяжести: CAD-ориентир является центром площади 2D-проекции.")
    print(f"Обновлены {OUT_X.name}, {OUT_Z.name}, {OUT_XZ.name}, {REPORT.name} и {CALIBRATION_JSON.name}.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preview", action="store_true", help="создать серые пиксельные сетки без калибровки в мм")
    args = parser.parse_args()
    if args.preview:
        make_preview()
    else:
        interactive_run()


if __name__ == "__main__":
    main()
