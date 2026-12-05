"""Интерактивная схема движения механизма Кланна в проекции XZ.

Запуск: python3 emu.py
Требуются numpy и matplotlib.
"""

import math

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, Polygon
from matplotlib.widgets import Button, Slider, TextBox


# Геометрия из числовой подстановки пункта 3 (все размеры в миллиметрах).
O = np.array([-27.0, 0.0])
A = np.array([-40.0, -12.0])
B = np.array([-27.0, 15.0])
L_OF = 5.0
L_AE = 20.6
L_FE = 20.0
L_CD = 19.2
L_BD = 30.0
H_A = 53.65
H_B = 17.93
REDUCTION = 15.0
DURATION_S = 60.0

# Эти значения нужны только для демонстрации интерфейса.
DEMO_RPM = 300.0
DEMO_PHASE_DEG = 45.0
DEMO_SPACING_MM = 32.0
DEMO_SUPPORT_COUNT = 4


def circle_intersections(center_1, radius_1, center_2, radius_2):
    """Возвращает две точки пересечения окружностей или сообщает о невозможности."""
    delta = center_2 - center_1
    distance = float(np.linalg.norm(delta))
    if distance == 0.0 or distance > radius_1 + radius_2 or distance < abs(radius_1 - radius_2):
        raise ValueError("Заданные звенья не образуют замкнутый контур.")

    along = (radius_1**2 - radius_2**2 + distance**2) / (2.0 * distance)
    height_sq = radius_1**2 - along**2
    height = math.sqrt(max(height_sq, 0.0))
    unit = delta / distance
    base = center_1 + along * unit
    perpendicular = np.array([-unit[1], unit[0]])
    return base + height * perpendicular, base - height * perpendicular


def cad_branch(center_1, radius_1, center_2, radius_2):
    """Берёт ветвь пересечения с тем же знаком, что у исходной CAD-сборки."""
    positive, negative = circle_intersections(center_1, radius_1, center_2, radius_2)
    direction = center_2 - center_1
    side_positive = direction[0] * (positive - center_1)[1] - direction[1] * (positive - center_1)[0]
    side_negative = direction[0] * (negative - center_1)[1] - direction[1] * (negative - center_1)[0]
    return positive if side_positive >= side_negative else negative


def position(theta):
    """Координаты шарниров и точки H при угле кривошипа theta, в мм."""
    # В исходном положении OF направлен влево; theta растёт по часовой стрелке.
    F = O + np.array([-L_OF * math.cos(theta), L_OF * math.sin(theta)])
    E = cad_branch(A, L_AE, F, L_FE)
    C = 2.0 * E - F  # E — середина CF, CE = EF.
    D = cad_branch(C, L_CD, B, L_BD)

    direction_cd = (D - C) / L_CD
    H = C + np.array(
        [-H_A * direction_cd[0] + H_B * direction_cd[1],
         -H_A * direction_cd[1] - H_B * direction_cd[0]]
    )
    return {"O": O, "A": A, "B": B, "F": F, "E": E, "C": C, "D": D, "H": H}


def cycle_points(sample_count=721):
    angles = np.linspace(0.0, 2.0 * math.pi, sample_count)
    return angles, [position(float(angle)) for angle in angles]


ANGLES, CYCLE = cycle_points()
H_PATH = np.array([pose["H"] for pose in CYCLE])
STEP_LENGTH_MM = float(np.max(H_PATH[:, 0]) - np.min(H_PATH[:, 0]))
GROUND_Z_MM = float(np.min(H_PATH[:, 1]))


def fmt(value, digits=1):
    return f"{value:.{digits}f}".replace(".", ",")


plt.rcParams["font.family"] = "DejaVu Sans"
fig = plt.figure(figsize=(14, 8))
fig.canvas.manager.set_window_title("Эмуляция механизма Кланна, проекция XZ")
ax = fig.add_axes([0.055, 0.39, 0.61, 0.55])
ax_distance = fig.add_axes([0.72, 0.53, 0.24, 0.39])
ax_distance.set_title("Теоретическое перемещение")
ax_distance.set_xlabel("Время, с")
ax_distance.set_ylabel("Путь корпуса, мм")
ax_distance.set_xlim(0.0, DURATION_S)
ax_distance.grid(True, alpha=0.3)

rpm_slider_ax = fig.add_axes([0.12, 0.31, 0.52, 0.025])
time_slider_ax = fig.add_axes([0.12, 0.26, 0.52, 0.025])
phase_slider_ax = fig.add_axes([0.12, 0.21, 0.52, 0.025])
spacing_slider_ax = fig.add_axes([0.12, 0.16, 0.52, 0.025])
support_slider_ax = fig.add_axes([0.12, 0.11, 0.52, 0.025])
rpm_slider = Slider(rpm_slider_ax, "nдв, об/мин", 0.0, 1000.0, valinit=DEMO_RPM, valstep=1.0)
time_slider = Slider(time_slider_ax, "t, с", 0.0, DURATION_S, valinit=0.0, valstep=0.1)
phase_slider = Slider(phase_slider_ax, "Шаг фазы, °", 0.0, 180.0, valinit=DEMO_PHASE_DEG, valstep=5.0)
spacing_slider = Slider(spacing_slider_ax, "Разнос, мм", 20.0, 60.0, valinit=DEMO_SPACING_MM, valstep=1.0)
support_slider = Slider(support_slider_ax, "Ножек в опоре", 0, 8, valinit=DEMO_SUPPORT_COUNT, valstep=1)

ax_measure = fig.add_axes([0.72, 0.39, 0.24, 0.055])
measure_box = TextBox(ax_measure, "Sизм за 60 с, мм", initial="")

ax_mode_button = fig.add_axes([0.72, 0.29, 0.105, 0.055])
ax_walk_button = fig.add_axes([0.72, 0.34, 0.24, 0.045])
ax_play_button = fig.add_axes([0.835, 0.29, 0.06, 0.055])
ax_reset_button = fig.add_axes([0.905, 0.29, 0.055, 0.055])
mode_button = Button(ax_mode_button, "1 ножка")
walk_button = Button(ax_walk_button, "Режим ходьбы")
play_button = Button(ax_play_button, "Пуск")
reset_button = Button(ax_reset_button, "Сброс")

status = fig.text(0.72, 0.17, "", va="top", fontsize=10)
contact_status = fig.text(0.72, 0.245, "", va="top", fontsize=9, color="#286b45")
note = fig.text(
    0.72, 0.055,
    "Зелёные H и линии: опорная группа.\n"
    "Зелёные круги: точки опоры на земле.\n"
    "Крест H может не совпадать с кругом.",
    va="bottom", fontsize=9, color="dimgray",
)

colors = ["#1769aa", "#d95f02", "#2a8f55", "#8e5ea2"]
leg_artists = []
for index in range(8):
    color = colors[index % len(colors)]
    (path_line,) = ax.plot([], [], "--", color=color, alpha=0.45, linewidth=1.4)
    moving_links = []
    for _ in range(7):
        (link,) = ax.plot([], [], color=color, linewidth=2.0)
        moving_links.append(link)
    (fixed_link,) = ax.plot([], [], color="#555555", linewidth=2.3)
    joint_markers = ax.scatter([], [], s=23, color=color, zorder=5)
    h_marker = ax.scatter([], [], s=85, marker="x", linewidths=2.8, color=color, zorder=7)
    support_marker = ax.scatter([], [], s=170, marker="o", facecolors="#00a85a",
                                edgecolors="#064d2c", linewidths=1.0, zorder=10)
    h_label = ax.text(0.0, 0.0, "", color=color, fontsize=10, weight="bold")
    (ground_drop,) = ax.plot([], [], ":", color=color, linewidth=1.2, alpha=0.8)
    leg_artists.append({
        "path": path_line, "links": moving_links, "fixed": fixed_link,
        "joints": joint_markers, "h": h_marker, "support_point": support_marker,
        "label": h_label,
        "drop": ground_drop,
    })

body_rails = {}
for anchor_name, anchor in (("A", A), ("O", O), ("B", B)):
    body_rails[anchor_name], = ax.plot([], [], "--", color="#777777", linewidth=1.0, alpha=0.7)
body_label = ax.text(0.0, 0.0, "", fontsize=8, color="#555555")
(ground_line,) = ax.plot([], [], color="#555555", linewidth=2.0, zorder=1)
ground_text = ax.text(0.0, 0.0, "", fontsize=9, color="#444444", va="bottom")
(direction_arrow,) = ax.plot([], [], color="#555555", linewidth=1.1)
direction_text = ax.text(0.0, 0.0, "+X", fontsize=9, color="#444444")

# Отдельный режим походки использует те же точки и звенья, что и расчётная модель.
walk_body = Polygon([[0.0, 0.0]], closed=True, facecolor="#d7e0e7",
                    edgecolor="#263746", linewidth=2.2, zorder=4)
ax.add_patch(walk_body)
walk_body_side = Polygon([[0.0, 0.0]], closed=True, facecolor="#9eafbc",
                         edgecolor="#263746", linewidth=1.6, zorder=3)
ax.add_patch(walk_body_side)
walk_nose = Polygon([[0.0, 0.0]], closed=True, facecolor="#bccbd5",
                    edgecolor="#34495e", linewidth=1.4, zorder=5)
ax.add_patch(walk_nose)
walk_body_label = ax.text(0.0, 0.0, "", ha="center", va="center",
                          fontsize=8, weight="bold", color="#34495e", zorder=6)
walk_gears = []
for gear_radius in (4.8, 3.6, 4.8):
    gear = Circle((0.0, 0.0), gear_radius, facecolor="#738695",
                  edgecolor="#263746", linewidth=1.2, zorder=6)
    ax.add_patch(gear)
    gear_hole = Circle((0.0, 0.0), 1.25, facecolor="#263746",
                       edgecolor="#d9e1e7", linewidth=0.7, zorder=7)
    ax.add_patch(gear_hole)
    walk_gears.append((gear, gear_hole))
(walk_ground,) = ax.plot([], [], color="#333333", linewidth=2.3, zorder=2)
walk_ground_ticks = []
for _ in range(13):
    tick_line, = ax.plot([], [], color="#73808a", linewidth=1.0, zorder=2)
    walk_ground_ticks.append(tick_line)
walk_ground_text = ax.text(0.0, 0.0, "земля", va="bottom", color="#444444", fontsize=9)
walk_direction = ax.annotate("", xy=(0.0, 0.0), xytext=(0.0, 0.0),
                             arrowprops={"arrowstyle": "->", "color": "#333333"},
                             color="#333333", fontsize=9)
WALK_LINKS = [("O", "F"), ("A", "E"), ("F", "E"), ("E", "C"),
              ("C", "D"), ("B", "D"), ("C", "H")]
WALK_LEGS = []
leg_stations = [(22.0, 1.0), (8.0, 1.0), (-8.0, -1.0), (-22.0, -1.0)]
for side in (1.0, -1.0):
    for side_leg_index, (station, orientation) in enumerate(leg_stations):
        WALK_LEGS.append({"side": side, "station": station,
                          "orientation": orientation,
                          "phase": side_leg_index / 4.0 + (0.125 if side < 0 else 0.0)})
walk_leg_artists = []
for leg_index in range(8):
    link_artists = []
    for link_index, _segment in enumerate(WALK_LINKS):
        width = 10.0 if link_index == len(WALK_LINKS) - 1 else 7.2
        (outline,) = ax.plot([], [], color="#263746", linewidth=width,
                             solid_capstyle="round", zorder=6)
        (plate,) = ax.plot([], [], color="#d9e1e7", linewidth=width - 2.8,
                           solid_capstyle="round", zorder=7)
        link_artists.append((outline, plate))
    joints = ax.scatter([], [], s=105, facecolors="#c9d3da", edgecolors="#263746",
                        linewidths=1.5, zorder=8)
    joint_holes = ax.scatter([], [], s=19, color="#263746", zorder=9)
    foot_pad, = ax.plot([], [], color="#263746", linewidth=12.0,
                        solid_capstyle="round", zorder=9)
    foot_inset, = ax.plot([], [], color="#d3dce2", linewidth=7.0,
                          solid_capstyle="round", zorder=10)
    foot = ax.scatter([], [], s=52, marker="o", edgecolors="#263746",
                      linewidths=1.3, zorder=11)
    walk_leg_artists.append({
        "links": link_artists, "joints": joints, "joint_holes": joint_holes,
        "foot_pad": foot_pad, "foot_inset": foot_inset, "foot": foot,
    })
(distance_line,) = ax_distance.plot([], [], color="#1769aa", linewidth=2.0, label="Теоретически")
(distance_cursor,) = ax_distance.plot([], [], "o", color="#16834a", markersize=7,
                                      label="Текущее положение")
(measured_point,) = ax_distance.plot([], [], "o", color="#d62728", markersize=6, label="Измерено за 60 с")
distance_note = ax_distance.text(0.02, 0.97, "", transform=ax_distance.transAxes, va="top", fontsize=9)
ax_distance.legend(loc="lower right", fontsize=8)

mode = 8
walk_mode = False
walk_view = 4
playing = False
sim_time = 0.0
timer = fig.canvas.new_timer(interval=60)


def module_offsets():
    if mode == 1:
        return [0.0]
    spacing = float(spacing_slider.val)
    return [(index - 3.5) * spacing for index in range(8)]


def update_kinematic_scene():
    """Рисует прежнюю кинематическую модель механизма без изменения её логики."""
    for artist in walk_leg_artists:
        for outline, plate in artist["links"]:
            outline.set_visible(False)
            plate.set_visible(False)
        artist["joints"].set_visible(False)
        artist["joint_holes"].set_visible(False)
        artist["foot_pad"].set_visible(False)
        artist["foot_inset"].set_visible(False)
        artist["foot"].set_visible(False)
    walk_body.set_visible(False)
    walk_body_side.set_visible(False)
    walk_nose.set_visible(False)
    walk_body_label.set_visible(False)
    for gear, gear_hole in walk_gears:
        gear.set_visible(False)
        gear_hole.set_visible(False)
    walk_ground.set_visible(False)
    for tick_line in walk_ground_ticks:
        tick_line.set_visible(False)
    walk_ground_text.set_visible(False)
    walk_direction.set_visible(False)

    offsets = module_offsets()
    phase_step = math.radians(float(phase_slider.val))
    rpm = float(rpm_slider.val)
    t = float(time_slider.val)
    cycles = rpm * t / (60.0 * REDUCTION)
    base_angle = 2.0 * math.pi * cycles
    support_count = int(support_slider.val)
    leg_phase_turns = [
        ((base_angle + index * phase_step) / (2.0 * math.pi)) % 1.0
        for index in range(8)
    ]
    support_indices = set(
        sorted(range(8), key=lambda index: leg_phase_turns[index])[:support_count]
    )

    mechanism_x = np.array([
        pose[name][0]
        for pose in CYCLE
        for name in ("A", "B", "O", "F", "E", "C", "D", "H")
    ])
    left = float(np.min(mechanism_x) + min(offsets))
    right = float(np.max(mechanism_x) + max(offsets))
    ground_line.set_data([left - 8.0, right + 8.0], [GROUND_Z_MM, GROUND_Z_MM])
    ground_text.set_position((left - 7.0, GROUND_Z_MM + 1.2))
    ground_text.set_text("условная поверхность опоры")
    direction_arrow.set_data([left + 8.0, left + 24.0], [GROUND_Z_MM - 2.0, GROUND_Z_MM - 2.0])
    direction_text.set_position((left + 25.0, GROUND_Z_MM - 3.3))

    for anchor_name, anchor in (("A", A), ("O", O), ("B", B)):
        rail = body_rails[anchor_name]
        rail.set_visible(mode == 8)
        rail.set_data(
            [anchor[0] + min(offsets), anchor[0] + max(offsets)],
            [anchor[1], anchor[1]],
        )
    body_label.set_visible(mode == 8)
    body_label.set_position((left + 1.0, B[1] + 2.0))
    # body_label.set_text("линии опор корпуса (схема)")

    for index, artist in enumerate(leg_artists):
        visible = index < len(offsets)
        for key in ("path", "fixed", "h", "support_point", "label", "drop"):
            artist[key].set_visible(visible)
        artist["joints"].set_visible(visible)
        for link in artist["links"]:
            link.set_visible(visible)
        if not visible:
            continue

        offset = offsets[index]
        phase = index * phase_step if mode == 8 else 0.0
        path = H_PATH + np.array([offset, 0.0])
        artist["path"].set_data(path[:, 0], path[:, 1])

        pose = position(base_angle + phase)
        p = {name: point + np.array([offset, 0.0]) for name, point in pose.items()}
        dynamic_segments = [("O", "F"), ("A", "E"), ("F", "E"), ("E", "C"),
                            ("C", "D"), ("B", "D"), ("C", "H")]
        for line, (first, second) in zip(artist["links"], dynamic_segments):
            line.set_data([p[first][0], p[second][0]], [p[first][1], p[second][1]])

        fixed_x = [p["A"][0], p["B"][0], p["O"][0], p["A"][0]]
        fixed_z = [p["A"][1], p["B"][1], p["O"][1], p["A"][1]]
        artist["fixed"].set_data(fixed_x, fixed_z)
        names = ["O", "A", "B", "F", "E", "C", "D"]
        joint_xy = np.array([p[name] for name in names])
        artist["joints"].set_offsets(joint_xy)
        artist["h"].set_offsets([p["H"]])
        in_support_phase = index in support_indices
        contact_color = "#198754" if in_support_phase else colors[index % len(colors)]
        artist["h"].set_color(contact_color)
        artist["label"].set_color(contact_color)
        artist["drop"].set_color("#00a85a" if in_support_phase else "#888888")
        artist["drop"].set_linestyle("-" if in_support_phase else ":")
        artist["drop"].set_linewidth(3.0 if in_support_phase else 1.0)
        artist["drop"].set_alpha(0.95 if in_support_phase else 0.35)
        if in_support_phase:
            artist["support_point"].set_offsets([[p["H"][0], GROUND_Z_MM]])
        else:
            artist["support_point"].set_offsets(np.empty((0, 2)))
        label = "H" if mode == 1 else f"H{index + 1}"
        artist["label"].set_position((p["H"][0] + 1.5, p["H"][1] + 1.5))
        artist["label"].set_text(label)
        artist["drop"].set_data([p["H"][0], p["H"][0]], [p["H"][1], GROUND_Z_MM])

    ax.set_xlim(left - 10.0, right + 10.0)
    visible_poses = CYCLE
    z_values = [point[name][1] for point in visible_poses for name in ("A", "B", "O", "F", "E", "C", "D")]
    ax.set_ylim(min(GROUND_Z_MM - 7.0, min(z_values) - 5.0), max(z_values) + 7.0)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("X, мм")
    ax.set_ylabel("Z, мм")
    mode_title = "8 ножек" if mode == 8 else "1 ножка"
    ax.set_title(f"Движение механизма Кланна в проекции XZ — {mode_title}")
    ax.grid(True, alpha=0.25)

    if mode == 8:
        supporting_names = ", ".join(f"H{index + 1}" for index in sorted(support_indices))
        if not supporting_names:
            supporting_names = "нет"
        contact_status.set_text(
            f"Условная опора: {support_count}/8 ножек\n{supporting_names}"
        )
    else:
        leg_state = "опорная фаза" if 0 in support_indices else "перенос"
        contact_status.set_text(
            f"Режим 1 ножки; опора задана для {support_count}/8\nH1: {leg_state}"
        )

def update_walk_scene():
    """Рисует движущийся корпус с копиями реального шарнирного контура Klann."""
    for artist in leg_artists:
        for key in ("path", "fixed", "h", "support_point", "label", "drop", "joints"):
            artist[key].set_visible(False)
        for link in artist["links"]:
            link.set_visible(False)
    for rail in body_rails.values():
        rail.set_visible(False)
    body_label.set_visible(False)
    ground_line.set_visible(False)
    ground_text.set_visible(False)
    direction_arrow.set_visible(False)
    direction_text.set_visible(False)

    t = float(time_slider.val)
    rpm = float(rpm_slider.val)
    cycles = rpm * t / (60.0 * REDUCTION)
    body_x = cycles * STEP_LENGTH_MM
    support_count = int(support_slider.val)
    duty = support_count / 8.0
    view_is_iso = walk_view == 8
    visible_indices = list(range(8)) if view_is_iso else list(range(4))
    stance_start = 0.30 - duty / 2.0

    def project_point(point, leg):
        if not view_is_iso:
            return np.array([
                leg["station"] + leg["orientation"] * (point[0] + 10.0),
                point[1] - GROUND_Z_MM,
            ])
        local_x = point[0] + 10.0
        fore_aft = leg["orientation"] * local_x * 0.62
        lateral = leg["side"] * abs(local_x) * 0.82
        world_x = leg["station"] + fore_aft
        return np.array([world_x + 0.42 * lateral,
                         point[1] - GROUND_Z_MM + 0.25 * lateral])

    def project_body_point(x, y, z):
        return np.array([x + 0.42 * y, z - GROUND_Z_MM + 0.25 * y])

    walk_body.set_visible(True)
    walk_body_side.set_visible(view_is_iso)
    walk_nose.set_visible(True)
    walk_body_label.set_visible(True)
    walk_body_label.set_text("КОРПУС")
    for gear, gear_hole in walk_gears:
        gear.set_visible(True)
        gear_hole.set_visible(True)
    if view_is_iso:
        top_face = [project_body_point(x, y, 20.0) for x, y in
                    ((-42.0, -22.0), (42.0, -22.0), (42.0, 22.0), (-42.0, 22.0))]
        side_face = [project_body_point(x, y, z) for x, y, z in
                     ((-42.0, 22.0, -16.0), (42.0, 22.0, -16.0),
                      (42.0, 22.0, 20.0), (-42.0, 22.0, 20.0))]
        walk_body.set_xy(top_face)
        walk_body_side.set_xy(side_face)
        walk_nose.set_xy([project_body_point(x, y, 23.0) for x, y in
                          ((-18.0, -12.0), (18.0, -12.0),
                           (18.0, 12.0), (-18.0, 12.0))])
        body_label_xy = project_body_point(0.0, 0.0, 22.0)
        walk_body_label.set_position(body_label_xy)
        for gear_index, (gear, gear_hole) in enumerate(walk_gears):
            gx = (-12.0, 0.0, 12.0)[gear_index]
            gear_xy = project_body_point(gx, 0.0, 20.7)
            gear.center = gear_xy
            gear_hole.center = gear_xy
        walk_ground.set_data([-150.0, 150.0], [0.0, 0.0])
        walk_ground_text.set_visible(False)
        walk_direction.xy = (110.0, -7.0)
        walk_direction.set_position((74.0, -7.0))
        walk_direction.set_text("вперёд")
        walk_direction.set_visible(True)
        ax.set_ylabel("")
        ax.set_title("Походка механизма Кланна — общий аксонометрический вид, 8 ног")
    else:
        body_outline = [(-44.0, -15.0), (-38.0, 13.0), (-26.0, 23.0),
                        (25.0, 23.0), (41.0, 13.0), (44.0, -15.0),
                        (31.0, -21.0), (-31.0, -21.0)]
        walk_body.set_xy([(x, z - GROUND_Z_MM) for x, z in body_outline])
        walk_nose.set_xy([(x, z - GROUND_Z_MM) for x, z in
                          ((-19.0, 14.0), (-16.0, 22.0),
                           (22.0, 22.0), (25.0, 14.0))])
        walk_body_label.set_position((0.0, 20.0 - GROUND_Z_MM))
        walk_body_side.set_visible(False)
        for gear_index, (gear, gear_hole) in enumerate(walk_gears):
            gear_xy = ((-12.0, 0.0, 12.0)[gear_index], 2.0 - GROUND_Z_MM)
            gear.center = gear_xy
            gear_hole.center = gear_xy
        walk_ground.set_data([-130.0, 130.0], [0.0, 0.0])
        walk_ground_text.set_visible(True)
        walk_ground_text.set_position((-112.0, 1.3))
        walk_ground_text.set_text("земля")
        walk_direction.xy = (105.0, -7.0)
        walk_direction.set_position((70.0, -7.0))
        walk_direction.set_text("+X")
        walk_direction.set_visible(True)
        ax.set_ylabel("Z, мм")
        ax.set_title("Походка механизма Кланна — проекция XZ, 4 ноги")

    for index, artist in enumerate(walk_leg_artists):
        visible = index in visible_indices
        for outline, plate in artist["links"]:
            outline.set_visible(visible)
            plate.set_visible(visible)
        artist["joints"].set_visible(visible)
        artist["joint_holes"].set_visible(visible)
        artist["foot_pad"].set_visible(visible)
        artist["foot_inset"].set_visible(visible)
        artist["foot"].set_visible(visible)
        if not visible:
            continue
        leg = WALK_LEGS[index]
        leg_cycle = cycles + leg["phase"]
        phase_from_stance = (leg_cycle - stance_start) % 1.0
        in_stance = support_count == 8 or (support_count > 0 and phase_from_stance < duty)
        pose = position(2.0 * math.pi * leg_cycle)
        projected = {name: project_point(point, leg) for name, point in pose.items()}
        far_side = view_is_iso and leg["side"] < 0
        outline_color = "#71808c" if far_side else "#263746"
        plate_color = "#e4eaee" if far_side else "#d9e1e7"
        for (outline, plate), (first, second) in zip(artist["links"], WALK_LINKS):
            start = projected[first]
            end = projected[second]
            outline.set_data([start[0], end[0]], [start[1], end[1]])
            plate.set_data([start[0], end[0]], [start[1], end[1]])
            outline.set_color(outline_color)
            plate.set_color(plate_color)
            outline.set_zorder(5 if far_side else 7)
            plate.set_zorder(6 if far_side else 8)

        joint_names = ("A", "B", "O", "F", "E", "C", "D")
        joint_xy = np.array([projected[name] for name in joint_names])
        artist["joints"].set_offsets(joint_xy)
        artist["joint_holes"].set_offsets(joint_xy)
        artist["joints"].set_facecolor("#dbe2e7" if far_side else "#c9d3da")
        artist["joints"].set_zorder(7 if far_side else 9)
        artist["joint_holes"].set_zorder(8 if far_side else 10)
        h = projected["H"]
        toe_dx = (1.0 if leg["orientation"] < 0 else -1.0) * 8.0
        toe_start = h - np.array([toe_dx, 0.0])
        toe_end = h + np.array([toe_dx, 0.0])
        artist["foot_pad"].set_data([toe_start[0], toe_end[0]], [toe_start[1], toe_end[1]])
        artist["foot_inset"].set_data([toe_start[0], toe_end[0]], [toe_start[1], toe_end[1]])
        artist["foot"].set_offsets([h])
        foot_color = "#278653" if in_stance else "#d47b29"
        artist["foot_inset"].set_color(foot_color)
        artist["foot"].set_facecolor(foot_color)

    tick_spacing = 25.0
    tick_phase = body_x % tick_spacing
    tick_positions = np.arange(-6, 7) * tick_spacing - tick_phase
    for tick_line, tick_x in zip(walk_ground_ticks, tick_positions):
        tick_line.set_visible(True)
        tick_line.set_data([tick_x, tick_x], [-1.5, 1.5])
    ax.set_xlim(-145.0, 145.0)
    if view_is_iso:
        ax.set_ylim(-25.0, 85.0)
        ax.set_xlabel("")
        ax.tick_params(labelbottom=False, labelleft=False)
        ax.grid(False)
    else:
        ax.set_ylim(-6.0, 80.0)
        ax.set_xlabel("X, мм")
        ax.tick_params(labelbottom=True, labelleft=True)
        ax.grid(True, alpha=0.22)
    ax.set_aspect("equal", adjustable="box")
    stance_text = f"опора: {support_count}/8; перенос: {8 - support_count}/8"
    visible_text = "общий вид (8 ног)" if view_is_iso else "проекция XZ (4 ноги)"
    contact_status.set_text(f"{visible_text}\n{stance_text}")


def update_distance_panel():
    rpm = float(rpm_slider.val)
    t = float(time_slider.val)
    times = np.linspace(0.0, DURATION_S, 121)
    distances = rpm * times / (60.0 * REDUCTION) * STEP_LENGTH_MM
    distance_line.set_data(times, distances)
    current_distance = rpm * t / (60.0 * REDUCTION) * STEP_LENGTH_MM
    distance_limit = max(float(distances[-1]) * 1.12, STEP_LENGTH_MM)
    distance_note.set_text(f"t = {fmt(t)} с\nSтеор(t) = {fmt(current_distance)} мм")
    distance_cursor.set_data([t], [current_distance])

    try:
        measured = float(measure_box.text.strip().replace(",", "."))
        theoretical_60 = rpm / REDUCTION * STEP_LENGTH_MM
        measured_point.set_data([DURATION_S], [measured])
        distance_limit = max(distance_limit, measured * 1.1)
        if theoretical_60 > 0.0:
            error_mm = abs(theoretical_60 - measured)
            error_percent = 100.0 * error_mm / theoretical_60
            status.set_text(
                f"Sтеор(60 с) = {fmt(theoretical_60)} мм\n"
                f"|ΔS| = {fmt(error_mm)} мм; ε = {fmt(error_percent)} %"
            )
        else:
            status.set_text("Для расчёта погрешности задайте nдв > 0.")
    except ValueError:
        measured_point.set_data([], [])
        status.set_text(
            f"Sтеор(60 с) = {fmt(rpm / REDUCTION * STEP_LENGTH_MM)} мм\n"
            "Введите измеренное Sизм, чтобы увидеть погрешность."
        )
    ax_distance.set_ylim(0.0, distance_limit)


def update_view(_value=None):
    if walk_mode:
        update_walk_scene()
    else:
        update_kinematic_scene()
    update_distance_panel()
    fig.canvas.draw_idle()


def toggle_mode(_event):
    global mode, walk_view
    if walk_mode:
        walk_view = 8 if walk_view == 4 else 4
        mode_button.label.set_text("Проекция XZ" if walk_view == 8 else "Общий вид")
    else:
        mode = 8 if mode == 1 else 1
        mode_button.label.set_text("8 ножек" if mode == 1 else "1 ножка")
    update_view()


def toggle_walk_mode(_event):
    global walk_mode
    walk_mode = not walk_mode
    walk_button.label.set_text("Кинематика" if walk_mode else "Режим ходьбы")
    if walk_mode:
        mode_button.label.set_text("Общий вид" if walk_view == 4 else "Проекция XZ")
        phase_slider.ax.set_alpha(0.4)
        spacing_slider.ax.set_alpha(0.4)
        note.set_text(
            "Метки пола движутся назад.\n"
            "Зелёный — опора; оранжевый — перенос."
        )
    else:
        mode_button.label.set_text("1 ножка" if mode == 8 else "8 ножек")
        phase_slider.ax.set_alpha(1.0 if mode == 8 else 0.55)
        spacing_slider.ax.set_alpha(1.0 if mode == 8 else 0.55)
        note.set_text(
            "Зелёные H и линии: опорная группа.\n"
            "Зелёные круги: точки опоры на земле.\n"
            "Крест H может не совпадать с кругом."
        )
    update_view()


def tick():
    global sim_time, playing
    sim_time += 0.3 if walk_mode else 0.15  # ускоренное модельное время
    if sim_time >= DURATION_S:
        sim_time = DURATION_S
        playing = False
        play_button.label.set_text("Пуск")
        timer.stop()
    time_slider.set_val(sim_time)


def toggle_play(_event):
    global playing, sim_time
    playing = not playing
    if playing:
        if sim_time >= DURATION_S:
            sim_time = 0.0
            time_slider.set_val(0.0)
        play_button.label.set_text("Пауза")
        timer.start()
    else:
        play_button.label.set_text("Пуск")
        timer.stop()


def reset(_event):
    global playing, sim_time
    playing = False
    sim_time = 0.0
    timer.stop()
    play_button.label.set_text("Пуск")
    time_slider.set_val(0.0)


def on_time_changed(value):
    global sim_time
    sim_time = value
    update_view()


rpm_slider.on_changed(update_view)
time_slider.on_changed(on_time_changed)
phase_slider.on_changed(update_view)
spacing_slider.on_changed(update_view)
support_slider.on_changed(update_view)
measure_box.on_submit(lambda _text: update_view())
mode_button.on_clicked(toggle_mode)
walk_button.on_clicked(toggle_walk_mode)
play_button.on_clicked(toggle_play)
reset_button.on_clicked(reset)
timer.add_callback(tick)

update_view()
plt.show()
