"""Сравнение двух профилей напряжений."""

import csv
import math
import tomllib
from pathlib import Path


RUN = Path(__file__).resolve().parents[1] / "run"
FIRST = RUN / "results" / "hole.profile.csv"
SECOND = "kirsh"  # Или Path("путь/ко/второму.csv").
OUTPUT = FIRST.with_suffix(".comparison.png")
SHOW = False

# Геометрия Кирша используется также при генерации границы.
PARAMS = RUN / "params.toml"
LOWER_LEFT = (0.0, 0.0)
HOLE_CENTER = (2.0, 1.0)
HOLE_RADIUS = 0.35

COMPONENTS = ("sigma_xx", "sigma_yy", "tau_xy")
LABELS = (r"$\sigma_{xx}$", r"$\sigma_{yy}$", r"$\tau_{xy}$")


def read_profile(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as source:
        rows = sorted(csv.DictReader(source, skipinitialspace=True), key=lambda row: float(row["s"]))
    if not rows:
        raise ValueError(f"{path}: пустой профиль")
    s = [float(row["s"]) for row in rows]
    stress = [
        [float(row[name] or "nan") if row.get("inside", "1").strip() == "1" else math.nan
         for row in rows]
        for name in COMPONENTS
    ]
    return s, stress


def kirsch_stress(x, y, tension):
    dx, dy = x - HOLE_CENTER[0], y - HOLE_CENTER[1]
    r = math.hypot(dx, dy)
    if r < HOLE_RADIUS * (1.0 - 1e-12):
        return (math.nan,) * 3

    q = (HOLE_RADIUS / r) ** 2
    c, s = dx / r, dy / r
    c2, s2 = c * c - s * s, 2 * c * s
    c4, s4 = c2 * c2 - s2 * s2, 2 * c2 * s2
    return (
        tension * (1 - q * (1.5 * c2 + c4) + 1.5 * q**2 * c4),
        tension * (-q * (0.5 * c2 - c4) - 1.5 * q**2 * c4),
        tension * (-q * (0.5 * s2 + s4) + 1.5 * q**2 * s4),
    )


def kirsch_profile(s):
    with PARAMS.open("rb") as source:
        config = tomllib.load(source)
    profile = config["profile"]
    tension = config["fem"]["kirsch_tension"]
    x0, y0 = profile.get("origin", (0.0, 0.0))
    angle = math.radians(math.remainder(profile["angle_deg"], 360))
    dx, dy = math.cos(angle), math.sin(angle)
    x_min, y_min = LOWER_LEFT
    x_max, y_max = 2 * HOLE_CENTER[0] - x_min, 2 * HOLE_CENTER[1] - y_min
    tol = 1e-12 * max(x_max - x_min, y_max - y_min)
    values = []
    for distance in s:
        x, y = x0 + distance * dx, y0 + distance * dy
        if x_min - tol <= x <= x_max + tol and y_min - tol <= y <= y_max + tol:
            values.append(kirsch_stress(x, y, tension))
        else:
            values.append((math.nan,) * 3)
    return list(zip(*values))


def main():
    import matplotlib
    if not SHOW:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    s1, first = read_profile(FIRST)
    if SECOND == "kirsh":
        s2, second = s1, kirsch_profile(s1)
        label1, label2 = "МКЭ", "Кирш"
    else:
        s2, second = read_profile(SECOND)
        label1, label2 = "Первый CSV", "Второй CSV"

    figure, axes = plt.subplots(3, 1, sharex=True, figsize=(8, 8), layout="constrained")
    for axis, name, a, b in zip(axes, LABELS, first, second):
        axis.plot(s1, [value / 1e6 for value in a], label=label1)
        axis.plot(s2, [value / 1e6 for value in b], "--", label=label2)
        axis.set_ylabel(f"{name}, МПа")
        axis.grid(alpha=0.3)
    axes[0].legend()
    axes[-1].set_xlabel(r"Координата профиля $s$")
    figure.savefig(OUTPUT, dpi=200)
    if SHOW:
        plt.show()
    plt.close(figure)


if __name__ == "__main__":
    main()
