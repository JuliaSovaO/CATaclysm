"""Стартові позиції для реальних запусків зі спрямованим ліхтариком.

Ліхтарик стоїть на підлозі посередині короткого краю арени і світить вздовж осі +x.
Роботи стартують лише всередині променя: до +-15 градусів від осі, 80-160 см від лампи.
Координати в см, арена 175 (вісь x) на 200 (вісь y); напрямок у градусах (0 = +x, проти годинникової).

    python scripts/make_cone_starts.py --n 10 --out data/real_starts_cone.csv
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

LAMP = np.array([10.0, 100.0])
HALF_ANGLE, D_MIN, D_MAX, MIN_PAIR = 15.0, 80.0, 160.0, 35.0


def point(rng: np.random.Generator) -> np.ndarray:
    d = rng.uniform(D_MIN, D_MAX)
    ang = np.radians(rng.uniform(-HALF_ANGLE, HALF_ANGLE))
    return LAMP + d * np.array([np.cos(ang), np.sin(ang)])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--out", default="data/real_starts_cone.csv")
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    f = lambda p: f"{p[0]:.0f}/{p[1]:.0f}"
    rows = []
    for i in range(args.n):
        while True:
            a, b = point(rng), point(rng)
            if np.linalg.norm(a - b) >= MIN_PAIR:
                break
        rows.append(
            {
                "scenario": "R1",
                "run": i + 1,
                "lamp_xy": f(LAMP),
                "A_xy": f(a),
                "A_heading_deg": int(rng.integers(0, 8)) * 45,
                "B_xy": f(b),
                "B_heading_deg": int(rng.integers(0, 8)) * 45,
                "obstacles_xy": "",
            }
        )
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"записано {len(rows)} стартів у {args.out}")


if __name__ == "__main__":
    main()
