"""Старти для реальних запусків з круговою лампою малого радіусу.

Лампа посередині арени 175 x 200 см (точка 87/100). Роботи стартують на 45-85 см від неї
у випадкових напрямках, не ближче 20 см до краю арени. Координати в см, кут у градусах
(0 = вісь x, проти годинникової).

    python scripts/make_close_starts.py --n 10 --out data/real_starts_close.csv
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

LAMP = np.array([87.0, 100.0])
W, H, MARGIN = 175.0, 200.0, 20.0
D_MIN, D_MAX, MIN_PAIR = 45.0, 85.0, 35.0


def point(rng: np.random.Generator) -> np.ndarray:
    while True:
        d = rng.uniform(D_MIN, D_MAX)
        ang = rng.uniform(0, 2 * np.pi)
        p = LAMP + d * np.array([np.cos(ang), np.sin(ang)])
        if MARGIN <= p[0] <= W - MARGIN and MARGIN <= p[1] <= H - MARGIN:
            return p


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--out", default="data/real_starts_close.csv")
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
