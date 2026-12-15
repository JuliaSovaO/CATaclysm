"""
start positions for runs with a cone lamp
python scripts/make_cone_starts.py --n 10 --out data/real_starts_cone.csv
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

ARENA, MARGIN, MIN_LAMP, MIN_PAIR = 200.0, 25.0, 100.0, 35.0


def sample(rng: np.random.Generator, scenario: str) -> dict:
    while True:
        lamp = rng.uniform(MARGIN + 20, ARENA - MARGIN - 20, 2)
        a, b = rng.uniform(MARGIN, ARENA - MARGIN, (2, 2))
        if np.linalg.norm(a - lamp) < MIN_LAMP or np.linalg.norm(b - lamp) < MIN_LAMP:
            continue
        if np.linalg.norm(a - b) < MIN_PAIR:
            continue
        obstacles = []
        if scenario == "R2":
            for _ in range(int(rng.integers(2, 5))):
                for _try in range(200):
                    o = rng.uniform(MARGIN, ARENA - MARGIN, 2)
                    if all(np.linalg.norm(o - p) > 30 for p in (lamp, a, b)) and all(
                        np.linalg.norm(o - q) > 30 for q in obstacles
                    ):
                        obstacles.append(o)
                        break
        return {
            "lamp": lamp,
            "a": a,
            "b": b,
            "ha": int(rng.integers(0, 8)) * 45,
            "hb": int(rng.integers(0, 8)) * 45,
            "obstacles": obstacles,
        }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=10, help="кількість стартів на сценарій")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--out", default="data/real_starts.csv")
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    rng_lamp = np.random.default_rng(
        args.seed + 1
    )  # окремий генератор: старти роботів лишаються такими ж, як без напрямку ліхтаря
    rows = []
    for sc in ("R0", "R1", "R2"):
        for i in range(args.n):
            s = sample(rng, sc)
            f = lambda p: f"{p[0]:.0f}/{p[1]:.0f}"
            rows.append(
                {
                    "scenario": sc,
                    "run": i + 1,
                    "lamp_xy": f(s["lamp"]),
                    "lamp_heading_deg": int(rng_lamp.integers(0, 8)) * 45,
                    "A_xy": f(s["a"]),
                    "A_heading_deg": s["ha"],
                    "B_xy": f(s["b"]),
                    "B_heading_deg": s["hb"],
                    "obstacles_xy": ";".join(f(o) for o in s["obstacles"]),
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
