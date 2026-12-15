"""Порівняння прогонів на реальних роботах із симуляцією (sim-to-real gap).

Вхід:
  data/real_runs.csv        один рядок на прогін (шаблон: data/real_runs_template.csv)
  results/*.csv             результати симуляції (cataclysm.eval.run_eval), рівні R0, R1, R2

Запуск:
  python scripts/analyze_real.py --real data/real_runs.csv --sim "results/R*_*.csv" --out results/real_vs_sim.md

У симуляції рахується успіх у межах того самого бюджету кроків, що й на роботі (--step-limit).
"""
from __future__ import annotations

import argparse
import csv
import glob
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cataclysm.eval.metrics import wilson_interval  # noqa: E402


def load_real(path: str) -> dict:
    g = defaultdict(list)
    with open(path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if not r.get("policy") or r["policy"].startswith("#"):
                continue
            g[(r["policy"], r["scenario"])].append(r)
    return g


def load_sim(patterns) -> dict:
    """patterns: один або кілька glob. Рівні N0..N2 (політика без сигналу партнера) зіставляємо зі сценаріями R0..R2."""
    if isinstance(patterns, str):
        patterns = [patterns]
    g = defaultdict(list)
    for pattern in patterns:
        for p in sorted(glob.glob(pattern)):
            with open(p, encoding="utf-8") as f:
                for r in csv.DictReader(f):
                    level = r["level"]
                    if level.startswith("N"):
                        level = "R" + level[1:]
                    g[(r["policy"].split(":")[0], level)].append(r)
    return g


def rate(k: int, n: int) -> str:
    if n == 0:
        return "-"
    lo, hi = wilson_interval(k, n)
    return f"{k / n:.2f} [{lo:.2f}, {hi:.2f}]"


def mean(xs: list[float]) -> str:
    return f"{sum(xs) / len(xs):.0f}" if xs else "-"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--real", default=str(ROOT / "data" / "real_runs.csv"))
    ap.add_argument("--sim", nargs="+", default=[str(ROOT / "results" / "R*_*.csv")],
                    help="один або кілька glob; N0..N2 зіставляються з R0..R2")
    ap.add_argument("--step-limit", type=int, default=300)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    real, sim = load_real(a.real), load_sim(a.sim)
    lines = ["| policy | scenario | real runs | real success [95% CI] | sim episodes | sim success within "
             f"{a.step_limit} steps [95% CI] | gap (sim - real) | real steps (successes) | sim steps (successes) | "
             "real collisions: obstacle / robot |", "|---|---|---|---|---|---|---|---|---|---|"]
    for key in sorted(real):
        pol, sc = key
        rr = real[key]
        n = len(rr)
        k = sum(int(float(r["success"])) for r in rr)
        steps_r = [float(r["steps"]) for r in rr if int(float(r["success"])) and r.get("steps")]
        co = sum(float(r.get("collisions_obstacle") or 0) for r in rr) / n
        cr = sum(float(r.get("collisions_robot") or 0) for r in rr) / n
        ss = sim.get((pol, sc), [])
        ok = [r for r in ss if int(float(r["success"])) and float(r["steps"]) <= a.step_limit]
        ns, ks = len(ss), len(ok)
        gap = f"{ks / ns - k / n:+.2f}" if ns else "-"
        steps_s = [float(r["steps"]) for r in ok]
        lines.append(f"| {pol} | {sc} | {n} | {rate(k, n)} | {ns} | {rate(ks, ns)} | {gap} | "
                     f"{mean(steps_r)} | {mean(steps_s)} | {co:.1f} / {cr:.1f} |")
    text = "\n".join(lines)
    print(text)
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
