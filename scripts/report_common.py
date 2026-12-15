"""
Common data, colors etc.
All numbers are taken from repository files:
  results/*.csv           simulation results (cataclysm.eval.run_eval)
  data/real_runs/*.csv    real runs on robots
"""

from __future__ import annotations

import csv
import glob
import math
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
REAL = ROOT / "data" / "real_runs"
ASSETS = ROOT / "assets"
MEDIA = ROOT / "media"
OUT = ROOT / "report" / "out"
FIG = OUT / "figures"

REPO_URL = "https://github.com/JuliaSovaO/CATaclysm"

# Кольори з брендбуку факультетів УКУ (Pantone 7624C, 7530C, 421C, 7527C, 267C)
MAROON = "#861719"
TAUPE = "#9C8D78"
GREY = "#B4AEA3"
SAND = "#DAD3BC"
PURPLE = "#5E2A91"
INK = "#2B2B2B"
C_GREEDY, C_REACTIVE, C_PPO, C_PPO_N = "#8C8C8C", TAUPE, MAROON, PURPLE

TITLE = "CATaclysm: децентралізований рій роботів Codey Rocky"
SUBTITLE = "IPPO у симуляції та перенесення на реальні роботи (sim-to-real)"
AUTHORS = "Дзюба Оксана, Сова Юлія"
AFFIL = "Український католицький університет · Факультет прикладних наук · курс «Штучний інтелект», 2026"

# ЗАПОВНИ перед здачею: хто що робив (3-5 рядків) і підтвердження, що обидві згодні.
CONTRIBUTIONS = [
    "Дзюба Оксана (до проміжного захисту): виміри, калібровані рівні C0-C2, навчання PPO, README.",
    "Сова Юлія: каркас репозиторію, SPEC, презентація midterm; далі нові виміри, рівні R/N, прошивка, "
    "реальні запуски, аналіз, постер, документація.",
    "Обидві погодили цей розподіл.",
]
# Чесна декларація про використання AI (короткий варіант для слайда і постера).
AI_USAGE = (
    "Claude (Anthropic) допомагав писати й рефакторити код, скрипти аналізу і прошивки, пояснював методи. "
    "Виміри, тренування, запуски на роботах і перевірку результатів виконали ми."
)

# Запасні значення симуляції (середня частка успіху, середні кроки, зіткнення робот-робот за епізод).
FALLBACK_SIM = {
    "success": {  # (policy, level): (p, n)
        ("greedy", "R0"): (0.975, 200),
        ("greedy", "R1"): (0.775, 200),
        ("greedy", "R2"): (0.715, 200),
        ("reactive", "R0"): (0.980, 200),
        ("reactive", "R1"): (0.840, 200),
        ("reactive", "R2"): (0.730, 200),
        ("ppo", "R0"): (1.000, 200),
        ("ppo", "R1"): (0.998, 200),
        ("ppo", "R2"): (0.993, 200),
        ("ppoN", "N0"): (1.000, 600),
        ("ppoN", "N1"): (0.995, 600),
        ("ppoN", "N2"): (0.997, 600),
        ("greedyN", "N0"): (0.970, 200),
        ("greedyN", "N1"): (0.780, 200),
        ("greedyN", "N2"): (0.675, 200),
    },
    "steps": {
        ("ppoN", "N0"): 57,
        ("ppoN", "N1"): 77,
        ("ppoN", "N2"): 115,
        ("greedyN", "N0"): 143,
        ("greedyN", "N1"): 242,
        ("greedyN", "N2"): 314,
    },
    "coll": {
        ("ppoN", "N0"): 0.7,
        ("ppoN", "N1"): 3.8,
        ("ppoN", "N2"): 3.2,
        ("greedyN", "N0"): 6.5,
        ("greedyN", "N1"): 27.2,
        ("greedyN", "N2"): 14.4,
    },
}


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return 0.0, 0.0
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return max(0.0, (c - h) / d), min(1.0, (c + h) / d)


def _read(path):
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def load_sim() -> dict:
    """Повертає {'success': {(key, level): (p, n)}, 'steps': {...}, 'coll': {...}, 'source': 'csv'|'fallback'}.

    key: greedy, reactive, ppo (рівні R, політика з сигналом IR сусіда), greedyN, ppoN (рівні N, політика без IR).
    """
    groups: dict = {}
    for p in sorted(glob.glob(str(RESULTS / "*.csv"))):
        rows = _read(p)
        for r in rows:
            if not r.get("level") or "success" not in r:
                continue
            level = r["level"]
            pol = r["policy"].split(":")[0]
            if level[0] == "N" and level[1:].isdigit():
                key = {"ppo": "ppoN", "greedy": "greedyN"}.get(pol)
            elif level[0] == "R" and level[1:].isdigit():
                key = pol if pol in ("greedy", "reactive", "ppo") else None
            else:
                key = None
            if key:
                groups.setdefault((key, level), []).append(r)
    need = [(k, f"R{i}") for k in ("greedy", "reactive", "ppo") for i in range(3)] + [
        (k, f"N{i}") for k in ("ppoN", "greedyN") for i in range(3)
    ]
    if not all(k in groups for k in need):
        warnings.warn("results/*.csv неповні: беру запасні числа з report_common.FALLBACK_SIM")
        return {**FALLBACK_SIM, "source": "fallback"}
    out = {"success": {}, "steps": {}, "coll": {}, "source": "csv"}
    for k, rows in groups.items():
        n = len(rows)
        out["success"][k] = (sum(int(float(r["success"])) for r in rows) / n, n)
        out["steps"][k] = sum(float(r["steps"]) for r in rows) / n
        out["coll"][k] = sum(float(r.get("collisions_agent", 0) or 0) for r in rows) / n
    return out


def load_real() -> dict:
    """{(condition, policy): [rows]} з data/real_runs/*.csv; числові поля перетворено."""
    g: dict = {}
    for p in sorted(glob.glob(str(REAL / "*.csv"))):
        for r in _read(p):
            r["run"] = int(r["run"])
            r["success"] = int(r["success"])
            r["time_s"] = float(r["time_s"])
            r["collisions"] = int(r["collisions"])
            r["both_reached"] = int(r["both_reached"] or 0)
            r["t_first_s"] = float(r["t_first_s"]) if r["t_first_s"] else None
            g.setdefault((r["condition"], r["policy"]), []).append(r)
    return g


def real_summary(real: dict) -> dict:
    s = {}
    for key, rows in real.items():
        n = len(rows)
        tf = [r["t_first_s"] for r in rows if r["t_first_s"] is not None]
        s[key] = {
            "n": n,
            "k": sum(r["success"] for r in rows),
            "both": sum(r["both_reached"] for r in rows),
            "coll": sum(r["collisions"] for r in rows) / n,
            "t_first": (sum(tf) / len(tf)) if tf else None,
            "n_tfirst": len(tf),
        }
    return s


def setup_matplotlib():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 13,
            "axes.edgecolor": "#555",
            "axes.labelcolor": INK,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.titleweight": "bold",
            "axes.titlesize": 14,
            "xtick.color": INK,
            "ytick.color": INK,
            "savefig.dpi": 220,
            "figure.facecolor": "white",
        }
    )
    return plt
