"""
summarize measurements for policy training and configs
python scripts/summarize_measurements.py
"""

from __future__ import annotations

import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean, pstdev

ROOT = Path(__file__).resolve().parents[1]


def rows(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with open(path, encoding="utf-8") as f:
        return [
            r for r in csv.DictReader(f) if r and not (r.get(next(iter(r))) or "").startswith("#")
        ]


def crossing(points: list[tuple[float, float]], level: float) -> float | None:
    """Найбільший x, де y ще >= level (лінійна інтерполяція до першого x, де y < level). points відсортовані за x."""
    pts = sorted(points)
    last_ok = None
    for i, (x, y) in enumerate(pts):
        if y >= level:
            last_ok = i
        else:
            break
    if last_ok is None:
        return None
    if last_ok == len(pts) - 1:
        return pts[-1][0]
    (x0, y0), (x1, y1) = pts[last_ok], pts[last_ok + 1]
    return x0 + (y0 - level) / (y0 - y1) * (x1 - x0) if y0 != y1 else x0


def by_x(items: list[tuple[float, float]]) -> list[tuple[float, float]]:
    g = defaultdict(list)
    for x, y in items:
        g[x].append(y)
    return sorted((x, mean(v)) for x, v in g.items())


def obstacle(d: Path) -> None:
    r = rows(d / "obstacle_flag.csv")
    print("\n== Прапорець перешкоди (binary_threshold_cm) ==")
    if not r:
        print("немає даних")
        return
    res = {}
    for obj in sorted({x["object"] for x in r}):
        pts = by_x(
            [(float(x["distance_cm"]), float(x["obstacle_frac"])) for x in r if x["object"] == obj]
        )
        c = crossing(pts, 0.5)
        res[obj] = c
        print(f"  {obj}: {c if c is None else round(c, 1)} см (точок: {len(pts)})")
    ok = [
        v
        for k, v in res.items()
        if v is not None and k in ("box", "wall", "robot_front", "robot_back")
    ]
    if ok:
        print(f"  => sensors.ir.binary_threshold_cm: {round(mean(ok), 0):.0f}")


def ir_link(d: Path) -> None:
    r = rows(d / "ir_link.csv")
    print("\n== ІЧ-зв'язок (mate_ir) ==")
    if not r:
        print("немає даних")
        return
    lamps = sorted({x["lamp"] for x in r})
    lamp = "1" if "1" in lamps else lamps[0]
    sel = [x for x in r if x["lamp"] == lamp]
    axis = [x for x in sel if float(x["tx_angle_deg"]) == 0 and float(x["rx_angle_deg"]) == 0]
    dist = by_x([(float(x["distance_cm"]), float(x["received_of_20"]) / 20) for x in axis])
    rng = crossing(dist, 0.5)
    print(
        f"  (лампа={lamp}) частка на осі за відстанями: "
        + ", ".join(f"{int(a)}см:{b:.2f}" for a, b in dist)
    )
    print(f"  => range_cm (частка >= 0.5): {None if rng is None else round(rng)}")
    if rng:
        near = [b for a, b in dist if a <= 0.7 * rng]
        if near:
            print(f"  => dropout_p: {1 - mean(near):.2f}")
        ref = min(dist, key=lambda p: abs(p[0] - 40))[0]
        for label, key_a, key_b in (
            ("tx_half_angle_deg", "tx_angle_deg", "rx_angle_deg"),
            ("rx_half_angle_deg", "rx_angle_deg", "tx_angle_deg"),
        ):
            pts = by_x(
                [
                    (float(x[key_a]), float(x["received_of_20"]) / 20)
                    for x in sel
                    if float(x["distance_cm"]) == ref and float(x[key_b]) == 0
                ]
            )
            c = crossing(pts, 0.5)
            print(f"  => {label} (на {int(ref)} см): {None if c is None else round(c)}")
    if len(lamps) > 1:
        print(
            "  ІЧ без лампи й з лампою порівняй вручну: "
            + ", ".join(
                f"лампа={lp}: "
                + ", ".join(
                    f"{int(a)}см:{b:.2f}"
                    for a, b in by_x(
                        [
                            (float(x["distance_cm"]), float(x["received_of_20"]) / 20)
                            for x in r
                            if x["lamp"] == lp
                            and float(x["tx_angle_deg"]) == 0
                            and float(x["rx_angle_deg"]) == 0
                        ]
                    )
                )
                for lp in lamps
            )
        )


def motion(d: Path) -> None:
    r = rows(d / "motion_calib.csv")
    print("\n== Крок руху (T_FWD, T_TURN, T_TURN_R, шум) ==")
    if not r:
        print("немає даних")
        return
    target = {"fwd": 3.0, "left": 30.0, "right": 30.0}
    unit = {"fwd": "см", "left": "град", "right": "град"}
    flag = {"fwd": "--t-fwd", "left": "--t-turn", "right": "--t-turn-right"}
    g = defaultdict(list)
    for x in r:
        g[(x["robot"], x["kind"], x["t_burst_s"])].append(x)
    for (robot, kind, t), items in sorted(g.items()):
        n = float(items[0]["n_bursts"])
        tot = [float(x["measured"]) for x in items]
        step = mean(tot) / n
        sig = (
            (pstdev(tot) / mean(tot) * math.sqrt(n)) if len(tot) > 1 and mean(tot) else float("nan")
        )
        new_t = float(t) * target[kind] / step
        print(
            f"  робот {robot}, {kind}, t_burst={t}: {step:.2f} {unit[kind]}/крок (ціль {target[kind]}), повторів {len(tot)}, "
            f"шум за крок ~ {sig:.2f} => {flag[kind]} {new_t:.3f}"
        )
    for robot in sorted({k[0] for k in g}):
        L = [
            mean(float(x["measured"]) for x in v)
            for k, v in g.items()
            if k[0] == robot and k[1] == "left"
        ]
        R = [
            mean(float(x["measured"]) for x in v)
            for k, v in g.items()
            if k[0] == robot and k[1] == "right"
        ]
        if L and R:
            print(
                f"  робот {robot}: ліворуч/праворуч = {mean(L) / mean(R):.2f} (має бути близько 1.0)"
            )


def gain(d: Path) -> None:
    r = rows(d / "robot_gain.csv")
    print("\n== Однаковість датчиків світла у двох роботів ==")
    if not r:
        print("немає даних")
        return
    g = defaultdict(dict)
    for x in r:
        g[float(x["distance_cm"])].setdefault(x["robot"], []).append(float(x["head_mean"]))
    for dist in sorted(g):
        if len(g[dist]) >= 2:
            a, b = (mean(v) for _, v in sorted(g[dist].items())[:2])
            print(
                f"  {int(dist)} см: {a:.1f} та {b:.1f}, відношення {a / b:.2f}"
                if b
                else f"  {int(dist)} см: нуль"
            )
    print(
        "  Якщо відношення виходить за 0.85...1.15 на ненасичених відстанях, запиши це в обмеження."
    )


def occlusion(d: Path) -> None:
    r = rows(d / "occlusion.csv")
    print("\n== Затінення лампи перешкодою (occlusion_factor) ==")
    if not r:
        print("немає даних")
        return
    g = defaultdict(list)
    for x in r:
        amb = float(x.get("head_ambient") or 0.0)  # показ без лампи: його віднімаємо
        w0, w1 = float(x["head_without"]) - amb, float(x["head_with"]) - amb
        if w0 > 0:
            g[x["object"]].append(max(0.0, w1 / w0))
    for obj, v in sorted(g.items()):
        print(f"  {obj}: частка світла, що проходить = {mean(v):.2f} (повторів {len(v)})")
    if g:
        print(f"  => sensors.light.occlusion_factor: {mean(mean(v) for v in g.values()):.2f}")


def timing(d: Path) -> None:
    r = rows(d / "timing.csv")
    print("\n== Час мережі й пам'ять ==")
    if not r:
        print("немає даних")
        return
    net = mean(float(x["net_s"]) for x in r)
    sens = mean(float(x["sensors_s"]) for x in r)
    free = min(float(x["mem_free_after_weights"]) for x in r)
    step = 0.2 + 0.15 + sens + net
    print(f"  net_s {net:.3f} c, sensors_s {sens:.3f} c, пам'яті після ваг мінімум {free:.0f} байт")
    print(f"  крок на роботі ~ {step:.2f} с, 300 кроків ~ {300 * step / 60:.1f} хв")
    print(
        "  => "
        + (
            "повна мережа ок"
            if net <= 0.25 and free >= 40000
            else "бери config/train/ppo_small.yaml"
        )
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=str(ROOT / "data" / "measurements"))
    a = ap.parse_args()
    d = Path(a.dir)
    obstacle(d)
    ir_link(d)
    motion(d)
    gain(d)
    occlusion(d)
    timing(d)


if __name__ == "__main__":
    main()
