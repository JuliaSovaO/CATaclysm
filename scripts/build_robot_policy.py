"""Збирає один файл для Codey Rocky: код робота (robot/run_policy.py) + ваги навченої політики.

Mblock завантажує на робота лише один скрипт, тому ваги вбудовуються в текст файлу
(int16 з масштабом на шар, base64). Запуск:

    python scripts/build_robot_policy.py models/ippo_seed0/best.pt --level R1 --robot-id A --out robot/build/policy_A.py
    python scripts/build_robot_policy.py models/ippo_seed0/best.pt --level R1 --robot-id B --out robot/build/policy_B.py
"""
from __future__ import annotations

import argparse
import base64
import re
import struct
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cataclysm.env import load_env_config  # noqa: E402
from cataclysm.train.common import load_checkpoint  # noqa: E402

BEGIN, END = "#@@CONFIG_BEGIN", "#@@CONFIG_END"


def quantize(w: np.ndarray) -> tuple[float, bytes, np.ndarray]:
    scale = float(np.abs(w).max()) / 32767.0 or 1.0
    q = np.round(w / scale).astype("<i2")
    return scale, q.tobytes(), q.astype(np.float64) * scale


def chunks(text: str, n: int = 110) -> str:
    parts = [text[i:i + n] for i in range(0, len(text), n)]
    return "(\n" + "\n".join(f'        "{p}"' for p in parts) + "\n    )"


def build_baseline(args: argparse.Namespace) -> str:
    cfg = load_env_config(args.level)
    other = "B" if args.robot_id == "A" else "A"
    lines = [
        f'ROBOT_ID = "{args.robot_id}"',
        f'OTHER_ID = "{other}"',
        "DIMS = (32, 64, 64, 4)",
        "SCALES = (1.0, 1.0, 1.0)",
        "BIASES = ((0.0,), (0.0,), (0.0,))",
        'WEIGHTS = ("", "", "")',
        "FRAME_STACK = 4",
        f"DELTA_SCALE = {float(cfg['sensors']['light']['delta_scale'])}",
        f"POWER_FWD = {args.power_fwd}",
        f"POWER_TURN = {args.power_turn}",
        f"T_FWD = {args.t_fwd}",
        f"T_TURN = {args.t_turn}",
        f"T_TURN_R = {getattr(args, 't_turn_right', None) or args.t_turn}",
        f"T_STOP = {args.t_stop}",
        f"T_SETTLE = {args.t_settle}",
        f"STEP_LIMIT = {args.step_limit}",
        "GREEDY = False",
        "IR_CLEAR = 1.0",
        "IR_OBSTACLE = 0.0",
        f"MATE_HOLD = {args.mate_hold}",
        f"USE_MATE = {args.baseline == 'reactive'}",
        f"LOG = {not args.no_log}",
        'KIND = "scan_go"',
        f"SEPARATE = {args.baseline == 'reactive'}",
    ]
    return _inject(args, lines)


def _inject(args, lines: list[str]) -> str:
    block = BEGIN + "\n" + "\n".join(lines) + "\n" + END
    src = Path(args.template).read_text(encoding="utf-8")
    new, n = re.subn(re.escape(BEGIN) + r".*?" + re.escape(END), lambda _: block, src, flags=re.S)
    if n != 1:
        raise SystemExit("У шаблоні немає блоку CONFIG_BEGIN/CONFIG_END")
    return new


def build(args: argparse.Namespace) -> str:
    if getattr(args, "baseline", None):
        return build_baseline(args)
    net, k, _ = load_checkpoint(args.checkpoint)
    lin = [m for m in net.actor if hasattr(m, "weight")]
    if len(lin) != 3:
        raise SystemExit("Очікується актор із двома прихованими шарами")
    dims = [lin[0].in_features] + [m.out_features for m in lin]
    cfg = load_env_config(args.level)
    delta_scale = float(cfg["sensors"]["light"]["delta_scale"])
    use_mate = bool(cfg["sensors"]["mate_ir"]["enabled"]) and not args.no_mate

    scales, blobs, biases = [], [], []
    err = 0.0
    for m in lin:
        w = m.weight.detach().numpy().astype(np.float64)
        s, raw, deq = quantize(w)
        scales.append(s)
        blobs.append(base64.b64encode(raw).decode("ascii"))
        biases.append(tuple(round(float(x), 6) for x in m.bias.detach().numpy()))
        err = max(err, float(np.abs(deq - w).max()))
    other = "B" if args.robot_id == "A" else "A"

    lines = [
        f'ROBOT_ID = "{args.robot_id}"',
        f'OTHER_ID = "{other}"',
        f"DIMS = {tuple(dims)}",
        f"SCALES = {tuple(scales)}",
        "BIASES = (\n" + "".join(f"    {b},\n" for b in biases) + ")",
        "WEIGHTS = (\n" + "".join(f"    {chunks(b)},\n" for b in blobs) + ")",
        f"FRAME_STACK = {k}",
        f"DELTA_SCALE = {delta_scale}",
        f"POWER_FWD = {args.power_fwd}",
        f"POWER_TURN = {args.power_turn}",
        f"T_FWD = {args.t_fwd}",
        f"T_TURN = {args.t_turn}",
        f"T_TURN_R = {getattr(args, 't_turn_right', None) or args.t_turn}",
        f"T_STOP = {args.t_stop}",
        f"T_SETTLE = {args.t_settle}",
        f"STEP_LIMIT = {args.step_limit}",
        f"GREEDY = {bool(args.greedy)}",
        "IR_CLEAR = 1.0",
        "IR_OBSTACLE = 0.0",
        f"MATE_HOLD = {args.mate_hold}",
        f"USE_MATE = {use_mate}",
        f"LOG = {not args.no_log}",
        'KIND = "net"',
        "SEPARATE = False",
    ]
    new = _inject(args, lines)
    print(f"layers {dims}, frame_stack {k}, delta_scale {delta_scale}, use_mate {use_mate}")
    print(f"max weight quantization error {err:.2e}; file size {len(new.encode('utf-8')) / 1024:.1f} KB")
    return new


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint", nargs="?", default=None, help="шлях до .pt; не потрібен для --baseline")
    ap.add_argument("--level", default="R1", help="рівень, з якого береться delta_scale і mate_ir.enabled")
    ap.add_argument("--robot-id", choices=["A", "B"], default="A")
    ap.add_argument("--template", default=str(ROOT / "robot" / "run_policy.py"))
    ap.add_argument("--out", default=None)
    ap.add_argument("--power-fwd", type=int, default=50)
    ap.add_argument("--power-turn", type=int, default=50)
    ap.add_argument("--t-fwd", type=float, default=0.2, help="тривалість руху вперед за один крок, с")
    ap.add_argument("--t-turn", type=float, default=0.2, help="тривалість повороту за один крок, с")
    ap.add_argument("--t-turn-right", type=float, default=None, help="тривалість повороту праворуч, якщо відрізняється від лівого")
    ap.add_argument("--t-stop", type=float, default=0.2)
    ap.add_argument("--t-settle", type=float, default=0.15, help="пауза після руху, щоб робот зупинився")
    ap.add_argument("--step-limit", type=int, default=300)
    ap.add_argument("--mate-hold", type=int, default=1)
    ap.add_argument("--greedy", action="store_true", help="найімовірніша дія замість семплування")
    ap.add_argument("--no-mate", action="store_true", help="mate_ir завжди 0 (для політики, навченої без нього)")
    ap.add_argument("--no-log", action="store_true")
    ap.add_argument("--baseline", choices=["scan_go", "reactive"], default=None,
                    help="замість мережі зібрати ручний baseline (без ваг)")
    args = ap.parse_args()
    if not args.baseline and not args.checkpoint:
        ap.error("потрібен шлях до чекпоінта або --baseline")
    out = Path(args.out or ROOT / "robot" / "build" / f"{args.baseline or 'policy'}_{args.robot_id}.py")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(build(args), encoding="utf-8")
    print("записано", out)


if __name__ == "__main__":
    main()
