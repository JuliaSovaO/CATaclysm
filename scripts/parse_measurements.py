"""Розбирає вивід measure_all.py (hex з mBlock або вже звичайний текст) і показує стабільні значення.

    python scripts/parse_measurements.py data/raw/box_a.txt data/raw/box_b.txt

Для кожного виміру (рядки SENS + RAW_head) друкує: середнє за всі 20 показів, середнє за останні 10 (hold = стабільна частина,
бо перші показів після натискання A часто ще "доходять" до значення), розкид хвоста і позначку, якщо вимір нестабільний.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "robot"))
from decode_hex import decode  # noqa: E402


HEXLINE = re.compile(r"^(?:[0-9a-fA-F]{2}\s?)+$")


def load(path: str) -> str:
    """Файл може бути hex, текстом або сумішшю (твої підписи + hex). Hex-блоки склеюємо й розкодовуємо."""
    out, block = [], []

    def flush() -> None:
        if block:
            raw = bytes.fromhex(" ".join(block).replace("  ", " "))
            out.append(raw.decode("utf-8", errors="replace"))
            block.clear()

    for line in Path(path).read_text(encoding="utf-8", errors="replace").splitlines():
        t = line.strip()
        if t and HEXLINE.match(t):
            block.append(t)
        else:
            flush()
            out.append(line + "\n")
    flush()
    return "".join(out)


def parse(text: str) -> list[dict]:
    out, last = [], None
    for line in text.replace("\r", "").split("\n"):
        parts = [p.strip().strip('"') for p in line.split(",")]
        if parts[0] == "SENS" and len(parts) > 3 and parts[1].isdigit():
            v = [float(x) for x in parts[1:] if x not in ("",)]
            last = {"idx": int(v[0]), "n": int(v[1]), "head": v[2], "head_min": v[3], "head_max": v[4], "head_std": v[5],
                    "front": v[6], "ir": v[10], "ir_min": v[11], "ir_max": v[12], "obstacle_frac": v[18], "raw": []}
            out.append(last)
        elif parts[0] == "RAW_head" and last is not None:
            last["raw"] = [float(x) for x in parts[2:] if x]
    return out


def main(paths: list[str]) -> None:
    print("файл,idx,n,head_all,head_tail10,tail_range,stable,ir_mean,obstacle_frac")
    for p in paths:
        for m in parse(load(p)):
            tail = m["raw"][-10:] or [m["head"]]
            tm, rng = sum(tail) / len(tail), max(tail) - min(tail)
            first = m["raw"][:3]
            drift = bool(first) and abs(sum(first) / len(first) - tm) > max(1.0, 0.05 * tm)
            stable = "ok" if rng <= max(0.6, 0.02 * tm) and not drift else ("хвіст ок, початок не збігся" if rng <= max(0.6, 0.02 * tm) else "НЕСТАБІЛЬНО")
            print(f"{Path(p).name},{m['idx']},{m['n']},{m['head']:.2f},{tm:.2f},{rng:.2f},{stable},{m['ir']:.2f},{m['obstacle_frac']:.2f}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    main(sys.argv[1:])
