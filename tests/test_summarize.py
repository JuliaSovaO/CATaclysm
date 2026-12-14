import csv
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _w(d, name, hdr, rows):
    with open(d / name, "w", newline="", encoding="utf-8") as f:
        c = csv.writer(f)
        c.writerow(hdr.split(","))
        c.writerows(rows)


def test_summary_runs_and_finds_threshold(tmp_path):
    _w(tmp_path, "obstacle_flag.csv", "idx,object,lamp,distance_cm,obstacle_frac,ir_mean,notes",
       [[0, "box", 1, 5, 1, 0, ""], [1, "box", 1, 10, 1, 0, ""], [2, "box", 1, 20, 0, 0, ""]])
    _w(tmp_path, "motion_calib.csv", "robot,kind,power,t_burst_s,n_bursts,measured,lateral_cm,battery_pct,notes",
       [["A", "fwd", 50, 0.2, 10, 20, 0, 90, ""], ["A", "fwd", 50, 0.2, 10, 22, 0, 90, ""]])
    out = subprocess.run([sys.executable, str(ROOT / "scripts" / "summarize_measurements.py"), "--dir", str(tmp_path)],
                         capture_output=True, text=True, check=True).stdout
    assert "binary_threshold_cm: 15" in out
    assert "--t-fwd" in out
