# Real-robot experiments

Goal: compare the learned policy (N2, `ppo_small`) with the greedy baseline on two real Codey Rocky robots.

## Setup

- Arena 175x200 cm with borders, flat floor.
- Same start positions for greedy and PPO (`data/real_starts_cone.csv`, `data/real_starts_close.csv`).
- Limit 120 s (300 steps). Success "any": at least one robot within 20 cm of the light; "both": both robots.

## Conditions

- **A, flashlight**: narrow beam, placed at (10, 100) cm on the short edge, pointing into the arena. Starts inside a +-15 deg cone, 80-160 cm away. 10 runs per policy.
- **B, lamp**: round LED strip lamp at (87, 100) cm, four hand-placed obstacles (chair legs) at (65,100), (105,100), (85,120), (85,80). Starts 45-85 cm away. PPO 9 runs, greedy 5 runs.

The flashlight is a narrow beam: a robot outside the beam sees only ambient light. The simulator lamp is isotropic, so there is no beam direction in the start files.

## Procedure

1. Build the policy: `python scripts/build_robot_policy.py <checkpoint|--baseline scan_go> --level N2 --robot-id A|B --t-fwd 0.16 --out robot/build/x.py` (turn times from `data/measurements/`).
2. Flash the script to each robot over USB (A and B), mode 0.
3. Place the robots at the start position, light on. Robot A starts after a 3-2-1 countdown, B stops the run.
4. Time with a stopwatch. Record who reached 20 cm and when, and count collisions.
5. Append the row to `data/real_runs/<condition>_<policy>.csv`.

## Analysis

`python scripts/analyze_real.py` (success rates, Fisher exact test, collisions). Figures: `python scripts/make_figures.py`.
