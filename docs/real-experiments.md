# Real-robot experiments: protocol

Goal: measure how the policy trained in simulation behaves on two real Codey Rocky robots and compare it with the simulation (sim-to-real gap).

## Setup

- Arena 200 x 200 cm, dark room, the same flashlight as in the calibration (on a stand, pointing at the arena). The light source is a flashlight, so it shines in one direction only. Its position (`lamp_xy`) and the direction of the beam (`lamp_heading_deg`, same axes as the robot headings: 0 deg along +x, counter-clockwise) are taken from `data/real_starts.csv`. In the simulation the beam direction is random too, and behind the flashlight there is only ambient light.
- Mark a circle of radius 20 cm around the lamp with tape (this is the capture radius used in the simulation).
- Scenarios match the simulation levels: **R0** (one robot in the circle is enough), **R1** (both robots in the circle), **R2** (R1 plus 2 to 4 small obstacles at the positions from the table).
- Starts: the same 10 starts per scenario for every policy (`python scripts/make_start_positions.py --n 10`). Run order is shuffled between policies so that battery level does not favour one of them.
- Policies: `ppo` (trained, from `models_R/ippo_seed<N>/best.pt`) and the hand-written baselines built with `scripts/build_robot_policy.py --baseline scan_go` (called `greedy` in the simulation tables and in `data/real_runs.csv`) and `--baseline reactive`. The `policy` column in `data/real_runs.csv` uses the simulation names: `ppo`, `greedy`, `reactive`.

## One run

1. Place both robots at the start points and headings from the table. Press button A on both robots (a 3 second countdown starts).
2. Start a phone video (the whole arena in the frame).
3. The robot stops itself after `STEP_LIMIT` steps (default 300). If the success condition is met earlier, press button B on both robots; the display shows the number of steps.
4. Success: R0, at least one robot has its centre inside the circle; R1 and R2, both robots. Count collisions with obstacles (touching an obstacle or a wall) and robot-robot collisions during the run.
5. Add one row to `data/real_runs.csv` (columns as in `data/real_runs_template.csv`). If a run is repeated for a technical reason (robot froze, battery died), write the reason in `notes` and do not count the failed attempt.

## Analysis

```bash
python scripts/analyze_real.py --real data/real_runs.csv --sim "results/R*_*.csv" --step-limit 300 --out results/real_vs_sim.md
```

The table gives, for each policy and scenario, the success rate with a Wilson 95% interval for the real robots and for the simulation (success within the same step budget), the gap, steps and collisions.

## Known differences between simulation and the real setup

- A real step lasts longer than 0.2 s: the robot moves for a fixed burst, stops, reads the sensors and computes. The policy is trained on discrete steps, so this should not matter, but the burst length has to be calibrated (`robot/run_policy.py`, modes 2 and 3).
- `ir_front` is a binary flag on the real robot; the `R` levels use the same binary reading.
- `mate_ir` is an infrared message between the robots; the range, the angles and the loss rate in `R*.yaml` come from the link test.
