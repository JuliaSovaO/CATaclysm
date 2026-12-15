# SPEC: CATaclysm (v1.0, final)

## 1. Problem

Two Codey Rocky robots must reach a light source using only local sensors (no camera, no map, no centre). One shared policy for both robots.

## 2. Environment (SwarmEnv, PettingZoo parallel API)

- Arena 200x200 cm in the sim (real arena 175x200 cm with borders). Step 0.2 s, 300 steps per episode.
- Capture: robot within 20 cm of the light. Level 0: one robot is enough (`capture_min_hunters: 1`); levels 1 and 2: both robots (`capture_min_hunters: 2`).
- Levels: C0-C2 (midterm), R0-R2 (with mate_ir), N0-N2 (mate_ir disabled). Level 2 adds 2-4 obstacles and motion noise (move 0.08, turn 0.2).
- Actions (4): forward burst, turn left, turn right, stop.
- Observation (8 numbers): ir_front, light, light_delta, mate_ir, last action one-hot (4). Deployed net stacks 2 frames.

## 3. Calibration (measured on the robots)

| Quantity | Value |
|---|---|
| IR obstacle threshold | 12 cm (binary) |
| IR link range | about 51 cm; received in 14-38% of 0.5 s windows |
| Forward burst | 0.16 s, about 3 cm |
| Turn times | left A 0.262 s, B 0.213 s; right A 0.183 s, B 0.182 s |
| Light vs distance | about 1/d^2 (k = 14400, p = 2, d0 = 5) |
| Ambient light | 6-9, drifts over time |
| Light sensor angle | flat up to +-60 deg (46, 45.6, 52.4, 48.6 at 0/30/45/60 deg), about 6-7 at 90 deg; sim uses cos^1.15 |
| Flashlight beam | very narrow: 76.6 at 0 deg, 13.2 at 20 deg, ambient from 40 deg |

The sim lamp is isotropic.

## 4. Methods

- IPPO with shared policy; deployed net `config/train/ppo_small.yaml` (frame stack 2, MLP [24,24], about 1.1k weights, 2M steps). A 64x64 net does not fit in Codey memory.
- Baselines: greedy (scan and go) and reactive (Boids-like).
- Metrics: success rate (Wilson 95% interval), steps to finish, robot-robot collisions. 200 episodes per level, 3 training seeds.

## 5. Deployment

`scripts/build_robot_policy.py` exports weights and calibrated timings to MicroPython (`robot/run_policy.py`). No IR signal from the other robot is used in the final policy (N).

## 6. Results

Sim N levels: PPO 1.000 / 0.995 / 0.997, greedy 0.970 / 0.780 / 0.675. R is about N. Real robots (both reached): lamp PPO 9/9 vs greedy 0/5; flashlight PPO 4/10 vs 0/10; any robot: flashlight 10/10 vs 0/10. Details and limits: README.md, `docs/real-experiments.md`.

## 7. Resolved open questions

- Are two robots enough to reach the light with local sensors only? Yes, in the sim and in the lamp condition.
- Does the IR signal from the other robot help? No in the sim (R is about N), and the real link is unreliable.
- Does the sim transfer to the robots? Partly: well for a wide lamp, the gap is large for a narrow beam.

## 8. Out of scope

Moving obstacles, a smart target, computer vision, more than two robots.

## Changelog

- v0.5 (midterm): C levels, sim only, sim-to-real planned.
- v1.0 (final): R/N levels, ppo_small, deployment, real-robot experiments, updated calibration.
