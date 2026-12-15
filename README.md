# CATaclysm

Two Codey Rocky robots reach a light source using only local sensors: no camera, no map, no central controller. One shared policy is trained with IPPO in a PettingZoo simulator (SwarmEnv) calibrated on our own measurements, then deployed on the real robots.

Course project, "Artificial Intelligence" (Ukrainian Catholic University, Faculty of Applied Sciences, 2026).
Team: Yuliia Sova ([@JuliaSovaO](https://github.com/JuliaSovaO)), Oksana Dziuba ([@Dandaizyer](https://github.com/Dandaizyer)).

**Status: final.** Simulation, training, deployment on the robots and real-robot experiments are done. Poster and slides: see `docs/report.md`.

## Task

- Goal: both robots end up within 20 cm of the light within 300 steps (60 s in the sim, 120 s on the robots).
- Sensors per robot: IR obstacle sensor (front, binary), head light sensor, IR link to the other robot, own last action.
- Actions: forward burst, turn left, turn right, stop.
- Observation: 8 numbers (ir_front, light, light_delta, mate_ir, last action one-hot), stacked over 2 frames for the deployed net.

## Approach

1. **Measurements on the robots** (`data/measurements/`): IR obstacle threshold, IR link range, motion timing, light law, light sensor angular response, flashlight beam profile, ambient drift.
2. **Simulator** `SwarmEnv` (PettingZoo parallel API), parameters in `config/env/*.yaml`, calibrated on those measurements.
3. **Training**: IPPO with a shared policy (`cataclysm/train/ppo.py`). Midterm net: frame stack 4, MLP 64x64. Deployed net `config/train/ppo_small.yaml`: frame stack 2, MLP [24,24], about 1.1k weights, because a 64x64 net gave `MemoryError` on the Codey board.
4. **Deployment**: `scripts/build_robot_policy.py` turns a checkpoint into a MicroPython script (`robot/run_policy.py` template); the IR link uses a simple ALOHA-style scheme.
5. **Baselines** without learning: `greedy` (scan and go to the light) and `reactive` (Boids-like rules).

### Levels

| Level | Meaning |
|---|---|
| C0, C1, C2 | midterm, calibrated sim (C0: one robot enough, C1: both must reach, C2: + 2-4 obstacles and motion noise) |
| R0, R1, R2 | final, with the IR signal from the other robot (`mate_ir`) |
| N0, N1, N2 | final, `mate_ir` disabled; this is what runs on the robots |

At level 0 one robot is enough (`capture_min_hunters: 1`); at levels 1 and 2 both robots must reach the light.

## Results

### Simulation (200 episodes per level, PPO = 3 seeds, 600 episodes)

| Level | Greedy | Reactive | PPO (R) | PPO (N) |
|---|---|---|---|---|
| level 0 | 0.975 | 0.980 | 1.000 | 1.000 |
| level 1 | 0.775 | 0.840 | 0.998 | 0.995 |
| level 2 | 0.715 | 0.730 | 0.993 | 0.997 |

(Greedy N: 0.970 / 0.780 / 0.675.) Mean steps to finish, N levels: PPO 57 / 77 / 115, greedy 143 / 242 / 314. Robot-robot collisions per episode, N levels: PPO 0.7 / 3.8 / 3.2, greedy 6.5 / 27.2 / 14.4.
R is about N, so the IR signal from the other robot gives no gain in the sim, and the N policy is deployed.

### Real robots

Arena 175x200 cm (the sim arena is 200x200 cm). Limit 120 s. Success "any" = at least one robot within 20 cm of the light, "both" = both robots. Same start positions for greedy and PPO. The deployed policy is the N2 one.

| Condition | Policy | Any robot | Both robots | Collisions per run |
|---|---|---|---|---|
| A: narrow flashlight at the arena edge, starts in a +-15 deg cone, 80-160 cm away (10 runs each) | greedy | 0/10 | 0/10 | 1.6 |
| | PPO | 10/10 | 4/10 | 1.0 |
| B: round LED lamp, 4 obstacles, starts 45-85 cm away (PPO 9, greedy 5 runs) | greedy | 1/5 | 0/5 | 1.4 |
| | PPO | 9/9 | 9/9 | 2.4 |

Fisher exact test: condition B both PPO 9/9 vs greedy 0/5, p < 0.001; condition A any 10/10 vs 0/10, p < 0.001; condition A both 4/10 vs 0/10, p = 0.087 (not significant). Matching sim levels: real "both" with lamp and obstacles corresponds to sim level 2 (greedy 0.675, PPO 0.997), flashlight "both" to level 1 (0.78 / 0.995), "any" to level 0. The gap between sim and real is largest for the narrow flashlight. Collisions on the robots include hits on walls, obstacles and the lamp, so they are not comparable with the sim numbers.
Per-run data: `data/real_runs/*.csv`.

## Limitations

- Few real runs (5-10 per cell), wide intervals; one run of the lamp series is missing.
- The flashlight beam is very narrow (76.6 at 0 deg, 13.2 at 20 deg, ambient from 40 deg), so a robot outside the beam sees only ambient light. The sim lamp is isotropic, which is why condition A has the largest sim-to-real gap.
- The head light sensor is flat up to +-60 deg, so the direction to the light is poorly defined; the sim uses cos^1.15.
- The IR link between robots is received in only 14-38% of 0.5 s windows, so the signal from the other robot was not used.
- Obstacles on the real arena were placed by hand (chair legs), the arena has borders that the sim does not model.
- Not done: moving obstacles, a smart target. A quick sandbox variant with a narrow beam in the sim (levels M) was tried with one seed and is not part of the results.

## Run it

```bash
python -m venv .venv
.venv\Scripts\activate          # Linux/macOS: source .venv/bin/activate
pip install -e .[dev]
pytest                           # 39 tests
```

Train (final, deployed net):

```bash
python -m cataclysm.train.ppo --config config/train/ppo_small.yaml --levels N0,N1,N2 --seed $S --out models_N
```

Midterm levels: `python -m cataclysm.train.ppo --seed $S --levels C0,C1,C2`.

Evaluate and aggregate:

```bash
python -m cataclysm.eval.run_eval --policy greedy --label greedy --level N2 --episodes 200 --out results/greedy_N2.csv
python -m cataclysm.eval.run_eval --policy ppo:models_N/ippo_seed0/best.pt --label ppo --train-seed 0 --level N2 --episodes 200 --out results/ppo_N2_s0.csv
python -m cataclysm.eval.table results/*.csv
```

Build and flash a robot policy, then run the real experiments: `docs/real-experiments.md`.

## Repository layout

```
cataclysm/      simulator, baselines, training, evaluation
config/         env/*.yaml (levels), train/*.yaml
robot/          MicroPython scripts for Codey Rocky
scripts/        policy build, real-run analysis, figures
data/           measurements/, real_runs/, start positions (see data/README.md)
docs/           SPEC, real-experiments, report, proposal, poster, slides
tests/          unit tests
```

## AI usage

We used Claude (Anthropic) as an assistant: it helped write and refactor code and explained methods. Measurements on the robots, training runs, real-robot experiments and checking of all numbers were done by us. Everything in this repo was reviewed by the team.

## Contribution statement

- **Oksana Dziuba** (until the midterm): measurements on the robots, calibrated levels C0-C2, PPO training and evaluation, result tables, README.
- **Yuliia Sova**: repository skeleton, SPEC, midterm presentation; after the midterm: new measurements and calibration, levels R and N, policy build and firmware, real-robot experiments, analysis, poster, final documentation.

Both authors agree with this split.

## License and data

Data are our own measurements and runs; no personal data, no scraped data. See `data/README.md`.
