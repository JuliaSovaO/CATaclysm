# Data

All data in this repo were collected by the team on the real robots and arena; nothing is scraped and there is no personal data.

- `measurements/`: calibration measurements (IR obstacle threshold, IR link, motion timing, light law, sensor angular response, flashlight beam profile, ambient light).
- `real_starts_cone.csv`: start positions and headings for condition A (narrow flashlight, +-15 deg cone, 80-160 cm).
- `real_starts_close.csv`: start positions for condition B (round lamp, 45-85 cm).
- `real_runs/{flashlight,lamp}_{greedy,ppo}.csv`: one row per run. Columns: `condition, policy, run, success, time_s, collisions, t_first_s, both_reached`. `success` = at least one robot within 20 cm; `both_reached` = both; `t_first_s` = time of the first arrival; `time_s` = run time (limit 120 s). Runs were timed by hand.
- Arena for real runs: 175x200 cm with borders. The simulator arena is 200x200 cm.
