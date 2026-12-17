## Tracking results

| run | robot | path | speed | controller | n | rms_pos_mm | max_pos_mm | rms_th_deg | solve_ms_mean | solve_ms_p95 | solve_ok | barrier_frac |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 20261204_track_01 | 0 | circle | mid | nominal | 1960 | 58.80 | 99.90 | 33.42 | 3.26 | 7.12 | 1.00 | 0.27 |
| 20261204_track_01 | 0 | circle | mid | gp | 980 | 57.72 | 183.51 | 66.69 | 30.42 | 54.68 | 1.00 | 0.28 |
| 20261204_track_01 | 0 | circle | mid | nn | 980 | 75.09 | 192.90 | 79.11 | 7.18 | 12.03 | 1.00 | 0.34 |
| 20261204_track_01 | 1 | circle | fast | nominal | 1404 | 66.55 | 117.42 | 29.85 | 3.03 | 7.04 | 1.00 | 0.42 |
| 20261204_track_01 | 1 | circle | fast | gp | 702 | 80.13 | 186.17 | 86.36 | 29.85 | 56.34 | 1.00 | 0.30 |
| 20261204_track_01 | 1 | circle | fast | nn | 702 | 60.64 | 164.72 | 70.62 | 7.03 | 11.93 | 1.00 | 0.35 |
| 20261204_track_01 | 2 | figure8 | fast | nominal | 3740 | 73.44 | 293.37 | 48.19 | 2.46 | 5.59 | 1.00 | 0.40 |
| 20261204_track_01 | 2 | figure8 | fast | gp | 1870 | 167.54 | 525.48 | 84.70 | 30.96 | 57.45 | 1.00 | 0.32 |
| 20261204_track_01 | 2 | figure8 | fast | nn | 1870 | 320.38 | 644.85 | 143.66 | 2.36 | 2.66 | 1.00 | 0.55 |

## Change vs nominal MPC

| run | robot | path | speed | controller | nominal_mm | this_mm | change_pct |
|---|---|---|---|---|---|---|---|
| 20261204_track_01 | 0 | circle | mid | gp | 58.8 | 57.7 | -1.8 |
| 20261204_track_01 | 0 | circle | mid | nn | 58.8 | 75.1 | 27.7 |
| 20261204_track_01 | 1 | circle | fast | gp | 66.6 | 80.1 | 20.4 |
| 20261204_track_01 | 1 | circle | fast | nn | 66.6 | 60.6 | -8.9 |
| 20261204_track_01 | 2 | figure8 | fast | gp | 73.4 | 167.5 | 128.1 |
| 20261204_track_01 | 2 | figure8 | fast | nn | 73.4 | 320.4 | 336.2 |
