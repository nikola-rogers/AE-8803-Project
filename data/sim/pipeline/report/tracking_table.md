## Tracking results

| run | robot | path | speed | controller | n | rms_pos_mm | max_pos_mm | rms_th_deg | solve_ms_mean | solve_ms_p95 | solve_ok | barrier_frac |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| track | 0 | circle | mid | nominal | 1960 | 1.49 | 3.25 | 1.42 | 2.77 | 2.88 | 1.00 | 0.00 |
| track | 0 | circle | mid | gp | 980 | 0.81 | 2.10 | 1.49 | 6.15 | 8.68 | 1.00 | 0.00 |
| track | 0 | circle | mid | nn | 980 | 0.87 | 2.42 | 1.44 | 3.35 | 3.69 | 1.00 | 0.00 |
| track | 1 | circle | fast | nominal | 1404 | 2.06 | 3.86 | 1.70 | 3.21 | 3.61 | 1.00 | 0.00 |
| track | 1 | circle | fast | gp | 702 | 0.81 | 1.98 | 1.96 | 6.45 | 8.32 | 1.00 | 0.00 |
| track | 1 | circle | fast | nn | 702 | 0.98 | 2.75 | 1.90 | 3.84 | 4.39 | 1.00 | 0.00 |
| track | 2 | figure8 | fast | nominal | 3740 | 1.58 | 3.53 | 1.42 | 2.83 | 3.16 | 1.00 | 0.00 |
| track | 2 | figure8 | fast | gp | 1870 | 1.05 | 2.71 | 1.48 | 6.00 | 8.37 | 1.00 | 0.00 |
| track | 2 | figure8 | fast | nn | 1870 | 1.05 | 2.60 | 1.43 | 3.42 | 3.70 | 1.00 | 0.00 |

## Change vs nominal MPC

| run | robot | path | speed | controller | nominal_mm | this_mm | change_pct |
|---|---|---|---|---|---|---|---|
| track | 0 | circle | mid | gp | 1.5 | 0.8 | -45.4 |
| track | 0 | circle | mid | nn | 1.5 | 0.9 | -42.0 |
| track | 1 | circle | fast | gp | 2.1 | 0.8 | -60.6 |
| track | 1 | circle | fast | nn | 2.1 | 1.0 | -52.4 |
| track | 2 | figure8 | fast | gp | 1.6 | 1.1 | -33.7 |
| track | 2 | figure8 | fast | nn | 1.6 | 1.0 | -33.8 |
