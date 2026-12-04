# Validation market with and without the consideration cutoff (frozen parameters, no retuning)

| moment | empirical | k = 3 | k = all |
|---|---|---|---|
| share_unchanged | 0.073 | 0.075 | 0.064 |
| pct_q05 | -0.240 | -0.251 | -0.251 |
| pct_q25 | -0.090 | -0.092 | -0.092 |
| pct_q50 | 0.000 | -0.000 | 0.000 |
| pct_q75 | 0.083 | 0.108 | 0.125 |
| pct_q95 | 0.330 | 0.572 | 0.572 |
| share_drop_gt20 | 0.082 | 0.074 | 0.077 |
| share_rise_gt20 | 0.108 | 0.186 | 0.189 |
| calibration distance | 0 | 30.7 | 31.7 |
| occupancy, all rules (target 0.841) | | 0.824 | 0.835 |
| sell-out share, loose | 0.045 | 0.006 | 0.004 |
| sell-out share, medium | 0.045 | 0.035 | 0.031 |
| sell-out share, tight | 0.045 | 0.456 | 0.400 |

Hold-out rows (§7 tolerances):

| moment | empirical | k = 3 | k = all |
|---|---|---|---|
| IQR/median, leads 11-20 (mid-window, matched N=4) | 0.150 | 0.111 (pass) | 0.115 (pass) |
| IQR/median, leads 0-2 vs mid-window | 0.173 | 0.098 (FAIL) | 0.101 (FAIL) |
| share of increases, pair ending at lead 14 (11-20 bucket) | 0.552 | 0.678 (pass) | 0.694 (pass) |
| median pct change inside 10 days | 0.000 | -0.022 (pass) | -0.006 (pass) |
| sell-out / closure share | 0.045 | 0.035 (pass) | 0.037 (pass) |
