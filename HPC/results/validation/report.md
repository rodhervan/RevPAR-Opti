# Validation of the trained markets (pre-registration §19)

Hold-out rows of §7 (tolerances as there; a market passes with 4 of 5). Pass-through: one-day comp-set pass-through, simulated tape (no pair FE; comp set = the other three hotels).
NYC through 2026-10-27: primary +0.047 [-0.015, +0.110], market control +0.114 [+0.054, +0.173].

| market | slot | H1 | H2 | H3 | H4 | H5 | passed | verdict | pass-through [95% CI] | occupancy |
|---|---|---|---|---|---|---|---|---|---|---|
| medium_R1 | pace | ✓ 0.104 | ✗ 0.080 | ✓ 0.693 | ✓ -0.017 | ✓ 0.038 | 4/5 | pass | +0.297 [+0.265, +0.329] | 0.816 |
| medium_R1 | ppo | ✗ 0.097 | ✗ 0.086 | ✓ 0.549 | ✓ -0.031 | ✗ 0.005 | 2/5 | fail | +0.333 [+0.299, +0.367] | 0.828 |
| loose_R1 | pace | ✓ 0.111 | ✗ 0.103 | ✗ 0.492 | ✓ -0.004 | ✗ 0.000 | 2/5 | fail | +0.327 [+0.289, +0.365] | 0.657 |
| loose_R1 | ppo | ✓ 0.102 | ✓ 0.117 | ✓ 0.566 | ✓ -0.040 | ✗ 0.002 | 4/5 | pass | +0.308 [+0.272, +0.345] | 0.659 |
| tight_R1 | pace | ✗ 0.085 | ✓ 0.102 | ✗ 0.884 | ✓ -0.004 | ✗ 0.323 | 2/5 | fail | +0.410 [+0.369, +0.451] | 0.930 |
| tight_R1 | ppo | ✓ 0.103 | ✗ 0.067 | ✓ 0.620 | ✓ -0.004 | ✗ 0.347 | 3/5 | fail | +0.233 [+0.190, +0.276] | 0.962 |
| medium_R0 | pace | ✓ 0.183 | ✗ 0.182 | ✓ 0.604 | ✗ 0.023 | ✗ 0.216 | 2/5 | fail | +0.022 [-0.047, +0.092] | 0.888 |
| medium_R0 | ppo | ✓ 0.184 | ✓ 0.343 | ✓ 0.572 | ✗ -0.055 | ✗ 0.237 | 3/5 | fail | +0.056 [+0.009, +0.103] | 0.883 |
| loose_R0 | pace | ✗ 0.259 | ✗ 0.258 | ✗ 0.242 | ✓ -0.004 | ✓ 0.037 | 2/5 | fail | +0.056 [-0.022, +0.134] | 0.805 |
| loose_R0 | ppo | ✓ 0.197 | ✓ 0.198 | ✗ 0.433 | ✗ -0.069 | ✓ 0.043 | 3/5 | fail | -0.258 [-0.323, -0.193] | 0.807 |
| tight_R0 | pace | ✗ 0.216 | ✗ nan | ✗ 0.953 | ✓ -0.002 | ✗ 0.314 | 1/5 | fail | +0.059 [-0.025, +0.144] | 0.915 |
| tight_R0 | ppo | ✗ 0.264 | ✗ nan | ✓ 0.578 | ✓ -0.031 | ✗ 0.318 | 2/5 | fail | +0.034 [-0.041, +0.108] | 0.957 |

Hold-out rows (empirical value; tolerance):

- H1: IQR/median, leads 11-20 (mid-window, matched N=4) (NYC 0.150; within 35% of matched empirical)
- H2: IQR/median, leads 0-2 vs mid-window (NYC 0.173; higher than mid-window)
- H3: share of increases, pair ending at lead 14 (11-20 bucket) (NYC 0.552; 0.50 to 0.70)
- H4: median pct change inside 10 days (NYC 0.000; -0.05 to 0.02)
- H5: sell-out / closure share (NYC 0.045; 0.02 to 0.10 (re-based, see preregistration deviations))

Calibration moments (descriptive; NYC vs each market with the pace slot):

| moment | NYC | medium_R1 | loose_R1 | tight_R1 | medium_R0 | loose_R0 | tight_R0 |
|---|---|---|---|---|---|---|---|
| share_unchanged | 0.073 | 0.056 | 0.054 | 0.126 | 0.062 | 0.035 | 0.089 |
| pct_q05 | -0.240 | -0.251 | -0.320 | -0.216 | -0.292 | -0.537 | -0.175 |
| pct_q25 | -0.090 | -0.092 | -0.105 | -0.092 | -0.092 | -0.223 | -0.092 |
| pct_q50 | 0.000 | -0.002 | -0.009 | 0.029 | 0.043 | -0.092 | 0.067 |
| pct_q75 | 0.083 | 0.107 | 0.096 | 0.244 | 0.202 | 0.133 | 0.367 |
| pct_q95 | 0.330 | 0.451 | 0.317 | 0.735 | 0.515 | 0.738 | 0.801 |
| share_drop_gt20 | 0.082 | 0.067 | 0.117 | 0.062 | 0.107 | 0.270 | 0.029 |
| share_rise_gt20 | 0.108 | 0.176 | 0.143 | 0.300 | 0.282 | 0.213 | 0.349 |
