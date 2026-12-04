# Standalone LSTM forecaster with classical planners (pre-registration §17.4)

Fixed-customer nights 70000-70199. Differences are relative profit per night. LSTM planner vs its filter-based counterpart: paired bootstrap over nights. PPO (§14 lagged, 30 seeds) vs planner: bootstrap over seeds, then nights. Descriptive, no decision rule.

## Profit

| market | DLP-LSTM vs fair DLP | SAA-LSTM vs fair SAA | PPO vs DLP-LSTM | PPO vs SAA-LSTM | PPO vs fair SAA |
|---|---|---|---|---|---|
| v2_medium_R1_kall (30 seeds) | -0.14% [-0.55%, +0.28%] | +0.98% [+0.26%, +1.72%] | +1.36% [+0.66%, +2.05%] | +2.82% [+2.10%, +3.54%] | +3.83% [+3.05%, +4.62%] |
| v2_loose_R1_kall (30 seeds) | +0.18% [-0.46%, +0.82%] | -0.21% [-0.92%, +0.48%] | +7.53% [+6.47%, +8.64%] | +1.26% [+0.58%, +1.95%] | +1.04% [+0.34%, +1.73%] |
| v2_tight_R1_kall (30 seeds) | -1.14% [-1.55%, -0.74%] | +3.48% [+2.46%, +4.51%] | +5.12% [+4.21%, +6.00%] | +0.91% [+0.11%, +1.67%] | +4.42% [+3.33%, +5.57%] |
| v2_medium_R0_kall (30 seeds) | -0.56% [-1.03%, -0.08%] | -0.42% [-1.31%, +0.52%] | +0.43% [-0.88%, +1.66%] | -1.41% [-2.38%, -0.46%] | -1.83% [-2.89%, -0.76%] |
| v2_loose_R0_kall (30 seeds) | -0.85% [-1.56%, -0.15%] | -0.26% [-1.30%, +0.77%] | +7.49% [+5.98%, +9.01%] | +0.40% [-0.80%, +1.57%] | +0.14% [-1.09%, +1.33%] |
| v2_tight_R0_kall (30 seeds) | -1.57% [-1.90%, -1.25%] | +1.58% [+0.69%, +2.51%] | +5.98% [+5.03%, +6.91%] | +1.51% [+0.67%, +2.41%] | +3.11% [+2.10%, +4.19%] |

## Forecast accuracy (RMSE of the log demand level of the period being priced)

Same trajectory for both (the DLP-LSTM prices). Interval: bootstrap over nights of the RMSE difference LSTM minus filter.

| market | nights | LSTM | particle filter | LSTM - filter [95% CI] | DLP-LSTM profit replayed exactly |
|---|---|---|---|---|---|
| v2_medium_R1_kall | 200 | 0.078 | 0.125 | -0.047 [-0.054, -0.041] | 100% |
| v2_loose_R1_kall | 200 | 0.081 | 0.120 | -0.039 [-0.045, -0.033] | 100% |
| v2_tight_R1_kall | 200 | 0.078 | 0.168 | -0.091 [-0.100, -0.081] | 100% |
| v2_medium_R0_kall | 200 | 0.133 | 0.133 | +0.000 [-0.006, +0.007] | 100% |
| v2_loose_R0_kall | 200 | 0.136 | 0.126 | +0.009 [+0.002, +0.017] | 100% |
| v2_tight_R0_kall | 200 | 0.139 | 0.174 | -0.035 [-0.043, -0.026] | 100% |
