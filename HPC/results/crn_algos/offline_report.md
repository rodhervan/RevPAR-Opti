# Offline learning from the hotel's history (pre-registration §16.7)

Fixed-customer nights 70000-70199; relative profit per night, 95% bootstrap interval (seeds, then nights; paired by night). BC and CQL: 30 seeds, final checkpoint, no tuning.

- v2_medium_R1_kall: profit/night history 23,033, fair DLP 23,271, BC 23,311, CQL 23,411, PPO 23,556
- v2_loose_R1_kall: profit/night history 26,566, fair DLP 26,800, BC 26,563, CQL 26,423, PPO 28,864
- v2_tight_R1_kall: profit/night history 17,814, fair DLP 18,055, BC 18,292, CQL 18,158, PPO 18,764
- v2_medium_R0_kall: profit/night history 22,517, fair DLP 22,808, BC 22,812, CQL 22,893, PPO 22,776
- v2_loose_R0_kall: profit/night history 21,692, fair DLP 21,823, BC 21,627, CQL 21,425, PPO 23,258
- v2_tight_R0_kall: profit/night history 18,019, fair DLP 18,250, BC 18,436, CQL 18,263, PPO 19,040

| market | learner | vs history | vs fair DLP | vs PPO |
|---|---|---|---|---|
| v2_medium_R1_kall | BC | +1.21% [+0.67%, +1.74%] | +0.18% [-0.27%, +0.63%] | -1.04% [-1.64%, -0.42%] |
| v2_medium_R1_kall | CQL | +1.64% [+1.18%, +2.12%] | +0.61% [+0.20%, +1.01%] | -0.61% [-1.20%, -0.02%] |
| v2_loose_R1_kall | BC | -0.01% [-0.71%, +0.71%] | -0.88% [-1.50%, -0.26%] | -7.96% [-8.86%, -7.08%] |
| v2_loose_R1_kall | CQL | -0.54% [-1.31%, +0.20%] | -1.41% [-2.05%, -0.79%] | -8.46% [-9.48%, -7.47%] |
| v2_tight_R1_kall | BC | +2.68% [+2.25%, +3.11%] | +1.31% [+1.02%, +1.61%] | -2.51% [-3.20%, -1.76%] |
| v2_tight_R1_kall | CQL | +1.93% [+1.51%, +2.37%] | +0.57% [+0.26%, +0.90%] | -3.22% [-3.93%, -2.48%] |
| v2_medium_R0_kall | BC | +1.31% [+0.70%, +1.93%] | +0.01% [-0.45%, +0.46%] | +0.16% [-1.00%, +1.40%] |
| v2_medium_R0_kall | CQL | +1.67% [+1.02%, +2.34%] | +0.37% [-0.10%, +0.83%] | +0.52% [-0.56%, +1.70%] |
| v2_loose_R0_kall | BC | -0.29% [-1.15%, +0.55%] | -0.90% [-1.56%, -0.25%] | -7.02% [-8.25%, -5.76%] |
| v2_loose_R0_kall | CQL | -1.22% [-2.10%, -0.34%] | -1.82% [-2.59%, -1.07%] | -7.88% [-9.13%, -6.64%] |
| v2_tight_R0_kall | BC | +2.31% [+1.96%, +2.66%] | +1.01% [+0.71%, +1.32%] | -3.17% [-3.94%, -2.34%] |
| v2_tight_R0_kall | CQL | +1.35% [+0.96%, +1.72%] | +0.06% [-0.30%, +0.42%] | -4.08% [-4.91%, -3.18%] |

## Reading (§16.7)

- Improves on the hotel's practice (>= 1% above the history, interval excluding 0): BC in 4/6, CQL in 4/6 markets.
- CQL at or above PPO (interval not below 0): 1/6 markets -> does not match simulator-trained RL; training in a simulator adds the difference to PPO.
