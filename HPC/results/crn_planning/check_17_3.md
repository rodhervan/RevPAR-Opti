# Planner strength check (pre-registration §17.3)

Fixed-customer nights 70000-70099. Differences are relative profit per night. Variant vs fair SAA: paired bootstrap over nights. PPO (§14 lagged, 30 seeds) vs planner: bootstrap over seeds, then nights.

## v2_medium_R0_kall (PPO seeds: 30)

| planner | profit/night | vs fair SAA [95% CI] | PPO vs planner [95% CI] |
|---|---|---|---|
| SAA (justo) | 23,311 | — | -2.17% [-3.73%, -0.62%] |
| SAA50 (justo) | 23,563 | +1.07% [-0.18%, +2.33%] | -3.20% [-4.94%, -1.49%] |
| SAA50-3p (justo) | 23,671 | +1.53% [+0.32%, +2.75%] | -3.65% [-5.15%, -2.13%] |
| SAA50-3p-riv (justo) | 23,603 | +1.25% [-0.04%, +2.53%] | -3.39% [-4.90%, -1.91%] |

PPO profit/night on these nights: 22,806.

## v2_loose_R1_kall (PPO seeds: 30)

| planner | profit/night | vs fair SAA [95% CI] | PPO vs planner [95% CI] |
|---|---|---|---|
| SAA (justo) | 28,496 | — | +0.40% [-0.62%, +1.47%] |
| SAA50 (justo) | 28,727 | +0.82% [-0.21%, +1.88%] | -0.40% [-1.43%, +0.65%] |
| SAA50-3p (justo) | 28,721 | +0.81% [+0.04%, +1.61%] | -0.38% [-1.19%, +0.47%] |
| SAA50-3p-riv (justo) | 28,483 | -0.06% [-1.24%, +1.10%] | +0.47% [-0.64%, +1.68%] |

PPO profit/night on these nights: 28,611.

