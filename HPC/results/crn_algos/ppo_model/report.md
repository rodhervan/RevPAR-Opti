# Matched-model control (pre-registration §17.2)

PPO-modelo: PPO with the §14 settings trained against rivals priced by the estimated rate-shopper model, evaluated in the true market. Fixed-customer nights; positive = PPO-modelo earns more.

| market | PPO-modelo seeds | profit/night | vs fair SAA | vs strongest §17.3 planner (100 nights) | vs §14 PPO |
|---|---|---|---|---|---|
| v2_medium_R0_kall | 30 | 22,250 | -4.10% [-5.38%, -2.89%] | -5.68% [-7.47%, -3.98%] (SAA50-3p (justo)) | -2.31% [-3.13%, -1.56%] |
| v2_loose_R1_kall | 30 | 27,845 | -2.54% [-3.36%, -1.73%] | -3.89% [-5.04%, -2.74%] (SAA50 (justo)) | -3.53% [-4.20%, -2.92%] |
