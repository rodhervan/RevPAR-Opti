# Value of the competitor price tape (Demand v2 grid)

Material = VOI_full >= 3% and paired 95% bootstrap CI excludes 0. EVPI uses the informed rollout benchmark (not a proven ceiling).

| cell | tightness | roster | sigma | Pi_blind | VOI_full | 95% CI | VOI_lagged | EVPI (bench) | blind vs fixed best | blind vs replay | material | seeds (blind/full) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| v2_loose_R0 | loose | R0 | sigma_hat | 23,114 | +4.5% | [+2.8%, +6.2%] | +nan% | -6.6% | +4.3% | +6.3% | True | 2/2 |
| v2_medium_R0 | medium | R0 | sigma_hat | 22,210 | +1.1% | [-0.3%, +2.4%] | +nan% | +2.6% | +3.2% | +4.9% | False | 2/2 |
| v2_tight_R0 | tight | R0 | sigma_hat | 18,850 | +0.6% | [-0.1%, +1.3%] | +nan% | -0.3% | +6.6% | +9.6% | False | 2/2 |
| v2_loose_R1 | loose | R1 | sigma_hat | 28,657 | +5.4% | [+4.0%, +6.7%] | +nan% | -3.8% | +16.3% | +18.4% | True | 2/2 |
| v2_medium_R1 | medium | R1 | sigma_hat | 22,310 | +9.1% | [+8.1%, +10.2%] | +7.0% | -0.4% | +11.8% | +14.8% | True | 3/3 |
| v2_tight_R1 | tight | R1 | sigma_hat | 18,382 | +0.9% | [+0.0%, +1.7%] | +nan% | +0.2% | +5.5% | +8.7% | False | 2/2 |
| v2_medium_R1_sigma0 | medium | R1 | sigma_0 | 22,642 | +6.1% | [+5.1%, +7.2%] | +nan% | -0.7% | +13.9% | +16.6% | True | 2/2 |
| v2_medium_R1_sigmahi | medium | R1 | sigma_hi | 21,551 | +10.7% | [+7.4%, +14.1%] | +nan% | +1.5% | +8.2% | +7.9% | True | 2/2 |

## Hypothesis verdicts (§8 rules)

- **H2_rival_informedness**: inconclusive  (['inconclusive', 'supported', 'inconclusive'])
- **H3_tightness_R1**: contradicted  (['contradicted', 'supported'])
- **H3_tightness_R0**: contradicted  (['inconclusive', 'contradicted'])
- **H4_volatility**: inconclusive  (['inconclusive', 'supported'])
- **H5_lag**: consistent  ({'voi_lagged': 0.06977890933249276, 'voi_full': 0.09083630271665721})
- **H1_baseline_v1_evidence**: not tested in v2 grid; v1 result stands  ({'sigma0_informed_rivals_voi_full': 0.06095030392741241})
