# Exploratory results (pre-registration §12)

Exploratory, not pre-registered. VIC = mean profit under the regime / blind - 1. Two-level CI resamples training seeds, then nights (§12). Material = VIC >= 3% and the two-level CI excludes 0.

## E1. Consideration set: k = 3 (grid) vs k = all

| cell | regime | VIC | two-level 95% CI | row CI (§8) | seeds r/blind | material |
|---|---|---|---|---|---|---|
| v2_loose_R0 | full, k=3 | +4.5% | [+1.8%, +7.4%] | [+2.8%, +6.2%] | 2/2 | yes |
| v2_loose_R0_kall | full, k=all | +0.0% | [-3.1%, +3.1%] | [-1.3%, +1.3%] | 4/4 | no |
| v2_loose_R1 | full, k=3 | +5.4% | [+2.5%, +8.5%] | [+4.0%, +6.7%] | 2/2 | yes |
| v2_loose_R1_kall | full, k=all | +6.0% | [+3.8%, +8.5%] | [+5.0%, +7.1%] | 4/4 | yes |
| v2_medium_R0 | full, k=3 | +1.1% | [-0.7%, +2.9%] | [-0.2%, +2.4%] | 2/2 | no |
| v2_medium_R0_kall | full, k=all | +0.0% | [-1.6%, +1.6%] | [-0.9%, +1.0%] | 4/4 | no |
| v2_medium_R1 | full, k=3 | +9.1% | [+6.9%, +11.6%] | [+8.0%, +10.2%] | 3/3 | yes |
| v2_medium_R1_kall | full, k=all | +2.3% | [+1.1%, +3.7%] | [+1.6%, +3.1%] | 4/4 | no |
| v2_tight_R0 | full, k=3 | +0.6% | [-0.6%, +1.8%] | [-0.1%, +1.2%] | 2/2 | no |
| v2_tight_R0_kall | full, k=all | +0.7% | [-0.1%, +1.5%] | [+0.2%, +1.2%] | 4/4 | no |
| v2_tight_R1 | full, k=3 | +0.9% | [-0.5%, +2.1%] | [-0.0%, +1.7%] | 2/2 | no |
| v2_tight_R1_kall | full, k=all | +0.4% | [-0.7%, +1.6%] | [-0.2%, +1.0%] | 4/4 | no |

- Headline rule (medium R1, k=all: VIC >= 3%, CI excludes 0, 0.5-1.5x k=3): **NOT robust** (ratio 0.26)
- Capacity ordering R1, k=all (loose > tight): supported
- Capacity ordering R0, k=all (loose > tight): inconclusive

## E2. What the competitor prices carry (medium R1)

| cell | regime | VIC | two-level 95% CI | row CI (§8) | seeds r/blind | material |
|---|---|---|---|---|---|---|
| v2_medium_R1 | full | +9.1% | [+6.9%, +11.6%] | [+8.0%, +10.2%] | 3/3 | yes |
| v2_medium_R1 | rms_only | +8.6% | [+6.2%, +11.1%] | [+7.4%, +9.8%] | 2/2 | yes |
| v2_medium_R1 | no_rms | +5.0% | [+2.0%, +8.1%] | [+3.8%, +6.2%] | 2/2 | yes |
| v2_medium_R1 | oracle | +7.6% | [+5.0%, +10.2%] | [+6.4%, +8.9%] | 2/2 | yes |
- rms_only / full = 0.94 (demand channel dominant if >= 0.7)
- no_rms / full = 0.55 (positioning channel dominant if >= 0.7)
- VIPD_learned = +7.6%; full vs oracle: inconclusive (supported = prices worth more than demand knowledge)

## E6. What the prices carry where the value survives (loose R1, k = all)

| cell | regime | VIC | two-level 95% CI | row CI (§8) | seeds r/blind | material |
|---|---|---|---|---|---|---|
| v2_loose_R1_kall | full | +6.0% | [+3.8%, +8.5%] | [+5.0%, +7.1%] | 4/4 | yes |
| v2_loose_R1_kall | lagged | +5.4% | [+3.5%, +7.5%] | [+4.4%, +6.4%] | 4/4 | yes |
| v2_loose_R1_kall | rms_only | +5.7% | [+2.9%, +8.9%] | [+4.3%, +7.2%] | 2/2 | yes |
| v2_loose_R1_kall | no_rms | +5.4% | [+2.5%, +8.6%] | [+3.9%, +6.8%] | 2/2 | yes |
| v2_loose_R1_kall | oracle | +5.5% | [+2.5%, +8.9%] | [+4.0%, +7.1%] | 2/2 | yes |
- rms_only / full = 0.95 (demand channel dominant if >= 0.7)
- no_rms / full = 0.89 (positioning channel dominant if >= 0.7)
- lagged / full = 0.89 (yesterday's prices suffice if >= 0.7)
- VIPD_learned = +5.5%; full vs oracle: inconclusive

## E3. All seeds pooled (two-level CI), and the H1 cell

| cell | regime | VIC | two-level 95% CI | row CI (§8) | seeds r/blind | material |
|---|---|---|---|---|---|---|
| v2_loose_R0 | full | +4.5% | [+1.8%, +7.4%] | [+2.8%, +6.2%] | 2/2 | yes |
| v2_loose_R1 | full | +5.4% | [+2.5%, +8.5%] | [+4.0%, +6.7%] | 2/2 | yes |
| v2_medium_R0 | full | +1.1% | [-0.7%, +2.9%] | [-0.2%, +2.4%] | 2/2 | no |
| v2_medium_R1 | full | +9.1% | [+6.9%, +11.6%] | [+8.0%, +10.2%] | 3/3 | yes |
| v2_tight_R0 | full | +0.6% | [-0.6%, +1.8%] | [-0.1%, +1.2%] | 2/2 | no |
| v2_tight_R1 | full | +0.9% | [-0.5%, +2.1%] | [-0.0%, +1.7%] | 2/2 | no |
| v2_medium_R1_sigma0 | full | +6.1% | [+3.9%, +8.4%] | [+5.1%, +7.2%] | 2/2 | yes |
| v2_medium_R1_sigmahi | full | +10.7% | [+5.2%, +17.3%] | [+7.4%, +14.2%] | 2/2 | yes |
| v2_medium_R0_sigma0 | full | -0.2% | [-2.3%, +1.7%] | [-1.5%, +1.0%] | 2/2 | no |

Orderings with the §8 rule on two-level intervals:
- H2 (R1 > R0): loose inconclusive, medium supported, tight inconclusive
- H3 R1 (tight > medium > loose): contradicted, inconclusive
- H3 R0: inconclusive, inconclusive
- H4 (hi > hat > 0): inconclusive, inconclusive
- H1 (constant level, uninformed rivals: VIC < 3% or CI includes 0): **consistent**

## E4. Checkpoint rule (VIC_full under best, final, mean of both)

| cell | best | final | mean | max move (pp) | materiality changes |
|---|---|---|---|---|---|
| v2_loose_R0 | +4.5% | +5.8% | +5.1% | 1.3 | False |
| v2_loose_R1 | +5.4% | +5.3% | +5.3% | 0.1 | False |
| v2_medium_R0 | +1.1% | +0.4% | +0.8% | 0.6 | False |
| v2_medium_R1 | +9.1% | +8.5% | +8.8% | 0.6 | False |
| v2_medium_R1_sigma0 | +6.1% | +7.8% | +6.9% | 1.7 | False |
| v2_medium_R1_sigmahi | +10.7% | +7.0% | +8.8% | 3.8 | False |
| v2_tight_R0 | +0.6% | +0.7% | +0.6% | 0.2 | False |
| v2_tight_R1 | +0.9% | +0.9% | +0.9% | 0.0 | False |

- Checkpoint rule immaterial (material cells move <= 1.5 pp, no materiality change): **False**

## E5. Price sensitivity and late WTP (medium R1)

| cell | regime | VIC | two-level 95% CI | row CI (§8) | seeds r/blind | material |
|---|---|---|---|---|---|---|
| v2_medium_R1 (grid) | full | +9.1% | [+6.9%, +11.6%] | [+8.0%, +10.2%] | 3/3 | yes |
| v2_medium_R1_beta05 | full | +7.9% | [+5.4%, +10.7%] | [+6.7%, +9.1%] | 2/2 | yes |
| v2_medium_R1_wtplate | full | +5.6% | [+2.8%, +8.6%] | [+4.4%, +6.9%] | 2/2 | yes |

## X3. Base market (k = all): value of daily competitor prices and the deployable agent vs current practice

| cell | VIC_lagged | two-level 95% CI | seeds | material | base-market VIC_lagged | lagged agent vs fixed best | vs pace rule | vs real NYC path | beats all three |
|---|---|---|---|---|---|---|---|---|---|
| v2_loose_R1_kall | +5.4% | [+3.5%, +7.5%] | 4/4 | yes | — | +12.6% [+10.7%, +14.7%] | +21.0% [+18.4%, +23.7%] | +15.0% [+12.7%, +17.2%] | yes |
| v2_medium_R1_kall | +1.5% | [+0.1%, +2.8%] | 4/4 | no | — | +12.1% [+9.9%, +14.2%] | +14.9% [+12.3%, +17.4%] | +13.1% [+10.9%, +15.4%] | yes |
| v2_tight_R1_kall | -0.4% | [-1.9%, +1.1%] | 4/4 | no | — | +5.7% [+4.0%, +7.4%] | +14.6% [+12.5%, +16.7%] | +10.4% [+8.6%, +12.1%] | yes |
| v2_loose_R0_kall | -0.7% | [-4.2%, +2.8%] | 4/4 | no | — | +2.7% [-1.2%, +6.4%] | +13.5% [+8.8%, +17.9%] | +4.5% [+0.5%, +8.1%] | no |
| v2_medium_R0_kall | -0.1% | [-1.9%, +1.6%] | 4/4 | no | — | +5.5% [+3.2%, +7.7%] | +8.0% [+5.4%, +10.6%] | +5.7% [+3.5%, +7.8%] | yes |
| v2_tight_R0_kall | -0.5% | [-1.9%, +0.6%] | 4/4 | no | — | +7.0% [+5.2%, +8.8%] | +17.5% [+15.0%, +19.9%] | +8.6% [+6.5%, +10.9%] | yes |

## X2. Market elasticity -0.7 (+ late-WTP arm)

| cell | VIC_lagged | two-level 95% CI | seeds | material | base-market VIC_lagged | lagged agent vs fixed best | vs pace rule | vs real NYC path | beats all three |
|---|---|---|---|---|---|---|---|---|---|
| v2_medium_R1_x2 | +3.3% | [+1.3%, +5.7%] | 3/3 | yes | +1.5% | +14.2% [+11.7%, +16.7%] | +10.6% [+8.4%, +12.8%] | +13.6% [+11.3%, +15.9%] | yes |
| v2_loose_R1_x2 | +5.2% | [+1.6%, +8.8%] | 3/3 | yes | +5.4% | +15.5% [+12.4%, +18.5%] | +20.3% [+16.6%, +24.3%] | +18.7% [+15.2%, +22.6%] | yes |
| v2_medium_R0_x2 | +1.1% | [-1.6%, +4.1%] | 3/3 | no | -0.1% | +11.0% [+7.1%, +15.2%] | +5.9% [+2.6%, +9.1%] | +4.6% [+1.6%, +7.9%] | yes |
| v2_tight_R1_x2 | +0.7% | [-0.6%, +2.4%] | 3/3 | no | -0.4% | +0.8% [-0.5%, +2.6%] | +11.9% [+9.2%, +14.6%] | +2.4% [+0.1%, +4.6%] | no |
| v2_medium_R1_x2late | +3.4% | [+1.1%, +6.1%] | 2/2 | yes | +1.5% | +13.5% [+10.9%, +16.3%] | +6.9% [+4.8%, +9.2%] | +16.2% [+13.1%, +19.4%] | yes |
| v2_loose_R1_x2late | +3.1% | [+0.6%, +5.7%] | 2/2 | yes | +5.4% | +11.8% [+8.5%, +14.9%] | +16.7% [+13.1%, +20.2%] | +16.5% [+13.0%, +20.4%] | yes |

## X4. Realistic informed rival (noisy forecast, inventory-aware)

| cell | VIC_lagged | two-level 95% CI | seeds | material | base-market VIC_lagged | lagged agent vs fixed best | vs pace rule | vs real NYC path | beats all three |
|---|---|---|---|---|---|---|---|---|---|
| v2_medium_R1_kall_noisy | +0.9% | [-0.9%, +2.8%] | 3/3 | no | +1.5% | +12.8% [+10.4%, +15.4%] | +13.9% [+11.1%, +16.6%] | +11.6% [+9.3%, +14.0%] | yes |
| v2_loose_R1_kall_noisy | +5.6% | [+3.4%, +7.9%] | 3/3 | yes | +5.4% | +17.5% [+14.8%, +20.0%] | +19.4% [+16.4%, +22.4%] | +15.4% [+13.0%, +17.8%] | yes |
| v2_medium_R1_kall_inv | -0.2% | [-1.4%, +1.0%] | 3/3 | no | +1.5% | +11.7% [+9.6%, +13.9%] | +13.8% [+11.6%, +16.1%] | +11.8% [+9.8%, +13.8%] | yes |
| v2_loose_R1_kall_inv | +2.5% | [-0.4%, +5.5%] | 3/3 | no | +5.4% | +7.8% [+4.7%, +11.0%] | +14.2% [+10.9%, +17.6%] | +9.8% [+6.7%, +13.0%] | yes |

