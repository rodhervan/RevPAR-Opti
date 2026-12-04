# X1: agents run in markets they were not trained on (best checkpoints, 200 nights)

Transfer = profit relative to the target market's own agents (same regime). Robust = transfer interval above -5% and beats the target's best fixed price and pace rule.

| source | target | changed | regime | transfer [95% CI] | vs fixed best | vs pace | robust |
|---|---|---|---|---|---|---|---|
| v2_medium_R0 | v2_loose_R0 | capacity | blind | -17.4% [-20.0%, -14.6%] | -13.9% [-16.6%, -11.0%] | -7.8% [-11.1%, -4.2%] | no |
| v2_tight_R0 | v2_loose_R0 | capacity | blind | -21.0% [-23.8%, -18.2%] | -17.6% [-20.4%, -14.8%] | -11.8% [-14.9%, -8.3%] | no |
| v2_medium_R0 | v2_loose_R0 | capacity | full | -19.0% [-21.8%, -16.2%] | -11.8% [-14.6%, -9.0%] | -5.5% [-8.7%, -2.0%] | no |
| v2_tight_R0 | v2_loose_R0 | capacity | full | -21.6% [-24.4%, -18.9%] | -14.6% [-17.2%, -11.9%] | -8.5% [-11.6%, -5.4%] | no |
| v2_medium_R0_kall | v2_loose_R0_kall | capacity | blind | -15.9% [-18.8%, -13.1%] | -13.0% [-15.9%, -10.0%] | -3.9% [-7.4%, -0.4%] | no |
| v2_tight_R0_kall | v2_loose_R0_kall | capacity | blind | -16.8% [-19.4%, -14.2%] | -14.0% [-16.9%, -11.0%] | -5.0% [-8.3%, -1.5%] | no |
| v2_medium_R0_kall | v2_loose_R0_kall | capacity | full | -15.3% [-18.0%, -12.3%] | -12.4% [-15.0%, -9.7%] | -3.2% [-6.3%, -0.1%] | no |
| v2_tight_R0_kall | v2_loose_R0_kall | capacity | full | -17.0% [-20.2%, -13.7%] | -14.1% [-17.1%, -10.9%] | -5.2% [-8.7%, -1.8%] | no |
| v2_medium_R1 | v2_loose_R1 | capacity | blind | -10.2% [-14.2%, -6.5%] | +4.4% [-0.3%, +9.1%] | +2.6% [-1.5%, +6.5%] | no |
| v2_tight_R1 | v2_loose_R1 | capacity | blind | -34.2% [-40.6%, -27.7%] | -23.5% [-30.9%, -15.9%] | -24.9% [-32.1%, -17.6%] | no |
| v2_medium_R1 | v2_loose_R1 | capacity | full | -7.3% [-9.3%, -5.0%] | +13.6% [+9.4%, +18.0%] | +11.6% [+8.7%, +14.9%] | no |
| v2_tight_R1 | v2_loose_R1 | capacity | full | -45.5% [-52.5%, -38.5%] | -33.2% [-42.1%, -24.3%] | -34.4% [-43.0%, -25.9%] | no |
| v2_medium_R1_kall | v2_loose_R1_kall | capacity | blind | -4.2% [-6.6%, -1.8%] | +2.4% [-0.3%, +5.2%] | +10.0% [+7.0%, +13.1%] | no |
| v2_tight_R1_kall | v2_loose_R1_kall | capacity | blind | -26.0% [-30.3%, -22.1%] | -20.9% [-25.5%, -16.5%] | -15.0% [-20.2%, -10.4%] | no |
| v2_medium_R1_kall | v2_loose_R1_kall | capacity | full | -9.8% [-11.9%, -7.7%] | +2.2% [-0.4%, +4.8%] | +9.8% [+6.6%, +12.9%] | no |
| v2_tight_R1_kall | v2_loose_R1_kall | capacity | full | -38.5% [-40.2%, -36.5%] | -30.3% [-32.5%, -27.8%] | -25.1% [-27.6%, -22.4%] | no |
| v2_loose_R0 | v2_medium_R0 | capacity | blind | -4.6% [-6.9%, -2.2%] | -1.6% [-4.1%, +1.2%] | +2.1% [-0.0%, +4.2%] | no |
| v2_tight_R0 | v2_medium_R0 | capacity | blind | -7.0% [-9.5%, -4.1%] | -4.0% [-7.0%, -0.8%] | -0.5% [-3.6%, +2.8%] | no |
| v2_loose_R0 | v2_medium_R0 | capacity | full | -7.4% [-9.5%, -5.0%] | -3.4% [-5.8%, -0.6%] | +0.2% [-1.6%, +2.2%] | no |
| v2_tight_R0 | v2_medium_R0 | capacity | full | -5.6% [-7.3%, -3.8%] | -1.5% [-3.7%, +0.6%] | +2.2% [-0.1%, +4.4%] | no |
| v2_loose_R0_kall | v2_medium_R0_kall | capacity | blind | -4.6% [-6.8%, -2.3%] | +0.7% [-1.3%, +2.9%] | +3.1% [+0.8%, +5.5%] | no |
| v2_tight_R0_kall | v2_medium_R0_kall | capacity | blind | -2.7% [-4.4%, -1.1%] | +2.7% [+0.6%, +4.8%] | +5.2% [+2.7%, +7.7%] | yes |
| v2_loose_R0_kall | v2_medium_R0_kall | capacity | full | -3.1% [-5.7%, -0.4%] | +2.4% [+0.1%, +4.6%] | +4.9% [+2.2%, +7.3%] | no |
| v2_tight_R0_kall | v2_medium_R0_kall | capacity | full | -2.2% [-3.9%, -0.3%] | +3.4% [+1.1%, +5.5%] | +5.9% [+3.2%, +8.4%] | yes |
| v2_loose_R1 | v2_medium_R1 | capacity | blind | +3.7% [+1.5%, +5.9%] | +15.9% [+13.6%, +18.4%] | +16.5% [+14.1%, +19.0%] | yes |
| v2_tight_R1 | v2_medium_R1 | capacity | blind | -18.3% [-23.6%, -13.2%] | -8.7% [-14.7%, -2.6%] | -8.2% [-14.6%, -1.8%] | no |
| v2_loose_R1 | v2_medium_R1 | capacity | full | -4.9% [-5.9%, -3.8%] | +16.0% [+13.3%, +18.9%] | +16.6% [+14.3%, +19.0%] | no |
| v2_tight_R1 | v2_medium_R1 | capacity | full | -31.4% [-37.0%, -25.7%] | -16.3% [-23.5%, -9.0%] | -15.8% [-23.2%, -8.3%] | no |
| v2_loose_R1_kall | v2_medium_R1_kall | capacity | blind | -0.3% [-1.6%, +0.9%] | +10.1% [+8.4%, +11.9%] | +12.8% [+10.5%, +15.2%] | yes |
| v2_tight_R1_kall | v2_medium_R1_kall | capacity | blind | -16.2% [-19.6%, -13.2%] | -7.4% [-11.4%, -3.6%] | -5.1% [-9.4%, -1.2%] | no |
| v2_loose_R1_kall | v2_medium_R1_kall | capacity | full | -4.9% [-6.9%, -2.8%] | +7.6% [+4.9%, +10.2%] | +10.2% [+7.1%, +13.3%] | no |
| v2_tight_R1_kall | v2_medium_R1_kall | capacity | full | -24.1% [-25.9%, -22.1%] | -14.2% [-16.7%, -11.5%] | -12.1% [-14.8%, -9.2%] | no |
| v2_loose_R0 | v2_tight_R0 | capacity | blind | -20.5% [-21.5%, -19.4%] | -15.3% [-16.4%, -14.1%] | -6.6% [-8.2%, -4.9%] | no |
| v2_medium_R0 | v2_tight_R0 | capacity | blind | -2.1% [-3.4%, -0.7%] | +4.4% [+2.9%, +6.0%] | +15.1% [+12.9%, +17.4%] | yes |
| v2_loose_R0 | v2_tight_R0 | capacity | full | -25.7% [-26.8%, -24.6%] | -20.3% [-21.5%, -19.1%] | -12.2% [-13.8%, -10.5%] | no |
| v2_medium_R0 | v2_tight_R0 | capacity | full | -2.3% [-3.3%, -1.3%] | +4.7% [+3.5%, +6.1%] | +15.4% [+13.4%, +17.5%] | yes |
| v2_loose_R0_kall | v2_tight_R0_kall | capacity | blind | -21.0% [-22.0%, -19.9%] | -15.1% [-16.2%, -13.8%] | -6.8% [-8.6%, -4.9%] | no |
| v2_medium_R0_kall | v2_tight_R0_kall | capacity | blind | -3.6% [-4.4%, -2.7%] | +3.7% [+2.5%, +5.0%] | +13.8% [+11.8%, +15.8%] | yes |
| v2_loose_R0_kall | v2_tight_R0_kall | capacity | full | -22.8% [-26.3%, -19.0%] | -16.5% [-20.3%, -12.6%] | -8.3% [-12.6%, -3.9%] | no |
| v2_medium_R0_kall | v2_tight_R0_kall | capacity | full | -2.0% [-2.8%, -1.1%] | +6.2% [+4.9%, +7.5%] | +16.5% [+14.5%, +18.6%] | yes |
| v2_loose_R1 | v2_tight_R1 | capacity | blind | -11.4% [-12.4%, -10.3%] | -6.5% [-8.1%, -5.0%] | -0.3% [-1.9%, +1.4%] | no |
| v2_medium_R1 | v2_tight_R1 | capacity | blind | -6.7% [-8.2%, -5.3%] | -1.6% [-3.6%, +0.3%] | +4.9% [+2.9%, +6.8%] | no |
| v2_loose_R1 | v2_tight_R1 | capacity | full | -21.6% [-23.8%, -19.3%] | -16.6% [-19.0%, -14.1%] | -11.1% [-13.7%, -8.3%] | no |
| v2_medium_R1 | v2_tight_R1 | capacity | full | -12.9% [-15.1%, -10.9%] | -7.3% [-9.8%, -5.2%] | -1.2% [-3.8%, +1.2%] | no |
| v2_loose_R1_kall | v2_tight_R1_kall | capacity | blind | -12.8% [-14.2%, -11.2%] | -7.5% [-9.2%, -5.8%] | +0.3% [-1.5%, +2.3%] | no |
| v2_medium_R1_kall | v2_tight_R1_kall | capacity | blind | -7.4% [-8.6%, -6.2%] | -1.8% [-3.2%, -0.4%] | +6.5% [+4.8%, +8.2%] | no |
| v2_loose_R1_kall | v2_tight_R1_kall | capacity | full | -24.7% [-27.2%, -22.2%] | -19.9% [-22.7%, -16.9%] | -13.1% [-16.2%, -10.0%] | no |
| v2_medium_R1_kall | v2_tight_R1_kall | capacity | full | -12.7% [-13.7%, -11.6%] | -7.0% [-8.6%, -5.4%] | +0.9% [-1.0%, +2.7%] | no |
| v2_loose_R0_kall | v2_loose_R0 | listing rule | blind | +0.8% [-1.3%, +3.0%] | +5.1% [+2.5%, +7.9%] | +12.6% [+9.8%, +15.6%] | yes |
| v2_loose_R0_kall | v2_loose_R0 | listing rule | full | -5.4% [-8.1%, -2.6%] | +3.0% [+0.1%, +6.1%] | +10.4% [+7.3%, +13.8%] | no |
| v2_loose_R0 | v2_loose_R0_kall | listing rule | blind | -1.4% [-3.6%, +0.9%] | +2.0% [-0.0%, +4.2%] | +12.7% [+9.7%, +15.8%] | no |
| v2_loose_R0 | v2_loose_R0_kall | listing rule | full | +0.0% [-2.8%, +3.3%] | +3.5% [+1.3%, +5.6%] | +14.3% [+11.0%, +17.9%] | yes |
| v2_loose_R1_kall | v2_loose_R1 | listing rule | blind | -1.6% [-5.1%, +1.8%] | +14.4% [+10.2%, +18.7%] | +12.4% [+8.7%, +15.9%] | no |
| v2_loose_R1_kall | v2_loose_R1 | listing rule | full | -0.5% [-1.9%, +0.9%] | +21.9% [+18.4%, +26.0%] | +19.8% [+17.1%, +22.8%] | yes |
| v2_loose_R1 | v2_loose_R1_kall | listing rule | blind | +0.5% [-1.4%, +2.7%] | +7.4% [+5.2%, +9.5%] | +15.4% [+12.8%, +18.2%] | yes |
| v2_loose_R1 | v2_loose_R1_kall | listing rule | full | -2.6% [-5.3%, -0.2%] | +10.3% [+7.1%, +13.4%] | +18.6% [+14.9%, +22.2%] | no |
| v2_medium_R0_kall | v2_medium_R0 | listing rule | blind | +0.6% [-1.2%, +2.3%] | +3.8% [+1.7%, +5.9%] | +7.6% [+5.4%, +10.0%] | yes |
| v2_medium_R0_kall | v2_medium_R0 | listing rule | full | -0.4% [-2.2%, +1.4%] | +3.9% [+1.6%, +6.1%] | +7.7% [+5.2%, +10.3%] | yes |
| v2_medium_R0 | v2_medium_R0_kall | listing rule | blind | -1.2% [-2.8%, +0.4%] | +4.3% [+2.2%, +6.6%] | +6.8% [+4.3%, +9.4%] | yes |
| v2_medium_R0 | v2_medium_R0_kall | listing rule | full | +1.1% [-0.6%, +2.9%] | +6.8% [+4.6%, +9.0%] | +9.4% [+6.8%, +12.0%] | yes |
| v2_medium_R1_kall | v2_medium_R1 | listing rule | blind | +2.1% [-0.0%, +4.5%] | +14.2% [+11.4%, +16.9%] | +14.8% [+11.7%, +17.9%] | yes |
| v2_medium_R1_kall | v2_medium_R1 | listing rule | full | -2.5% [-3.7%, -1.4%] | +18.8% [+16.1%, +21.7%] | +19.5% [+16.9%, +22.2%] | yes |
| v2_medium_R1 | v2_medium_R1_kall | listing rule | blind | -2.1% [-3.8%, -0.5%] | +8.1% [+5.6%, +10.6%] | +10.8% [+7.9%, +13.7%] | yes |
| v2_medium_R1 | v2_medium_R1_kall | listing rule | full | -0.8% [-1.9%, +0.3%] | +12.2% [+10.4%, +14.1%] | +14.9% [+12.5%, +17.3%] | yes |
| v2_tight_R0_kall | v2_tight_R0 | listing rule | blind | +0.9% [-0.1%, +2.1%] | +7.6% [+6.3%, +8.9%] | +18.5% [+16.5%, +20.7%] | yes |
| v2_tight_R0_kall | v2_tight_R0 | listing rule | full | +0.4% [-0.4%, +1.2%] | +7.6% [+6.3%, +9.0%] | +18.6% [+16.4%, +20.8%] | yes |
| v2_tight_R0 | v2_tight_R0_kall | listing rule | blind | -0.4% [-1.3%, +0.3%] | +7.1% [+5.7%, +8.5%] | +17.5% [+15.4%, +19.6%] | yes |
| v2_tight_R0 | v2_tight_R0_kall | listing rule | full | -0.7% [-1.5%, +0.2%] | +7.5% [+6.0%, +9.0%] | +18.0% [+15.9%, +20.1%] | yes |
| v2_tight_R1_kall | v2_tight_R1 | listing rule | blind | +0.6% [-0.6%, +1.8%] | +6.2% [+4.6%, +7.8%] | +13.2% [+11.3%, +15.2%] | yes |
| v2_tight_R1_kall | v2_tight_R1 | listing rule | full | +0.9% [-0.3%, +2.2%] | +7.3% [+5.8%, +8.8%] | +14.5% [+12.7%, +16.3%] | yes |
| v2_tight_R1 | v2_tight_R1_kall | listing rule | blind | -0.7% [-2.0%, +0.7%] | +5.3% [+3.9%, +6.8%] | +14.2% [+12.3%, +16.2%] | yes |
| v2_tight_R1 | v2_tight_R1_kall | listing rule | full | -0.4% [-1.5%, +0.7%] | +6.0% [+4.6%, +7.6%] | +15.0% [+13.0%, +16.9%] | yes |
| v2_loose_R1 | v2_loose_R0 | rival group | blind | -4.3% [-6.6%, -1.9%] | -0.2% [-3.1%, +2.6%] | +6.9% [+4.0%, +10.0%] | no |
| v2_loose_R1 | v2_loose_R0 | rival group | full | -9.7% [-14.2%, -5.2%] | -1.6% [-6.4%, +3.5%] | +5.4% [+0.1%, +10.5%] | no |
| v2_loose_R1_kall | v2_loose_R0_kall | rival group | blind | -4.3% [-7.0%, -1.6%] | -0.9% [-3.9%, +1.9%] | +9.4% [+5.6%, +13.1%] | no |
| v2_loose_R1_kall | v2_loose_R0_kall | rival group | full | -8.9% [-12.4%, -5.2%] | -5.7% [-9.0%, -2.8%] | +4.1% [+0.2%, +7.9%] | no |
| v2_loose_R0 | v2_loose_R1 | rival group | blind | -3.0% [-6.5%, +0.6%] | +12.8% [+9.4%, +16.9%] | +10.8% [+7.2%, +14.3%] | no |
| v2_loose_R0 | v2_loose_R1 | rival group | full | -7.8% [-9.5%, -6.1%] | +13.0% [+9.5%, +17.0%] | +11.0% [+8.4%, +13.8%] | no |
| v2_loose_R0_kall | v2_loose_R1_kall | rival group | blind | +1.5% [-0.7%, +3.8%] | +8.5% [+6.5%, +10.6%] | +16.6% [+13.9%, +19.5%] | yes |
| v2_loose_R0_kall | v2_loose_R1_kall | rival group | full | -6.8% [-9.6%, -4.1%] | +5.6% [+2.5%, +8.7%] | +13.5% [+9.8%, +17.4%] | no |
| v2_medium_R1 | v2_medium_R0 | rival group | blind | +0.6% [-1.1%, +2.4%] | +3.8% [+1.9%, +5.9%] | +7.7% [+5.5%, +9.8%] | yes |
| v2_medium_R1 | v2_medium_R0 | rival group | full | -2.9% [-5.6%, -0.4%] | +1.2% [-1.7%, +4.1%] | +5.0% [+2.2%, +7.6%] | no |
| v2_medium_R1_kall | v2_medium_R0_kall | rival group | blind | +0.6% [-0.9%, +2.1%] | +6.2% [+4.4%, +8.0%] | +8.8% [+6.6%, +10.9%] | yes |
| v2_medium_R1_kall | v2_medium_R0_kall | rival group | full | -2.4% [-4.2%, -0.3%] | +3.1% [+1.2%, +5.1%] | +5.6% [+3.3%, +7.9%] | yes |
| v2_medium_R0 | v2_medium_R1 | rival group | blind | -4.1% [-6.1%, -2.0%] | +7.2% [+4.6%, +9.9%] | +7.8% [+4.6%, +10.9%] | no |
| v2_medium_R0 | v2_medium_R1 | rival group | full | -10.8% [-12.7%, -9.2%] | +8.7% [+6.1%, +11.5%] | +9.3% [+6.0%, +12.6%] | no |
| v2_medium_R0_kall | v2_medium_R1_kall | rival group | blind | -4.7% [-6.1%, -3.3%] | +5.3% [+2.9%, +7.6%] | +7.9% [+5.1%, +10.8%] | no |
| v2_medium_R0_kall | v2_medium_R1_kall | rival group | full | -6.3% [-7.9%, -4.7%] | +5.9% [+3.5%, +8.5%] | +8.5% [+5.8%, +11.4%] | no |
| v2_tight_R1 | v2_tight_R0 | rival group | blind | -0.8% [-1.9%, +0.3%] | +5.7% [+4.2%, +7.3%] | +16.5% [+14.4%, +18.8%] | yes |
| v2_tight_R1 | v2_tight_R0 | rival group | full | -7.0% [-11.6%, -2.7%] | -0.3% [-5.5%, +4.6%] | +9.9% [+4.0%, +15.7%] | no |
| v2_tight_R1_kall | v2_tight_R0_kall | rival group | blind | -1.3% [-2.5%, -0.2%] | +6.2% [+4.5%, +7.8%] | +16.5% [+14.3%, +18.8%] | yes |
| v2_tight_R1_kall | v2_tight_R0_kall | rival group | full | -5.5% [-7.8%, -3.3%] | +2.4% [-0.5%, +4.8%] | +12.4% [+9.1%, +15.5%] | no |
| v2_tight_R0 | v2_tight_R1 | rival group | blind | +0.8% [-0.5%, +2.1%] | +6.3% [+4.5%, +8.1%] | +13.4% [+11.5%, +15.4%] | yes |
| v2_tight_R0 | v2_tight_R1 | rival group | full | -5.3% [-7.3%, -3.3%] | +0.7% [-1.6%, +3.2%] | +7.4% [+5.0%, +9.9%] | no |
| v2_tight_R0_kall | v2_tight_R1_kall | rival group | blind | -0.1% [-1.3%, +1.2%] | +6.0% [+4.6%, +7.5%] | +15.0% [+13.1%, +16.8%] | yes |
| v2_tight_R0_kall | v2_tight_R1_kall | rival group | full | -4.3% [-6.0%, -2.7%] | +1.9% [-0.2%, +4.0%] | +10.6% [+8.1%, +13.1%] | no |

## Summary by kind of misspecification

| changed | pairs | median transfer | worst transfer | robust pairs | beats fixed best | beats pace |
|---|---|---|---|---|---|---|
| capacity | 48 | -12.7% | -45.5% | 8/48 | 12/48 | 17/48 |
| listing rule | 24 | -0.4% | -5.4% | 20/24 | 23/24 | 24/24 |
| rival group | 24 | -4.3% | -10.8% | 8/24 | 15/24 | 24/24 |

## Final vs best checkpoint, own market

| market | regime | best | final | change |
|---|---|---|---|---|
| v2_loose_R0 | blind | 23,114 | 22,758 | -1.5% |
| v2_loose_R0 | full | 24,149 | 24,073 | -0.3% |
| v2_loose_R0_kall | blind | 23,244 | 23,229 | -0.1% |
| v2_loose_R0_kall | full | 23,250 | 23,469 | +0.9% |
| v2_loose_R1 | blind | 28,657 | 28,808 | +0.5% |
| v2_loose_R1 | full | 30,193 | 30,326 | +0.4% |
| v2_loose_R1_kall | blind | 27,063 | 27,192 | +0.5% |
| v2_loose_R1_kall | full | 28,695 | 28,690 | -0.0% |
| v2_medium_R0 | blind | 22,210 | 22,182 | -0.1% |
| v2_medium_R0 | full | 22,448 | 22,277 | -0.8% |
| v2_medium_R0_kall | blind | 22,636 | 22,599 | -0.2% |
| v2_medium_R0_kall | full | 22,644 | 22,731 | +0.4% |
| v2_medium_R1 | blind | 22,310 | 22,425 | +0.5% |
| v2_medium_R1 | full | 24,336 | 24,320 | -0.1% |
| v2_medium_R1_kall | blind | 22,950 | 22,864 | -0.4% |
| v2_medium_R1_kall | full | 23,489 | 23,264 | -1.0% |
| v2_tight_R0 | blind | 18,850 | 18,773 | -0.4% |
| v2_tight_R0 | full | 18,953 | 18,910 | -0.2% |
| v2_tight_R1 | blind | 18,382 | 18,474 | +0.5% |
| v2_tight_R1 | full | 18,539 | 18,633 | +0.5% |
| v2_tight_R1_kall | blind | 18,781 | 18,773 | -0.0% |
| v2_tight_R1_kall | full | 18,848 | 18,916 | +0.4% |
