# Algorithm comparison, stage 3 (pre-registration §16)

Best checkpoints, test nights 70000-70199, up to 30 training seeds per configuration (column seeds; fewer = partial). Reference: untuned PPO of §14 (same cells, regimes, seeds 0-29). Intervals: bootstrap of each algorithm's seeds independently, then the common nights. Better = at least +1% with the 95% interval above 0; worse = interval below 0. Tuning cell: v2_medium_R1_kall (lagged), marked *.

## PPO-LSTM

| cell | regime | seeds | profit/night | seed sd | PPO (§14) | difference vs PPO [95% CI] | verdict | clairvoyant share (algo / PPO) |
|---|---|---|---|---|---|---|---|---|
| v2_medium_R1_kall* | lagged | 30 | 23,547 | 170 | 23,418 (sd 152) | +0.55% [-0.03%, +1.13%] | - | 85.7% / 85.3% |
| v2_loose_R1_kall | lagged | 30 | 28,606 | 258 | 28,543 (sd 226) | +0.22% [-0.51%, +0.94%] | - | 84.5% / 84.7% |
| v2_tight_R1_kall | lagged | 30 | 18,923 | 188 | 18,782 (sd 124) | +0.76% [+0.15%, +1.35%] | - | 87.2% / 86.4% |
| v2_medium_R0_kall | lagged | 30 | 23,452 | 259 | 22,643 (sd 259) | +3.57% [+2.64%, +4.64%] | better | 82.0% / 79.2% |
| v2_loose_R0_kall | lagged | 30 | 23,678 | 344 | 23,347 (sd 463) | +1.42% [+0.26%, +2.58%] | better | 76.0% / 74.8% |
| v2_tight_R0_kall | lagged | 30 | 19,223 | 87 | 19,005 (sd 156) | +1.15% [+0.64%, +1.69%] | better | 87.2% / 86.2% |
| v2_medium_R1_kall | blind | 30 | 22,828 | 304 | 22,836 (sd 309) | -0.03% [-0.86%, +0.76%] | - | 83.1% / 83.3% |
| v2_loose_R1_kall | blind | 30 | 27,228 | 1,068 | 27,203 (sd 461) | +0.09% [-1.62%, +1.62%] | - | 80.9% / 79.9% |
| v2_tight_R1_kall | blind | 30 | 18,794 | 136 | 18,671 (sd 178) | +0.66% [+0.10%, +1.26%] | - | 86.6% / 85.9% |
| v2_medium_R0_kall | blind | 30 | 23,370 | 213 | 22,530 (sd 403) | +3.73% [+2.72%, +4.76%] | better | 81.6% / 78.9% |
| v2_loose_R0_kall | blind | 30 | 23,338 | 226 | 23,282 (sd 368) | +0.24% [-0.74%, +1.23%] | - | 75.1% / 74.4% |
| v2_tight_R0_kall | blind | 30 | 19,159 | 92 | 18,918 (sd 188) | +1.27% [+0.73%, +1.84%] | better | 87.0% / 86.1% |

**Decision rule (lagged cells):** better in 3, worse in 0 of 6. Does not replace PPO; reported as a comparison.

Value of competitor information (lagged vs blind, matched seeds):

| cell | VIC under PPO-LSTM [two-level CI] | VIC under PPO (§14) |
|---|---|---|
| v2_medium_R1_kall | +3.2% [+2.4%, +4.0%] | +2.6% [+1.8%, +3.3%] |
| v2_loose_R1_kall | +5.1% [+3.7%, +6.8%] | +4.9% [+3.9%, +6.0%] |
| v2_tight_R1_kall | +0.7% [+0.1%, +1.2%] | +0.6% [+0.1%, +1.2%] |
| v2_medium_R0_kall | +0.4% [-0.3%, +1.0%] | +0.5% [-0.4%, +1.5%] |
| v2_loose_R0_kall | +1.5% [+0.5%, +2.4%] | +0.3% [-0.8%, +1.4%] |
| v2_tight_R0_kall | +0.3% [+0.0%, +0.7%] | +0.5% [-0.1%, +1.0%] |

## PPO-tuned

| cell | regime | seeds | profit/night | seed sd | PPO (§14) | difference vs PPO [95% CI] | verdict | clairvoyant share (algo / PPO) |
|---|---|---|---|---|---|---|---|---|
| v2_medium_R1_kall* | lagged | 30 | 23,469 | 231 | 23,418 (sd 152) | +0.22% [-0.37%, +0.78%] | - | 85.6% / 85.3% |
| v2_loose_R1_kall | lagged | 30 | 28,627 | 412 | 28,543 (sd 226) | +0.29% [-0.56%, +1.13%] | - | 84.8% / 84.7% |
| v2_tight_R1_kall | lagged | 30 | 18,839 | 142 | 18,782 (sd 124) | +0.31% [-0.23%, +0.83%] | - | 86.8% / 86.4% |
| v2_medium_R0_kall | lagged | 30 | 23,544 | 172 | 22,643 (sd 259) | +3.98% [+3.01%, +4.98%] | better | 82.3% / 79.2% |
| v2_loose_R0_kall | lagged | 30 | 23,811 | 280 | 23,347 (sd 463) | +1.99% [+0.93%, +3.15%] | better | 76.5% / 74.8% |
| v2_tight_R0_kall | lagged | 30 | 19,234 | 82 | 19,005 (sd 156) | +1.21% [+0.72%, +1.75%] | better | 87.3% / 86.2% |
| v2_medium_R1_kall | full | 30 | 23,617 | 184 | 23,529 (sd 133) | +0.37% [-0.14%, +0.87%] | - | n/a |
| v2_loose_R1_kall | full | 30 | 29,051 | 355 | 28,747 (sd 280) | +1.06% [+0.24%, +1.88%] | better | n/a |
| v2_tight_R1_kall | full | 30 | 18,987 | 148 | 18,858 (sd 120) | +0.69% [+0.18%, +1.18%] | - | n/a |
| v2_medium_R0_kall | full | 30 | 23,881 | 191 | 22,729 (sd 335) | +5.07% [+4.03%, +6.17%] | better | n/a |
| v2_loose_R0_kall | full | 30 | 24,320 | 371 | 23,435 (sd 420) | +3.78% [+2.59%, +4.96%] | better | n/a |
| v2_tight_R0_kall | full | 30 | 19,277 | 85 | 19,062 (sd 114) | +1.12% [+0.67%, +1.58%] | better | n/a |
| v2_medium_R1_kall | blind | 30 | 22,945 | 189 | 22,836 (sd 309) | +0.48% [-0.52%, +1.56%] | - | n/a |
| v2_loose_R1_kall | blind | 30 | 26,771 | 519 | 27,203 (sd 461) | -1.59% [-2.85%, -0.24%] | worse | n/a |
| v2_tight_R1_kall | blind | 30 | 18,828 | 86 | 18,671 (sd 178) | +0.84% [+0.28%, +1.44%] | - | n/a |
| v2_medium_R0_kall | blind | 30 | 23,200 | 209 | 22,530 (sd 403) | +2.97% [+1.84%, +4.20%] | better | n/a |
| v2_loose_R0_kall | blind | 30 | 22,398 | 526 | 23,282 (sd 368) | -3.80% [-5.10%, -2.45%] | worse | n/a |
| v2_tight_R0_kall | blind | 30 | 19,181 | 66 | 18,918 (sd 188) | +1.39% [+0.81%, +2.04%] | better | n/a |

**Decision rule (lagged cells):** better in 3, worse in 0 of 6. Does not replace PPO; reported as a comparison.

Value of competitor information (lagged vs blind, matched seeds):

| cell | VIC under PPO-tuned [two-level CI] | VIC under PPO (§14) |
|---|---|---|
| v2_medium_R1_kall | +2.3% [+1.5%, +3.0%] | +2.6% [+1.8%, +3.3%] |
| v2_loose_R1_kall | +6.9% [+5.7%, +8.2%] | +4.9% [+3.9%, +6.0%] |
| v2_tight_R1_kall | +0.1% [-0.4%, +0.6%] | +0.6% [+0.1%, +1.2%] |
| v2_medium_R0_kall | +1.5% [+0.8%, +2.1%] | +0.5% [-0.4%, +1.5%] |
| v2_loose_R0_kall | +6.3% [+5.0%, +7.7%] | +0.3% [-0.8%, +1.4%] |
| v2_tight_R0_kall | +0.3% [-0.1%, +0.6%] | +0.5% [-0.1%, +1.0%] |

Value of competitor information (full vs blind, matched seeds):

| cell | VIC under PPO-tuned [two-level CI] | VIC under PPO (§14) |
|---|---|---|
| v2_medium_R1_kall | +2.9% [+2.1%, +3.7%] | +3.0% [+2.3%, +3.8%] |
| v2_loose_R1_kall | +8.5% [+7.3%, +9.7%] | +5.7% [+4.7%, +6.8%] |
| v2_tight_R1_kall | +0.8% [+0.4%, +1.3%] | +1.0% [+0.4%, +1.6%] |
| v2_medium_R0_kall | +2.9% [+2.3%, +3.6%] | +0.9% [-0.1%, +1.9%] |
| v2_loose_R0_kall | +8.6% [+7.1%, +10.1%] | +0.7% [-0.5%, +1.8%] |
| v2_tight_R0_kall | +0.5% [+0.1%, +0.9%] | +0.8% [+0.3%, +1.3%] |

## SAC

| cell | regime | seeds | profit/night | seed sd | PPO (§14) | difference vs PPO [95% CI] | verdict | clairvoyant share (algo / PPO) |
|---|---|---|---|---|---|---|---|---|
| v2_medium_R1_kall* | lagged | 30 | 23,658 | 81 | 23,418 (sd 152) | +1.02% [+0.46%, +1.61%] | better | 86.1% / 85.3% |
| v2_loose_R1_kall | lagged | 30 | 28,329 | 308 | 28,543 (sd 226) | -0.75% [-1.67%, +0.17%] | - | 84.3% / 84.7% |
| v2_tight_R1_kall | lagged | 30 | 18,747 | 113 | 18,782 (sd 124) | -0.18% [-0.79%, +0.40%] | - | 86.3% / 86.4% |
| v2_medium_R0_kall | lagged | 30 | 22,424 | 173 | 22,643 (sd 259) | -0.97% [-1.95%, +0.07%] | - | 78.5% / 79.2% |
| v2_loose_R0_kall | lagged | 30 | 20,871 | 372 | 23,347 (sd 463) | -10.61% [-12.06%, -9.14%] | worse | 67.3% / 74.8% |
| v2_tight_R0_kall | lagged | 30 | 19,083 | 65 | 19,005 (sd 156) | +0.41% [-0.19%, +1.04%] | - | 86.6% / 86.2% |
| v2_medium_R1_kall | blind | 30 | 21,512 | 178 | 22,836 (sd 309) | -5.80% [-7.05%, -4.44%] | worse | 78.3% / 83.3% |
| v2_loose_R1_kall | blind | 30 | 23,504 | 536 | 27,203 (sd 461) | -13.60% [-14.89%, -12.20%] | worse | 68.9% / 79.9% |
| v2_tight_R1_kall | blind | 30 | 18,742 | 57 | 18,671 (sd 178) | +0.38% [-0.17%, +0.98%] | - | 86.5% / 85.9% |
| v2_medium_R0_kall | blind | 30 | 22,168 | 155 | 22,530 (sd 403) | -1.61% [-2.99%, -0.10%] | worse | 77.7% / 78.9% |
| v2_loose_R0_kall | blind | 30 | 19,828 | 307 | 23,282 (sd 368) | -14.84% [-16.09%, -13.57%] | worse | 63.8% / 74.4% |
| v2_tight_R0_kall | blind | 30 | 18,973 | 59 | 18,918 (sd 188) | +0.29% [-0.41%, +1.03%] | - | 86.2% / 86.1% |

**Decision rule (lagged cells):** better in 1, worse in 1 of 6. Does not replace PPO; reported as a comparison.

Value of competitor information (lagged vs blind, matched seeds):

| cell | VIC under SAC [two-level CI] | VIC under PPO (§14) |
|---|---|---|
| v2_medium_R1_kall | +10.0% [+9.0%, +10.9%] | +2.6% [+1.8%, +3.3%] |
| v2_loose_R1_kall | +20.5% [+18.7%, +22.4%] | +4.9% [+3.9%, +6.0%] |
| v2_tight_R1_kall | +0.0% [-0.6%, +0.6%] | +0.6% [+0.1%, +1.2%] |
| v2_medium_R0_kall | +1.2% [+0.2%, +2.1%] | +0.5% [-0.4%, +1.5%] |
| v2_loose_R0_kall | +5.3% [+3.1%, +7.2%] | +0.3% [-0.8%, +1.4%] |
| v2_tight_R0_kall | +0.6% [+0.2%, +1.0%] | +0.5% [-0.1%, +1.0%] |

## TQC

| cell | regime | seeds | profit/night | seed sd | PPO (§14) | difference vs PPO [95% CI] | verdict | clairvoyant share (algo / PPO) |
|---|---|---|---|---|---|---|---|---|
| v2_medium_R1_kall* | lagged | 30 | 22,441 | 1,467 | 23,418 (sd 152) | -4.17% [-6.71%, -2.18%] | worse | 81.3% / 85.3% |
| v2_loose_R1_kall | lagged | 30 | 27,322 | 2,497 | 28,543 (sd 226) | -4.28% [-7.87%, -2.05%] | worse | 80.3% / 84.7% |
| v2_tight_R1_kall | lagged | 30 | 16,776 | 2,135 | 18,782 (sd 124) | -10.68% [-15.42%, -7.58%] | worse | 77.3% / 86.4% |
| v2_medium_R0_kall | lagged | 30 | 21,977 | 504 | 22,643 (sd 259) | -2.94% [-4.22%, -1.79%] | worse | 76.6% / 79.2% |
| v2_loose_R0_kall | lagged | 30 | 22,129 | 1,792 | 23,347 (sd 463) | -5.22% [-8.36%, -2.95%] | worse | 70.9% / 74.8% |
| v2_tight_R0_kall | lagged | 30 | 17,015 | 2,494 | 19,005 (sd 156) | -10.47% [-15.49%, -6.26%] | worse | 77.3% / 86.2% |
| v2_medium_R1_kall | blind | 30 | 20,876 | 538 | 22,836 (sd 309) | -8.58% [-9.96%, -7.05%] | worse | 75.8% / 83.3% |
| v2_loose_R1_kall | blind | 30 | 23,801 | 883 | 27,203 (sd 461) | -12.51% [-14.11%, -10.84%] | worse | 69.9% / 79.9% |
| v2_tight_R1_kall | blind | 30 | 14,925 | 3,241 | 18,671 (sd 178) | -20.06% [-26.85%, -14.45%] | worse | 68.9% / 85.9% |
| v2_medium_R0_kall | blind | 30 | 21,491 | 399 | 22,530 (sd 403) | -4.61% [-5.89%, -3.28%] | worse | 74.9% / 78.9% |
| v2_loose_R0_kall | blind | 30 | 20,917 | 809 | 23,282 (sd 368) | -10.16% [-11.75%, -8.67%] | worse | 67.1% / 74.4% |
| v2_tight_R0_kall | blind | 30 | 16,992 | 1,725 | 18,918 (sd 188) | -10.18% [-13.70%, -7.33%] | worse | 77.4% / 86.1% |

**Decision rule (lagged cells):** better in 0, worse in 6 of 6. Does not replace PPO; reported as a comparison.

Value of competitor information (lagged vs blind, matched seeds):

| cell | VIC under TQC [two-level CI] | VIC under PPO (§14) |
|---|---|---|
| v2_medium_R1_kall | +7.5% [+4.5%, +10.0%] | +2.6% [+1.8%, +3.3%] |
| v2_loose_R1_kall | +14.8% [+10.0%, +18.1%] | +4.9% [+3.9%, +6.0%] |
| v2_tight_R1_kall | +12.4% [+3.3%, +23.4%] | +0.6% [+0.1%, +1.2%] |
| v2_medium_R0_kall | +2.3% [+1.0%, +3.4%] | +0.5% [-0.4%, +1.5%] |
| v2_loose_R0_kall | +5.8% [+2.0%, +8.8%] | +0.3% [-0.8%, +1.4%] |
| v2_tight_R0_kall | +0.1% [-6.4%, +6.3%] | +0.5% [-0.1%, +1.0%] |

## DQN

| cell | regime | seeds | profit/night | seed sd | PPO (§14) | difference vs PPO [95% CI] | verdict | clairvoyant share (algo / PPO) |
|---|---|---|---|---|---|---|---|---|
| v2_medium_R1_kall* | lagged | 30 | 23,029 | 153 | 23,418 (sd 152) | -1.66% [-2.21%, -1.14%] | worse | 84.0% / 85.3% |
| v2_loose_R1_kall | lagged | 30 | 27,506 | 364 | 28,543 (sd 226) | -3.63% [-4.57%, -2.73%] | worse | 81.7% / 84.7% |
| v2_tight_R1_kall | lagged | 30 | 18,581 | 177 | 18,782 (sd 124) | -1.07% [-1.61%, -0.52%] | worse | 85.8% / 86.4% |
| v2_medium_R0_kall | lagged | 30 | 22,330 | 287 | 22,643 (sd 259) | -1.38% [-2.27%, -0.46%] | worse | 78.0% / 79.2% |
| v2_loose_R0_kall | lagged | 30 | 21,366 | 812 | 23,347 (sd 463) | -8.49% [-10.02%, -6.97%] | worse | 68.3% / 74.8% |
| v2_tight_R0_kall | lagged | 30 | 18,700 | 128 | 19,005 (sd 156) | -1.60% [-2.15%, -1.03%] | worse | 84.7% / 86.2% |
| v2_medium_R1_kall | blind | 30 | 20,152 | 227 | 22,836 (sd 309) | -11.75% [-13.06%, -10.35%] | worse | 73.4% / 83.3% |
| v2_loose_R1_kall | blind | 30 | 23,571 | 415 | 27,203 (sd 461) | -13.35% [-14.53%, -12.05%] | worse | 69.5% / 79.9% |
| v2_tight_R1_kall | blind | 30 | 18,315 | 130 | 18,671 (sd 178) | -1.90% [-2.60%, -1.16%] | worse | 84.5% / 85.9% |
| v2_medium_R0_kall | blind | 30 | 21,296 | 187 | 22,530 (sd 403) | -5.48% [-6.83%, -4.01%] | worse | 74.4% / 78.9% |
| v2_loose_R0_kall | blind | 30 | 20,231 | 640 | 23,282 (sd 368) | -13.11% [-14.53%, -11.78%] | worse | 65.2% / 74.4% |
| v2_tight_R0_kall | blind | 30 | 18,463 | 130 | 18,918 (sd 188) | -2.40% [-3.12%, -1.61%] | worse | 83.8% / 86.1% |

**Decision rule (lagged cells):** better in 0, worse in 6 of 6. Does not replace PPO; reported as a comparison.

Value of competitor information (lagged vs blind, matched seeds):

| cell | VIC under DQN [two-level CI] | VIC under PPO (§14) |
|---|---|---|
| v2_medium_R1_kall | +14.3% [+13.0%, +15.6%] | +2.6% [+1.8%, +3.3%] |
| v2_loose_R1_kall | +16.7% [+15.0%, +18.4%] | +4.9% [+3.9%, +6.0%] |
| v2_tight_R1_kall | +1.5% [+0.8%, +2.1%] | +0.6% [+0.1%, +1.2%] |
| v2_medium_R0_kall | +4.9% [+3.7%, +6.0%] | +0.5% [-0.4%, +1.5%] |
| v2_loose_R0_kall | +5.6% [+3.5%, +7.7%] | +0.3% [-0.8%, +1.4%] |
| v2_tight_R0_kall | +1.3% [+0.7%, +1.9%] | +0.5% [-0.1%, +1.0%] |

## APPO

| cell | regime | seeds | profit/night | seed sd | PPO (§14) | difference vs PPO [95% CI] | verdict | clairvoyant share (algo / PPO) |
|---|---|---|---|---|---|---|---|---|
| v2_medium_R1_kall* | lagged | 30 | 22,488 | 590 | 23,418 (sd 152) | -3.97% [-5.07%, -3.02%] | worse | 81.5% / 85.3% |
| v2_loose_R1_kall | lagged | 30 | 27,328 | 439 | 28,543 (sd 226) | -4.26% [-5.14%, -3.40%] | worse | 80.2% / 84.7% |
| v2_tight_R1_kall | lagged | 30 | 17,775 | 464 | 18,782 (sd 124) | -5.36% [-6.54%, -4.28%] | worse | 81.5% / 86.4% |
| v2_medium_R0_kall | lagged | 30 | 22,179 | 212 | 22,643 (sd 259) | -2.05% [-2.85%, -1.22%] | worse | 77.3% / 79.2% |
| v2_loose_R0_kall | lagged | 30 | 22,415 | 378 | 23,347 (sd 463) | -3.99% [-5.11%, -2.82%] | worse | 71.6% / 74.8% |
| v2_tight_R0_kall | lagged | 30 | 18,243 | 386 | 19,005 (sd 156) | -4.01% [-4.97%, -3.11%] | worse | 82.7% / 86.2% |
| v2_medium_R1_kall | blind | 30 | 22,226 | 430 | 22,836 (sd 309) | -2.67% [-3.88%, -1.49%] | worse | 80.5% / 83.3% |
| v2_loose_R1_kall | blind | 30 | 26,306 | 530 | 27,203 (sd 461) | -3.30% [-4.51%, -2.04%] | worse | 77.4% / 79.9% |
| v2_tight_R1_kall | blind | 30 | 17,865 | 432 | 18,671 (sd 178) | -4.32% [-5.40%, -3.31%] | worse | 82.3% / 85.9% |
| v2_medium_R0_kall | blind | 30 | 22,185 | 337 | 22,530 (sd 403) | -1.53% [-2.59%, -0.43%] | worse | 77.3% / 78.9% |
| v2_loose_R0_kall | blind | 30 | 22,470 | 249 | 23,282 (sd 368) | -3.49% [-4.41%, -2.50%] | worse | 72.3% / 74.4% |
| v2_tight_R0_kall | blind | 30 | 18,222 | 341 | 18,918 (sd 188) | -3.68% [-4.56%, -2.79%] | worse | 82.6% / 86.1% |

**Decision rule (lagged cells):** better in 0, worse in 6 of 6. Does not replace PPO; reported as a comparison.

Value of competitor information (lagged vs blind, matched seeds):

| cell | VIC under APPO [two-level CI] | VIC under PPO (§14) |
|---|---|---|
| v2_medium_R1_kall | +1.2% [-0.2%, +2.5%] | +2.6% [+1.8%, +3.3%] |
| v2_loose_R1_kall | +3.9% [+2.6%, +5.1%] | +4.9% [+3.9%, +6.0%] |
| v2_tight_R1_kall | -0.5% [-1.8%, +0.9%] | +0.6% [+0.1%, +1.2%] |
| v2_medium_R0_kall | -0.0% [-0.9%, +0.8%] | +0.5% [-0.4%, +1.5%] |
| v2_loose_R0_kall | -0.2% [-1.3%, +0.8%] | +0.3% [-0.8%, +1.4%] |
| v2_tight_R0_kall | +0.1% [-1.0%, +1.1%] | +0.5% [-0.1%, +1.0%] |

## IMPALA

| cell | regime | seeds | profit/night | seed sd | PPO (§14) | difference vs PPO [95% CI] | verdict | clairvoyant share (algo / PPO) |
|---|---|---|---|---|---|---|---|---|
| v2_medium_R1_kall* | lagged | 30 | 21,952 | 543 | 23,418 (sd 152) | -6.26% [-7.29%, -5.31%] | worse | 79.4% / 85.3% |
| v2_loose_R1_kall | lagged | 30 | 26,396 | 684 | 28,543 (sd 226) | -7.52% [-8.64%, -6.46%] | worse | 77.3% / 84.7% |
| v2_tight_R1_kall | lagged | 30 | 17,160 | 528 | 18,782 (sd 124) | -8.63% [-9.82%, -7.45%] | worse | 79.2% / 86.4% |
| v2_medium_R0_kall | lagged | 30 | 21,581 | 515 | 22,643 (sd 259) | -4.69% [-5.81%, -3.53%] | worse | 75.3% / 79.2% |
| v2_loose_R0_kall | lagged | 30 | 22,137 | 326 | 23,347 (sd 463) | -5.18% [-6.23%, -4.11%] | worse | 71.4% / 74.8% |
| v2_tight_R0_kall | lagged | 30 | 17,401 | 594 | 19,005 (sd 156) | -8.44% [-9.65%, -7.21%] | worse | 79.1% / 86.2% |
| v2_medium_R1_kall | blind | 30 | 21,588 | 711 | 22,836 (sd 309) | -5.47% [-6.98%, -3.90%] | worse | 78.2% / 83.3% |
| v2_loose_R1_kall | blind | 30 | 26,239 | 466 | 27,203 (sd 461) | -3.54% [-4.62%, -2.43%] | worse | 77.1% / 79.9% |
| v2_tight_R1_kall | blind | 30 | 17,350 | 499 | 18,671 (sd 178) | -7.07% [-8.27%, -5.97%] | worse | 79.9% / 85.9% |
| v2_medium_R0_kall | blind | 30 | 21,813 | 485 | 22,530 (sd 403) | -3.18% [-4.40%, -1.99%] | worse | 76.1% / 78.9% |
| v2_loose_R0_kall | blind | 30 | 22,445 | 337 | 23,282 (sd 368) | -3.60% [-4.63%, -2.59%] | worse | 72.2% / 74.4% |
| v2_tight_R0_kall | blind | 30 | 17,595 | 460 | 18,918 (sd 188) | -7.00% [-8.07%, -5.96%] | worse | 80.1% / 86.1% |

**Decision rule (lagged cells):** better in 0, worse in 6 of 6. Does not replace PPO; reported as a comparison.

Value of competitor information (lagged vs blind, matched seeds):

| cell | VIC under IMPALA [two-level CI] | VIC under PPO (§14) |
|---|---|---|
| v2_medium_R1_kall | +1.7% [+0.1%, +3.3%] | +2.6% [+1.8%, +3.3%] |
| v2_loose_R1_kall | +0.6% [-0.6%, +1.8%] | +4.9% [+3.9%, +6.0%] |
| v2_tight_R1_kall | -1.1% [-2.6%, +0.5%] | +0.6% [+0.1%, +1.2%] |
| v2_medium_R0_kall | -1.1% [-2.3%, +0.1%] | +0.5% [-0.4%, +1.5%] |
| v2_loose_R0_kall | -1.4% [-2.4%, -0.4%] | +0.3% [-0.8%, +1.4%] |
| v2_tight_R0_kall | -1.1% [-2.7%, +0.5%] | +0.5% [-0.1%, +1.0%] |

