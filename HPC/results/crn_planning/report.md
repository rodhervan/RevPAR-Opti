# Planning policies and realistic ceiling (pre-registration §17)

Fixed-customer nights 70000-70199, 6 base markets. PPO = §14 lagged agent (30 seeds). Intervals: bootstrap of PPO's seeds and of nights (paired by night).

## v2_medium_R1_kall  (clairvoyant 27,607 per night)

| policy | mean profit | worst 10% nights | share of clairvoyant | PPO vs policy [95% CI] |
|---|---|---|---|---|
| PPO (rezagado, §14) | 23,556 | 14,275 | 85.3% | |
| PPO ajustado (§16.1) | 23,626 | 14,346 | 85.6% | |
| PPO-LSTM (§16.1) | 23,672 | 14,808 | 85.7% | |
| miope (informado) | 14,578 | 11,944 | 52.8% | +61.6% [+58.2%, +64.9%] |
| miope (realista) | 14,602 | 12,159 | 52.9% | +61.3% [+57.9%, +64.7%] |
| miope (justo) | 14,780 | 12,162 | 53.5% | +59.4% [+56.0%, +62.8%] |
| DLP (informado) | 23,409 | 14,961 | 84.8% | +0.6% [-0.1%, +1.3%] |
| DLP (realista) | 23,258 | 14,665 | 84.2% | +1.3% [+0.6%, +2.0%] |
| DLP (justo) | 23,271 | 14,834 | 84.3% | +1.2% [+0.5%, +1.9%] |
| SAA (informado) | 23,929 | 15,719 | 86.7% | -1.6% [-2.2%, -0.9%] |
| SAA (realista) | 23,449 | 15,213 | 84.9% | +0.5% [-0.3%, +1.2%] |
| SAA (justo) | 22,688 | 13,218 | 82.2% | +3.8% [+3.0%, +4.6%] |

Attainable share (PPO / informed SAA): **98.4%** [97.8%, 99.1%]. PPO at or above realistic DLP: yes (significantly better); at or above realistic SAA: yes; near the ceiling (≥ 95%): yes; headroom (informed SAA ≥ 3% above PPO): no.

**§17.1 (fair planners).** PPO / fair SAA: **103.8%** [103.0%, 104.6%]. PPO at or above fair DLP: yes (significantly better); at or above fair SAA: yes (significantly better); fair SAA ≥ 3% above PPO: no. Tuned PPO / fair SAA (exploratory): 104.1% [103.4%, 105.0%].

## v2_loose_R1_kall  (clairvoyant 34,077 per night)

| policy | mean profit | worst 10% nights | share of clairvoyant | PPO vs policy [95% CI] |
|---|---|---|---|---|
| PPO (rezagado, §14) | 28,864 | 13,678 | 84.7% | |
| PPO ajustado (§16.1) | 28,887 | 13,141 | 84.8% | |
| PPO-LSTM (§16.1) | 28,810 | 13,244 | 84.5% | |
| miope (informado) | 19,283 | 13,026 | 56.6% | +49.7% [+46.4%, +52.8%] |
| miope (realista) | 19,273 | 13,071 | 56.6% | +49.8% [+46.2%, +53.1%] |
| miope (justo) | 19,440 | 13,225 | 57.0% | +48.5% [+45.1%, +51.8%] |
| DLP (informado) | 26,697 | 12,868 | 78.3% | +8.1% [+7.0%, +9.3%] |
| DLP (realista) | 26,598 | 12,746 | 78.1% | +8.5% [+7.4%, +9.7%] |
| DLP (justo) | 26,800 | 12,505 | 78.6% | +7.7% [+6.6%, +8.9%] |
| SAA (informado) | 29,535 | 14,708 | 86.7% | -2.3% [-2.9%, -1.6%] |
| SAA (realista) | 29,194 | 13,728 | 85.7% | -1.1% [-1.8%, -0.5%] |
| SAA (justo) | 28,570 | 13,432 | 83.8% | +1.0% [+0.3%, +1.7%] |

Attainable share (PPO / informed SAA): **97.7%** [97.1%, 98.4%]. PPO at or above realistic DLP: yes (significantly better); at or above realistic SAA: no; near the ceiling (≥ 95%): yes; headroom (informed SAA ≥ 3% above PPO): no.

**§17.1 (fair planners).** PPO / fair SAA: **101.0%** [100.3%, 101.7%]. PPO at or above fair DLP: yes (significantly better); at or above fair SAA: yes (significantly better); fair SAA ≥ 3% above PPO: no. Tuned PPO / fair SAA (exploratory): 101.1% [100.3%, 101.9%].

## v2_tight_R1_kall  (clairvoyant 21,715 per night)

| policy | mean profit | worst 10% nights | share of clairvoyant | PPO vs policy [95% CI] |
|---|---|---|---|---|
| PPO (rezagado, §14) | 18,764 | 14,731 | 86.4% | |
| PPO ajustado (§16.1) | 18,841 | 14,637 | 86.8% | |
| PPO-LSTM (§16.1) | 18,945 | 15,072 | 87.2% | |
| miope (informado) | 9,219 | 7,579 | 42.5% | +103.5% [+101.0%, +106.1%] |
| miope (realista) | 9,198 | 7,646 | 42.4% | +104.0% [+101.5%, +106.5%] |
| miope (justo) | 9,334 | 7,877 | 43.0% | +101.0% [+98.6%, +103.4%] |
| DLP (informado) | 17,895 | 14,340 | 82.4% | +4.9% [+4.0%, +5.7%] |
| DLP (realista) | 18,079 | 15,145 | 83.3% | +3.8% [+3.0%, +4.6%] |
| DLP (justo) | 18,055 | 15,059 | 83.1% | +3.9% [+3.1%, +4.7%] |
| SAA (informado) | 18,998 | 15,979 | 87.5% | -1.2% [-2.0%, -0.5%] |
| SAA (realista) | 18,730 | 14,874 | 86.3% | +0.2% [-0.5%, +0.9%] |
| SAA (justo) | 17,972 | 12,820 | 82.8% | +4.4% [+3.3%, +5.5%] |

Attainable share (PPO / informed SAA): **98.8%** [98.0%, 99.5%]. PPO at or above realistic DLP: yes (significantly better); at or above realistic SAA: yes; near the ceiling (≥ 95%): yes; headroom (informed SAA ≥ 3% above PPO): no.

**§17.1 (fair planners).** PPO / fair SAA: **104.4%** [103.3%, 105.5%]. PPO at or above fair DLP: yes (significantly better); at or above fair SAA: yes (significantly better); fair SAA ≥ 3% above PPO: no. Tuned PPO / fair SAA (exploratory): 104.8% [103.8%, 106.0%].

## v2_medium_R0_kall  (clairvoyant 28,741 per night)

| policy | mean profit | worst 10% nights | share of clairvoyant | PPO vs policy [95% CI] |
|---|---|---|---|---|
| PPO (rezagado, §14) | 22,776 | 13,221 | 79.2% | |
| PPO ajustado (§16.1) | 23,657 | 15,268 | 82.3% | |
| PPO-LSTM (§16.1) | 23,563 | 15,165 | 82.0% | |
| miope (informado) | 13,203 | 11,921 | 45.9% | +72.5% [+67.5%, +77.2%] |
| miope (realista) | 13,221 | 11,927 | 46.0% | +72.3% [+67.6%, +76.8%] |
| miope (justo) | 13,484 | 12,120 | 46.9% | +68.9% [+64.3%, +73.4%] |
| DLP (informado) | 21,134 | 14,787 | 73.5% | +7.8% [+6.3%, +9.3%] |
| DLP (realista) | 21,104 | 14,719 | 73.4% | +7.9% [+6.4%, +9.4%] |
| DLP (justo) | 22,808 | 15,743 | 79.4% | -0.1% [-1.5%, +1.1%] |
| SAA (informado) | 24,307 | 16,995 | 84.6% | -6.3% [-7.5%, -5.1%] |
| SAA (realista) | 24,213 | 17,173 | 84.2% | -5.9% [-7.2%, -4.8%] |
| SAA (justo) | 23,200 | 14,615 | 80.7% | -1.8% [-2.9%, -0.8%] |

Attainable share (PPO / informed SAA): **93.7%** [92.5%, 94.9%]. PPO at or above realistic DLP: yes (significantly better); at or above realistic SAA: no; near the ceiling (≥ 95%): no; headroom (informed SAA ≥ 3% above PPO): yes.

**§17.1 (fair planners).** PPO / fair SAA: **98.2%** [97.1%, 99.2%]. PPO at or above fair DLP: yes; at or above fair SAA: no; fair SAA ≥ 3% above PPO: no. Tuned PPO / fair SAA (exploratory): 102.0% [101.1%, 102.9%].

## v2_loose_R0_kall  (clairvoyant 31,083 per night)

| policy | mean profit | worst 10% nights | share of clairvoyant | PPO vs policy [95% CI] |
|---|---|---|---|---|
| PPO (rezagado, §14) | 23,258 | 12,702 | 74.8% | |
| PPO ajustado (§16.1) | 23,767 | 12,872 | 76.5% | |
| PPO-LSTM (§16.1) | 23,625 | 12,348 | 76.0% | |
| miope (informado) | 17,331 | 12,239 | 55.8% | +34.2% [+30.9%, +37.4%] |
| miope (realista) | 17,338 | 12,209 | 55.8% | +34.1% [+30.8%, +37.2%] |
| miope (justo) | 17,547 | 12,307 | 56.5% | +32.5% [+29.5%, +35.6%] |
| DLP (informado) | 20,996 | 11,919 | 67.5% | +10.8% [+9.4%, +12.3%] |
| DLP (realista) | 20,929 | 11,827 | 67.3% | +11.1% [+9.6%, +12.6%] |
| DLP (justo) | 21,823 | 11,673 | 70.2% | +6.6% [+5.2%, +8.0%] |
| SAA (informado) | 25,023 | 13,781 | 80.5% | -7.1% [-8.2%, -6.0%] |
| SAA (realista) | 24,908 | 13,884 | 80.1% | -6.6% [-7.8%, -5.5%] |
| SAA (justo) | 23,231 | 12,403 | 74.7% | +0.1% [-1.1%, +1.3%] |

Attainable share (PPO / informed SAA): **92.9%** [91.8%, 94.0%]. PPO at or above realistic DLP: yes (significantly better); at or above realistic SAA: no; near the ceiling (≥ 95%): no; headroom (informed SAA ≥ 3% above PPO): yes.

**§17.1 (fair planners).** PPO / fair SAA: **100.1%** [98.9%, 101.3%]. PPO at or above fair DLP: yes (significantly better); at or above fair SAA: yes; fair SAA ≥ 3% above PPO: no. Tuned PPO / fair SAA (exploratory): 102.3% [101.4%, 103.2%].

## v2_tight_R0_kall  (clairvoyant 22,096 per night)

| policy | mean profit | worst 10% nights | share of clairvoyant | PPO vs policy [95% CI] |
|---|---|---|---|---|
| PPO (rezagado, §14) | 19,040 | 14,738 | 86.2% | |
| PPO ajustado (§16.1) | 19,289 | 15,364 | 87.3% | |
| PPO-LSTM (§16.1) | 19,266 | 15,471 | 87.2% | |
| miope (informado) | 8,505 | 7,551 | 38.5% | +123.9% [+119.7%, +127.9%] |
| miope (realista) | 8,517 | 7,598 | 38.5% | +123.5% [+119.6%, +127.6%] |
| miope (justo) | 8,722 | 7,880 | 39.5% | +118.3% [+114.6%, +121.7%] |
| DLP (informado) | 16,622 | 13,727 | 75.2% | +14.5% [+13.5%, +15.7%] |
| DLP (realista) | 16,895 | 14,432 | 76.5% | +12.7% [+11.5%, +13.9%] |
| DLP (justo) | 18,250 | 15,688 | 82.6% | +4.3% [+3.4%, +5.2%] |
| SAA (informado) | 19,308 | 16,001 | 87.4% | -1.4% [-2.1%, -0.7%] |
| SAA (realista) | 19,178 | 15,373 | 86.8% | -0.7% [-1.4%, -0.1%] |
| SAA (justo) | 18,466 | 13,281 | 83.6% | +3.1% [+2.1%, +4.2%] |

Attainable share (PPO / informed SAA): **98.6%** [97.9%, 99.3%]. PPO at or above realistic DLP: yes (significantly better); at or above realistic SAA: no; near the ceiling (≥ 95%): yes; headroom (informed SAA ≥ 3% above PPO): no.

**§17.1 (fair planners).** PPO / fair SAA: **103.1%** [102.1%, 104.2%]. PPO at or above fair DLP: yes (significantly better); at or above fair SAA: yes (significantly better); fair SAA ≥ 3% above PPO: no. Tuned PPO / fair SAA (exploratory): 104.5% [103.5%, 105.5%].

## §17 interpretation (counts over the 6 markets)

- PPO at or above realistic DLP: 6/6
- PPO at or above realistic SAA: 2/6
- Attainable share ≥ 95% (near the realistic ceiling): 4/6
- Informed SAA ≥ 3% above PPO (room to improve): 2/6

## §17.1 interpretation: fair planners, same information as the agent (counts over the 6 markets)

- PPO at or above fair DLP: 6/6
- PPO at or above fair SAA: 5/6
- Fair SAA ≥ 3% above PPO (demonstrated room to improve): 0/6

