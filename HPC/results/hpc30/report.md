# 30-seed replication (hpc30)

Best checkpoints, 200 evaluation nights. Intervals: two-level bootstrap (training seeds, then nights), regimes compared on matched seeds. Material = VIC >= 3% and interval excludes 0.

## Every configuration

| preset | regime | seeds | mean profit | seed range (min-max) | final vs best |
|---|---|---|---|---|---|
| v2_loose_R0 | blind | 30 | 23,205 | 21,640-23,770 | -2.1% |
| v2_loose_R0 | full | 30 | 24,120 | 22,919-24,821 | -0.1% |
| v2_loose_R0_kall | blind | 30 | 23,282 | 22,160-23,843 | -0.6% |
| v2_loose_R0_kall | full | 30 | 23,435 | 22,413-24,176 | +0.1% |
| v2_loose_R0_kall | lagged | 30 | 23,347 | 21,965-24,078 | +0.0% |
| v2_loose_R0_resort | lagged | 30 | 22,143 | 20,604-23,749 | +1.4% |
| v2_loose_R1 | blind | 30 | 28,761 | 26,775-29,547 | +0.3% |
| v2_loose_R1 | full | 30 | 30,481 | 29,847-30,768 | +0.0% |
| v2_loose_R1_kall | blind | 30 | 27,203 | 26,250-28,017 | -0.1% |
| v2_loose_R1_kall | full | 30 | 28,747 | 28,147-29,320 | -0.0% |
| v2_loose_R1_kall | lagged | 30 | 28,543 | 28,216-29,054 | +0.2% |
| v2_loose_R1_kall | no_rms | 30 | 28,094 | 27,326-28,818 | +0.0% |
| v2_loose_R1_kall | oracle | 30 | 28,387 | 27,995-28,732 | -0.3% |
| v2_loose_R1_kall | rms_only | 30 | 28,223 | 27,878-28,579 | -0.2% |
| v2_loose_R1_kall_inv | blind | 30 | 23,144 | 22,413-23,790 | -0.0% |
| v2_loose_R1_kall_inv | lagged | 30 | 23,306 | 22,316-24,179 | +0.3% |
| v2_loose_R1_kall_noisy | blind | 30 | 26,965 | 25,416-27,906 | +0.1% |
| v2_loose_R1_kall_noisy | lagged | 30 | 28,460 | 27,893-29,032 | -0.0% |
| v2_loose_R1_x2 | blind | 30 | 22,911 | 21,979-24,343 | +0.0% |
| v2_loose_R1_x2 | lagged | 30 | 24,169 | 23,135-24,704 | +0.1% |
| v2_loose_R1_x2late | blind | 30 | 23,485 | 22,492-24,690 | -0.1% |
| v2_loose_R1_x2late | lagged | 30 | 24,608 | 23,905-25,181 | +0.3% |
| v2_medium_R0 | blind | 30 | 22,127 | 21,036-22,784 | +0.2% |
| v2_medium_R0 | full | 30 | 22,181 | 21,382-22,753 | +0.2% |
| v2_medium_R0_kall | blind | 30 | 22,530 | 21,332-23,242 | -0.0% |
| v2_medium_R0_kall | full | 30 | 22,729 | 21,938-23,333 | -0.0% |
| v2_medium_R0_kall | lagged | 30 | 22,643 | 22,055-23,194 | -0.0% |
| v2_medium_R0_sigma0 | blind | 30 | 22,273 | 21,488-22,936 | +0.1% |
| v2_medium_R0_sigma0 | full | 30 | 22,383 | 21,774-22,739 | +0.3% |
| v2_medium_R0_x2 | blind | 30 | 21,674 | 20,992-22,824 | -0.1% |
| v2_medium_R0_x2 | lagged | 30 | 21,847 | 21,269-22,518 | +0.3% |
| v2_medium_R1 | blind | 30 | 22,474 | 21,235-23,243 | +0.1% |
| v2_medium_R1 | full | 30 | 24,159 | 23,679-24,461 | +0.3% |
| v2_medium_R1 | lagged | 30 | 23,798 | 22,678-24,252 | +0.2% |
| v2_medium_R1 | no_rms | 30 | 23,140 | 22,185-23,729 | +0.2% |
| v2_medium_R1 | oracle | 30 | 23,913 | 22,781-24,199 | -0.1% |
| v2_medium_R1 | rms_only | 30 | 24,018 | 22,867-24,312 | +0.2% |
| v2_medium_R1_beta05 | blind | 30 | 22,695 | 21,571-23,284 | +0.0% |
| v2_medium_R1_beta05 | full | 30 | 24,161 | 23,435-24,532 | +0.2% |
| v2_medium_R1_kall | blind | 30 | 22,836 | 22,099-23,258 | -0.0% |
| v2_medium_R1_kall | full | 30 | 23,529 | 23,136-23,771 | +0.1% |
| v2_medium_R1_kall | lagged | 30 | 23,418 | 23,038-23,646 | +0.1% |
| v2_medium_R1_kall_inv | blind | 30 | 23,343 | 22,761-23,781 | +0.1% |
| v2_medium_R1_kall_inv | lagged | 30 | 23,559 | 23,220-23,897 | +0.2% |
| v2_medium_R1_kall_noisy | blind | 30 | 23,114 | 22,385-23,623 | +0.2% |
| v2_medium_R1_kall_noisy | lagged | 30 | 23,619 | 23,215-23,921 | -0.1% |
| v2_medium_R1_resort | lagged | 30 | 23,216 | 22,622-23,543 | +0.1% |
| v2_medium_R1_sigma0 | blind | 30 | 22,715 | 22,160-23,298 | +0.2% |
| v2_medium_R1_sigma0 | full | 30 | 24,138 | 23,701-24,384 | +0.2% |
| v2_medium_R1_sigmahi | blind | 30 | 22,445 | 21,135-23,374 | -0.2% |
| v2_medium_R1_sigmahi | full | 30 | 23,174 | 22,000-24,182 | -0.0% |
| v2_medium_R1_wtplate | blind | 30 | 22,598 | 21,733-23,562 | +0.1% |
| v2_medium_R1_wtplate | full | 30 | 24,374 | 23,001-24,968 | +0.2% |
| v2_medium_R1_x2 | blind | 30 | 21,589 | 20,575-21,983 | -0.2% |
| v2_medium_R1_x2 | lagged | 30 | 22,209 | 21,914-22,558 | +0.3% |
| v2_medium_R1_x2late | blind | 30 | 21,786 | 20,567-22,535 | +0.2% |
| v2_medium_R1_x2late | lagged | 30 | 22,481 | 20,896-22,828 | +0.5% |
| v2_tight_R0 | blind | 30 | 18,827 | 18,445-19,020 | -0.6% |
| v2_tight_R0 | full | 30 | 18,998 | 18,478-19,186 | -0.2% |
| v2_tight_R0_kall | blind | 30 | 18,918 | 18,418-19,171 | -0.3% |
| v2_tight_R0_kall | full | 30 | 19,062 | 18,819-19,301 | -0.1% |
| v2_tight_R0_kall | lagged | 30 | 19,005 | 18,643-19,213 | -0.0% |
| v2_tight_R1 | blind | 30 | 18,389 | 18,043-18,619 | -0.2% |
| v2_tight_R1 | full | 30 | 18,615 | 18,166-18,834 | -0.3% |
| v2_tight_R1_kall | blind | 30 | 18,671 | 18,124-18,953 | +0.2% |
| v2_tight_R1_kall | full | 30 | 18,858 | 18,595-19,073 | +0.1% |
| v2_tight_R1_kall | lagged | 30 | 18,782 | 18,350-18,946 | +0.1% |
| v2_tight_R1_x2 | blind | 30 | 22,982 | 22,846-23,365 | -0.1% |
| v2_tight_R1_x2 | lagged | 30 | 23,145 | 22,683-23,559 | +0.1% |

## Value of competitor information (regime vs blind, same preset)

| preset | regime | VIC | two-level 95% CI | seeds | material |
|---|---|---|---|---|---|
| v2_loose_R0 | full | +3.9% | [+2.7%, +5.2%] | 30 | yes |
| v2_loose_R0_kall | full | +0.7% | [-0.5%, +1.8%] | 30 | no |
| v2_loose_R0_kall | lagged | +0.3% | [-0.8%, +1.4%] | 30 | no |
| v2_loose_R1 | full | +6.0% | [+4.7%, +7.4%] | 30 | yes |
| v2_loose_R1_kall | full | +5.7% | [+4.7%, +6.8%] | 30 | yes |
| v2_loose_R1_kall | lagged | +4.9% | [+3.9%, +6.0%] | 30 | yes |
| v2_loose_R1_kall | no_rms | +3.3% | [+2.4%, +4.3%] | 30 | yes |
| v2_loose_R1_kall | oracle | +4.4% | [+3.4%, +5.5%] | 30 | yes |
| v2_loose_R1_kall | rms_only | +3.8% | [+2.8%, +4.7%] | 30 | yes |
| v2_loose_R1_kall_inv | lagged | +0.7% | [-0.4%, +1.9%] | 30 | no |
| v2_loose_R1_kall_noisy | lagged | +5.5% | [+4.3%, +6.9%] | 30 | yes |
| v2_loose_R1_x2 | lagged | +5.5% | [+4.1%, +6.9%] | 30 | yes |
| v2_loose_R1_x2late | lagged | +4.8% | [+3.4%, +6.2%] | 30 | yes |
| v2_medium_R0 | full | +0.2% | [-0.8%, +1.3%] | 30 | no |
| v2_medium_R0_kall | full | +0.9% | [-0.1%, +1.9%] | 30 | no |
| v2_medium_R0_kall | lagged | +0.5% | [-0.4%, +1.5%] | 30 | no |
| v2_medium_R0_sigma0 | full | +0.5% | [-0.3%, +1.3%] | 30 | no |
| v2_medium_R0_x2 | lagged | +0.8% | [-0.3%, +1.9%] | 30 | no |
| v2_medium_R1 | full | +7.5% | [+6.2%, +9.0%] | 30 | yes |
| v2_medium_R1 | lagged | +5.9% | [+4.6%, +7.3%] | 30 | yes |
| v2_medium_R1 | no_rms | +3.0% | [+1.8%, +4.3%] | 30 | no |
| v2_medium_R1 | oracle | +6.4% | [+5.1%, +7.8%] | 30 | yes |
| v2_medium_R1 | rms_only | +6.9% | [+5.6%, +8.3%] | 30 | yes |
| v2_medium_R1_beta05 | full | +6.5% | [+5.2%, +7.8%] | 30 | yes |
| v2_medium_R1_kall | full | +3.0% | [+2.3%, +3.8%] | 30 | yes |
| v2_medium_R1_kall | lagged | +2.6% | [+1.8%, +3.3%] | 30 | no |
| v2_medium_R1_kall_inv | lagged | +0.9% | [+0.3%, +1.6%] | 30 | no |
| v2_medium_R1_kall_noisy | lagged | +2.2% | [+1.4%, +3.0%] | 30 | no |
| v2_medium_R1_sigma0 | full | +6.3% | [+5.2%, +7.4%] | 30 | yes |
| v2_medium_R1_sigmahi | full | +3.2% | [+1.5%, +5.2%] | 30 | yes |
| v2_medium_R1_wtplate | full | +7.9% | [+6.4%, +9.4%] | 30 | yes |
| v2_medium_R1_x2 | lagged | +2.9% | [+1.9%, +3.9%] | 30 | no |
| v2_medium_R1_x2late | lagged | +3.2% | [+2.0%, +4.4%] | 30 | yes |
| v2_tight_R0 | full | +0.9% | [+0.4%, +1.4%] | 30 | no |
| v2_tight_R0_kall | full | +0.8% | [+0.3%, +1.3%] | 30 | no |
| v2_tight_R0_kall | lagged | +0.5% | [-0.1%, +1.0%] | 30 | no |
| v2_tight_R1 | full | +1.2% | [+0.6%, +1.8%] | 30 | no |
| v2_tight_R1_kall | full | +1.0% | [+0.4%, +1.6%] | 30 | no |
| v2_tight_R1_kall | lagged | +0.6% | [+0.1%, +1.2%] | 30 | no |
| v2_tight_R1_x2 | lagged | +0.7% | [-0.1%, +1.7%] | 30 | no |

## Practical value: each agent vs current practice in its market

| preset | regime | vs best fixed price | vs pace rule | vs real NYC path | beats all three |
|---|---|---|---|---|---|
| v2_loose_R0 | blind | +4.7% [+2.3%, +7.1%] | +12.1% [+9.5%, +14.8%] | +6.7% [+4.4%, +9.2%] | yes |
| v2_loose_R0 | full | +8.8% [+6.4%, +11.4%] | +16.5% [+13.8%, +19.4%] | +10.9% [+8.5%, +13.4%] | yes |
| v2_loose_R0_kall | blind | +3.6% [+1.8%, +5.5%] | +14.5% [+11.6%, +17.7%] | +5.4% [+3.6%, +7.4%] | yes |
| v2_loose_R0_kall | full | +4.3% [+2.3%, +6.3%] | +15.2% [+12.2%, +18.4%] | +6.1% [+4.1%, +8.2%] | yes |
| v2_loose_R0_kall | lagged | +3.9% [+1.9%, +5.9%] | +14.8% [+11.9%, +17.9%] | +5.7% [+3.7%, +7.8%] | yes |
| v2_loose_R0_resort | lagged | +1.5% [-1.1%, +4.2%] | +9.9% [+6.6%, +13.5%] | -0.8% [-3.3%, +1.7%] | no |
| v2_loose_R1 | blind | +16.7% [+13.5%, +20.3%] | +14.7% [+12.2%, +17.2%] | +18.8% [+15.9%, +21.8%] | yes |
| v2_loose_R1 | full | +23.7% [+20.0%, +28.0%] | +21.5% [+19.0%, +24.1%] | +25.9% [+22.7%, +29.3%] | yes |
| v2_loose_R1_kall | blind | +7.4% [+5.6%, +9.3%] | +15.4% [+12.9%, +18.1%] | +9.7% [+7.4%, +11.8%] | yes |
| v2_loose_R1_kall | full | +13.5% [+11.6%, +15.4%] | +22.0% [+19.4%, +24.8%] | +15.9% [+13.8%, +18.0%] | yes |
| v2_loose_R1_kall | lagged | +12.7% [+10.9%, +14.5%] | +21.1% [+18.6%, +23.9%] | +15.1% [+13.1%, +17.1%] | yes |
| v2_loose_R1_kall | no_rms | +10.9% [+9.2%, +12.7%] | +19.2% [+16.8%, +21.9%] | +13.2% [+11.1%, +15.2%] | yes |
| v2_loose_R1_kall | oracle | +12.1% [+10.3%, +14.0%] | +20.5% [+17.9%, +23.1%] | +14.4% [+12.4%, +16.5%] | yes |
| v2_loose_R1_kall | rms_only | +11.4% [+9.6%, +13.3%] | +19.8% [+17.3%, +22.3%] | +13.8% [+11.7%, +15.8%] | yes |
| v2_loose_R1_kall_inv | blind | +5.4% [+3.1%, +7.7%] | +11.6% [+9.1%, +14.1%] | +7.3% [+5.2%, +9.4%] | yes |
| v2_loose_R1_kall_inv | lagged | +6.1% [+3.8%, +8.2%] | +12.3% [+9.9%, +14.9%] | +8.1% [+5.9%, +10.2%] | yes |
| v2_loose_R1_kall_noisy | blind | +10.9% [+8.2%, +13.6%] | +12.7% [+10.1%, +15.6%] | +9.0% [+6.6%, +11.4%] | yes |
| v2_loose_R1_kall_noisy | lagged | +17.1% [+14.8%, +19.4%] | +19.0% [+16.3%, +21.9%] | +15.0% [+13.1%, +17.1%] | yes |
| v2_loose_R1_x2 | blind | +8.4% [+6.2%, +10.6%] | +13.0% [+10.1%, +16.0%] | +11.4% [+8.8%, +14.2%] | yes |
| v2_loose_R1_x2 | lagged | +14.3% [+12.0%, +16.7%] | +19.2% [+16.0%, +22.4%] | +17.5% [+14.8%, +20.4%] | yes |
| v2_loose_R1_x2late | blind | +6.7% [+4.6%, +8.9%] | +11.3% [+8.6%, +14.2%] | +11.2% [+8.6%, +14.0%] | yes |
| v2_loose_R1_x2late | lagged | +11.8% [+9.6%, +14.0%] | +16.7% [+13.8%, +19.7%] | +16.5% [+13.8%, +19.4%] | yes |
| v2_medium_R0 | blind | +2.8% [+0.8%, +4.7%] | +6.6% [+4.5%, +8.7%] | +4.5% [+2.7%, +6.4%] | yes |
| v2_medium_R0 | full | +3.0% [+1.0%, +5.1%] | +6.9% [+4.7%, +9.1%] | +4.8% [+2.9%, +6.7%] | yes |
| v2_medium_R0_kall | blind | +5.1% [+3.3%, +6.9%] | +7.6% [+5.4%, +9.9%] | +5.3% [+3.6%, +7.0%] | yes |
| v2_medium_R0_kall | full | +6.0% [+4.2%, +7.8%] | +8.6% [+6.4%, +10.9%] | +6.3% [+4.4%, +8.0%] | yes |
| v2_medium_R0_kall | lagged | +5.6% [+3.8%, +7.4%] | +8.2% [+5.9%, +10.4%] | +5.9% [+4.1%, +7.6%] | yes |
| v2_medium_R0_sigma0 | blind | +3.7% [+1.7%, +5.5%] | +6.0% [+3.9%, +8.1%] | +5.6% [+3.9%, +7.3%] | yes |
| v2_medium_R0_sigma0 | full | +4.2% [+2.3%, +6.0%] | +6.5% [+4.4%, +8.5%] | +6.1% [+4.4%, +7.9%] | yes |
| v2_medium_R0_x2 | blind | +10.8% [+7.6%, +14.4%] | +5.7% [+3.3%, +8.1%] | +4.4% [+2.1%, +6.8%] | yes |
| v2_medium_R0_x2 | lagged | +11.7% [+8.4%, +15.2%] | +6.5% [+4.1%, +9.1%] | +5.2% [+2.8%, +7.8%] | yes |
| v2_medium_R1 | blind | +12.6% [+10.2%, +15.2%] | +13.2% [+10.4%, +16.0%] | +15.6% [+12.9%, +18.5%] | yes |
| v2_medium_R1 | full | +21.0% [+18.4%, +23.9%] | +21.7% [+19.3%, +24.1%] | +24.3% [+21.1%, +27.7%] | yes |
| v2_medium_R1 | lagged | +19.2% [+16.7%, +22.1%] | +19.9% [+17.4%, +22.3%] | +22.4% [+19.3%, +25.7%] | yes |
| v2_medium_R1 | no_rms | +15.9% [+13.5%, +18.4%] | +16.6% [+14.1%, +19.2%] | +19.0% [+16.1%, +22.1%] | yes |
| v2_medium_R1 | oracle | +19.8% [+17.3%, +22.5%] | +20.5% [+18.1%, +23.0%] | +23.0% [+19.8%, +26.3%] | yes |
| v2_medium_R1 | rms_only | +20.3% [+17.7%, +23.1%] | +21.0% [+18.6%, +23.4%] | +23.5% [+20.5%, +27.0%] | yes |
| v2_medium_R1_beta05 | blind | +13.4% [+10.9%, +15.9%] | +15.0% [+12.2%, +17.7%] | +16.5% [+13.8%, +19.3%] | yes |
| v2_medium_R1_beta05 | full | +20.7% [+18.0%, +23.5%] | +22.4% [+19.9%, +24.8%] | +24.0% [+21.0%, +27.5%] | yes |
| v2_medium_R1_kall | blind | +9.9% [+8.0%, +11.7%] | +12.6% [+10.3%, +15.0%] | +11.0% [+9.0%, +13.0%] | yes |
| v2_medium_R1_kall | full | +13.3% [+11.5%, +15.1%] | +16.1% [+13.9%, +18.4%] | +14.3% [+12.4%, +16.3%] | yes |
| v2_medium_R1_kall | lagged | +12.7% [+11.0%, +14.5%] | +15.5% [+13.3%, +17.8%] | +13.8% [+11.8%, +15.8%] | yes |
| v2_medium_R1_kall_inv | blind | +11.4% [+9.6%, +13.5%] | +13.6% [+11.4%, +15.8%] | +11.5% [+9.9%, +13.1%] | yes |
| v2_medium_R1_kall_inv | lagged | +12.5% [+10.5%, +14.6%] | +14.7% [+12.5%, +16.9%] | +12.6% [+10.9%, +14.3%] | yes |
| v2_medium_R1_kall_noisy | blind | +10.8% [+8.8%, +13.0%] | +11.9% [+9.5%, +14.5%] | +9.6% [+7.7%, +11.6%] | yes |
| v2_medium_R1_kall_noisy | lagged | +13.2% [+11.2%, +15.5%] | +14.3% [+12.0%, +16.8%] | +12.0% [+10.2%, +13.9%] | yes |
| v2_medium_R1_resort | lagged | +15.3% [+12.7%, +18.3%] | +12.9% [+10.5%, +15.4%] | +13.3% [+11.3%, +15.4%] | yes |
| v2_medium_R1_sigma0 | blind | +14.3% [+12.3%, +16.4%] | +12.8% [+10.3%, +15.3%] | +17.0% [+14.4%, +19.9%] | yes |
| v2_medium_R1_sigma0 | full | +21.4% [+19.0%, +24.0%] | +19.8% [+17.6%, +22.2%] | +24.3% [+21.0%, +27.8%] | yes |
| v2_medium_R1_sigmahi | blind | +12.7% [+9.0%, +16.8%] | +12.2% [+8.0%, +16.4%] | +12.4% [+8.1%, +16.9%] | yes |
| v2_medium_R1_sigmahi | full | +16.4% [+12.5%, +20.6%] | +15.9% [+11.8%, +20.1%] | +16.0% [+11.4%, +20.9%] | yes |
| v2_medium_R1_wtplate | blind | +9.3% [+6.5%, +11.9%] | +6.5% [+4.0%, +9.1%] | +10.0% [+7.5%, +12.5%] | yes |
| v2_medium_R1_wtplate | full | +17.9% [+15.4%, +20.5%] | +14.9% [+12.6%, +17.2%] | +18.6% [+16.0%, +21.3%] | yes |
| v2_medium_R1_x2 | blind | +11.2% [+8.9%, +13.4%] | +7.7% [+5.6%, +9.7%] | +10.6% [+8.5%, +12.7%] | yes |
| v2_medium_R1_x2 | lagged | +14.4% [+12.2%, +16.6%] | +10.8% [+8.9%, +12.6%] | +13.7% [+11.7%, +15.8%] | yes |
| v2_medium_R1_x2late | blind | +10.4% [+8.3%, +12.7%] | +4.1% [+2.1%, +6.0%] | +13.0% [+10.5%, +15.7%] | yes |
| v2_medium_R1_x2late | lagged | +14.0% [+11.6%, +16.4%] | +7.4% [+5.5%, +9.2%] | +16.6% [+13.9%, +19.7%] | yes |
| v2_tight_R0 | blind | +6.5% [+5.1%, +7.8%] | +17.4% [+15.4%, +19.5%] | +9.5% [+7.5%, +11.6%] | yes |
| v2_tight_R0 | full | +7.5% [+6.1%, +8.8%] | +18.4% [+16.4%, +20.5%] | +10.5% [+8.5%, +12.7%] | yes |
| v2_tight_R0_kall | blind | +6.6% [+5.3%, +7.8%] | +17.0% [+15.0%, +19.0%] | +8.2% [+6.5%, +10.0%] | yes |
| v2_tight_R0_kall | full | +7.4% [+6.2%, +8.7%] | +17.9% [+15.8%, +19.8%] | +9.0% [+7.2%, +10.9%] | yes |
| v2_tight_R0_kall | lagged | +7.1% [+5.8%, +8.4%] | +17.5% [+15.5%, +19.6%] | +8.7% [+6.9%, +10.7%] | yes |
| v2_tight_R1 | blind | +5.5% [+4.2%, +7.0%] | +12.5% [+10.8%, +14.3%] | +8.7% [+7.3%, +10.1%] | yes |
| v2_tight_R1 | full | +6.8% [+5.3%, +8.4%] | +13.9% [+12.2%, +15.7%] | +10.1% [+8.8%, +11.4%] | yes |
| v2_tight_R1_kall | blind | +5.5% [+4.2%, +6.9%] | +14.5% [+12.8%, +16.3%] | +10.3% [+9.0%, +11.7%] | yes |
| v2_tight_R1_kall | full | +6.6% [+5.3%, +8.0%] | +15.6% [+13.9%, +17.4%] | +11.4% [+10.2%, +12.6%] | yes |
| v2_tight_R1_kall | lagged | +6.2% [+4.9%, +7.5%] | +15.2% [+13.5%, +16.9%] | +11.0% [+9.7%, +12.2%] | yes |
| v2_tight_R1_x2 | blind | +0.2% [-0.3%, +0.9%] | +11.4% [+8.7%, +14.1%] | +1.9% [-0.6%, +4.2%] | no |
| v2_tight_R1_x2 | lagged | +1.0% [-0.2%, +2.2%] | +12.1% [+9.9%, +14.4%] | +2.6% [+0.6%, +4.5%] | no |

## Pre-registered hypotheses (§6 grid, k = 3) with 30 seeds

- H2 (R1 > R0) loose / medium / tight: inconclusive, supported, inconclusive
- H3 R1 (tight > medium, medium > loose): contradicted, inconclusive
- H3 R0 (tight > medium, medium > loose): inconclusive, contradicted
- H4 (hi > hat, hat > 0): contradicted, inconclusive
- H1 (constant level, uninformed rivals): +0.5% [-0.3%, +1.3%] -> consistent
- H5 (lagged <= full): lagged +5.9%, full +7.5%

## X5: one agent across markets (general lagged agent vs specialist lagged agents)

| test market | general vs specialist | seeds (general / specialist) |
|---|---|---|
| T1 medium R1 | -29.8% [-34.0%, -25.7%] | 30 / 30 |
| T2 loose R1 | -21.8% [-25.5%, -18.3%] | 30 / 30 |
| T3 tight R1 | -34.7% [-40.7%, -28.7%] | 30 / 30 |
| T4 medium R0 | -23.0% [-27.6%, -18.6%] | 30 / 30 |
| T5 loose R0 | -18.3% [-21.3%, -15.6%] | 30 / 30 |
| T6 tight R0 | -42.6% [-48.8%, -36.7%] | 30 / 30 |
| T7 medium R1, elasticity -0.7 | -20.2% [-22.8%, -17.6%] | 30 / 30 |
| T8 loose R1, elasticity -0.7 | -18.0% [-20.7%, -15.5%] | 30 / 30 |
| T9 medium R1, Resort curve | -26.1% [-30.3%, -22.0%] | 30 / 30 |
| T10 loose R0, Resort curve | -12.4% [-15.8%, -9.3%] | 30 / 30 |
