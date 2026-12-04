## v2_medium_R1

| regime | hotel | profit trunc | profit untrunc | occ trunc | occ untrunc |
|---|---|---|---|---|---|
| blind | learner | 22,310 | 22,310 | 0.921 | 0.921 |
| blind | matcher | 20,288 | 21,180 | 0.822 | 0.851 |
| blind | rms | 17,918 | 18,625 | 0.748 | 0.770 |
| blind | shocked_pace | 17,327 | 18,413 | 0.799 | 0.839 |
| blind | **market total** | 77,843 | 80,528 | | |
| lagged | learner | 23,866 | 23,866 | 0.991 | 0.991 |
| lagged | matcher | 20,211 | 21,248 | 0.834 | 0.872 |
| lagged | rms | 14,833 | 16,038 | 0.617 | 0.661 |
| lagged | shocked_pace | 16,906 | 18,116 | 0.789 | 0.838 |
| lagged | **market total** | 75,816 | 79,269 | | |
| full | learner | 24,336 | 24,336 | 0.986 | 0.986 |
| full | matcher | 20,563 | 21,263 | 0.839 | 0.864 |
| full | rms | 14,593 | 15,175 | 0.614 | 0.634 |
| full | shocked_pace | 17,188 | 18,022 | 0.801 | 0.833 |
| full | **market total** | 76,680 | 78,796 | | |

- market-total ranking, low to high: truncated ['lagged', 'full', 'blind']; untruncated ['full', 'lagged', 'blind'] -> CHANGED

## v2_medium_R0

| regime | hotel | profit trunc | profit untrunc | occ trunc | occ untrunc |
|---|---|---|---|---|---|
| blind | learner | 22,210 | 22,210 | 0.896 | 0.896 |
| blind | matcher | 21,191 | 21,298 | 0.842 | 0.846 |
| blind | pace | 20,551 | 20,715 | 0.844 | 0.849 |
| blind | random | 12,666 | 12,666 | 0.995 | 0.995 |
| blind | **market total** | 76,617 | 76,889 | | |
| full | learner | 22,448 | 22,448 | 0.904 | 0.904 |
| full | matcher | 21,084 | 21,197 | 0.837 | 0.841 |
| full | pace | 20,517 | 20,722 | 0.846 | 0.852 |
| full | random | 12,360 | 12,360 | 0.997 | 0.997 |
| full | **market total** | 76,409 | 76,727 | | |

- market-total ranking, low to high: truncated ['full', 'blind']; untruncated ['full', 'blind'] -> same

