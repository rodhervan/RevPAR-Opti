# §21 Training budget (exploratory; 10 seeds, fixed-customer mode, test nights 70000-70199)

## Was 1.2M steps enough? (it300 vs it150, same runs)

| market | lagged it150 | lagged change to 2.4M | blind it150 | blind change to 2.4M | smallest budget ≥ 99% of 2.4M (lagged / blind) |
|---|---|---|---|---|---|
| medium_R1 | 23,611 | +0.2% [-0.1%, +0.4%] | 23,007 | -0.7% [-2.0%, +0.1%] | 0.48M / 0.24M |
| loose_R1 | 28,918 | +0.0% [-0.8%, +0.7%] | 27,081 | +0.8% [+0.4%, +1.3%] | 0.60M / 0.72M |
| tight_R1 | 18,763 | +0.5% [+0.2%, +0.8%] | 18,684 | +0.0% [-0.3%, +0.3%] | 0.60M / 0.48M |
| medium_R0 | 22,677 | -0.1% [-0.9%, +0.6%] | 22,718 | +0.1% [-0.2%, +0.4%] | 0.24M / 0.36M |
| loose_R0 | 23,311 | -0.0% [-0.8%, +0.6%] | 23,251 | -0.3% [-1.6%, +0.7%] | 0.60M / 0.60M |
| tight_R0 | 19,045 | +0.2% [-0.1%, +0.6%] | 18,934 | -0.1% [-1.0%, +0.7%] | 0.24M / 0.24M |

## Value of competitor information against budget (VIC = lagged / blind − 1, seeds matched)

| market | VIC at 1.2M | VIC at 2.4M | change | criterion met? |
|---|---|---|---|---|
| medium_R1 | +2.6% [+1.8%, +3.5%] | +3.5% [+2.1%, +5.4%] | +0.9% [-0.1%, +2.3%] | no |
| loose_R1 | +6.8% [+5.5%, +8.3%] | +6.0% [+4.5%, +7.5%] | -0.8% [-1.8%, +0.0%] | no |
| tight_R1 | +0.4% [-0.2%, +1.1%] | +0.9% [+0.2%, +1.6%] | +0.5% [+0.0%, +0.9%] | n/a (not an informed 100/150 market) |
| medium_R0 | -0.2% [-1.2%, +0.8%] | -0.4% [-1.6%, +0.8%] | -0.2% [-1.1%, +0.5%] | n/a (not an informed 100/150 market) |
| loose_R0 | +0.3% [-0.8%, +1.1%] | +0.6% [-0.6%, +1.6%] | +0.3% [-0.5%, +1.1%] | n/a (not an informed 100/150 market) |
| tight_R0 | +0.6% [-0.2%, +1.6%] | +0.9% [-0.0%, +2.0%] | +0.3% [-0.3%, +1.3%] | n/a (not an informed 100/150 market) |

## Checkpoint selection (lagged and blind; test nights)

Validation pick = snapshot at or before it150 with the highest mean profit on the validation nights (per run).

| market | regime | best by training return (used) | final at 1.2M | validation pick | validation pick − training-return pick |
|---|---|---|---|---|---|
| medium_R1 | lagged | 23,548 | 23,611 | 23,654 | +0.5% [+0.2%, +0.9%] |
| medium_R1 | blind | 22,992 | 23,007 | 23,045 | +0.2% [+0.0%, +0.5%] |
| loose_R1 | lagged | 28,840 | 28,918 | 28,941 | +0.4% [-0.1%, +0.9%] |
| loose_R1 | blind | 27,031 | 27,081 | 27,119 | +0.3% [+0.1%, +0.6%] |
| tight_R1 | lagged | 18,759 | 18,763 | 18,789 | +0.2% [+0.0%, +0.3%] |
| tight_R1 | blind | 18,668 | 18,684 | 18,703 | +0.2% [-0.0%, +0.5%] |
| medium_R0 | lagged | 22,707 | 22,677 | 22,734 | +0.1% [-0.1%, +0.3%] |
| medium_R0 | blind | 22,716 | 22,718 | 22,720 | +0.0% [-0.2%, +0.2%] |
| loose_R0 | lagged | 23,347 | 23,311 | 23,389 | +0.2% [-0.1%, +0.5%] |
| loose_R0 | blind | 23,287 | 23,251 | 23,365 | +0.3% [-0.1%, +0.8%] |
| tight_R0 | lagged | 19,082 | 19,045 | 19,085 | +0.0% [-0.1%, +0.2%] |
| tight_R0 | blind | 19,055 | 18,934 | 19,090 | +0.2% [+0.0%, +0.3%] |

## Check: snapshot it150 against the §14 final checkpoint

- medium_R1 lagged: it150 = §14 final in 4/10 seeds
- medium_R1 blind: it150 = §14 final in 4/10 seeds
- loose_R1 lagged: it150 = §14 final in 3/10 seeds
- loose_R1 blind: it150 = §14 final in 8/10 seeds
- tight_R1 lagged: it150 = §14 final in 9/10 seeds
- tight_R1 blind: it150 = §14 final in 8/10 seeds
- medium_R0 lagged: it150 = §14 final in 4/10 seeds
- medium_R0 blind: it150 = §14 final in 5/10 seeds
- loose_R0 lagged: it150 = §14 final in 5/10 seeds
- loose_R0 blind: it150 = §14 final in 8/10 seeds
- tight_R0 lagged: it150 = §14 final in 7/10 seeds
- tight_R0 blind: it150 = §14 final in 4/10 seeds
