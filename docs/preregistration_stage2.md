# Pre-registration: the value of competitor price information for a single RL-priced hotel

**Status:** frozen before any Demand v2 training run. The git commit that introduces
this file is the timestamp; later edits go only in §11 (deviations log).
**Date:** 2026-09-21
**Repo state at freeze:** Stage 2 v1 results in `data/results/stage2_results.csv`
(memoryless and reactive rosters, blind/lagged regimes, 3 seeds); Demand v2 code
not yet written; empirical moments in `data/calibration/nyc_market_moments.json`
and `data/calibration/wtp_by_lead.json`.

---

## 1. Research question

An independent hotel without a revenue-management system can price using only
its own booking pace and the calendar, or it can also watch the public OTA rates
of its competitive set (rate-shopping tools, or manual checks). **How much is that
competitor price tape worth, and under which market conditions?**

This is a value-of-information question. Stage 1 measured the value of the
stochastic solution and the value of adaptivity for a monopolist; Stage 2
measures the value of competitor information for a hotel in a market. Both are
instances of the same idea: how much expected profit a decision maker gains
from an additional piece of information, given an optimizing policy that uses it.

## 2. Why this needs pre-registration

The v1 result ("competitor prices are worth approximately nothing") is an
artifact of a demand model in which the only hidden variable is a constant
per-episode level that own sales reveal within a few periods. Demand v2 is being
built to remove exactly that artifact. There is therefore an obvious risk of
tuning the new simulator until the tape becomes valuable. This document fixes the
hypotheses, the experimental grid, the decision rule, the validation moments and
their tolerances, and the interpretation of every outcome, before the simulator
parameters are calibrated and before any run starts.

## 3. Quantities

All quantities are per stay-night episode of $T = 30$ booking periods, for the
learner hotel only, evaluated on common random numbers (same seeds across arms).

- $\Pi_r$: expected total return of the learner under information regime
  $r \in \{\text{blind}, \text{lagged}, \text{full}\}$ with the best PPO checkpoint,
  $\Pi_r = \sum_{i \in S_1} \alpha(i)\, \mathbb E^{\pi_r}\big[\sum_{t=1}^{T} c_t(X_t, a_t) \mid X_1 = i\big]$
  with immediate return $c_t(i, a) = (a - u_L)\, \mathbb E[q_{L,t} \mid X_t = i, a]$
  (epochs $E$, state $X_t$, initial distribution $\alpha$ as in
  `docs/mdp_formulation_book_notation.md`; in dollars, i.e. $\rho = 1$),
  estimated by the mean over common-random-number episodes of the realized
  profit $\sum_t (p_t - u_L)\, q_t$.
- **Value of the tape:** $\mathrm{VOI}_r = (\Pi_r - \Pi_{\text{blind}}) / \Pi_{\text{blind}}$.
- **Value of perfect demand information (upper bound of any information):**
  $\mathrm{EVPI} = (\Pi_{\text{oracle}} - \Pi_{\text{blind}}) / \Pi_{\text{blind}}$, where the
  oracle is the informed dynamic-programming ceiling where it is exact
  (tape-independent rosters) and the informed rollout benchmark otherwise
  (reported as a benchmark, not a bound; see `docs/rl_market_model.md` §8).
- **Tape share of the information gap:** $\mathrm{VOI}_{\text{full}} / \mathrm{EVPI}$
  when EVPI is exact.
- Regimes: blind = no competitor prices in the observation; lagged = last
  period's competitor prices; full = current-period competitor prices.

## 4. Hypotheses

- **H1 (baseline, already observed in v1).** With a constant hidden demand level
  and uninformed rule-based rivals, $\mathrm{VOI}_{\text{full}} \approx 0$.
- **H2 (rival informedness).** When at least one rival observes the demand level
  (informed revenue-management system) the tape carries information about demand
  that own sales do not yet contain, so $\mathrm{VOI}_{\text{full}}$ is
  material and larger than under uninformed rivals.
- **H3 (capacity tightness).** $\mathrm{VOI}_{\text{full}}$ increases with capacity
  tightness, because the cost of mispricing a night that will sell out is higher
  and rivals' sell-outs (closures) redirect demand.
- **H4 (demand volatility).** $\mathrm{VOI}_{\text{full}}$ increases with the
  volatility of the evolving demand level, because own sales become a noisier
  signal of the current level.
- **H5 (lag).** $\mathrm{VOI}_{\text{lagged}} \le \mathrm{VOI}_{\text{full}}$, and the gap
  is larger under high volatility.

Directional predictions are stated so that they can fail. A flat map (no cell
material) is a legitimate outcome and is written up as such (§9).

## 5. Fixed settings (not varied)

| Setting | Value | Source |
|---|---|---|
| Hotels | 4 (learner + 3 rivals), homogeneous quality tier | v1 |
| Horizon | 30 periods, one stay night | v1 |
| Price grid | [50, 500] USD, continuous action | v1 |
| Unit cost | 40 USD per room sold; reward is profit | decision 2026-09-21 |
| Choice model | logit within a consideration set of the 3 cheapest affordable hotels, $\beta_p = 0.0099$ | `choice_model_params.json`, OTA sort order |
| Arrivals | lead-shaped profile from the 119k lead-time shares, scaled to the NYC 84.1 percent occupancy anchor at the medium tightness level | `demand_parameters.json`, `nyc_market_notes.md` |
| Willingness to pay | by lead bucket from `wtp_by_lead.json` (flat median, thicker upper tail near arrival), rescaled to NYC price levels | 119k bookings |
| Demand level | $m \sim U(0.7, 1.3)$ per episode, then AR(1) in logs: $x_{t+1} = \rho x_t + \sigma \epsilon_t$, $\rho = 0.9$ | Demand v2 |
| PPO | lr 1e-4, entropy 0.005, reward scale 1e-3, 150 iterations, best checkpoint by training return, 4 workers | Stage 1 stability protocol |
| Evaluation | 200 common-seed episodes (seeds 70000+), 40 probe episodes (seeds 80000+) | `scripts/run_stage2.py` |

## 6. Experimental grid

Factors:

- **Tightness** (learner and rival capacity, arrivals fixed): loose 150 rooms,
  medium 100 rooms, tight 60 rooms per hotel.
- **Rival roster:**
  - R0 uninformed: pace ($\delta = 0.10$), matcher, zero-intelligence (v1 reactive roster).
  - R1 informed and shocked: informed RMS (noisy signal of the true level,
    noise sd 0.15), shocked pace (flash promotions and closures at the calibrated
    rates of §7), matcher.
- **Regime:** blind, full at every cell; lagged at the headline cell only.
- **Volatility** $\sigma \in \{0, \hat\sigma, 2\hat\sigma\}$ where $\hat\sigma$ is the
  calibrated value from §7. Swept at the headline cell only; $\hat\sigma$ everywhere else.
- **Headline cell:** medium tightness, roster R1, $\hat\sigma$.

Run count:

| Block | Cells | Regimes | Seeds | Runs |
|---|---|---|---|---|
| Main grid: tightness x roster | 6 | 2 | 2 | 24 |
| Headline cell extras | 1 | lagged + third seed for all three regimes | | 5 |
| Volatility sweep at headline (sigma 0 and 2 sigma-hat) | 2 | 2 | 2 | 8 |
| **Total** | | | | **37** |

Budget: a v1 run takes about 8 minutes (150 iterations at 3 s each on the RTX 5080
setup). Demand v2 has more arrivals per period and a per-customer loop; the first
Demand v2 run is timed and if a run exceeds 25 minutes the loose-tightness row is
dropped first, then the volatility sweep is reduced to $2\hat\sigma$ only.

Baselines evaluated in every cell without training: fixed price (best of a
grid), pace rule in the learner slot, zero-intelligence floor, informed DP
ceiling where exact, informed rollout benchmark otherwise, and the **empirical
replay** policy (median real NYC price path by lead from the snapshots, rescaled
to the cell's price level).

## 7. Simulator validation gate (before any training run)

The market is simulated with rule-based hotels only (roster R1, no learner) and
the same moments computed by `scripts/analyze_market_moments.py` are computed on
the simulated price tape.

**Calibration moments** (used to set the free parameters, then frozen):
share of unchanged prices between consecutive periods, quantiles of percent
price change, share of drops larger than 20 percent, share of rises larger than
20 percent. Free parameters: promotion probability and depth, closure
probability, pace $\delta$, AR(1) $\sigma$.

**Hold-out moments** (not used for calibration; must be met without further
tuning):

| Moment | Empirical (NYC) | Tolerance |
|---|---|---|
| Within-night IQR over median, leads 11 to 45 | 0.35 to 0.37 | 0.25 to 0.50 |
| Within-night IQR over median, leads 0 to 5 | 0.43 to 0.47 | higher than mid-window value |
| Share of price increases, leads 11 to 45 | 0.57 to 0.61 | 0.50 to 0.70 |
| Median percent change inside 10 days of arrival | about 0 or slightly negative | in [-0.05, 0.02] |
| Sell-out or closure share of hotel-nights | 0.139 | 0.08 to 0.20 |

Gate outcome:

- **Pass:** all hold-out rows inside tolerance. Parameters are appended to §11
  and frozen. Training starts.
- **Fail:** the misses are reported in the thesis validation table, the
  parameters are still frozen (no second round of tuning against hold-out
  moments), and every result carries the caveat. Training still starts.

The point of the gate is that it can fail visibly, not that it must pass.

## 8. Decision rule

A cell shows a **material tape value** if both hold:

1. $\mathrm{VOI}_{\text{full}} \ge 0.03$ (3 percent of blind profit), and
2. the 95 percent bootstrap interval of the paired per-episode profit difference
   (full minus blind, common seeds, pooled over the cell's seeds) excludes zero.

A hypothesis is **supported** if the predicted ordering holds in every pair of
adjacent cells along its factor with non-overlapping bootstrap intervals, and
**contradicted** if the ordering is reversed in any adjacent pair with
non-overlapping intervals. Anything else is **inconclusive** and is reported as such.

Sanity conditions a trained policy must meet before its cell is counted (else
the cell is rerun once with a new seed and, if it fails again, reported as a
training failure): scarcity slope negative (price rises as remaining capacity
falls), best-checkpoint profit at least the best fixed price, and a
non-degenerate price distribution (within-episode price standard deviation
above 5 USD).

## 9. Interpretation committed in advance

- **All cells immaterial.** The thesis states that under a demand model matching
  the observed NYC price dynamics, a hotel's own booking pace already contains the
  information a competitor tape would add, and that rate-shopping data has low
  decision value for an independent hotel of this type. This is the honest
  version of the v1 result and is a publishable negative finding.
- **Material only under informed rivals (H2 supported, H3 or H4 not).** The tape
  is worth watching only when rivals know more about demand than the hotel
  does; its value is a proxy for their revenue-management systems.
- **Material under tightness or volatility, regardless of rivals.** The tape's
  value comes from market structure, not from rival sophistication, and scales
  with the cost of mispricing.
- **Material everywhere.** Competitor information is generally valuable; the v1
  null was a modeling artifact, which the thesis documents as a cautionary
  result about simulator assumptions.

No outcome will be described as "RL beats X by Y percent" as a headline. The
headline is the map of $\mathrm{VOI}$ over the grid together with EVPI.

## 10. Exploratory (not pre-registered)

Behavioral probes (responsiveness, demand sensitivity, price versus market),
cross-roster transfer, learning-curve comparisons, the cheapest-feasible choice
model, $\beta_p \times 3$, and any post-hoc explanation of mechanisms are
exploratory and will be labeled as such.

## 11. Deviations log

Entries are appended, never edited, in the form `date | what changed | why | consequence`.

- 2026-09-21 | document created | freeze before Demand v2 | none
- 2026-09-21 | Appendix A comp set changed from all other NYC hotels to each hotel's 8 nearest hotels by median price, with the market-wide median change as a separate control | the city-wide comp-set change is a night-level variable and is collinear with the night x pair fixed effects; the residual leave-one-out variation is mechanical and produced a spurious negative coefficient (-2.67, se 0.98) on the first run | the decision rule and interpretation of Appendix A are unchanged; the first-run spec is reported as unidentified, not as a result
- 2026-09-21 | sell-out/closure hold-out moment corrected from 0.139 to 0.045 and its tolerance re-based from 0.08-0.20 to 0.02-0.10 | the original proxy counted a hotel as sold out whenever it was missing at leads 1 and 3; on days when the Xotelo fetch failed (Sep 15-18 outage, partial fetches with as few as 14 hotels) every hotel was missing. scripts/validate_market.py counts an absence only when the snapshot-day x lead fetch returned at least 50 hotels | tolerance changed before calibration; documented in the thesis validation table
- 2026-09-21 | within-night dispersion hold-out compared at matched market size (empirical IQR/median recomputed on random 4-hotel subsets, 25 draws) with tolerance within 35 percent of the matched empirical value, instead of the absolute 0.25-0.50 band | the absolute band was measured on 71-hotel nights; a 4-hotel market cannot reproduce that quantity by construction | direction toward arrival (near-arrival dispersion higher than mid-window) unchanged
- 2026-09-21 | all empirical moments for the gate recomputed on the lead grid inside the 30-day window (30/14/7/3/1) | the simulated market cannot be observed at 60 and 90 days | calibration moments now: share unchanged 0.073, pct change quantiles -0.240/-0.090/0.000/0.083/0.330, drops >20 percent 0.082, rises >20 percent 0.108
- 2026-09-21 | structural change to the pace rule before the calibration was frozen: the pace target follows the expected booking curve (lead-time arrival profile) and a budgeted occupancy equal to the market anchor (0.841), instead of linear pace to 100 percent | with a late-heavy booking curve and a 100 percent budget every pace hotel was permanently behind pace and cut price every period, producing a downward drift (median change -4 percent per pair, share of increases 0.36 at lead 14) that no shock or volatility parameter could offset; a revenue manager compares on-the-books to a forecast, not to a straight line | this was decided after seeing the first hold-out table (share of increases and sell-out rows failed), so it IS a second look at hold-out moments; it is a change in the rule's definition, not a parameter search, and it is applied identically to rosters R0 and R1
- 2026-09-21 | dispersion hold-out compared inside real comp sets of 4 price-adjacent hotels (hotels ranked by median price and grouped consecutively) instead of 4 random hotels | random quartets mix budget and luxury hotels and measure cross-sectional quality heterogeneity, which a homogeneous 4-hotel market cannot reproduce by construction; the pre-registered fixed setting is homogeneous quality | matched empirical values become 0.150 (mid-window) and 0.173 (near arrival)
- 2026-09-21 | sell-out share by tightness added as a DIAGNOSTIC (not a gate criterion) | needed to interpret H3: loose 0.002, medium 0.037, tight 0.463 at the frozen parameters; the empirical 0.045 sits at the medium cell | none
- 2026-09-21 | PARAMETERS FROZEN: promotion prob 0.029 (depth 0.25), closure prob 0.024, stickiness 0.053, pace delta 0.047, AR(1) sigma 0.026, arrival scale 1.142 (uniform 9.1 to 27.4 base customers per period); random search 120 draws, 150 episodes, seed 2026, calibration distance 9.9 | end of calibration | GATE RESULT: 4 of 5 hold-out rows pass; FAIL on "near-arrival dispersion higher than mid-window" (simulated 0.100 vs 0.120 mid-window; empirical 0.173 vs 0.150). Simulated rivals converge toward arrival (matcher and pace rules pull together), real comp sets diverge. Per §7 no further tuning; every result carries this caveat and the thesis validation table reports it
- 2026-09-21 | volatility sweep changed from {0, sigma-hat, 2 sigma-hat} to {0, sigma-hat = 0.026, 0.15} | sigma-hat is weakly identified by price-change moments and came out small; 2 sigma-hat = 0.052 is indistinguishable from sigma-hat in 150 evaluation episodes, so the pre-registered sweep would test nothing. The high arm 0.15 is chosen a priori (a level swing of about 15 percent per period) before any training run | H4 is tested on a wider, still pre-specified, range
- 2026-09-22 | clarification of the §6 budget note: all training runs are CPU-only (RLlib default, no GPU requested; the policy network is tiny and the cost is Python environment simulation across 4 rollout workers). Measured Demand v2 run time 8.4 min (502 s), within the 25-min rule; no cells dropped | the note named the RTX 5080 machine, which could be read as GPU training | none
- 2026-09-22 | GRID COMPLETE: 37/37 runs trained and evaluated; verdicts recorded in data/results/voi_map.md (H2 inconclusive, H3 contradicted in both rows, H4 inconclusive, H5 consistent) | end of the pre-registered experiment | analysis from here on is exploratory and labelled as such
- 2026-09-21 | notation aligned with the reference text | consistency with thesis | no change in definitions
- 2026-10-01 | exploratory plan added as §12 (E1-E5) and committed before any of its runs | an independent evaluation (docs/evaluations/stage2_evaluation_2026-09-30.md) found that the 3-cheapest consideration cutoff, training-seed variance, checkpoint selection and replay truncation could each change a reported conclusion | none on the pre-registered results; new runs are written to separate *_explore / *_final files
- 2026-10-01 | (unlogged until now) the validation-gate market is not "roster R1, no learner" | `scripts/validate_market.py` puts a second shocked pace hotel in the learner slot and uses a shocked matcher, while training R1 has a plain matcher and the learner; R0 was never validated | every result carries the caveat that the validated market differs from the trained markets
- 2026-10-01 | (unlogged until now) R0 pace rule uses step 0.047 with the booking-curve target, not the 0.10 written in §6 | the structural pace change and the frozen delta (entries of 2026-09-21) were applied to both rosters | none beyond the existing entries
- 2026-10-01 | (unlogged until now) EVPI is not reported | the informed rollout benchmark is below blind PPO in 5 of 8 cells, so it is not an upper reference | a learned demand oracle (E2, E6) gives VIPD instead, labelled a benchmark
- 2026-10-01 | (unlogged until now) the second clause of H5 ("the gap is larger under high volatility") was not tested | the grid has no lagged runs in the volatility cells | H5 is reported as its first clause only
- 2026-10-01 | (unlogged until now) calibration figures in the 2026-09-21 freeze entry do not match a re-evaluation | at the frozen parameters the distance is 30.7 (`scripts/kall_moments.py`, 150 episodes), not 9.9; the stored validation run gives 0.098 vs 0.111 for the failed row, not 0.100 vs 0.120 | the objective is noisy at 150 episodes; the stored validation JSON is the reference
- 2026-10-01 | E1 is reported with 4 training seeds per k = all cell, although §12 named seeds 0-1 | seeds 2-3 come from E3, whose branch was set by the E1 rule | same verdict with seeds 0-1 only (medium R1: 3.2% [1.8, 4.7], ratio 0.36)
- 2026-10-01 | E2/E6 decomposition regimes have 2 seeds against 3-4 in blind/full; `scripts/analyze_explore.py` now compares regimes on the training seeds both have | the first E6 table compared 2 seeds with 4 (lagged/full 0.87); matched seeds give 1.02 | reported numbers use matched seeds
- 2026-10-01 | two runs resumed from `latest` mid-training (`v2_loose_R0_kall_blind` at iteration 120, `v2_loose_R0_kall_full` at 10) | the training streams were stopped to cap PyTorch threads | progress.csv has duplicated iterations for these runs; the resume design is the same as in the grid
- 2026-10-01 | E5 ran only with the k = 3 cutoff | specified before E1 showed the cutoff drives the value | E5 is reported as a k = 3 result; its k = all version is part of X2 (§13)
- 2026-10-01 | **base market from here on: logit over all affordable hotels (k = all)** | E1: the cutoff has no literature support (Ursu 2018; Chen & Yao 2017), the calibration cannot distinguish it (distance 30.7 vs 31.7), and it produced most of the grid's value | the pre-registered k = 3 grid remains the confirmatory result (rung S1 of the thesis staircase); all later experiments (§13) use k = all
- 2026-10-01 | X2 market elasticity computed exactly instead of by simulation | at equal prices and unconstrained capacity demand has a closed form (booking-curve weights × lognormal WTP survival; logit share for the own-price case, `scripts/measure_elasticity.analytic`); the simulated estimate named in §13 has noise of about ±0.2 with wide WTP dispersion because random streams desynchronise across prices (it matches the exact value, −1.8 vs −1.77, in the base market) | X2 frozen at WTP log-σ ×2.97 (market elasticity −0.70) and arrival scale 1.093 (all-rules occupancy 0.838); calibration distance 22.5, hold-out 4/5 (`data/calibration/x2_params.json`). Enz rules-only check: pattern not reproduced in any market (X2 R1: occupancy index 0.62, RevPAR index 0.72), because one-hotel price sensitivity stays near −2.8 with identical hotels; reported, not tuned
- 2026-10-01 | correction to the X2 rationale in §13 | the "literature range about −0.4 to −1.0" came from an unverified search summary; Canina & Carvell (2005), abstract verified, report about −0.14 for urban US hotels (−0.11 to −0.31 by segment); the project's own 119k estimate is −0.38 | the pre-registered X2 target −0.7 is kept as specified, and is reported as the price-sensitive end of the hotel evidence; a realistic market is likely less price-sensitive still
- 2026-10-09 | campaign hpc30: 7 of the first ~110 seeds failed at Ray startup on node nodei-9 ("The current node timed out during startup", busy node), before any training iteration | Ray startup is now retried after a random pause (`revpar.hpc.init_ray_for_slurm`, synced to the cluster while the campaign runs) | no effect on results: the failed seeds never trained, and the manager's repair pass reruns them from scratch, so they are not resumed runs
- 2026-10-16 | hpc30 complete (2026-10-11): 2,130 of 2,130 seeds trained and evaluated. The repair pass resubmitted 16 seeds in 7 configurations, not 7: all had failed at Ray startup before any iteration and reran from scratch, so there are no resumed runs | correction of the 2026-10-09 count | none on results
- 2026-10-16 | correction to §14 and HPC/HPC_SETUP.md §9: full-length training is not bit-reproducible across machines. Seeds 0-3 on Hypatia match the workstation runs exactly in 57 of 195 overlapping runs; the rest diverge after 3-17 iterations (the October validation compared only 5-20 iterations). Likely floating-point and sampling-order differences inside RLlib | runs are independent valid draws, but seeds 0-3 are not a reproducibility check | the 30-seed estimates are used as specified; the reproducibility claim is withdrawn
- 2026-10-19 | §16 added (algorithm comparison with hyperparameter tuning; step 16.1 PPO-LSTM with tuned-PPO control), committed with its trial files before any of its runs | earlier entries used one untuned learner | none on earlier results
- 2026-10-19 | §16.2 (SAC), §16.3 (TQC) and §16.4 added and committed with their trial files before any of their runs; both are run in advance, before the 16.1 result, through an unattended pipeline | §16 said a later step would be decided after the previous one's results; changed at the author's request because cluster load is expected to rise at the end of the semester | protocol, rules and decision criteria unchanged; selection between stages is mechanical
- 2026-10-20 | §16.1 stage 3: `ppo_lstm` v2_tight_R0_kall blind seed 6 failed at Ray startup in both repair passes (node nodei-7 overloaded; it never trained) and was rerun once more by hand, excluding that node | the author asked for all 30 seeds; the failure is unrelated to the run's outcome | logged in HPC/campaign/algo_ppo_lstm/repairs.txt; §16.1 results are reported with 30 seeds if the rerun succeeds
- 2026-10-20 | §16.5 (DQN) added and committed with its trial file before any of its runs; run in advance through the §16.4 pipeline | same reason as SAC/TQC (cluster load) | none on the protocol
- 2026-10-21 | Ray startup on the cluster now waits up to 300 s for the node to register (`revpar.hpc.init_ray_for_slurm`) instead of Ray's hard-coded 30 s, and an iteration with no finished episode is logged instead of crashing the run (`train_market.py`); synced while the §16 campaigns run, so it applies to jobs starting after 2026-10-21 17:00 UTC | on the saturated cluster 15 of 77 training jobs on 2026-10-21 failed at startup, before any training (including the hand rerun of `ppo_lstm` tight_R0 blind seed 6, a third time) | none on results: both changes act before training or on logging only; failed seeds are still rerun from scratch by the repair passes
- 2026-10-21 | §17.1 added (fair planners: estimated competitor model, yesterday's rival prices only, rival occupancy unknown), committed before any of its runs; §17's informed SAA relabelled "optimistic ceiling" | the §17 planners knew the rivals' rules, today's rival prices and rival occupancy, which a hotel cannot know (raised by the author after the §17 results) | §17 numbers stay on record with their labels; the RL-vs-OR verdict is taken from §17.1
- 2026-10-22 | §17.1 fair planners run on the workstation (`planning_eval.py --infos fair --workers 30`) instead of Hypatia | Hypatia unreachable since about 22:00 UTC on 2026-10-21 (university network problem, notified by email); the author chose to run locally | none: same code (commit 41dcf56), same seeds, deterministic per night
- 2026-10-24 | FREEZE declared (author, 2026-10-24): no new experiment specifications after 2026-10-27; SAC (§16.2) and DQN (§16.5) are reported with what has finished by about 2026-11-05, labelled incomplete otherwise; §16 steps 5-7 (APPO/IMPALA, DreamerV3, offline learning) are not run unless specified before the freeze | thesis draft due 2026-11-01; evaluation of 2026-10-24 | none on results
- 2026-10-24 | §17.2 (matched-model control) and §17.3 (planner strength check) added at the author's request, committed before any of their runs | evaluation of 2026-10-24 found the §17.1 information not equal (agent trained on true rivals) and the planner configuration untested | none on earlier results
- 2026-10-24 | §17.4 (standalone LSTM forecaster with DLP and SAA) added at the author's request, before the 2026-10-27 freeze and before any of its runs | the author asked for a standalone LSTM baseline next to RL | none on earlier results
- 2026-10-24 | §16.6 (APPO, IMPALA) added and committed with its trial files before any of their runs; the author chose APPO/IMPALA and offline learning among the remaining §16 steps (DreamerV3 dropped), with priority over the §17.4 LSTM evaluation; the §17.3 planner array was set to low priority (nice 10000) | author's priority | none on results
- 2026-10-24 | descriptive analysis added at the advisor's request (exploratory, no training, no decision rule): what the learned policies are (policy maps, reaction to rival prices, price paths, a depth-3 decision tree distilled from the tuned agent and evaluated as a policy) and how every policy behaves against the hotel's constraints (prices at the bounds, daily price changes, sell-outs, unsold rooms) with VaR and CVaR at 5% and 10%; replays of the recorded fixed-customer price paths (scripts/policy_probe.py, scripts/policy_report.py, HPC/results/policy/) | the results showed outcomes but not the policies or their feasibility | none on earlier results
- 2026-10-27 | §16.7 (offline learning: BC and CQL from a logged fair-DLP history) added on the freeze date, before any of its runs; it replaces §16 step 7 (offline learning from clairvoyant paths; IQL and MARWIL dropped) | the clairvoyant prices on information the agent cannot observe; a hotel's own history is the realistic data source; MARWIL needs whole-episode data that RLlib's column reader does not build | a calibration run on test nights 70000-70019 (one market) checked code and run time only; no setting was chosen from it
- 2026-10-27 | queue re-ordered (author, after the evaluation of 10-27): §17.2 submitted by hand (manager 784921) with priority over the waiting DQN tasks (nice 100 on DQN's pending arrays); then BC/CQL (§16.7), the §17.4 LSTM, and APPO/IMPALA last, reported as incomplete if not finished by 2026-11-05 | §17.2 decides the RL-vs-planning claim and was fifth in the queue | none on any setting
- 2026-10-27 | test-night uses outside evaluation, logged for completeness: the §16.7 calibration (nights 70000-70019, code and run time only) and the descriptive trees of 10-24 (fitted and scored on nights 70000-70199, so in-sample; §18.4 refits them on validation nights) | found by the evaluation of 10-27 | none on any verdict; the tree figures are relabelled in-sample
- 2026-10-28 | RESULTS CUT-OFF EXTENDED from 2026-11-05 to 2026-11-12 (author), decided before any §16.5 lagged-R0, §16.7, §17.4 or §18 result was seen | cluster throughput fell to about 8 concurrent runs (fair share 0.004); the extension buys writing time and lets the queued pre-registered work finish | anything unfinished on 11-12 is reported as incomplete
- 2026-10-28 | §16.6 APPO and IMPALA CUT (author): held pipeline 783553 cancelled (never started), IMPALA never submitted | about 6,000 CPU-h with no room behind DQN; the tuned learners tie within 0.5% on the tuning cell, so more learners do not change the conclusions | APPO/IMPALA are reported as specified but not run
- 2026-10-28 | §16.7 (BC/CQL), §17.4 and §18 moved to the express partition (author: a separate channel from DQN's training partitions), run by `HPC/cluster/express_chain.sh` as bundles of parallel tasks (`express_bundle.sh`); the §17.4 arrays 783554/783555 (held, never started) cancelled and resubmitted as express bundles with the same commands; BC/CQL run directly from `express_tasks_offline.txt` (same settings as the manifests) instead of the campaign manager; the workstation is the fallback for BC/CQL only | throughput; express had idle capacity | none on any setting
- 2026-10-28 | §17.2 evaluated on the workstation instead of Hypatia (cluster evaluation jobs starved by fair share); seed 11 of loose R1 retrained on the workstation because its cluster run never finished an episode (no best/; silent Ray env-runner failure) | timing; a failed run | none: same code and settings; the failed run is kept on disk, unused
- 2026-10-28 | DQN priorities corrected: the nice=100 set on 10-27 to let §17.2 go first also put the lagged R0 groups (784894/6/8) behind blind groups submitted later; lagged groups restored to nice 0 and the blind groups (784900, 784902, 785142, 785532) set to nice 100 | the §16 decision rule uses the lagged markets; our fair-share factor fell to 0.004 (about 8 concurrent runs), so not every DQN group can finish by 11-05 | none on any setting; blind DQN groups may be reported incomplete
- 2026-10-27 | logged late: §16.3 TQC stage 3 needed repair arrays 783496-783511 for 32 seeds that failed at Ray startup (node nodei-7 overloaded; they never trained) and were rerun from scratch excluding that node; TQC finished 360/360. §16.5 DQN stages 1-2 are complete on Hypatia (40/40 stage-1 trials, including t00); the repo copy lacked three trials only because it had not been fetched | found by the evaluation of 10-27 | none: failures unrelated to the runs' outcomes
- 2026-10-27 | §18 (robustness of the existing policies, evaluation only) added on the freeze date, before any of its runs | committee questions on price smoothness, seasonality and events, misspecification, rule validity and mechanism | no new training; no earlier verdict changes
- 2026-10-28 | §17.4 (forecasters and LSTM planners) run on the workstation instead of the express partition (author; its express bundles commented out of `express_queue.txt` so nothing runs twice); paused and resumed twice, finished nights kept (planning_eval skips them) | the author asked for it locally; express was busy with BC/CQL | none: same code, settings and nights
- 2026-10-29 | §17.4 forecast accuracy measured by a replay (`scripts/analyze_lstm_planners.py --replay`): `planning_eval.py` did not store the forecasts, so DLP-LSTM was replayed on the same nights with the fair planners' particle filter in the shadow (every replayed night reproduces the stored DLP-LSTM profit exactly). Both forecasts are scored on the DLP-LSTM trajectory | the forecasts were not stored | none: descriptive, measured on the pre-registered nights
- 2026-10-29 | §16.7 BC/CQL evaluated on the workstation (`scripts/wsl/eval_bc_cql.sh`) instead of the cluster; checkpoints fetched without `latest/` | cluster evaluation jobs starved by fair share (as §17.2 and DQN R1) | none: same scripts and nights
- 2026-10-30 | §18 implementation (`scripts/robustness_eval.py`), settled before any full run: tested on the workstation on 3 test nights with 2 seeds (every policy reproduced its stored profit exactly; no setting chosen from the outputs); the fair SAA and clairvoyant paths read from `data/robustness/<preset>_paths.csv`, packed from the workstation's results because Hypatia's copies of the fair SAA paths were incomplete; the planners (fair DLP) are built from the base market, so their demand prior and rival model stay those of §17.1 in every scenario; the fixed-price grid has 19 prices (as the §15 bracket) and its best price is chosen per scenario on the test nights (hindsight, as written); 18.3 and 18.5 use the §14 PPO only; the 18.4 trees use the `policy_rules.py` settings (depth 3, min leaf max(200, n/200)) on the 30 seeds' pooled decisions; run as the express bundle `robust18` (32 tasks) | implementation details not fixed by §18 | none on any verdict
- 2026-10-30 | §18 bundle: the five level tasks of the first job (787563) failed together about 85 min in (cause unknown: logs overwritten by the rerun; memory 7 of 40 GB); the chain resubmitted the bundle (787647), which skipped finished rows and completed every task; row counts complete, no duplicates | transient failure | none: same code and nights
- 2026-10-27 | §16.5 DQN stage-3 manager restarted with a queue limit of 260 instead of 120 (job 784893 replaces 784248), with the author's approval | the 48 held §17.4 jobs filled the 120 limit, so 30-seed groups went out one at a time | none: same manifest and settings; groups already submitted were skipped
- 2026-10-31 | the hold-out row "near-arrival dispersion higher than mid-window" (§7 row 2, §19 H2) is set aside in the write-ups; the other four rows are reported as before | no study supports the pattern, and it rests on 68 stay nights of one city in one season (it is not noise within that sample: night bootstrap of the difference +0.023 [0.006, 0.043]); decided by the author after seeing that the row fails in the calibration market and in 8 of 12 §19 runs, so it is a post-hoc reporting change | the row's results stay in HPC/results/validation/report.md and data/calibration/market_v2_validation.json; the Spanish write-up names the dropped row and the reason. Update the same day: re-measured on unseen data (scripts/dispersion_by_lead.py), the widening appears in NYC after the cutoff (+0.016 [-0.009, 0.035]) and in Lisbon (+0.040 [0.005, 0.047]) but not in Algarve (-0.008 [-0.034, 0.014]); a literature search found no hotel study of cross-hotel dispersion by lead time. The write-up now presents it as a tested pattern not shown to hold in general, left for future work
- 2026-11-04 | §16.6 APPO and IMPALA run after all, with the §16.6 protocol unchanged (trial files committed 2026-10-24): APPO first, IMPALA when APPO's stage 3 has submitted everything (sequencer step `drained algo_appo`), queue limit 140 each, node nodei-7 excluded as for DQN | the author deferred them on 10-31 rather than cutting them, and the training partitions are idle since DQN finished on 11-03 | none on any other result; whatever is not finished by the 2026-11-12 cut-off is reported as incomplete
- 2026-11-04 | §20 (depth of the readable rules) added after the 10-27 freeze, exploratory | the 2026-11-01 review of how policies are reported found depth 3 untested | none on §18.4, which stays as reported
- 2026-11-04 | §21 (training budget) and §22 (wider demand level) added after the 10-27 freeze, exploratory, on the express partition | asked by the author on 11-04; §21 also answers the advisor's question on checkpoint selection; §22 follows the §18.2 level finding | none on reported results unless §21's VIC criterion is met; code additions are opt-in (`--snapshot-every`, `--best-until`, new `_wide` presets, a `loguniform` level spec), so earlier runs are unchanged
- 2026-11-04 | §16.5 DQN repairs, recorded late (asked for by the 11-04 evaluation). Since 10-25, 70 of our training tasks (DQN and the other campaigns of that period) failed, all with Ray's 'node timed out during startup' error before their first iteration, so no checkpoint existed. The campaign manager resubmitted them in repair rounds (`HPC/campaign/algo_dqn/repairs.txt` on Hypatia: 11-01 and 11-02, round 2 empty on 11-03). Every repair log shows a fresh start and none resumed. The repairs are the same seeds with the same settings; 360/360 finished | transient Slurm/Ray startup failures on loaded nodes | none
- 2026-11-04 | §22 amended before any §22 run started (scenarios m = 0.35 and 2.8 added); §23 (full-observation trees) and §24 (operating-envelope gate) added after the freeze, exploratory | the 11-04 evaluation and the advisor's comment C21 | none on reported results
- 2026-11-15 | §26 e38: `v2_medium_R0_e38` lagged seed 17 hung at Ray startup before its first iteration (job cancelled at its limit, no checkpoint) and was rerun from scratch by the campaign's repair round 1 (`HPC/campaign/e38/repairs.txt`); 360/360 runs finished | transient Ray startup failure on a loaded node | none (fresh start, same seed and settings)
- 2026-11-15 | §26 e38 fair planners: 5 of the 78 planner tasks (SAA chunks: `v2_medium_R0_e38` 4/10, `v2_loose_R0_e38` 1-4/10) hit the 12 h limit and were resubmitted with a 24 h limit (array 802158); finished nights are skipped, so they continue where they stopped | SAA is slower in the wider-WTP market than the 12 h sizing of §17 assumed | none on settings; the planner rows of those two markets wait for the rerun
- 2026-11-15 | §27 Stage 1: seed 22 at elasticity -0.4 failed at its first iteration with no finished episode (slow Ray start, `KeyError: env_runners` in `train_calibrated.py`) and was rerun from scratch (802156) with the evaluation of -0.4 redone (802157); `train_calibrated.py` now logs an iteration with no finished episode instead of crashing, as `train_market.py` since 2026-10-21 | transient startup failure | none (logging only; fresh start, same seed and settings)

## 12. Exploratory plan (written 2026-10-01, committed before any of these runs)

Everything in this section is exploratory (post-grid) and will be labelled as such. It
comes from the independent evaluation `docs/evaluations/stage2_evaluation_2026-09-30.md`.
None of it changes §6-§9 or the verdicts in `data/results/voi_map.md`.

**Common settings.** Same PPO settings as §5 (150 iterations, 4 rollout workers, best
checkpoint by training return). The same 200 evaluation nights (seeds 70000-70199). Code:
presets and regimes in `src/revpar/market/config.py` (`_kall`, `_beta05`, `_wtplate`,
`v2_medium_R0_sigma0`, `EXPLORE_REGIMES`). Evaluation: `scripts/eval_grid.py --explore`,
which skips the rollout benchmark and writes `data/results/stage2_results_explore.csv` and
`v2_episodes_explore/`. The pre-registered result files are never written by these runs.

**Exploratory statistics.** For a cell and regime r against blind:

    VIC_r = mean profit under r / mean profit under blind − 1

Each mean is taken over all (training seed, night) pairs. The interval is a two-level
bootstrap with 4,000 draws. Each draw resamples the training seeds of r and of blind with
replacement, independently, because seed indices do not pair across regimes. It then
resamples the 200 nights with replacement, with the same nights for both regimes. The RNG
is seeded per cell. Per-seed means are reported alongside. Material means VIC ≥ 3% and the
two-level 95% interval excludes 0. The row bootstrap of §8 is also reported for
comparison with the grid.

**E1. Consideration set (k = all affordable).**
- Question: does VIC_full, and its ordering across capacity, survive when customers choose
  by logit over all affordable hotels, with no 3-cheapest cutoff?
- Runs: `v2_{loose,medium,tight}_R1_kall` and `v2_{loose,medium}_R0_kall`, blind and full,
  seeds 0-1 (20 runs).
- Caveat: the k = all market is not recalibrated, because retuning would be a second look
  at the hold-out moments. Its rules-only moments are reported next to the k = 3 ones.
- Diagnostic: share of periods in which the blind agent is strictly the most expensive of
  four open hotels.
- Rule:
  - Headline robust if VIC_full(medium R1, k=all) ≥ 3%, its two-level interval excludes 0,
    and it lies within 0.5-1.5× the k = 3 value.
  - Capacity ordering robust if loose > tight holds with non-overlapping two-level
    intervals in R1, and in R0 where both cells exist.
- Interpretation:
  - Robust: keep the headline. The capacity pattern may be presented as a finding,
    conditional on the calibration caveat for the loose and tight cells.
  - VIC_full(medium R1) < 3%, or its interval includes 0: the k = 3 headline is reported
    as the value of knowing one's rank in a price-sorted list, and the capacity pattern is
    attributed to the cutoff.
  - VIC holds but the capacity ordering changes: keep VIC, drop the capacity reading.

**E2. What the competitor prices carry, and a learned demand benchmark (medium R1).**
- Runs: three new observation regimes, seeds 0-1 (6 runs). The pre-registered blind and
  full runs are reused.
  - `rms_only`: current prices, informed hotel only.
  - `no_rms`: current prices of shocked pace and matcher only.
  - `oracle`: blind observation plus the true current demand level m_t.
- Metrics: VIC_rms_only, VIC_no_rms, and VIPD_learned = Π_oracle / Π_blind − 1. The
  oracle is labelled a learned benchmark, not a bound.
- Rule:
  - Demand channel dominant if VIC_rms_only ≥ 0.7 × VIC_full.
  - Positioning/shock channel dominant if VIC_no_rms ≥ 0.7 × VIC_full.
  - If VIC_full > VIPD_learned with disjoint intervals, the prices carry value beyond
    demand knowledge (a strategic channel).
- Interpretation: demand-dominant supports the reading of H2. Positioning-dominant means
  the conclusions must speak of competitive positioning, not demand information.

**E3. Training seeds where verdicts hinge, and the H1 cell.**
- Runs: seeds 2-3, blind and full, at `v2_loose_R0`, `v2_loose_R1`, `v2_medium_R1_sigma0`,
  `v2_medium_R1_sigmahi` and `v2_medium_R0` (20 runs). Plus the new H1 cell
  `v2_medium_R0_sigma0` (constant level, uninformed rivals), blind and full, seeds 0-1
  (4 runs).
- Branch: if E1 meets its headline-robust rule, E3 runs as written. Otherwise the 20 seed
  runs move to the `_kall` versions of the same capacity cells (loose R0/R1, medium R0) and
  `v2_medium_R1_kall` instead of the two volatility cells. The H1 cell is unchanged.
- Metric: VIC_full with the two-level bootstrap over 4 seeds. H2-H4 orderings are
  re-derived with the §8 comparison rule applied to two-level intervals.
- Rule: H1 consistent if VIC_full(medium R0, sigma 0) < 3% or its interval includes 0.

**E4. Checkpoint rule and untruncated replay (no training).**
- Checkpoint rule: evaluate the `final` checkpoint of all 37 pre-registered runs
  (`eval_grid.py --checkpoint final`). Recompute VIC_full per cell under best, final, and
  the mean of the two.
  - Rule: the checkpoint rule is immaterial if every material cell moves by ≤ 1.5 pp and
    no cell changes materiality. Otherwise headline numbers are reported as a range across
    rules.
- Replay: rerun the medium R1 and R0 replays with `agent_vs_rivals.py --no-truncate`,
  where rivals keep selling after the agent sells out.
  - Rule: a replay claim (who loses, market total by regime) is kept only if its sign and
    ranking survive.

**E5. Price sensitivity and late willingness to pay (medium R1).**
- Runs: `v2_medium_R1_beta05` (logit price coefficient 0.0050, half) and
  `v2_medium_R1_wtplate` (WTP median ×1.15 at leads ≤ 7). Blind and full, seeds 0-1
  (8 runs).
- Rule: robust if VIC_full ≥ 3% with the two-level interval excluding 0 in each variant.
- Interpretation: if beta05 removes VIC, the value of the prices depends on elastic
  demand, which Enz (2004, 2009) question. If wtplate raises VIC, the flat-WTP assumption
  is conservative.

**Order.** Night of 1 Oct: E1, then E2, then E5. 2 Oct: E4. Night of 3 Oct: E3 on the
branch set by E1.

**E6 (added 2026-10-01 after E1 and before running E6).** E1 left one robust cell:
loose R1 without the cutoff (VIC_full +6.0%, 4 seeds). E2 ran in the k = 3 market, where
part of the value is the cutoff. E6 repeats E2 where the value survives.
- Runs: `v2_loose_R1_kall` with regimes `rms_only`, `no_rms`, `oracle` and `lagged`,
  seeds 0-1 (8 runs). The four blind and four full seeds from E1/E3 are reused.
- Metrics, rules and interpretation: as in E2, plus VIC_lagged / VIC_full.
  - Yesterday's prices suffice if VIC_lagged ≥ 0.7 × VIC_full.
- E6 does not change the E1 verdict. It describes what the surviving value consists of.

## 13. Staircase toward a usable agent (written 2026-10-01, each block committed before its runs)

Goal and framing: `wiki/synthesis/thesis_direction.md`, `docs/plan_to_tool_2026-10-01.md`.
Everything here is exploratory relative to the §6 grid.

**Common settings.**
- Base market: k = all (§11, 2026-10-01). Same PPO settings, 150 iterations, best
  checkpoint, 200 evaluation nights (70000-70199). Statistics as in §12, on matched seeds.
- **Deployable agent = lagged regime** (own bookings + yesterday's competitor prices).
- The value of competitor prices is **VIC_lagged** (lagged vs blind). Full is reported
  only where it already exists.
- **Practical-value metric**, every cell: the deployable agent's profit relative to:
  - the best fixed price (tuned with hindsight on that market);
  - the pace rule;
  - the real NYC price path.

  "Beats current practice" means the two-level 95% interval of the ratio minus 1 excludes 0
  against all three.

**X1. What a hotelier loses if the simulator is wrong (evaluation only, no training).**
- Agents: the best checkpoints of the k = 3 and k = all runs, blind and full, all seeds.
- Each agent is evaluated, on the same 200 nights, in:
  - (a) its own market;
  - (b) the same cell with the other listing rule (k = 3 ↔ k = all);
  - (c) the other capacities, same roster and listing rule;
  - (d) the other roster, same capacity and listing rule.
- Metric:
  - transfer ratio = profit of the transferred agent / profit of the target market's own
    agents in the same regime (seeds pooled), minus 1;
  - also its profit against the target market's best fixed price and pace rule.
- Rule: robust to misspecification if transferred agents keep ≥ 95% of the target's
  specialist profit and still beat its best fixed price and pace rule.
- Also in X1:
  - the `final` checkpoints of the k = all runs (as E4);
  - untruncated replays of `v2_medium_R1_kall` and `v2_loose_R1_kall` (as E4, for the
    mechanism).
- Interpretation:
  - Robust: an agent trained in an imperfect simulator still beats the rules, which
    supports deployment.
  - Large losses: a single-market agent is fragile, and X5 is required.

**X2. Hotel-realistic price sensitivity.**
- Market elasticity (all hotels change price together) is −1.8 in the base market; the
  literature range is about −0.4 to −1.0. The target is **−0.7**: the midpoint, close to
  the average of tourism-demand reviews. The project's own within-night fixed-effects
  estimate from the 119k data is −0.38.
- Construction:
  - every lead bucket's WTP log-σ is multiplied by one factor c, solved so the simulated
    market elasticity (`scripts/measure_elasticity.py`, all hotels at 275) equals −0.7
    (analytic value about 1.07 / 0.35);
  - WTP medians are unchanged;
  - the arrival scale is re-solved so the all-rules validation market keeps occupancy
    0.841;
  - the logit price coefficient is unchanged;
  - moments are reported against NYC, with no tuning on them.
- Rules-only check against Enz (2004, 2009): a fixed-price hotel 10% above its comp-set
  median should show relative occupancy < 1 and relative RevPAR > 1. Reported for k = 3,
  k = all and X2.
- Runs:
  - preset family `_x2`: medium R1, loose R1, medium R0, tight R1; blind and lagged;
    seeds 0-2 (24 runs);
  - late-WTP arm `_x2late` (WTP median ×1.15 at leads ≤ 7, as E5): medium R1 and loose R1;
    blind and lagged; seeds 0-1 (8 runs).
- Rules:
  - practical-value metric as above;
  - VIC_lagged material as in §12;
  - each cell is compared with its k = all base value.
- Interpretation: if the agent's advantage over current practice survives realistic
  sensitivity, the S1-S2 behaviour was not an artefact of an over-elastic market. If
  VIC_lagged collapses, competitor prices matter only in over-elastic markets.

**X3. Stability of the base market (no new code).**
- Runs:
  - lagged regime, seeds 0-3, in all six k = all cells (24 runs);
  - `v2_tight_R1_kall` blind and full, seeds 2-3 (4 runs);
  - `v2_tight_R0_kall` blind and full, seeds 0-3 (8 runs).
- Metric: VIC_lagged and VIC_full with 4 seeds; practical-value metric for the lagged agent.
- Rule: as §12. The base-market map (2 rosters × 3 capacities) is reported with these
  numbers.

**X4. Realistic informed rival.** All competitor value left at k = all comes from the
informed hotel, which reads true demand (noise 0.15) and ignores its own inventory.
- Variants:
  - `noisy`: noise_sd 0.30 and smoothing 0.3, a forecast error in the range reported for
    hotel arrival forecasts (Weatherford & Kimes 2003, to verify);
  - `inv`: the informed hotel also multiplies its price by its booking pace, i.e. rooms
    sold against the expected booking curve (the pace rule's target), in the spirit of
    occupancy- and time-based multipliers (Bayoumi et al. 2013).
- Runs: `v2_{loose,medium}_R1_kall_{noisy,inv}`; blind and lagged; seeds 0-2 (24 runs).
- Rule: VIC_lagged material as in §12.
- Interpretation: if VIC_lagged stays material under both variants, the value is not an
  artefact of a perfect rival. If it collapses, competitor prices are worth something only
  against a perfectly informed rival, and the tool should rely on own pickup.

**X5. One agent across a family of markets.** A detailed specification (randomization
ranges, test markets, specialists, decision rule) will be appended here before any X5 run.
Outline:
- training over randomized capacity, demand level, price level and rival mix;
- lagged observation, prices relative to the market;
- tested on unseen capacities and on the Resort Hotel booking curve;
- rule: the general agent keeps ≥ 90% of each test market's specialist profit and beats
  its current-practice baselines.

**Order.** X3 runs first (no code). X1 evaluates while X2 is coded. X2 runs next, then X4,
then X5.

**X5 detailed specification (added 2026-10-01, before any X5 code was run).** X1 showed an
agent trained for one hotel size loses up to 45% at another size (median −12.8%) and often
falls below a fixed price, while a wrong listing rule or rival group costs little. X5 trains
one agent over a family of markets and tests it on fixed markets.

- **Family** (all drawn independently at every episode reset):
  - roster R0 or R1 (probability 1/2 each);
  - learner capacity C and each rival's capacity uniform on 60-226 rooms;
  - demand per room τ ~ U(0.6, 1.7): base arrivals = frozen base × (total rooms / 400) × τ.
    τ = 1 is the medium cell; loose is about 0.67, tight about 1.67;
  - price level λ ~ U(0.6, 1.4): price bounds, WTP medians, the informed anchor and unit
    cost all × λ. NYC is about 1, Lisbon/Algarve about 0.7;
  - WTP dispersion multiplier ~ U(1, 2.97): market elasticity from −1.77 to −0.70;
  - k = all, City Hotel booking curve, AR(1) σ 0.026, level prior as in the base market.
- **Observation**: the lagged regime, plus own capacity C/250 and demand per room τ/2. A
  hotelier knows its room count and its usual demand from its own history. Prices are
  normalised by the market's own bounds, so the policy sees relative prices.
- **Runs**: `v2_family`, lagged seeds 0-3 and blind seeds 0-1, 300 iterations, best
  checkpoint (6 runs).
- **Specialists for the out-of-distribution markets**: `v2_medium_R1_resort` and
  `v2_loose_R0_resort` (k = all, Resort Hotel booking curve), lagged, seeds 0-2 (6 runs).
- **Test markets** (fixed parameters, 200 evaluation nights):
  - T1-T6: the six k = all cells. Specialists: the X3 lagged agents.
  - T7-T8: X2 medium R1 and loose R1. Specialists: the X2 lagged agents.
  - T9-T10: the two Resort-curve markets. Specialists as above; this booking curve is never
    seen in training.
  - T11: medium R1 k = all at price level λ = 0.7 (Lisbon-like); no specialist.
- **Metrics**:
  - general / specialist profit − 1, with the two-level bootstrap;
  - the general agent against the market's best fixed price, the pace rule, and the real
    NYC path (scaled by λ);
  - VIC_lagged inside the family (general lagged vs general blind) per test market.
- **Rule**: S4 succeeds if the general agent keeps ≥ 90% of each specialist's profit
  (interval lower bound above −10%) and beats the best fixed price and the pace rule
  (intervals exclude 0) in every test market.
- **Interpretation**:
  - Success: a single agent with information a hotelier has prices sensibly across sizes,
    demand levels, price levels and elasticities. This is the agent the prototype uses.
  - Partial success, with failures concentrated in the Resort markets: the agent needs the
    hotel's own booking curve. The prototype then has to be trained per booking-curve
    family.

## 14. 30-seed replication on Hypatia (written 2026-10-09, before any of its runs)

**Why.** The grid and §12-§13 used 2-4 training seeds per configuration. Seed-to-seed
variation is of the same order as the effects (headline seeds 7.4-11.2%). The project norm
from 2026-10-09 is at least 30 seeds per configuration. Runs move to the Uniandes cluster
Hypatia, where training and evaluation were verified bit-identical to the workstation
(`HPC/HPC_SETUP.md` §9).

**Configurations.** Every configuration trained so far: 71 lines in
`HPC/cluster/campaign_hpc30.txt`, submitted in this order:

| Tier | Contents | Configurations |
|---|---|---|
| A | Base market k = all: 6 cells × blind / lagged / full | 18 |
| B | X2 (4 cells + late-WTP arm, blind / lagged) and X4 (4 cells, blind / lagged) | 20 |
| C | The §6 grid (k = 3), as pre-registered | 17 |
| D | E2 and E6 decomposition regimes, E5 sensitivity, the H1 cell | 12 |
| E | X5 as specified (`v2_family` lagged and blind, 300 iterations) and its two Resort specialists | 4 |

**Settings.** Identical to the original runs:
- PPO settings, 150 iterations (300 for `v2_family`), 4 env runners.
- Training seeds 0-29. Seeds 0-3 repeat the existing workstation runs; because training is
  bit-identical, they double as a reproducibility check.
- Checkpoints go to `checkpoints_hpc30/` on the cluster. Evaluation output goes to
  `HPC/results/hpc30/` (`scripts/campaign_eval.py`).
- Evaluation uses the same 200 nights (70000-70199) and both the best checkpoint (primary,
  as before) and the final one. Rule baselines are computed once per preset, without the
  rollout benchmark.
- Submission is automated by `HPC/cluster/campaign_manager.sh`.

**Statistics.** As in §12-§13: two-level bootstrap (training seeds, then nights), regimes
compared on matched seeds, materiality VIC ≥ 3% with the interval excluding 0. The §6
verdicts are re-derived with the §8 comparison rule on these intervals, and the §12-§13
decision rules are applied unchanged.

**Which number is reported.** Decided now, before seeing any 30-seed result:
- The 30-seed estimates replace the 2-4-seed estimates as the reported numbers in the
  thesis.
- The original pre-registered §6 verdicts (2-3 seeds) are still reported as the
  confirmatory record, next to their 30-seed replication.
- Where the two disagree, both are shown, and the text follows the 30-seed result.

**Failures and resumes.** A seed that fails or hits the time limit is resubmitted by the
manager (up to two repair passes) and resumes from its last `latest/` checkpoint. Resumed
runs are valid but not bit-identical. Each one is listed in
`HPC/campaign/hpc30/repairs.txt` and logged in §11. Seeds still missing after the repair
passes are reported as missing, not replaced.

**X5.** It is rerun exactly as specified, although the 2-4-seed version failed its rule.
Any change to the X5 design (for example reward normalisation) will be a separate,
separately specified entry.

**Planned after training (specified separately before it runs).** X1 cross-market
evaluation with 30 seeds.

## 15. Perfect-information reference: clairvoyant planner (written 2026-10-17, before any of its runs)

**Why.** The policies so far have no "best possible" reference. The informed rollout earned
less than the blind agent, the demand-oracle agent is learned and not a bound (the lagged
agent beats it in one cell), and the exact DP applies only to non-reacting rivals.

**Fixed-customer mode** (`MarketConfig.crn`, evaluation only).
- The default simulator draws random numbers in a price-dependent order: one choice shock
  per affordable hotel. A planner that knows the future could therefore choose prices that
  steer which customers appear, inflating the reference.
- In fixed-customer mode each night has separate streams: one for the demand path, one per
  period for the customers (arrivals, willingness to pay, one choice shock per hotel), and
  one per rival.
- A night's customers are then identical under any price path (`tests/test_market_crn.py`).
- Same distributions as the default mode; only the draws differ. Training and every
  earlier result are unchanged (default mode).

**Clairvoyant planner** (`src/revpar/market/clairvoyant.py`).
- It knows the whole night (every customer, demand path, rival shock) and simulates the
  rivals' reactions exactly.
- It searches the learner's 30 prices:
  - beam searches of width 8 and 16 on a $25 grid, scored by realised profit plus a
    rollout at constant price;
  - and the best price path of the evaluated policies on that night;
  - each start is improved by coordinate descent (grid prices and moves of ±5 to ±60
    USD) until a sweep finds nothing;
  - the best local optimum is kept.
- It is a lower bound on the true clairvoyant optimum. Because policies' paths are among
  its starts, it is never below any evaluated policy on any night.
- Search-quality check before freezing (4 nights, medium R1 k = all): starts end in local
  optima that differ by 0-2%, and no single start always wins. Hence the multi-start design.

**Markets.** 11, listed in `HPC/cluster/crn_markets.txt`:
- the 6 base cells (k = all);
- the 4 X2 cells;
- the original headline cell (`v2_medium_R1`).

**Evaluated on the same 200 fixed-customer nights:**
- the rule baselines;
- all 30-seed agents of §14 (best checkpoints, every regime trained for the market);
- the planner.

Script: `scripts/crn_eval.py`, run on Hypatia as `HPC/cluster/crn_eval.sh`.

**Metrics.**
- Per market:
  - clairvoyant profit per night;
  - each policy's share of it (Π_policy / Π_clairvoyant);
  - the gap in USD per night, with a two-level bootstrap (training seeds, then nights).
- For the trade-off figure: mean profit per night and the mean profit of the worst 10% of
  nights (20 of 200).
- No decision rule. This is a descriptive reference, and it does not change any §6-§14
  verdict.

**Not claimed.** The planner is not a policy: it uses the future. The gap measures what
perfect foresight of demand, customers and rival shocks would add, not what a better
learner could reach.

## 16. Algorithm comparison with hyperparameter tuning (written 2026-10-19, before any of its runs)

**Why.** Every result so far uses one learner, PPO, with hand-set settings that were never
tuned. Against the clairvoyant reference (§15) the lagged agent captures 73-89% of the
attainable profit. Part of that gap is foresight no policy can have, but part may be the
learner. This entry asks whether another RLlib algorithm, tuned with the same budget,
earns more on the same markets.

**One algorithm at a time.** Each algorithm is a step with its own subsection (§16.1,
§16.2, ...), written and committed before its runs. The order is fixed now; whether to run
a later step is decided after the previous one's results:
1. PPO with memory (LSTM), with tuned PPO without memory as its control (this entry);
2. SAC; 3. TQC; 4. DQN on a $10 price grid (Rainbow options); 5. APPO / IMPALA;
6. DreamerV3; 7. offline learning from clairvoyant price paths (BC, MARWIL, IQL, CQL).

**Tuning protocol (identical for every algorithm).**
- Tuning cell: `v2_medium_R1_kall`, lagged. Every trial is scored on the **validation
  nights 90000-90199**, which are disjoint from the test nights 70000-70199 and the probe
  nights 80000-80039. Test nights are never used for any choice.
- Budget: 1.2 million environment steps per trial (the 150 × 8,000 steps of every PPO run so
  far); iterations = 1.2M / train batch.
- Score: validation profit per night of the best checkpoint by training return (the
  checkpoint rule of all earlier runs).
- **Stage 1:** 40 configurations, seed 0. Trial `t00` is the current setting; `t01`-`t39`
  are drawn at random from the space below (`scripts/tune.py make`, draw seed 20261019).
  The drawn trial files are committed with this entry (`HPC/cluster/tune/<space>_stage1.txt`).
- **Stage 2:** the 5 best stage-1 trials are retrained with seeds 1-4.
- **Selection:** the trial with the highest mean validation profit over seeds 0-4.
- Random search with full-length trials, not Bayesian search with early stopping: it is
  deterministic, fits one Slurm array per stage, and a 40-trial budget per algorithm is
  affordable. Every algorithm gets the same 40 + 20 runs.
- Fixed in every trial: γ = 1 (the objective is the undiscounted profit of the night),
  reward scale 10⁻³, value clip 10, 4 env runners.

**Confirmation (stage 3).** The selected configuration is trained with seeds 0-29 on the 6
base cells (k = all), blind and lagged: 12 configurations, 360 runs, under
`checkpoints_algos/<space>/`. Evaluation as in §14 (`scripts/campaign_eval.py`, nights
70000-70199, best checkpoint primary) and the fixed-customer clairvoyant share of §15
(`scripts/crn_eval.py`) on the same 6 cells.

**Comparison and decision rule.**
- Reference: the §14 PPO agents of the same cell and regime (seeds 0-29).
- Different algorithms are independent samples: the bootstrap resamples each algorithm's
  training seeds separately, then the (common) nights.
- In a cell, an algorithm is **better** if its mean profit per night exceeds PPO's by at
  least 1% with the 95% interval excluding 0, and **worse** if it is below PPO with the
  interval excluding 0.
- It replaces PPO as the thesis learner if it is better in at least 4 of the 6 lagged cells
  and worse in none. Otherwise it is reported as a comparison only.
- Reported with it: the share of the clairvoyant profit, and the value of competitor
  information (lagged vs blind, matched seeds) recomputed under that algorithm. The §6-§15
  verdicts are not changed by this entry.
- Home advantage: the tuning cell is one of the 6 test cells. Results are shown for it and
  separately for the other 5 cells (transfer to markets not used for tuning).

### 16.1 PPO with memory (LSTM) and tuned PPO control

**Why memory.** The PPO policy sees only the current observation. A hotel's history within
the night (its own pickup and the rivals' recent moves) may say something about the night's
demand that a single snapshot does not. An LSTM over the 30 periods lets the policy use it.

**Spaces** (`scripts/tune.py`, spaces `ppo_lstm` and `ppo`):

| Hyperparameter | Values | Current setting |
|---|---|---|
| learning rate | log-uniform 3·10⁻⁵ to 10⁻³ | 10⁻⁴ |
| entropy coefficient | log-uniform 10⁻⁴ to 3·10⁻² | 0.005 |
| train batch (steps) | 4,000 / 8,000 / 16,000 | 8,000 |
| minibatch | 128 / 256 / 512 / 1,024 (≤ batch) | 512 |
| epochs per batch | 5 / 10 / 20 / 30 | 30 |
| clip | 0.1 / 0.2 / 0.3 | 0.3 |
| GAE λ | 0.9 / 0.95 / 1.0 | 1.0 |
| hidden layers | 64-64 / 128-128 / 256-256 | 256-256 |
| shared policy and value layers | yes / no | yes |
| LSTM cell (`ppo_lstm` only) | 32 / 64 / 128 / 256 | (64) |
| sequence length (`ppo_lstm` only) | 10 / 20 / 30 periods | (30) |

In `ppo_lstm` the hidden layers are the feed-forward layers before the LSTM. Its `t00` is
the current setting plus an LSTM of 64 cells over the whole night.

**Control.** The `ppo` space runs stages 1-2 with the same protocol. It separates the effect
of memory from the effect of tuning. At stage 3 it is trained on the 6 lagged cells only (180
runs), and only if its selected trial is not `t00`; otherwise the §14 runs are the control.

**Evaluation of recurrent policies.** The policy starts each night from its initial state
and carries it through the 30 periods (`MarketRLPolicy`), greedily as for all agents.

**Compute.** Stage 1: 80 runs; stage 2: 40 runs; stage 3: 360 (+180) runs, on Hypatia
(`HPC/cluster/tune_array.sh`, then `HPC/cluster/train_array.sh`).

### 16.2 SAC (written 2026-10-19, before any of its runs)

**Why SAC.** Soft actor-critic is the standard off-policy method for continuous actions. It
keeps every transition in a replay buffer and learns from it many times, where PPO uses each
batch once. It also maximises entropy, which keeps exploring prices.

**Fixed settings** (on top of the §16 protocol):
- 150 iterations of at least 8,000 steps each (the 1.2M-step budget); learning starts after
  the first 8,000 steps.
- 4 env runners, each collecting one night (30 steps) per sampling round.
- RLlib's prioritised replay buffer, capacity 10⁶ (the whole budget fits).
- Twin Q-networks; γ = 1; reward scale 10⁻³.
- Greedy evaluation: the mean action through the tanh squashing (`MarketRLPolicy`).

**Space** (`scripts/tune.py`, space `sac`; `t00` = RLlib's defaults):

| Hyperparameter | Values | t00 |
|---|---|---|
| actor learning rate | log-uniform 10⁻⁵ to 10⁻³ | 3·10⁻⁵ |
| critic learning rate | log-uniform 3·10⁻⁵ to 3·10⁻³ | 3·10⁻⁴ |
| entropy-temperature learning rate | log-uniform 3·10⁻⁵ to 3·10⁻³ | 3·10⁻⁴ |
| target update rate τ | 0.002 / 0.005 / 0.01 / 0.02 | 0.005 |
| initial temperature α | 0.01 / 0.1 / 1 | 1 |
| target entropy | auto (−1) / −2 | auto |
| batch per update | 256 / 512 / 1,024 | 256 |
| n-step returns | 1 / 3 | 1 |
| replay ratio (samples replayed per sample collected) | 8 / 16 / 32 / 64 | 64 |
| hidden layers | 64-64 / 128-128 / 256-256 | 256-256 |

**Why the replay ratio stops at 64.** In RLlib 2.54 an update costs about 0.17 ms per
replayed sample on a single CPU, so the run time scales with the replay ratio. At ratio 64
with 256-256 networks, a run takes about 8 hours on Hypatia (200 s per iteration; TQC with 5
critics 290 s), against about 30 minutes for a PPO run. Ratio 64 is close to RLlib's default (about 51). Higher ratios learn faster per step
but would cost about a day per run (ratio 256: 450 s per iteration). The run time of every
trial is reported.

**Stage 3.** The 6 base cells, blind and lagged, seeds 0-29: 360 runs.

### 16.3 TQC (written 2026-10-19, before any of its runs)

**Why TQC.** Truncated quantile critics extends SAC: each critic learns a distribution of
returns (25 quantiles) and the highest quantiles are dropped, which limits the
over-estimation of value that off-policy critics are prone to.

**Settings and space.** As SAC (§16.2), plus:

| Hyperparameter | Values | t00 |
|---|---|---|
| critics | 2 / 3 / 5 | 2 |
| top quantiles dropped per critic | 0 / 2 / 5 | 2 |

**Stage 3.** As SAC: 360 runs.

### 16.4 Running steps 16.2 and 16.3 in advance (written 2026-10-19)

- SAC and TQC are run without waiting for the 16.1 result and the decision on whether to
  continue. The reason is cluster load: it is expected to rise as the semester ends.
- Each runs unattended as one pipeline job (`HPC/cluster/tune_pipeline.sh`): stage 1, then
  stage 2 (`tune.py stage2`), then selection and the stage-3 manifest (`tune.py manifest`),
  then the 30 seeds (`campaign_manager.sh`), then the fixed-customer evaluation (`crn_eval.sh`).
  Every choice in it is mechanical, by the §16 rules; nothing is decided by hand between
  stages.
- Jobs may run in any of the `short`, `medium` and `long` partitions (same nodes, separate
  per-user limits). This has no effect on the results.
- Trials that fail are resubmitted once; trials still missing after that are reported as
  missing.

### 16.5 DQN on a price grid (written 2026-10-20, before any of its runs)

**Why DQN.** It is a value-based method: it learns the value of each price and picks the
best one, instead of learning a price directly. The hotel posts one of 46 prices on a $10
grid from 50 to 500 (`revpar.market.wrappers.DiscretePriceEnv`), which is also how prices
are set in practice. The market is unchanged.

**Fixed settings.** As SAC (§16.2): 150 iterations of at least 8,000 steps, learning from
step 8,000, 4 env runners with one night per sampling round, prioritised replay of capacity
10⁶, γ = 1, reward scale 10⁻³. Double Q-learning is always on. Epsilon-greedy exploration
falls linearly from 1 to 0.02 (0.05 in `t00`). Evaluation takes the greedy price
(`MarketRLPolicy`).

**Space** (`scripts/tune.py`, space `dqn`; `t00` = RLlib's defaults on the protocol's
fragment and replay ratio). The Rainbow components are the switchable options (n-step,
dueling, distributional):

| Hyperparameter | Values | t00 |
|---|---|---|
| learning rate | log-uniform 3·10⁻⁵ to 10⁻³ | 5·10⁻⁴ |
| batch per update | 64 / 256 / 1,024 | 32 |
| replay ratio | 8 / 16 / 32 / 64 | 64 |
| n-step returns | 1 / 3 | 1 |
| dueling heads | no / yes | yes |
| distributional atoms (support −10 to 60 in scaled units) | 1 / 51 | 1 |
| steps between target-network updates | 500 / 2,000 / 8,000 | 500 |
| epsilon decay (steps) | 40,000 / 120,000 / 400,000 | 10,000 |
| hidden layers | 64-64 / 128-128 / 256-256 | 256-256 |

**Stage 3.** As SAC: 360 runs. Run in advance through the same pipeline (§16.4).

### 16.6 APPO and IMPALA (written 2026-10-24, before any of their runs)

**Why.** Step 5 of the §16 order; the author asked for the remaining RL algorithms before the
freeze. IMPALA (V-trace off-policy correction of asynchronous actors) and APPO (IMPALA with a
PPO-style clipped objective) are the distributed actor-critic family.

**Protocol.** As §16 (tuning cell, validation nights, stage 1 with 40 trials, stage 2 with the top 5
on seeds 1-4, selection, stage 3 with 30 seeds on the 6 base cells, blind and lagged; decision
rule unchanged). Differences forced by the algorithms:
- Iterations are time-based, so every run stops when 1.2 million environment steps have been
  sampled (`--max-steps`; iterations of about 1 s keep the overshoot below 1%).
- Asynchronous sampling makes runs not bit-reproducible even on one machine; seeds still fix
  the initialisation and the environment streams.

**Spaces** (`scripts/tune.py`, spaces `appo` and `impala`; trial `t00` = RLlib defaults):

| Hyperparameter | Values | RLlib default |
|---|---|---|
| learning rate | log-uniform 3·10⁻⁵ to 10⁻³ | 5·10⁻⁴ |
| entropy coefficient | log-uniform 10⁻⁴ to 3·10⁻² | 0.01 |
| train batch per learner | 500 / 2,000 / 8,000 | 500 |
| value-loss coefficient | 0.25 / 0.5 / 1.0 | 0.5 |
| gradient clipping | 10 / 40 / 100 | 40 |
| hidden layers | 64-64 / 128-128 / 256-256 | 256-256 |
| shared policy and value layers | yes / no | yes |
| clip (`appo` only) | 0.2 / 0.3 / 0.4 | 0.4 |
| circular-buffer iterations per batch (`appo` only) | 1 / 2 / 4 | 2 |

**Smoke test (2026-10-24, workstation).** Both run; with defaults IMPALA's training return
collapses after about 0.3M steps (its best checkpoint is kept), APPO stays flat. Reported as
found; tuning addresses it.

**Run.** Unattended §16.4 pipelines on Hypatia, with the planner check (§17.3) at lower priority.

### 16.7 Offline learning from the hotel's own history (written 2026-10-27, before any of its runs)

**Why.** Every agent so far learned by trial and error in the simulator. A real hotel cannot
experiment with its own rooms, but it has a history: the prices it posted, what it sold and the
rivals' prices from its rate shopper. This step asks how good a policy can be learned from that
history alone, with no simulator. It replaces step 7 of the §16 order. The history comes from the
fair DLP of §17.1, not from the clairvoyant paths: the clairvoyant prices on information the
agent cannot observe, so imitating it would teach prices whose reasons are invisible to the agent.

**History** (`scripts/offline_data.py`, one dataset per market):
- 1,000 past nights per market (seeds 60000-60999, disjoint from every other set), about three
  years of a hotel's arrival dates. Training mode (not fixed-customer), as for every RL run.
- The hotel priced with fair DLP (§17.1) plus a manager's deviation N(0, 20 USD) per period,
  clipped to 50-500. The deviation stands for overrides in real practice and gives the data
  some price variation.
- Recorded per period, as the lagged agent sees it: observation, action (agent units), reward
  (scale 10⁻³), next observation, end of night. 30,000 transitions per market.
- The same pricing (the **behaviour policy**, label "DLP con desvíos (historial)") is also run on
  the fixed-customer test nights 70000-70199.

**Learners** (`scripts/train_market.py --algo bc|cql --offline-data data/offline/<preset>`):
- **BC** (behaviour cloning): imitates the history's prices.
- **CQL** (conservative Q-learning, SAC-based): learns the value of prices from the history and
  penalises prices the history rarely contains; γ = 1; behaviour-cloning warm-up during the
  first 10% of iterations.
- RLlib defaults otherwise, with 256-256 networks (as PPO). Batch 256, 200 iterations × 100
  gradient updates = 20,000 updates.
- **No tuning and no checkpoint selection.** A hotel without a simulator could not score
  candidate settings or checkpoints, so the final checkpoint is used (stored also as `best/`).
- Lagged regime only (the history holds lagged observations). The 6 base markets, seeds 0-29:
  2 × 6 × 30 = 360 runs, under `checkpoints_algos/bc` and `checkpoints_algos/cql`.

**Calibration done before this entry** (2026-10-27, workstation): one market
(`v2_medium_R1_kall`), a 100-night history, 4,000 updates, scored on test nights 70000-70019. It
was used only to check the code and the run time (BC 30 s, CQL 140 s). No setting was chosen
from its scores: CQL 23,456, fair DLP 23,335, BC 22,899 per night.

**Evaluation.** Fixed-customer test nights 70000-70199 (`scripts/crn_eval.py --agents-only`,
labels `BC`, `CQL`) and the §14 campaign evaluation. Compared with the behaviour policy, fair DLP
(§17.1) and the §14 lagged PPO on the same nights; bootstrap over seeds and nights (nights only for
the planners).

**Reading (committed now)**, per market, then as a count over the 6:
- *Improves on the hotel's practice:* CQL (or BC) above the behaviour policy by ≥ 1% with the 95%
  interval excluding 0.
- *Matches simulator-trained RL:* CQL at or above §14 PPO (interval not below 0) in ≥ 4 of 6
  markets. Then a simulator is not needed given a history of this quality. Otherwise the result is
  reported as "offline learning improves on (or matches) the history; training in a simulator adds
  the difference to PPO".
- BC is expected to land near the behaviour policy (a check that the data and code work), not to
  beat it.

**Run.** On Hypatia. The history is generated by `HPC/cluster/offline_data_array.sh` (one 8-CPU
task per market) as a low-priority filler. The training campaigns follow IMPALA in the sequencer.

## 17. Planning policies and a realistic ceiling (written 2026-10-21, before any of its runs)

**Why.** The agents beat every rule but capture only 73-89% of the clairvoyant profit (§15).
The clairvoyant knows each customer before posting a price, which no hotel can. Two
questions follow:
- How does RL compare with the classical operations-research policies of revenue
  management (the "MILP" and "stochastic programming" of the thesis title)?
- How much of the clairvoyant gap is attainable at all?

**Policies** (`src/revpar/market/planning.py`; each re-decides every period):
- *Myopic:* the price that maximises this period's expected profit (50 simulated periods,
  $10 grid), ignoring the opportunity cost of capacity.
- *DLP:* re-solved deterministic LP. For each remaining period and each price on a $25
  grid, expected demand comes from 20 simulated periods, with the rivals held at their
  current prices. The LP maximises profit subject to remaining capacity, and the hotel posts
  the LP's price mix for the current period (bid-price logic; Gallego & van Ryzin 1994,
  Cooper 2002).
- *SAA:* rolling-horizon stochastic programme by sample average approximation.
  - Plans "price p1 now, p2 until arrival" (p1, p2 on a $25 grid) are scored on 20
    simulated futures, the same futures for every plan, including the rivals' reactions.
  - The best p1 is refined by ±5 to ±15 USD and posted; the plan is re-made next period.

**Information versions.**
- *Informed:* knows the market model and the night's current demand level (the hidden
  multiplier and its AR(1) state), but not the future customers or shocks. This is the
  **realistic ceiling**: everything a perfect forecaster could know without seeing the
  future customers.
- *Realistic:* knows the market model but estimates the demand level from its own sales
  (particle filter, 400 particles, Poisson likelihood of the hotel's sales given the posted
  prices).
- Both simulate the rivals with their true rules and states. That is more competitor
  information than the lagged agent has (it sees yesterday's prices only), so the
  comparison is generous to the planners.
- Simulated futures never use the night's real customers or shocks (`branch` re-seeds
  every generator; tested).

**Evaluation.**
- The 6 base cells (k = all), the same 200 fixed-customer nights as §15 (70000-70199),
  6 policies (3 policies × 2 versions). The planners are deterministic given the night,
  so there are no training seeds.
- Script `scripts/planning_eval.py`, run on the workstation (no RL training needed).
- Output: `HPC/results/crn_planning/<preset>/policies.csv`.
- Compared with the §14 lagged PPO, the §16.1 tuned PPO and PPO-LSTM, and the §15
  clairvoyant on the same nights.

**Quantities.** Per market:
- mean profit per night, mean of the worst 10% of nights, share of the clairvoyant;
- PPO (lagged) relative to each planner, with a bootstrap over training seeds and nights
  (nights only for the planners);
- the **attainable share**: lagged PPO profit / informed SAA profit.

**Interpretation committed in advance** (per market, then as a count over the 6):
- Lagged PPO at or above realistic DLP and realistic SAA (95% interval not below 0): RL
  matches or beats classical RM planning with less competitor information.
- Attainable share ≥ 95%: the agent is near the realistic ceiling, and most of the gap to
  the clairvoyant is foresight that no non-anticipative policy can have.
- Informed SAA above lagged PPO by at least 3% (interval excluding 0): there is room to
  improve the agent. The next steps are then RL on top of DLP (residual policy) and
  imitation of informed SAA (§17 follow-ups, specified separately).
- Caveat: SAA searches a restricted family of plans (two prices) with sampled futures,
  so informed SAA is a lower bound on the realistic ceiling, not the ceiling itself.

### 17.1 Fair planners: no knowledge of the rivals' rules (written 2026-10-21, before any of its runs)

**Why.** The §17 planners know three things a hotel does not have:
- the rivals' exact pricing rules (used to simulate their reactions);
- today's rival prices, which they read from the copied market state (the lagged agent sees
  yesterday's prices only);
- the rivals' private state (remaining rooms, the informed rival's demand signal).

The §17 comparison is therefore not fair to the agent. §17's results stay on record, under
these labels:
- "informed SAA" becomes the **optimistic ceiling**: perfect knowledge of the demand level
  and of the competitors, no foresight of customers;
- the realistic planners are described as "realistic about demand, with perfect knowledge
  of competitors".

**Fair version** (`info = "fair"`, label "justo"; `RivalModel` and `branch_fair` in
`src/revpar/market/planning.py`):
- **Competitor model estimated from rate-shopper history.** Each rival's posted price is
  regressed (OLS) on:
  - its prices yesterday and the day before;
  - the median of the other hotels' prices yesterday, and the hotel's own price yesterday;
  - days to arrival (and their interaction with its own lagged price), and a "closed
    yesterday" indicator.
  
  Surprises are drawn from the model's empirical residuals. The model is fitted on 3,000
  simulated past nights of the same market (seeds 50000-52999, disjoint from every
  evaluation, validation and probe night). During those nights the hotel priced by a random
  walk (start 150-400 USD, steps N(0, 25)), and only prices were recorded, as a rate shopper
  records them.
- **Only yesterday's rival prices are used.** Today's are forecast with the model: its mean
  for myopic and DLP, a draw for SAA.
- **Rival occupancy is not observed.** The planners use each rival's average remaining rooms
  by days to arrival (comp-set statistics of the STR kind), or zero when a rival is visibly
  closed.
- **The demand level is estimated from the hotel's own sales** (the §17 particle filter).
- Everything else as in §17: same policies, grids, numbers of simulated futures and nights.

**Runs.**
- Myopic, DLP and SAA, fair version only, on the 6 base markets and the 200 fixed-customer
  nights.
- Run on Hypatia as 78 single-CPU tasks (`HPC/cluster/planning_array.sh`,
  `HPC/cluster/planning_tasks.txt`).
- Results merged into `HPC/results/crn_planning/<preset>/policies.csv`.
- Check before the runs: the informed and realistic versions reproduce their stored §17
  values exactly with this code (tested on night 70000).

**Interpretation committed in advance** (replaces the realistic-planner rows of §17 for the
RL-vs-OR question):
- Lagged PPO at or above fair DLP and fair SAA (interval not entirely below 0): RL matches
  or beats classical RM planning with the same information.
- **Attainable share** = lagged PPO / fair SAA, reported alongside PPO / optimistic ceiling.
- If fair SAA exceeds lagged PPO by at least 3% (interval excluding 0), there is
  demonstrated room to improve the agent with realistic information. The §17 follow-ups
  (residual RL on DLP, imitation of the planner) are then specified.

### 17.2 Matched-model control (written 2026-10-24, before any of its runs)

**Why.** In §17.1 the fair planners forecast the rivals with a linear model fitted on
rate-shopper history, while the agent was trained against the true rival rules. The
independent evaluation of 2026-10-24 notes that knowing the rules is worth 2-7% to SAA, the
same size as the PPO-vs-fair-SAA differences. This control gives the agent exactly the
planners' knowledge of the rivals.

**Design.**
- Training market: the true market except that every rival prices with the §17.1
  `RivalModel` (same fit: 3,000 history nights, seeds 50000-52999, OLS on rate-shopper lags,
  residuals resampled). Demand, capacities and the learner's observations are unchanged.
- Learner: PPO with the §14 settings (untuned), lagged regime, 150 iterations, seeds 0-29.
- Markets: `v2_medium_R0_kall` (the one market where fair SAA beat PPO) and
  `v2_loose_R1_kall` (largest value of competitor information). 60 runs.
- Evaluation in the **true** market, on the §15 fixed-customer nights 70000-70199
  (`scripts/crn_eval.py --agents-only`, label `PPO-modelo`).

**Comparison and reading (committed now).**
- PPO-modelo vs fair SAA (§17.1) and vs §14 PPO, same nights; bootstrap over seeds and nights.
- PPO-modelo at or above fair SAA (interval not below 0) in both markets: with identical
  knowledge of the rivals, RL matches or beats SAA.
- PPO-modelo below fair SAA (interval below 0) in either market: the §17.1 parity relied on
  the agent's training against the true rivals; the RL-vs-planning claim is reported as
  "on par only when the agent can learn the rivals' behaviour".
- PPO-modelo vs §14 PPO measures what training against the true rivals is worth.

### 17.3 Planner strength check (written 2026-10-24, before any of its runs)

**Why.** The §17.1 planners use one configuration (20 simulated futures, two-price plans, a
demand filter that reads only the hotel's own sales). A weak planner would flatter RL.

**Variants of fair SAA** (all with the §17.1 rival model and information):
- `SAA50`: 50 simulated futures instead of 20;
- `SAA50-3p`: 50 futures and three-price plans (p1 today, p2 over the first half of the
  remaining periods, p3 afterwards), searched by coordinate descent from the best two-price
  plan on the $25 grid, then p1 refined by ±5 to ±15 USD;
- `SAA50-3p-riv`: as `SAA50-3p`, with a demand filter that also reads the rivals' posted
  prices. The rival model is refitted with the night's demand level as a regressor (a hotel
  can estimate past nights' levels ex post from its own final bookings; using the true
  historical level favours the planner), and the filter adds the Gaussian likelihood of the
  observed rival prices given each particle's level.

**Runs.** `v2_medium_R0_kall` and `v2_loose_R1_kall`, fixed-customer nights 70000-70099 (100
nights), on Hypatia (single-CPU tasks).

**Reading (committed now).**
- For each variant: profit vs fair SAA (§17.1) and vs §14 PPO on the same 100 nights.
- If no variant beats fair SAA by 1% or more (interval excluding 0): the §17.1 planner is
  not materially under-powered.
- If a variant beats §14 PPO in a market where fair SAA did not (interval excluding 0), the
  §17.1 RL-vs-planning verdict for that market is revised to the stronger planner and
  reported as such.

### 17.4 Standalone LSTM forecaster with classical planners (written 2026-10-24, before any of its runs)

**Why.** The author asked for a standalone LSTM (not inside RL), shown even if weaker. A
common industry design is "predict, then optimise": a learned forecaster feeds a classical
optimiser. Here an LSTM replaces the model-based demand filter of the fair planners, so the
comparison isolates the forecasting component.

**Forecaster** (`src/revpar/market/forecast.py`).
- Input at each decision: the lagged observation vector the agent sees (days to arrival,
  remaining capacity, own last price, own recent sales, yesterday's rival prices, their median).
- Output: mean and log-variance of the log demand level of the period being priced (Gaussian
  negative log-likelihood).
- One-layer LSTM with 64 units, trained per market on 3,000 simulated history nights (seeds
  50000-52999, the hotel pricing by a random walk, as for the §17.1 rival model), 30 epochs,
  Adam, learning rate 10⁻³, torch seed 0; the last 10% of nights held out for a fit report.
- Target: the true historical demand level (a hotel can estimate past nights' levels ex post
  from final bookings; this favours the forecaster).

**Planners.**
- `DLP-LSTM (justo)`: fair DLP with the level set to the forecaster's mean.
- `SAA-LSTM (justo)`: fair SAA (20 futures, two-price plans) with each future's level drawn
  from the forecaster's predictive distribution.
- Rivals as in §17.1 (estimated model, yesterday's prices, rival occupancy unknown).

**Runs.** The 6 base markets, fixed-customer nights 70000-70199, on Hypatia.

**Reading (committed now).**
- Each LSTM planner vs its filter-based counterpart (fair DLP, fair SAA) and vs §14 PPO on the
  same nights; bootstrap over nights (and PPO seeds).
- Forecast accuracy: RMSE of log level, LSTM vs particle filter, on the evaluation nights.
- Descriptive, no decision rule: reported as a standalone machine-learning baseline next to
  RL and classical planning.

## 18. Robustness of the existing policies, evaluation only (written 2026-10-27, before any of its runs)

**Why.** The independent evaluation of 2026-10-27 and the author's defence preparation raised
questions that existing results do not answer:
- Real pricing is limited in how much it can move from one day to the next. Do the comparisons
  survive such a limit?
- How do the agents handle nights unlike their training: low season, events, a late surge?
- What happens when the agent is wrong about the market's price sensitivity?
- Are the readable rules (depth-3 trees) valid out of sample?
- Where exactly does the lagged agent's edge come from?

No new policy is trained. Every block uses existing checkpoints and runs on Hypatia only (author,
2026-10-27). It is exploratory robustness: it does not change any earlier verdict.

**Common.**
- Policies:
  - §14 lagged PPO (seeds 0-29, best checkpoints) and §16.1 tuned PPO (seeds 0-29);
  - the rules: best fixed price, re-optimised with hindsight for each scenario (this favours the
    rule), pace, and the NYC path;
  - fair DLP (§17.1).
- Fixed-customer nights 70000-70199 and the 6 base markets, unless stated otherwise.
- Bootstrap over seeds, then nights (agents); over nights only (rules and planners).
- No choice is made from test nights.
- Holm correction within each family of 6 markets.

**18.1 Daily price-change limit.**
- Limits: the posted price may move at most ±20% or ±10% from the policy's own price the day
  before. The first day of the night is free.
- How each policy is limited:
  - Agents and DLP: closed loop. Each decision is clipped to the limit before it is posted, and
    the next decision sees the clipped history. The agents were not trained with the limit, so
    this is conservative for them.
  - SAA and the oracle: open-loop replay of their recorded paths with the clip applied. This is a
    lower bound on what they would earn under the limit.
  - A constrained oracle search at ±20% on nights 70000-70049 in `v2_medium_R1_kall` and
    `v2_tight_R0_kall`. It is reported as missing if it is not finished by 2026-11-03.
- Metric: the profit change per policy; PPO vs fair DLP and fair SAA under each limit; PPO's
  share of the limited oracle.
- Reading:
  - "Comparisons robust to smoothness" if no PPO-vs-planner difference falls by more than 1
    percentage point in any market.
  - Otherwise the report says which side gains.
- Reference data: the NYC snapshots (research log, 2026-10-27) show a mean change of 12% between
  observations 2 days apart, with 17% of changes above 20%.

**18.2 Demand level, season and events.**
- Scenarios (night demand level m fixed instead of drawn from U(0.7, 1.3); the within-night AR(1)
  drift kept):
  - m = 0.5 (low season, below the training range);
  - m = 1.6 and m = 2.0 (event nights, above it);
  - a late surge: base draw, with the level doubled from 10 days before arrival.
- Data anchor (descriptive, no compute): the NYC snapshots' rate on event nights listed in
  `data/market/nyc_events.csv` relative to other nights of the same hotels and lead times.
- The fair DLP keeps its §17.1 demand filter. Its prior is the training range, which is the
  realistic misspecification a planner would also have.
- Metric: PPO vs best fixed price, pace, NYC path and fair DLP in each scenario × market.
- Reading:
  - "Robust to level shifts" if PPO is not below the best fixed price (interval not entirely
    below 0) in every scenario × market.
  - Otherwise the tool needs a calendar or event input and a level distribution matched to the
    data. That is reported as future work.

**18.3 Wrong price sensitivity.**
- Four pairs: `v2_medium_R1_kall`, `v2_loose_R1_kall`, `v2_medium_R0_kall` and `v2_tight_R1_kall`,
  each with its X2 counterpart (`_x2`, market elasticity -0.7).
- Base-market agents are evaluated in the X2 market, and X2 agents in the base market (§14
  checkpoints, lagged).
- Metric: loss against the market's own agents, and against the best fixed price.
- Reading as X1: the median and worst loss, and whether the misspecified agent still beats the
  best fixed price.

**18.4 Readable rules, out of sample.**
- The agents' decisions are recorded on the validation nights 90000-90199.
- Depth-3 trees are fitted on the four variables of `scripts/policy_rules.py`, for all 6 markets
  (PPO untuned and tuned), and scored on the test nights.
- Metric: the share of the agent's gain over the best fixed price that the tree retains.
- Reading:
  - "usable rule" if ≥ 90%;
  - "approximate description" if 50-90%;
  - otherwise "not distillable at depth 3".

**18.5 Where the lagged agent's edge comes from.**
- In the 3 R1 and 3 R0 markets, the lagged agent's observation is altered at test time:
  - (a) the informed rival's price (the same rival slot in R0) is replaced by the median of the
    other rivals, and the median slot is recomputed;
  - (b) all rival prices are frozen at their values on the first day.
- Metric: the profit loss against the unaltered agent.
- Reading: the loss under (a) in R1 minus that in R0 is the part of the edge that comes from
  reading the informed rival. Loss (b) is the value of following rival moves at all.

**18.6 Reporting.**
- Holm correction as above.
- The value of competitor information is also reported against the best blind policy across
  learners (§16), not only against blind PPO.

**Runs.**
- Agent evaluations: array tasks on Hypatia, a few CPUs each (about 300,000 agent-nights in
  total).
- DLP under the limit and the scenarios: 1-CPU filler tasks (about 18 s per night).
- Replays: seconds.
- Script: `scripts/robustness_eval.py`, tested on the workstation on a handful of nights before
  submission.

## 19. Validation of the trained markets (written 2026-10-30, before any of its runs; post-freeze, exploratory)

**Why.** The §7 gate validated an all-rules market (medium capacity, a shocked pace hotel in the
learner slot, k = 3). No result comes from that market. The six base markets of the results (k = all;
R0 and R1 rosters; 60, 100 and 150 rooms) were never checked against the hold-out moments. The
independent evaluation of 2026-10-30 (component D) asked for this check. It is evaluation only: nothing
is trained or tuned, and no market setting changes whatever it shows.

**Markets and learner slot.**
- The 6 base markets, training mode (not fixed-customer), lagged regime.
- The learner slot priced two ways:
  - the pace rule of the §15 bracket;
  - §14 lagged PPO, seed 0, best checkpoint.
- 150 nights each (seeds 90000-90149, the validation range).

**Moments** (`scripts/validate_trained_markets.py`, reusing `scripts/validate_market.py`):
- The simulated price tape is observed on the lead grid 30/14/7/3/1, as in §7. The empirical side is
  the frozen NYC snapshot tape, computed exactly as in §7.
- The 8 calibration moments are reported descriptively. The 5 hold-out rows of §7 are scored with
  their §7 tolerances.
- Availability as in §7 (sold out, or a rival posting the cap, which is how a closure is
  represented). The learner slot counts as unavailable only when sold out: the agent posting the
  cap is a price, not a closure.
- 6th row, descriptive: the one-day comp-set pass-through. The NYC regression is run on the daily
  simulated tape. The comp set of each hotel is the other three hotels, so the comp-set and market
  changes coincide. The §A night × pair fixed effects would then leave only the mechanical
  leave-one-out variation, which the Appendix A note shows produces a spurious negative coefficient.
  So the specification is the NYC market-control one without that control: own log change on the
  lagged comp-set median log change and the lagged own change, with hotel and lead-bucket dummies,
  SE clustered by night. It is compared with the NYC estimates (primary +0.047 [−0.015, +0.110];
  market control +0.114; through 2026-10-27).

**Reading.**
- A market "passes" if 4 of the 5 hold-out rows pass, the bar the §7 market met.
- All six pass: the results come from markets as valid as the calibrated one.
- R1 markets fail more rows than R0: the value-of-information results rest on a less validated
  market, which the thesis says next to its table.
- Simulated pass-through far above the NYC estimates: the simulated rivals follow each other more
  than real hotels do. This is reported as a limitation of the rival design.
- Results by learner slot are reported side by side; neither is preferred.

**Run.** Express bundle on Hypatia: 12 tasks (6 markets × 2 learner slots), 1 CPU each. Tested on the
workstation on a few nights first.

---

## 20. Depth of the readable rules (written 2026-11-04, before any of its runs; post-freeze, exploratory)

**Why.** §18.4 fitted depth-3 trees to the agents' decisions; depth 3 was chosen for readability
before any measurement and no other depth was tried. Out of sample the depth-3 tree keeps 51-64% of
the agent's gain over the best fixed price in two markets and less than 40% in the other four. This
step asks whether that is a property of depth 3 or of the policies: how deep a tree must be to keep
most of the gain. Evaluation only; nothing is trained, and the §18.4 results stay as reported.

**Design** (`scripts/robustness_eval.py --block trees --depths 2,3,4,5,6,8`):
- Same as §18.4 in everything but depth: the 6 base markets; §14 lagged PPO and §16.1 tuned PPO,
  30 seeds, best checkpoints; their decisions on validation nights 90000-90199 pooled over seeds;
  inputs days to arrival, rooms left, own sales in the last 3 days and the rival median;
  `DecisionTreeRegressor`, min leaf max(200, n/200), random_state 0; each tree scored as a policy on
  the fixed-customer test nights 70000-70199.
- Depths 2, 3, 4, 5, 6 and 8. Depth 3 repeats §18.4 and must reproduce its numbers (a check).
- Output `HPC/results/robustness/trees_depth/<preset>.csv` and `<preset>_trees.json` (leaves, R²
  on validation, rules).

**Reading** (per market and agent, share = (tree - best fixed) / (agent - best fixed), best fixed
with hindsight on the test nights as in §18.4, bootstrap over nights):
- Reported as a curve of share against depth.
- The smallest depth whose share reaches 90% is the policy's "readable depth". If none of the depths
  reaches 90%, the policy is reported as not compressible into a small tree at depth 8 or less.
- No depth replaces the depth-3 table of the write-ups because of this step. If the
  sweep shows a small depth (4-5) is enough, that is reported as an option for the final document.

**Run.** Express bundle `trees_depth` on Hypatia: 6 tasks (one per market), 3 CPUs each. Tested on a
cluster node on 2 nights first (output to a scratch folder).

---

## 21. Training budget (written 2026-11-04, before any of its runs; post-freeze, exploratory)

**Why.** Every RL run of §14-§16 trains for 1.2 million environment steps. That budget was fixed in
§6 and never tested. Two questions follow. Would a smaller budget have been enough? And would a larger one
change the results? The second matters most for the value of competitor information (VIC). On the
training curves the blind agents were still improving at 1.2M steps, so a longer budget could narrow
the lagged-blind gap. A third question comes from the advisor (2026-11-04): checkpoints are selected
on training return. Would selecting on the validation nights pick differently?

**Runs.** §14 PPO (settings of `HPC/cluster/campaign_hpc30.txt`, `--workers 4`) in the 6 base markets,
lagged and blind, seeds 0-9, 300 iterations (2.4M steps). Each run also keeps:
- a copy of the policy every 15 iterations (`--snapshot-every 15`: 120k steps, 20 snapshots);
- the best-training-return checkpoint within the first 150 iterations (`--best-until 150`, the §14 rule).
120 runs under `checkpoints_budget/`. Up to iteration 150 a run is the §14 run of the same seed, unless it
is resumed after an interruption. The check: snapshot it150 equals the §14 `final/`.

**Evaluation** (`scripts/budget_wide_eval.py --block budget`). Fixed-customer mode. Every snapshot,
`best_it150`, `best`, `final` and the §14 run's `best`/`final` are scored on the validation nights
90000-90199 and the test nights 70000-70199, in the run's own regime.

**Reading** (bootstrap over seeds, then nights; per market):
- **Learning curve:** test profit against steps, per regime.
- **Was 1.2M enough?** The change from snapshot it150 to it300, per regime. "Enough" if the
  change is under 0.5% or its interval includes 0. A budget that reaches 99% of the it300 profit is
  reported as the smallest sufficient one.
- **Value of information against budget:** VIC(k) = lagged(k) / blind(k) - 1 at each snapshot k. The
  headline is affected if VIC at it300 is below half of VIC at it150 with the interval of the difference
  excluding 0 in an informed market (100 or 150 rooms). Then the thesis states the VIC at both budgets.
- **Checkpoint selection:** on the test nights, `best_it150` (training return, the rule used) against
  the snapshot at or before it150 with the highest validation profit, and against it150 itself.
- 10 seeds, not 30: exploratory. The §14 30-seed numbers stay the reported ones unless the VIC
  criterion above is met.

**Run.** Express bundle `budget21` (120 training tasks, 5 CPUs each, seed-major), then
`budget21_eval` (6 tasks, one per market). Tested on the workstation (4 iterations; 2 nights).

## 22. Wider demand level (written 2026-11-04, before any of its runs; post-freeze, exploratory)

**Why.** §18.2 found the agents fail outside the training range of the demand level, U(0.7, 1.3).
- At half demand they earn 4-15% less than the best fixed price, and fair DLP beats them in 5 of 6
  markets. At double demand they are below the best fixed price in all six.
- Real nights vary more: the NYC stay-night rate index has an IQR ratio of 1.9 and a 5-95% ratio of 3.2,
  against 1.35 for the simulated level.

The question is whether the failure comes from the training range or from the method. A hotel would set
the range from its own history, so it is a tool requirement. Nothing about the demand model is refitted.
Only the range of the hidden night level changes.

**Runs.**
- Markets: the 6 base markets with the night level drawn log-uniform on [0.5, 2.0] (presets
  `v2_<capacity>_<roster>_kall_wide`; median 1.0, 5-95% ratio about 3.2). Everything else as §14.
- Agents: lagged PPO with §14 settings, seeds 0-29, 150 iterations. 180 runs under
  `checkpoints_wide/`.

**Evaluation** (`scripts/budget_wide_eval.py --block wide`):
- The agents are scored in the **base** market on the test nights. The rows have the §18.2 format, so
  they compare with the §14 agents, fair DLP and the fixed-price grid of §18.2 on the same nights.
- Scenarios: "base" (level U(0.7, 1.3), the nights of every other result) and the §18.2 scenarios
  m = 0.5, 1.6, 2.0 and the late surge.
- Fair DLP keeps the base market's prior, as in §18.2.

**Reading** (bootstrap over seeds and nights; per market and scenario):
- **Benefit:** PPO-wide against §14 PPO, against the best fixed price (hindsight per scenario, as
  §18.2) and against fair DLP, at m = 0.5 and m = 2.0.
- **Cost:** PPO-wide against §14 PPO on the base nights.
- **Readings:**
  - "The range, not the method": PPO-wide is above the best fixed price at m = 0.5 and at m = 2.0 in at
    least 4 of 6 markets.
  - "Cheap": the cost on base nights is under 1% in at least 4 of 6.
  - Otherwise it is reported as found; a wider range is not enough.
- Exploratory. No base-market result is replaced.

**Run.** Express bundle `wide22` (180 training tasks, 5 CPUs each, seed-major), then `wide22_eval`.
Queued after §21. Tested on the workstation (2 iterations; 2 nights).

**Amendment (2026-11-04, same day, before any §22 run started; suggested by the 11-04 evaluation).**
m = 0.5 and 2.0 are the edges of the new training range, so they do not test extrapolation. Two
scenarios outside it are added: m = 0.35 and m = 2.8, each about 1.4 times beyond an edge on the
log scale.
- The wide agents are scored at these levels too.
- The §14 agents, the rules, the fixed-price grid and fair DLP are scored at them by a new block,
  `robustness_eval.py --block level_ext`. It is the §18.2 level block with these two levels, on the
  same test nights.
- Reading, added: whether PPO-wide still beats the best fixed price at m = 0.35 and 2.8 (≥ 4 of 6).
  If not, the wider range moves the edge of the envelope; it does not remove it.

---

## 23. Readable rules from the full observation (written 2026-11-04, before any of its runs; post-freeze, exploratory)

**Why.** The §18.4 and §20 trees see four summary inputs: days to arrival, rooms left, sales in the
last 3 days and the rival median. §18.5 shows the lagged agent relies on the informed rival's own
price, which the median hides. "No tree of depth ≤ 8 keeps 90%" (§20) may partly reflect the inputs,
not the policy.

**Design.** As §20 (same decisions on the validation nights, depths 2, 3, 4, 5, 6 and 8, same leaf
rule, scored on the test nights). The trees read the agent's whole observation vector: days/T, rooms
left, own last price, own sales by day, each rival's price by name, and the median.
- Command: `robustness_eval.py --block trees --depths 2,3,4,5,6,8 --tree-features full`.
- Output: `trees_full/`, with feature importances.

**Reading.** Share of the gain over the best fixed price by depth, against §20 at the same depth.
- If the full-observation trees keep clearly more at depth 3-4 (≥ 10 points in ≥ 3 markets), the
  summary inputs were the limit, and the readable rule should name the informed rival.
- Otherwise the policy itself is hard to compress.

## 24. Operating-envelope gate (written 2026-11-04, before any of its runs; post-freeze, exploratory)

**Why.** §18.2 shows the agent fails outside the demand range it was trained on. The advisor (comment
C21, 11-04) asks for the tool to switch to the planner when a night leaves that range. This step tests
a simple version of that gate. Evaluation only.

**Gate** (`scripts/gate_eval.py`).
- **Envelope:** for each day to arrival t, the 1st-99th percentile of the §14 lagged agent's own
  bookings on hand at t. It is computed on the validation nights 90000-90199 in the base market,
  pooled over the 30 seeds.
- **Switch:** the agent prices until its bookings on hand leave the envelope; from then on fair DLP
  (§17.1) prices the rest of the night. The switch is final.
- **DLP's state:** its demand filter and rate-shopper history are updated every day from the start of
  the night, so it takes over with the night's information.

**Evaluation.**
- Fixed-customer mode, test nights 70000-70199, §14 PPO seeds 0-9.
- Six scenarios: base, m = 0.35, 0.5, 2.0, 2.8, and the late surge.
- The agent alone, fair DLP and the best fixed price on the same nights come from the §18.2 level
  block and the `level_ext` block.

**Reading** (paired by seed and night; bootstrap over seeds, then nights; per market and scenario):
- **Cost:** gated against the agent alone on base nights, plus how often the gate trips there.
- **Benefit:** gated against the agent alone, and against fair DLP, in each scenario.
- **"The gate works":** on base nights it costs under 0.5% in ≥ 4 of 6 markets, and at m = 0.5 it
  is above the agent alone in ≥ 4 of 6 (interval excluding 0).
- **At double demand,** where the agent beats DLP in 5 of 6 (§18.2), the gate may cost profit. That
  is reported as the price of the safeguard.
- **Not tuned:** one envelope (1-99%) and one switch rule, fixed here. No other variant is tried.

**Run.** One express bundle, `ext2324`, with the `level_ext` block, the §23 trees and the gate, one
task per market each. Tested on a cluster node (2 nights, 1 seed) first.

## 25. Out-of-time stability of the calibration targets (written 2026-11-07, before any of its computations; post-freeze, exploratory)

**Question** (advisor comment C9). The market layer was calibrated on the NYC captures up to the frozen cutoff
2026-09-21 (38 capture days). Do the eight calibration moments and the five held-out statistics hold on the captures
taken after it (2026-09-22 to 2026-11-07, about 45 NYC days)? Post-cutoff captures have been used before only for other
statistics (the 10-27 price-movement summary and the Appendix A regression rerun), never for these.

**Method.** Frozen code and definitions of `scripts/validate_market.py` (grid leads 30/14/7/3/1, healthy-fetch rule,
matched 4-hotel dispersion, the same sell-out proxy). The empirical tape is restricted by capture date to three windows.
- *Calibration* (captures ≤ 2026-09-21): must reproduce `data/calibration/market_v2_validation.json`, as a code check.
- *Post-cutoff* (captures > 2026-09-21): the out-of-time test.
- *All* (every capture to 2026-11-07): what a recalibration today would target.

A price change is used only when both of its captures fall in the window. The simulated column is not re-run: the
parameters and the simulated statistics stay those of the frozen file. No recalibration.

**Statistics.** For each window: the 8 calibration moments (share unchanged; 5th, 25th, 50th, 75th and 95th percentiles of the
percentage change; shares of drops and of rises above 20 %) and the 5 held-out statistics with their frozen pass/fail
rules. Post-cutoff minus calibration differences get 95 % intervals from a bootstrap over stay nights (1,000 draws).
Also the calibration distance of the frozen simulator to each window's moments (the objective of `--calibrate`).

**Reading committed in advance.**
- A moment is *stable* if the post-cutoff value lies within its own calibration scale of the calibration value (0.05 for
  percentiles, 0.03 for shares; the scales of the calibration distance).
- The targets *hold out of time* if all 8 moments are stable and the 5 held-out verdicts of the frozen simulator are
  unchanged. Then Section 5.3 may say so, and the March recalibration is a confirmation, not a necessity.
- Otherwise, the moments that moved are reported, and recalibration on the longer series becomes necessary before any
  claim about price dynamics beyond the calibration window.

**Code.** `scripts/oot_calibration_check.py` → `data/results/oot_calibration_check.csv`. Workstation, minutes.

---

## 26. Market at the data's price sensitivity (written 2026-11-14, before any of its computations or runs; post-freeze, exploratory)

**Why.** The less price-sensitive market of §13 (X2, market elasticity −0.70) is still above the verified hotel evidence
(about −0.14 for urban US hotels, Canina and Carvell 2005; −0.383 from the project's within-night estimate on the 119k
bookings; correction logged 2026-10-01). The WSC v2.1 review asks whether the agent's advantage holds at a realistic
elasticity. This block repeats X2 at the data's value. Its results are not used in the WSC draft until the author
decides.

**Market** (preset family `_e38`, same construction as X2, nothing else changed).
- Every lead bucket's WTP log-σ is multiplied by one factor c, solved exactly (`scripts/measure_elasticity.analytic`,
  all hotels at 275 USD, capacity unconstrained) so the market elasticity is **−0.383**. The analytic curve gives c of
  about 5.6 (−0.43 at 5, −0.36 at 6).
- WTP medians, the logit coefficient, the rivals and the k = all choice set are unchanged.
- The arrival scale is re-solved so the all-rules validation market keeps occupancy 0.841.
- Both are solved once by `scripts/calibrate_x2.py --target -0.383 --out data/calibration/e38_params.json` and frozen
  in `src/revpar/market/config.py` before any training run. The NYC moments and held-out statistics are reported, not
  tuned on.
- Known risk, stated in advance: with log-σ near 2 a large share of customers will pay more than the 500 USD ceiling,
  so the agent may learn to price at the ceiling. The share of the agent's days at the ceiling is reported.

**Runs** (campaign `e38`, `HPC/cluster/campaign_e38.txt`).
- All six markets (60, 100 and 150 rooms; informed and uninformed rivals), blind and lagged, the §14 reference PPO with
  its frozen settings, 150 iterations, seeds 0-29 (360 runs). Checkpoints in `checkpoints_e38/`.
- Then the fixed-customer evaluation of §15 (`scripts/crn_eval.py`, test nights 70000-70199) for the six markets:
  practice rules, best fixed price, fair planners as in §15, the oracle, and the agents.

**Reading committed in advance** (as X2 and §12; paired by seed and night, two-level bootstrap 95 % intervals).
- **Advantage over practice:** lagged agent against the best fixed price, pacing and the NYC path, per market. It
  *survives* in a market if the gain over the best fixed price has an interval excluding zero.
- **VIC_lagged** (lagged minus blind), per market, *material* as in §12 (at least 3 % with an interval excluding 0).
- **Comparison** with the base market (−1.8) and X2 (−0.70) cell by cell, giving the trend of each quantity across the
  three elasticities.
- Also reported: the agent's share of days at the 500 USD ceiling, and the agent against fair DLP and fair SAA.
- **Not tuned:** one target (−0.383), one construction, no change to the agent's settings. If the market cannot be
  built as specified (no solution, or occupancy cannot reach 0.841), that is logged and reported, not worked around.

---

## 27. Stage 1 frozen re-run: single hotel, 30 seeds, finer grid (written 2026-11-14, before any of its runs)

**Why.** Stage 1 (single hotel, no competitors; MILP, stochastic programming and RL) rests on the 2026-08-21 Step C
benchmark, which has one PPO training seed per elasticity, PPO lagging at elasticity -1.6, and a 21-point price grid
(40 USD apart) that makes VSS partly a discretization artefact. The thesis has no Stage 1 results section. This block
is the frozen re-run proposed on 2026-10-31, now requested by the author.

**Environment and learner (frozen, nothing tuned).** `CalibratedHotelPricingEnv` at the five elasticities -0.4, -0.8,
-1.2, -1.6 and -2.0, with the settings of `scripts/train_calibrated.py` used on 2026-08-21 (PPO, lr 1e-4, train batch
8,000, minibatch 512, entropy 0.005, gamma 1, value clip 10, rewards x 1e-3), 150 iterations, seeds 0-29 (150 runs),
best checkpoint by training return as before. Runs on Hypatia (`HPC/cluster/stage1_array.sh`, checkpoints in
`checkpoints_stage1/eps_<e>_s<seed>/`), after campaign e38 (one task at a time).

**Evaluation.** `scripts/stage1_eval.py` (`HPC/cluster/stage1_eval.sh`, one task per elasticity): the Step C baselines
WS (wait-and-see), RP, EEV, FixedRef and Paced on an 81-point price grid, and the 30 PPO seeds, on the same 300
evaluation episodes (seeds 20000-20299) with 200 demand scenarios; per-episode revenues are kept.

**Reading committed in advance** (per elasticity; paired by episode; two-level bootstrap, seeds then episodes).
- PPO (mean over seeds) against RP, EEV, Paced and FixedRef, and its share of WS.
- VSS = RP - EEV and EVPI lower bound = WS - RP on the 81-point grid, compared with the 21-point values of 2026-08-21
  (how much of the old VSS was the grid).
- PPO is *at parity* with the best static benchmark if the interval of the difference includes zero, *better* if it
  is above zero.
- Not tuned: no change to the learner, the environment or the benchmarks after seeing results.

**Separate step (workstation, WSL only).** The thesis's Gurobi LP/MILP and two-stage SP models are wired into the same
evaluation afterwards (Gurobi is licensed in WSL only); they are reported on the same episodes and are not part of
the cluster runs.

---

## 28. Value of competitor information under tuned PPO (written 2026-11-15, before any of its runs; post-freeze)

**Why.** Section 16.1 trained tuned PPO (trial t02) only in the lagged regime, as the control of the memory
comparison, so VIC under it is not measured. It is the strongest learner of Table 6 (within 1% of the best algorithm in
every market), and the author may make it the paper's main agent (decision pending).

**Runs** (campaign `algo_ppo_vic`, `HPC/cluster/campaign_algo_ppo_vic.txt`). Tuned PPO with exactly the settings and
iterations of its lagged runs (`campaign_algo_ppo.txt`: lr 8.05e-4, entropy 5.12e-4, batch 16,000, minibatch 128,
30 epochs, clip 0.3, lambda 0.95, 256-256, separate value network, 75 iterations), in the six base markets, blind and
full regimes, seeds 0-29 (360 runs), checkpoints beside the lagged ones in `checkpoints_algos/ppo/`, standard-mode
evaluation by the campaign manager into `HPC/results/algos/ppo/` (test nights 70000-70199, best checkpoints).

**Reading committed in advance** (as section 12 and section 16; matched seeds, two-level bootstrap).
- VIC_lagged and VIC_full under tuned PPO per market, *material* as in section 12 (at least 3% with the interval above
  zero), next to VIC under the reference PPO and under PPO-LSTM.
- Blind tuned PPO against blind reference PPO per market (is the reference still not beaten among blind learners).
- The section 6-16 verdicts are not changed by this entry; nothing is tuned.

**Exploratory addition (2026-11-17, written after the section 28 results, not pre-registered).** Because blind tuned PPO
is weaker than the blind reference in both 150-room markets, VIC under tuned PPO is inflated there. A learner-independent
check compares, per market, the best informed agent among the eight online learners with the best blind one, both
maxima re-selected in every bootstrap replicate (`scripts/vic_envelope.py`, `HPC/results/algos/vic_envelope.csv`).
It is reported as exploratory and does not change the section 12 reading.

---

## 29. Sensitivity of VIC to the informed rival and to price sensitivity (written 2026-11-22, before any of its runs; post-freeze)

**Why.** The advisor's review of WSC v2.3 (2026-11-21, items O1.2 and O2.2; plan in
`docs/plan_revision_advisor_2026-11-21.md`) asks how VIC depends on the informed rival's signal noise ν and smoothing θ,
and on the logit price coefficient β, in the informed 100- and 150-room markets. The author chose one factor at a time
(2026-11-22), not the full ν × θ grid.

**Markets** (presets `v2_{medium,loose}_R1_kall_<var>` in `src/revpar/market/config.py`; k = all; each changes one
setting of the base informed market and nothing else; no re-calibration).
- `nu05`: ν = 0.05 (base 0.15; ν = 0.30 is the X4 `noisy` market, already run in §14).
- `th01`, `th06`: θ = 0.1 and 0.6 (base 0.3; θ is the weight of the newest signal, 1 = no smoothing).
- `bhalf`, `b2`: β = 0.5 and 2 times the calibrated 0.0099. Choice is two-stage (willingness to pay decides whether a
  customer buys, the logit only splits buyers among affordable hotels), so β moves share between hotels, not the
  number of buyers; occupancy under all rules is reported, not re-tuned.

**Runs** (campaign `sens`, `HPC/cluster/campaign_sens.txt`). The §14 reference PPO with its frozen settings,
150 iterations, blind and lagged, seeds 0-29: 3 rival variants × 2 capacities × 2 regimes (360 runs, tier S, first),
then 2 β values × 2 capacities × 2 regimes (240 runs, tier B). Checkpoints `checkpoints_sens/`, standard-mode
evaluation by the campaign manager into `HPC/results/sens/`. Then the fixed-customer evaluation of §15 without the
planner (`scripts/crn_eval.py --no-planner`, nights 70000-70199, rules and agents) for these ten markets and for the
four X4 markets (`noisy`, `inv`, checkpoints of §14), which had no fixed-customer evaluation.

**Reading committed in advance** (paired by seed and night, two-level bootstrap 95% intervals; fixed-customer mode is
the main mode from this entry on, at the author's decision of 2026-11-22, standard mode also reported).
- VIC_lagged (lagged minus blind) per market, *material* as in §12 (at least 3% with the interval above zero).
- Figure: VIC against ν ∈ {0.05, 0.15, 0.30}, one line per capacity, θ = 0.3; the same against θ ∈ {0.1, 0.3, 0.6}
  at ν = 0.15. The base values (ν = 0.15, θ = 0.3, β) come from §14.
- For β/2 and 2β: VIC and the lagged agent's gain over the best fixed price, next to the base β.
- VIC with the inventory-managing informed rival (X4 `inv`) with its interval, in the same table.
- Nothing is tuned; no factor value is added after seeing results. A market where training fails (fewer than 25
  seeds with `final/` after the repair rounds) is reported as such.

**SAA50-3p as the main stochastic planner (advisor item O3, same date).** The fair SAA50-3p of §17.3 (50 futures,
three-period re-solve) runs on the six base markets and all 200 test nights (`HPC/cluster/planning_tasks_saa3p.txt`,
48 one-core tasks of 25 nights at low priority beside campaign `sens`; the 200 nights done in §17.3 are kept). It replaces fair
SAA as the stochastic planner of Table 5 and Fig. 2; fair SAA stays in the appendix. Reading as §17.1: agent against
the planner per market, paired by night, two-level bootstrap.

**PPO tuned in the blind regime (advisor item R2, same date).** Section 16 tuned PPO in the lagged regime only (cell
informed 100 rooms), and §28 found the lagged-tuned settings weaker than the reference when blind in both 150-room
markets. The §16 protocol is repeated with the regime set to blind: the same 40 configurations of
`HPC/cluster/tune/ppo_stage1.txt` (copied to `ppo_blind_stage1.txt`, not re-drawn), seed 0, scored on the validation
nights 90000-90199; the top 5 retrained with seeds 1-4; the configuration with the highest mean validation profit over
seeds 0-4 is trained blind in the six base markets with seeds 0-29 (180 runs), through `HPC/cluster/tune_pipeline.sh`
(`SPACE=ppo_blind`, `REGIMES=blind`), with the fixed-customer evaluation of the agents. Reading: VIC with both tuned
agents (lagged-tuned lagged agent against blind-tuned blind agent) per market, *material* as in §12, next to VIC
under the reference and the learner-independent check of §28; and which settings the two tunings select.


**Price-level factor (advisor item O2.3; author's decision of 2026-11-22, written 2026-11-23 before any of its runs).**
The factor 3 multiplies the City Hotel willingness-to-pay medians (NYC median best rate of about 300 USD over the City
Hotel median accepted rate of 100 EUR) and sets the informed rival's anchor (100 × factor). Markets
`v2_{medium,loose}_R1_kall_{w25,w35}` use 2.5 and 3.5 in both places; unit cost, the 50–500 USD band, β and the pace
rule's opening price are unchanged. Arrivals are re-solved so the all-rules validation market keeps occupancy 0.841
(`scripts/calibrate_wtp_scale.py`, `data/calibration/wtp_scale_params.json`): arrival scale 0.985 and 0.996
(occupancy 0.834 and 0.833; the same procedure gives 0.833 at factor 3; at the base arrival scale the factor moves
occupancy only from 0.819 to 0.839, because the pace rules re-price to their budget). The NYC calibration distance is
reported, not tuned on (5.1, 23.5 and 83.5 at 2.5, 3 and 3.5). Campaign `wtp`: reference PPO, blind and lagged, seeds
0-29 (240 runs), fixed-customer evaluation without the planner. Reading: VIC and the lagged agent's gain over the best
fixed price next to the base factor; the conclusions *hold* if every material/not-material verdict and the sign of
the gain are unchanged.

**Optional items, prepared 2026-11-22 before any of their runs** (launched with `HPC/cluster/launch_optional.sh`
when the required campaigns leave room; nothing tuned).
- *Negative binomial arrivals (O6).* `DemandConfig.arrival_dispersion`: the day's count is Poisson-gamma with the same
  mean as the base law and variance 1.18 times the mean, the value that reproduces the data's 1.18 under the
  statistic of `scripts/arrival_dispersion.py` (the base law gives 1.52). Markets `v2_{medium,loose}_R1_kall_nb`;
  reference PPO blind and lagged, seeds 0-29 (campaign `opt_nb`, 120 runs); fixed-customer evaluation without the
  planner; fair DLP and fair SAA50-3p on the same 200 nights. Reading: VIC, gain over the best fixed price, and the
  agent against fair DLP and SAA50-3p, next to the base markets; the conclusions *hold* if every sign and every
  material/not-material verdict is unchanged.
- *Tanh-squashed policy (R4).* `--tanh` (`src/revpar/market/rl_modules.py`): the Gaussian sample is squashed by tanh,
  so the gradient uses the density of the posted action; KL of the underlying Gaussians (exact), entropy by one
  reparameterised sample; greedy action tanh(mean). The two 60-room markets, lagged, reference settings otherwise,
  seeds 0-29 (campaign `opt_tanh`, 60 runs), evaluated in fixed-customer mode as `PPO-tanh`. Reading: profit against
  the clipped reference (matched seeds, two-level bootstrap) and the share of days at the 500 USD ceiling.
- *Blind planner (R1.3).* DLP with information `blind`: no rival price is seen; each rival is forecast by its average
  posted price and remaining rooms by days to arrival from the planner's simulated history, and the demand filter
  reads only own prices and sales. Six base markets, 200 nights. Reading: blind PPO against blind DLP, and VIC of the
  planner (fair DLP against blind DLP) next to VIC of PPO.

**Remaining advisor items, written 2026-11-23 before any of their runs** (nothing tuned on results).
- *Low-reaction informed market (O1.1).* The matcher of the informed roster moves only a share `adjust` of the way
  from its last price to the lagged median of the other hotels each day (`Matcher(adjust=...)`, `preset_v2(...,
  matcher_adjust=...)`). `adjust` is solved per capacity by bisection so that the one-day comp-set pass-through of the
  simulated tape with the pace rule in the learner slot (statistic of `scripts/validate_trained_markets.py`, nights
  90000-90149) equals the NYC estimate 0.047 (`scripts/calibrate_matcher_adjust.py`,
  `data/calibration/matcher_adjust_params.json`). At full matching the statistic is 0.30-0.33; a frozen matcher
  gives 0.02, so the target is reachable. Arrivals, willingness to pay and the other rivals are unchanged (occupancy
  is reported; it rises from 0.83 to about 0.86 in the 100-room market because the slow matcher stays nearer its
  starting price). Markets `v2_{medium,loose}_R1_kall_lowreact`; reference PPO blind, lagged and full, seeds 0-29
  (campaign `lowreact`, 180 runs), fixed-customer evaluation without the planner. Reading: VIC_lagged and VIC_full
  per capacity next to the base markets, *material* as in §12; with O1.2 and O1.3 this gives the measured range that
  replaces "probably an upper bound".
- *MMW optimality gap of SAA50-3p (O3.3).* `scripts/mmw_gap.py`. Per base market, 30 decision days fixed before the
  runs (nights drawn without replacement among the 200 evaluation nights, days to arrival uniform on 3-30; generator
  seeded by 2911 and the market name). On each, the true market is replayed along the price path the planner
  posted, with its demand filter updated and sampled as in that run; then, within the planner's model and plan class:
  candidate = its own 50-future solve; upper estimate = mean optimal value of 10 independent 50-future solves (Mak,
  Morton and Wood 1999; biased low because the solve is a coordinate search); lower estimate = the candidate's value
  on 500 fresh futures; gap = (upper - lower) / lower with a normal 95% interval. Also today's price with 20, 50 and
  100 futures. Reading: gap distribution per market (mean, median, 90th percentile, share of days with the upper
  interval end below 1%), share of days whose price changes from 20 to 50 and from 50 to 100 futures. A gap that is
  small says the planner solves its own model well, not that the model is right.
- *DLP variants (O4.1-O4.3).* Every DLP run now logs the first period's price mix (prices with positive weight, top
  weight). Equally informed DLP in the six base markets, 200 nights, four variants: post the top-weight price
  (`dlp_top`), post a draw from the mix (`dlp_draw`, seeded by night and day), and the mean of the mix with 100 and 200
  demand streams (`dlp100`, `dlp200`; the base uses 20). Reading: share of days on which the mix has more than one
  price; profit of each variant against base DLP and against the PPO reference (lagged) on the same nights.
- *30 seeds for the transfer and the gate (R5.4).* Evaluation only, §14 checkpoints (seeds 0-29), fixed-customer mode,
  test nights 70000-70199. Transfer: every base-market agent (blind, lagged, full) in its own market and the other two
  capacities of its roster (`scripts/cross_eval.py --ckpt-root checkpoints_hpc30 --capacity-only --crn`), read as
  in X1 (`scripts/analyze_x1.py`: loss against the target market's own agents, two-level bootstrap). Gate: the §24
  protocol unchanged, extended from seeds 0-9 to 0-29 (`scripts/gate_eval.py --seeds 10-29`). The family-trained agent
  (one run) stays exploratory and is labelled so.

**Reporting analyses added 2026-11-27 (written after the §29 results; no run, nothing tuned; post hoc).**
- Table 6 (§16 verdicts): 95% intervals shown, plus a two-sided bootstrap p-value per comparison (20,000 replicates,
  same resampling as `scripts/analyze_algos.py`) and Holm's step-down correction over the 42 comparisons of the table
  (family-wise 5%), `scripts/table6_holm.py`. The pre-registered §16 rule and its verdicts are unchanged; the paper
  reports which verdicts survive Holm and the same table in fixed-customer mode as a check.
- SAA50-3p made the paper's stochastic planner (advisor O3.2): its logged paths replayed for the price-change limit,
  risk and smoothness statistics (`scripts/saa3p_main.py`) and compared with the reference, tuned, PPO-LSTM and
  matched-model PPO agents (`scripts/saa3p_compare.py`), as §17-§18 did for SAA with 20 futures.

**Two further runs, written 2026-11-27 before any of them (author's go-ahead the same day; post-freeze).**
- *Combined informed market (advisor O1, "which case is typical").* Presets `v2_{medium,loose}_R1_kall_lrinv`: the
  low-reaction matcher AND the inventory-managing informed rival of X4 together, nothing else changed. The matcher's
  `adjust` was re-solved in this market by the O1.1 procedure (`scripts/calibrate_matcher_adjust.py --inv`,
  `data/calibration/matcher_adjust_inv_params.json`): 0.061 at 100 rooms (pass-through 0.043, se 0.016, occupancy
  0.866) and 0.006 at 150 rooms (0.054, se 0.015, occupancy 0.733); NYC 0.047. Campaign `lrinv`: reference PPO (§14
  settings), blind and lagged, seeds 0-29, 150 iterations (120 runs), then the fixed-customer evaluation without
  planner. Reading as §12 and the rest of §29: VIC_lagged per capacity with the two-level bootstrap, *material* = at
  least 3% with the interval above zero; gain of the lagged agent over the best fixed price. Whatever the result, it
  is reported as the variant closest to a real market among those run, next to the 12 one-factor variants.
- *Tuning ablation (advisor R2.3, "which parameters produce the gain").* Market: uninformed 100 rooms
  (`v2_medium_R0_kall`), lagged, where tuned PPO gains most over the reference (+4.0%). Six campaigns `abl_{lr,ent,
  batch,mb,lam,vf}`, each the tuned settings (trial t02) with ONE setting put back to the reference value: learning
  rate 1e-4; entropy 0.005; batch 8,000 with 150 iterations (same 1.2 M steps); minibatch 512; λ = 1.0; shared value
  network. Seeds 0-29 (180 runs), standard-mode evaluation by the campaign manager (test nights 70000-70199, best
  checkpoints), as §16. Reading: each ablated agent against tuned PPO (independent seeds, bootstrap as §16); a setting
  "matters" if putting it back loses at least 1% with the 95% interval below zero, Holm over the six comparisons;
  also each against the reference. Interactions are not measured (one setting at a time), which the paper will say.
- Order: `lrinv` first, the six ablation managers start when its manager ends (`HPC/cluster/launch_r23.sh`).

**Results of the two further runs (2026-11-29) and a deviation.** Combined market: VIC_lagged +1.6% [1.2, 2.2] with
100 rooms and +0.9% [0.4, 1.5] with 150, not material. Ablation: λ = 1.0 (−2.8%) and the shared value network (−1.1%)
matter, the other four settings do not. *Deviation:* blind seed 22 of the 150-room combined market trained without
recording episode returns and left no `best` checkpoint, so that market was read with 29 seed pairs; the analysis now
pairs regimes on their common seeds (`scripts/analyze_sens.py`).

**Four more items, written 2026-11-29 before any of them (author's go-ahead the same day: "queue everything";
post-freeze). Launcher `HPC/cluster/launch_r24.sh`, one task after another.**
- *Missing seed.* The run without a `best` checkpoint is moved aside (not deleted) and blind seed 22 of
  `v2_loose_R1_kall_lrinv` is trained again with the same command; the fixed-customer evaluation then adds it. The
  30-seed value replaces the 29-seed one, whatever it is.
- *Exact optimality gap of SAA50-3p (advisor O3.3).* `scripts/mmw_exact.py`: the ten replications of the MMW upper
  estimate, same futures and filter draws as `scripts/mmw_gap.py`, solved by enumeration of the whole plan class
  (today's price on the 5 USD grid, which is what the 25 USD grid with the planner's 5-15 USD refinement reaches;
  the two later prices on the 25 USD grid; 32,851 plans), on the first 10 of the 30 fixed decision days of each of
  the six markets (the order of `sampled_days` is random and was fixed before §29's first gap run). 60 days in all,
  because enumeration costs about 60 times the coordinate search. Reading: the mean of the exact optima is a
  statistical upper bound within the planner's model and plan class; gap = (upper − lower) / lower with the lower
  estimate already computed (candidate plan on 500 fresh futures); reported per market as mean, 90th percentile and
  the mean one-sided 95% limit, next to the search-based gap on the same 60 days and the share of replications in
  which the coordinate search already found the optimum. If the exact gap differs from the search-based one, the
  paper reports the exact one and says by how much the search fell short. Checked before launch on one day: the
  enumeration reproduces `_score3` to the cent and the stored search value of replication 0.
- *Corners of signal noise and smoothing (advisor O1.2).* Presets `v2_{medium,loose}_R1_kall_{nu05,nu30}{th01,th06}`:
  ν ∈ {0.05, 0.30} crossed with θ ∈ {0.1, 0.6}, nothing else changed. Campaign `cross`: reference PPO (§14 settings),
  blind and lagged, seeds 0-29, 150 iterations (480 runs), fixed-customer evaluation without planner. Reading as the
  rest of §29 (VIC_lagged per capacity, two-level bootstrap, *material* = at least 3% with the interval above zero).
  With the five one-factor points already run this gives the full 3 × 3 grid; it is reported as a grid (table or
  figure of VIC against ν, one line per θ), and the question is only whether the two factors compound beyond the
  one-factor range (1.8-3.5% with 100 rooms, 4.8-7.1% with 150).
- *Offline learning from wider logs (advisor R6).* The logged history of §16.7 with the manager's deviation at
  sd 50 and 80 USD instead of 20 (`REVPAR_OFFLINE_NOISE`, same nights 60000-60999, same DLP, same random stream
  scaled), in the informed and the uninformed 100-room markets. BC and CQL with the §16.7 settings, 30 seeds each
  (240 runs; campaigns `offw_{bc,cql}{50,80}`), evaluated in fixed-customer mode on the test nights, final
  checkpoint, as §16.7. Reading: each against the reference lagged PPO and against its own behaviour policy on the
  test nights (`historial_sd<sd>`), bootstrap as `scripts/analyze_offline.py`; the question is whether a wider log
  closes the gap to the simulator-trained agent (CQL at or above PPO, interval not below zero) or not. Two markets
  and not six, to bound the cost; the paper will say so.
- Not run: re-basing the market on the price level 2.5 (author's decision pending; it repeats every training run),
  and an information-relaxation bound on the clairvoyant reference (needs a model that does not exist yet).

**Missing seed, result (2026-11-29).** Blind seed 22 re-trained and evaluated: the combined 150-room market reads
VIC_lagged +1.0% [0.5, 1.5] on 30 seed pairs (29 pairs gave +0.9% [0.4, 1.5]), not material; it replaces the 29-seed
value in the paper (v2.11).

**Exact gap, result (2026-11-29).** 60 of 60 days. Exact gap per market 0.1-1.2% (mean), against 0.0-1.1% by the
coordinate search on the same days; shortfall of the search at most 0.09 points; search optimal in 55-77% of
replications; mean one-sided 95% limit 1.8-3.2%. Reported in the paper as pre-registered (v2.12, Appendix B and 6.3).

**Corners and wider logs, results (2026-11-30).** Corners: VIC_lagged with 100 rooms +2.8, +3.2, +2.3 and +0.4%
[−0.4, 1.2] (ν 0.05/θ 0.1, 0.05/0.6, 0.30/0.1, 0.30/0.6) and with 150 rooms +6.1, +6.8, +5.4 and +4.1%; the factors
compound beyond the one-factor range only at ν 0.30 with θ 0.6. Wider logs: neither BC nor CQL reaches PPO at sd 50
(−0.9 to −1.9%; BC in the uninformed market within its interval) or at sd 80 (BC −1.4 to −2.0%, CQL −8.8 and −20.0%),
so a wider log does not close the gap. No deviations. Reported in the paper as table rows, not a figure (v2.13).

**Sampling width of the held-out statistics (written 2026-12-01, before its computation; exploratory, advisor A3).**
Question: are the tolerance bands of the four held-out statistics of the calibration market wide or narrow next to
the sampling variability of the New York values they are centred on? No band, statistic or simulator parameter
changes, and no verdict is re-decided; the bands stay as written on 2026-09-21 (V1 and V4 as re-based in the logged
deviations). Method: the frozen empirical tape (`validate_market.empirical_tape()`, captures up to the cutoff) is
resampled 1,000 times by stay night (as in §25), and the four New York statistics are recomputed with the frozen
code (`matched_dispersion`, `moments_from_tape`); as a second view, hotels are resampled instead for V2-V4 (not for
V1, where a duplicated hotel inside a comp set of four would shrink the dispersion artificially). Reported: the 95%
percentile interval of each statistic, whether it lies inside the band, and the ratio of band width to interval
width. Script `scripts/heldout_bootstrap.py`, output `data/results/heldout_bootstrap.csv`. Whatever the outcome it is
reported in Section 5.3 in one sentence, including if an interval is wider than its band.

**Upper bound on the perfect-information optimum (written 2026-12-01, before its computation; exploratory, advisor
O5.3).** Question: how far above the clairvoyant reference can the true perfect-information optimum of a night be?
The advisor's route (information relaxation with penalties) needs the inner problem of each night solved exactly or
bounded from above; this computes such a bound with zero penalty. Relaxation: the rivals are removed and the hotel may
refuse customers. On a fixed-customer night the customers of each day and their willingness to pay do not depend on
prices, and in the market the hotel sells on day t only to customers whose willingness to pay covers its price and
never more than its rooms, so the relaxed optimum is at least the profit of any price path, with or without
foresight. Selling j customers on a day is best done at the j-th highest willingness to pay of that day (capped at
500 USD, at least 50), so the relaxed problem is an exact dynamic program over days and rooms left. Nights
70000-70199, the six result markets, local computation (`scripts/clairvoyant_bound.py`, output
`data/results/clairvoyant_bound.csv`). Checks: the extracted customers reproduce the simulator's arrivals per day on
the reference's stored path, and the bound is at least the reference on every night. Reported whatever the outcome:
the mean bound per market, the reference as a share of it and the lagged agent as a share of it. The bound is
expected to be loose because it gives the hotel the whole market's customers; whether it enters the paper is the
author's decision after seeing it.

**Sampling width and upper bound, results (2026-12-01).** Sampling width: bands 1.6 to 6.1 times as wide as the 95%
intervals; every interval inside its band except V2 over stay nights (49.1-61.3% against a band of 50-70%). Reported
in Section 5.3 with the exception (v2.14). Upper bound: 27,196, 41,881 and 56,166 USD per night with 60, 100 and 150
rooms; the reference is 80-81%, 66-69% and 55-61% of it, the lagged agent 69-70%, 54-56% and 41-51%. Both checks
passed. Not in the paper pending the author's decision. No deviations.

---

## Appendix A. Real-data companion test (independent of the simulator)

**Question:** do real NYC hotels visibly react to their competitive set's prices?

**Data:** best OTA rate per hotel, stay night and snapshot day (`data/snapshots/*.csv`, NYC).
For hotel $i$, stay night $d$, consecutive observation pairs $k$:
$\Delta_{i,d,k} = \log p_{i,d,k} - \log p_{i,d,k-1}$. The comp-set change is the
median of $\Delta_{j,d,k}$ over $j \ne i$ on the same stay night and observation pair.

**Pre-specified regression:**

$$\Delta_{i,d,k} = \alpha_i + \gamma_{d,k} + \beta_1 \bar\Delta_{-i,d,k-1} + \beta_2 \Delta_{i,d,k-1} + \theta\, \mathbf{1}[\text{lead bucket}] + u_{i,d,k}$$

with hotel fixed effects $\alpha_i$, stay-night by observation-pair fixed effects
$\gamma_{d,k}$ absorbing shocks common to the whole night, standard errors
clustered by stay night. The coefficient of interest is $\beta_1$ (lagged comp-set
response). A contemporaneous specification with $\bar\Delta_{-i,d,k}$ is also
reported but is confounded by unmodeled common shocks and is secondary.

**Interpretation committed in advance:** $\beta_1 > 0$ and significant means
real hotels follow their comp set with a lag, so the tape is at least used in
practice; it does not by itself show the tape is valuable. $\beta_1 \approx 0$
means observed pricing is not visibly reactive to rivals, which weakens the
practical case for the tape independently of the simulator.
