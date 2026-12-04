# RevPAR-Opti

Code, study protocol and result files for the paper

**A Reinforcement-Learning Pricing Agent for Independent Hotels: The Value of Competitor Information and Its Use as a
Decision Tool** (Rodrigo Hernández, Department of Industrial Engineering, Universidad de los Andes; master's thesis
work, manuscript in preparation).

The paper states daily hotel pricing with competitors as a single-agent, finite-horizon POMDP in which only the
observation changes across information regimes (blind, lagged, full). It measures what a reinforcement-learning agent
gains over the pricing rules hotels use, how much of that gain comes from seeing competitor prices, and how the agent
compares with classical planners that receive the same information. Everything runs inside one market simulator
calibrated to public data.

## What is here

| Path | Content |
|---|---|
| `src/revpar/` | The package. `market/` holds the market simulator (`env.py`, `demand.py`, `behaviors.py`), the six markets and their variants (`config.py`), the classical planners (`planning.py`), the clairvoyant reference (`clairvoyant.py`), the demand forecaster (`forecast.py`) and the practice rules and benchmarks (`oracle.py`, `benchmark.py`). |
| `scripts/` | Entry points: calibration (`calibrate_*.py`, `price_stats.py`), validation (`validate_market.py`, `validate_trained_markets.py`, `heldout_bootstrap.py`), training (`train_market.py`, `tune.py`, `offline_data.py`, `train_forecaster.py`), evaluation (`crn_eval.py`, `planning_eval.py`, `campaign_eval.py`, `robustness_eval.py`, `gate_eval.py`, `budget_wide_eval.py`, `cross_eval.py`, `x5_eval.py`, `mmw_gap.py`, `mmw_exact.py`, `clairvoyant_bound.py`), analysis (`analyze_*.py`, `table4_fixed_customer.py`, `table6_holm.py`, `vic_learners_fc.py`, `saa3p_*.py`) and figures (`plot_*.py`). Each script starts with a description of its inputs, outputs and the protocol section it implements. |
| `docs/preregistration_stage2.md` | The study protocol, fixed before the runs: hypotheses, market grid, held-out statistics, decision rules, every later experiment as it was added, and the log of deviations with their reasons. |
| `HPC/cluster/` | The Slurm job scripts and the campaign definitions (one line per training run) as they were submitted. |
| `HPC/results/`, `data/results/`, `data/robustness/` | Result files behind the tables and figures: per-policy and per-night evaluation CSVs, summaries and analysis reports. |
| `checkpoints_*/` | Training curves (`progress.csv`) and run state (`state.json`) of every training run of the main campaigns. Model weights are not included. |
| `data/calibration/`, `data/market/` | Calibrated parameters and the New York statistics the simulator is calibrated and validated against. |
| `data/forecasters/` | The trained LSTM demand forecasters of the planner control. |
| `tests/` | Unit tests of the simulator, planners and clairvoyant reference (`pytest`). |

## Where the main results come from

| In the paper | Script | Result file |
|---|---|---|
| Agent against the practice rules | `scripts/table4_fixed_customer.py` | `HPC/results/crn/table4_fixed_customer.csv` |
| Value of competitor information by learner | `scripts/vic_learners_fc.py`, `scripts/analyze_blind_tuned.py` | `HPC/results/algos/vic_learners_fc.csv`, `HPC/results/algos/blind_tuned.csv` |
| Agent against the planners and the clairvoyant reference | `scripts/saa3p_main.py`, `scripts/saa3p_compare.py`, `scripts/analyze_crn.py` | `HPC/results/crn_planning/saa3p_main.csv`, `HPC/results/crn/summary.csv` |
| Algorithm comparison | `scripts/analyze_algos.py`, `scripts/table6_holm.py` | `HPC/results/algos/report.md`, `HPC/results/algos/table6_holm.csv` |
| Robustness of the value of information | `scripts/analyze_sens.py` | `HPC/results/sens/`, `HPC/results/wtp/`, `HPC/results/lrinv/` |
| Offline learners | `scripts/analyze_offline.py`, `scripts/analyze_offline_wide.py` | `HPC/results/crn_algos/offline_summary.csv`, `HPC/results/crn_algos/offline_wide.csv` |
| Demand outside the training range and the gate | `scripts/analyze_wide.py`, `scripts/analyze_gate.py` | `HPC/results/budget/`, `HPC/results/robustness/` |
| Optimality gap of the stochastic planner | `scripts/mmw_gap.py`, `scripts/mmw_exact.py` | `HPC/results/mmw/`, `HPC/results/mmw_exact/` |
| Validation of the result markets | `scripts/validate_trained_markets.py` | `HPC/results/validation/` |

## Running it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt        # the environment of the runs: Python 3.11, Ray RLlib 2.54.0, PyTorch 2.10
pip install -e .
pytest tests
python scripts/train_market.py --help
```

The runs of the paper were made on a Slurm cluster with five CPU cores and no GPU per run (`HPC/cluster/`); one
training run takes about 23 minutes. `requirements.txt` lists CUDA wheels of a workstation as well, which
`HPC/cluster/setup_env.sh` leaves out for a CPU-only environment.

## Data

- **Bookings.** Demand shapes and willingness to pay are estimated from the public dataset of Antonio, de Almeida and
  Nunes (2019), "Hotel Booking Demand Datasets", *Data in Brief* 22:41–49. It is not redistributed here. To rerun
  `scripts/calibrate_demand.py`, place `hotel_bookings.csv` in `Data_Gathering/data/`.
- **New York rates.** The price dynamics come from daily captures of the published rates of 71 New York hotels
  (`data/hotel_universe.csv` lists them; `src/revpar/data_gathering/` is the collector). The raw daily captures are
  not included in this repository. The statistics computed from them, which are all the simulator uses, are in
  `data/calibration/` and `data/market/`.
