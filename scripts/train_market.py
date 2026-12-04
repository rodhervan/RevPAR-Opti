"""Train PPO in the learner slot of a competitive-market preset (WSL, ray).

Usage (WSL, rl_env active, repo root):
    python scripts/train_market.py --preset memoryless --regime lagged --iters 150

Stage-1 stability protocol carried over: reward scaled x1e-3, lr 1e-4,
entropy 0.005, value clip in scaled units, BEST checkpoint by training
return retained (final also saved). Checkpoints:
    checkpoints_market/<preset>_<regime>[_s<seed>]/{best,final,latest}

Pause / resume: a `latest` checkpoint + `state.json` are written every
--save-every iterations. Kill the process any time; re-running the same
command resumes from `latest` (losing at most --save-every iterations).
A run whose `final` exists is skipped. A run being trained by another live
process (train.lock holding its pid) is skipped too, so several batch
streams can share one run list.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import signal
import socket
import sys
import time
from pathlib import Path

from ray.rllib.algorithms.algorithm import Algorithm
from ray.rllib.algorithms.ppo import PPOConfig
from ray.tune.registry import register_env

from revpar.hpc import init_ray_for_slurm
from revpar.market.config import REGIMES, get_preset
from revpar.market.env import CompetitiveHotelMarketEnv

REPO_ROOT = Path(__file__).resolve().parents[1]
REWARD_SCALE = 1e-3


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", default="memoryless")
    ap.add_argument("--regime", default="lagged", choices=list(REGIMES))
    ap.add_argument("--iters", type=int, default=150)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--entropy", type=float, default=0.005)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--save-every", type=int, default=10,
                    help="write a resumable `latest` checkpoint every N iterations")
    # Training budget (pre-registration §21). Unset = no extra checkpoints, runs unchanged.
    ap.add_argument("--snapshot-every", type=int,
                    help="also keep a copy of the policy every N iterations in snap/it<NNN>")
    ap.add_argument("--best-until", type=int,
                    help="also keep the best-training-return checkpoint among the first K iterations in best_it<K>")
    # Hyperparameter search (pre-registration §16). Left unset, RLlib's defaults apply, so
    # the runs of §6-§15 are reproduced exactly.
    hp = ap.add_argument_group("hyperparameters (unset = defaults of the §6-§15 runs)")
    hp.add_argument("--algo", default="ppo", choices=("ppo", "sac", "tqc", "dqn", "appo", "impala", "bc", "cql"))
    # Offline learning (§16.7): BC and CQL from a logged history (scripts/offline_data.py), no simulator
    hp.add_argument("--offline-data", help="directory of logged-history parquet files (bc, cql)")
    hp.add_argument("--updates-per-iter", type=int, default=100, help="offline: gradient updates per iteration")
    hp.add_argument("--bc-iters", type=int, help="CQL: iterations of behaviour-cloning warm-up (default 10%%)")
    hp.add_argument("--gpu", action="store_true", help="put the learner on one GPU (workstation benchmark, 2026-10-28)")
    # APPO / IMPALA (§16.6). Iterations are time-based, so runs stop at --max-steps instead.
    hp.add_argument("--max-steps", type=int, help="stop when this many environment steps were sampled")
    hp.add_argument("--vf-coef", type=float, help="value-loss coefficient (RLlib default 0.5)")
    hp.add_argument("--grad-clip", type=float, help="gradient clipping (RLlib default 40)")
    hp.add_argument("--cb-iters", type=int, help="APPO circular-buffer iterations per batch (default 2)")
    hp.add_argument("--train-batch", type=int, help="PPO train batch (default 8000); SAC/TQC batch (256)")
    hp.add_argument("--minibatch", type=int, default=512)
    hp.add_argument("--epochs", type=int, help="PPO num_epochs (RLlib default 30)")
    hp.add_argument("--clip", type=float, help="PPO clip_param (RLlib default 0.3)")
    hp.add_argument("--lam", type=float, help="GAE lambda (RLlib default 1.0)")
    hp.add_argument("--hidden", help="hidden layer sizes, e.g. 256,256 (RLlib default)")
    hp.add_argument("--vf-share", type=int, choices=(0, 1), help="share policy/value layers (default 1)")
    hp.add_argument("--tanh", action="store_true",
                    help="PPO: tanh-squashed Gaussian policy instead of a clipped Gaussian (§29, advisor item R4)")
    hp.add_argument("--lstm", action="store_true", help="recurrent policy (LSTM memory over the night)")
    hp.add_argument("--lstm-cell", type=int, default=64)
    hp.add_argument("--max-seq-len", type=int, default=30)
    # SAC / TQC (§16.2-16.3). Unset = RLlib defaults. An iteration samples at least 8,000 steps,
    # so 150 iterations = the 1.2M steps of a PPO run, and learning starts after one iteration.
    hp.add_argument("--actor-lr", type=float)
    hp.add_argument("--critic-lr", type=float)
    hp.add_argument("--alpha-lr", type=float)
    hp.add_argument("--tau", type=float)
    hp.add_argument("--initial-alpha", type=float)
    hp.add_argument("--target-entropy", help="'auto' (= -1) or a number")
    hp.add_argument("--n-step", type=int)
    hp.add_argument("--intensity", type=float, help="replay ratio: replayed / sampled steps")
    hp.add_argument("--fragment", type=int, help="steps per env runner per sampling round (RLlib default 1)")
    hp.add_argument("--buffer", choices=("per", "uniform"), help="replay buffer (RLlib default: prioritized)")
    hp.add_argument("--n-critics", type=int, help="TQC critics (default 2)")
    hp.add_argument("--drop-quantiles", type=int, help="TQC top quantiles dropped per critic (default 2)")
    # DQN (§16.5): $10 price grid (revpar.market.wrappers.DiscretePriceEnv); --lr, --train-batch,
    # --n-step, --intensity, --fragment, --hidden as above. Double Q-learning always on.
    hp.add_argument("--dueling", type=int, choices=(0, 1), help="dueling heads (RLlib default 1)")
    hp.add_argument("--atoms", type=int, help="distributional atoms (1 = expected value)")
    hp.add_argument("--target-freq", type=int, help="steps between target-network updates (default 500)")
    hp.add_argument("--eps-steps", type=int, help="steps over which epsilon falls from 1 to --eps-final")
    hp.add_argument("--eps-final", type=float, default=0.02)
    ap.add_argument("--run-dir", help="run directory relative to the checkpoint root "
                    "(default <preset>_<regime>[_s<seed>])")
    ap.add_argument("--rivals", default="true", choices=("true", "model"),
                    help="model: rivals priced by the fitted rate-shopper model (§17.2 matched-model control)")
    args = ap.parse_args()

    if args.preset == "v2_family":   # X5: one agent over a family of markets (revpar.market.family)
        from revpar.market.family import FamilyMarketEnv  # noqa: PLC0415

        def make_family(ctx):
            return FamilyMarketEnv(args.regime, reward_scale=REWARD_SCALE,
                                   seed=args.seed * 1000 + getattr(ctx, "worker_index", 0))
        register_env("hotel_market", make_family)
    else:
        cfg = get_preset(args.preset, information_regime=args.regime, reward_scale=REWARD_SCALE)
        if args.algo == "dqn":
            from revpar.market.wrappers import DiscretePriceEnv  # noqa: PLC0415
            register_env("hotel_market", lambda _c: DiscretePriceEnv(CompetitiveHotelMarketEnv(cfg)))
        elif args.rivals == "model":
            from revpar.market.planning import ModelRivalMarketEnv  # noqa: PLC0415
            register_env("hotel_market", lambda _c: ModelRivalMarketEnv(cfg))
        else:
            register_env("hotel_market", lambda _c: CompetitiveHotelMarketEnv(cfg))

    if args.algo == "ppo":
        algo_cfg = (
            PPOConfig()
            .environment("hotel_market")
            .env_runners(num_env_runners=args.workers)
            .debugging(seed=args.seed)
            .training(
                gamma=1.0,
                lr=args.lr,
                train_batch_size=args.train_batch or 8000,
                minibatch_size=args.minibatch,
                entropy_coeff=args.entropy,
                vf_clip_param=10.0,
                **{k: v for k, v in (("num_epochs", args.epochs), ("clip_param", args.clip),
                                     ("lambda_", args.lam)) if v is not None},
            )
        )
    elif args.algo == "dqn":
        algo_cfg = _dqn_config(args)
    elif args.algo in ("appo", "impala"):
        algo_cfg = _async_config(args)
    elif args.algo in ("bc", "cql"):
        algo_cfg = _offline_config(args)
    else:
        algo_cfg = _off_policy_config(args)
    model = {}
    if args.hidden:
        model["fcnet_hiddens"] = [int(h) for h in args.hidden.split(",")]
    if args.vf_share is not None:
        model["vf_share_layers"] = bool(args.vf_share)
    if args.lstm:
        model.update(use_lstm=True, lstm_cell_size=args.lstm_cell, max_seq_len=args.max_seq_len)
    if args.tanh:
        from ray.rllib.core.rl_module.default_model_config import DefaultModelConfig  # noqa: PLC0415
        from ray.rllib.core.rl_module.rl_module import RLModuleSpec  # noqa: PLC0415

        from revpar.market.rl_modules import SquashedPPOTorchRLModule  # noqa: PLC0415
        assert args.algo == "ppo" and not args.lstm, "--tanh is for feed-forward PPO"
        algo_cfg = algo_cfg.rl_module(rl_module_spec=RLModuleSpec(module_class=SquashedPPOTorchRLModule,
                                                                  model_config=DefaultModelConfig(**model)))
    elif model:
        from ray.rllib.core.rl_module.default_model_config import DefaultModelConfig  # noqa: PLC0415
        algo_cfg = algo_cfg.rl_module(model_config=DefaultModelConfig(**model))
    if args.gpu:
        algo_cfg = algo_cfg.learners(num_gpus_per_learner=1)
    ckpt_root = Path(os.environ.get("REVPAR_CKPT_ROOT", REPO_ROOT / "checkpoints_market"))
    out_dir = ckpt_root / (args.run_dir or
                           f"{args.preset}_{args.regime}" + (f"_s{args.seed}" if args.seed else ""))
    best_dir, final_dir, latest_dir = out_dir / "best", out_dir / "final", out_dir / "latest"
    state_file = out_dir / "state.json"

    if final_dir.exists():
        print(f"already complete ({final_dir}); skipping")
        return
    out_dir.mkdir(parents=True, exist_ok=True)
    lock = out_dir / "train.lock"
    if not _acquire(lock):
        print(f"already complete or in progress elsewhere (locked by {lock.read_text().strip()}); skipping")
        return
    # Slurm stops jobs (time limit, scancel) with SIGTERM; exit normally so the lock is released.
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    try:
        init_ray_for_slurm()
        _train(args, algo_cfg, out_dir, best_dir, final_dir, latest_dir, state_file)
    finally:
        lock.unlink(missing_ok=True)


def _off_policy_config(args):
    """SAC or TQC on the same environment, gamma = 1 and the reward scale of every run."""
    if args.algo == "tqc":
        from ray.rllib.algorithms.tqc import TQCConfig as Config  # noqa: PLC0415
    else:
        from ray.rllib.algorithms.sac import SACConfig as Config  # noqa: PLC0415
    te = args.target_entropy
    opt = {"actor_lr": args.actor_lr, "critic_lr": args.critic_lr, "alpha_lr": args.alpha_lr,
           "tau": args.tau, "initial_alpha": args.initial_alpha, "n_step": args.n_step,
           "training_intensity": args.intensity,
           "target_entropy": None if te is None else (te if te == "auto" else float(te))}
    if args.buffer == "uniform":
        opt["replay_buffer_config"] = {"type": "EpisodeReplayBuffer", "capacity": 1_000_000}
    if args.algo == "tqc":
        opt.update(n_critics=args.n_critics, top_quantiles_to_drop_per_net=args.drop_quantiles)
    return (
        Config()
        .environment("hotel_market")
        .env_runners(num_env_runners=args.workers,
                     **({"rollout_fragment_length": args.fragment} if args.fragment else {}))
        .debugging(seed=args.seed)
        .reporting(min_sample_timesteps_per_iteration=8000)
        .training(gamma=1.0, train_batch_size_per_learner=args.train_batch or 256,
                  num_steps_sampled_before_learning_starts=8000,
                  **{k: v for k, v in opt.items() if v is not None})
    )


def _async_config(args):
    """APPO or IMPALA (V-trace) on the same environment, gamma = 1 and the reward scale of every run."""
    if args.algo == "appo":
        from ray.rllib.algorithms.appo import APPOConfig as Config  # noqa: PLC0415
    else:
        from ray.rllib.algorithms.impala import IMPALAConfig as Config  # noqa: PLC0415
    opt = {"lr": args.lr, "entropy_coeff": args.entropy, "vf_loss_coeff": args.vf_coef, "grad_clip": args.grad_clip,
           "train_batch_size_per_learner": args.train_batch}
    if args.algo == "appo":
        opt.update(clip_param=args.clip, circular_buffer_iterations_per_batch=args.cb_iters)
    return (
        Config()
        .environment("hotel_market")
        .env_runners(num_env_runners=args.workers)
        .debugging(seed=args.seed)
        .reporting(min_time_s_per_iteration=1)       # short iterations: overshoot of --max-steps stays < 1%
        .training(gamma=1.0, **{k: v for k, v in opt.items() if v is not None})
    )


def _offline_config(args):
    """BC or CQL trained only on the logged history; the environment gives the spaces, never samples."""
    if args.algo == "bc":
        from ray.rllib.algorithms.bc import BCConfig as Config  # noqa: PLC0415
        opt = {}
    else:
        from ray.rllib.algorithms.cql import CQLConfig as Config  # noqa: PLC0415
        opt = {"gamma": 1.0, "lr": None,                  # CQL takes actor/critic/alpha rates (defaults)
               "bc_iters": args.bc_iters if args.bc_iters is not None else args.iters // 10}
    files = sorted(str(p.resolve()) for p in Path(args.offline_data).glob("*.parquet"))
    if not files:
        raise SystemExit(f"no parquet files in {args.offline_data}")
    if args.algo == "bc":
        opt["lr"] = args.lr
    env = CompetitiveHotelMarketEnv(get_preset(args.preset, information_regime=args.regime))
    return (
        Config()
        .environment("hotel_market", observation_space=env.observation_space, action_space=env.action_space)
        .env_runners(num_env_runners=0)
        .learners(num_learners=0)
        .debugging(seed=args.seed)
        .offline_data(input_=files, input_read_method="read_parquet",
                      dataset_num_iters_per_learner=args.updates_per_iter)
        .training(train_batch_size_per_learner=args.train_batch or 256, **opt)
    )


def _dqn_config(args):
    """DQN on the $10 price grid; same budget, iteration size, gamma and reward scale as SAC."""
    from ray.rllib.algorithms.dqn import DQNConfig  # noqa: PLC0415
    opt = {"lr": args.lr, "n_step": args.n_step, "training_intensity": args.intensity,
           "target_network_update_freq": args.target_freq,
           "dueling": None if args.dueling is None else bool(args.dueling)}
    if args.atoms and args.atoms > 1:   # distributional; scaled night profit lies well inside
        opt.update(num_atoms=args.atoms, v_min=-10.0, v_max=60.0)
    if args.eps_steps:
        opt["epsilon"] = [(0, 1.0), (args.eps_steps, args.eps_final)]
    return (
        DQNConfig()
        .environment("hotel_market")
        .env_runners(num_env_runners=args.workers,
                     **({"rollout_fragment_length": args.fragment} if args.fragment else {}))
        .debugging(seed=args.seed)
        .reporting(min_sample_timesteps_per_iteration=8000)
        .training(gamma=1.0, double_q=True, train_batch_size_per_learner=args.train_batch or 32,
                  num_steps_sampled_before_learning_starts=8000,
                  replay_buffer_config={"type": "PrioritizedEpisodeReplayBuffer", "capacity": 1_000_000,
                                        "alpha": 0.6, "beta": 0.4},
                  **{k: v for k, v in opt.items() if v is not None})
    )


def _acquire(lock: Path) -> bool:
    """Create the lock atomically; a lock left by a dead process is replaced.

    The lock holds "host:pid". A pid can only be checked on its own host, so under
    Slurm (one array task per run) a lock from another node is a killed job's leftover.
    """
    if lock.exists():
        host, _, pid = lock.read_text().strip().rpartition(":")
        if host and host != socket.gethostname():
            if not os.environ.get("SLURM_JOB_ID"):
                return False                  # held on another machine (shared filesystem)
            lock.unlink(missing_ok=True)
        else:
            try:
                os.kill(int(pid), 0)
                return False                  # holder is alive
            except (ValueError, ProcessLookupError, PermissionError):
                lock.unlink(missing_ok=True)  # stale (PermissionError: pid reused by another user)
    try:
        fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        return False
    os.write(fd, f"{socket.gethostname()}:{os.getpid()}".encode()); os.close(fd)
    return True


def _save(algo, path: Path) -> None:
    """Checkpoint atomically: a kill mid-save never leaves a half-written best/final/latest."""
    tmp, old = path.with_name(path.name + ".tmp"), path.with_name(path.name + ".old")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    algo.save_to_path(str(tmp))
    shutil.rmtree(old, ignore_errors=True)
    if path.exists():
        path.rename(old)
    tmp.rename(path)
    shutil.rmtree(old, ignore_errors=True)


def _recover(path: Path) -> None:
    """Undo a kill between the two renames in _save, and drop unfinished temp dirs."""
    old = path.with_name(path.name + ".old")
    if not path.exists() and old.exists():
        old.rename(path)
    shutil.rmtree(old, ignore_errors=True)
    shutil.rmtree(path.with_name(path.name + ".tmp"), ignore_errors=True)


def _train(args, algo_cfg, out_dir, best_dir, final_dir, latest_dir, state_file) -> None:

    for d in (best_dir, final_dir, latest_dir):
        _recover(d)
    start, best, best_k = 0, float("-inf"), float("-inf")
    best_k_dir = out_dir / f"best_it{args.best_until}" if args.best_until else None
    if best_k_dir is not None:
        _recover(best_k_dir)
    if latest_dir.exists() and state_file.exists():
        state = json.loads(state_file.read_text())
        start, best = state["iters_done"], state["best"]
        best_k = state.get("best_k", float("-inf"))
        algo = Algorithm.from_checkpoint(str(latest_dir))
        print(f"resumed from {latest_dir} at iteration {start} (best so far ${best / REWARD_SCALE:,.0f})", flush=True)
    else:
        algo = algo_cfg.build_algo()

    def save_latest(iters_done: int) -> None:
        _save(algo, latest_dir)
        state_file.write_text(json.dumps({"iters_done": iters_done, "best": best, "best_k": best_k}))

    # Per-iteration progress log (read by the dashboard Training Monitor).
    out_dir.mkdir(parents=True, exist_ok=True)
    progress_file = out_dir / "progress.csv"
    if not progress_file.exists() or start == 0:
        progress_file.write_text("iter,return_usd,best_usd,timestamp,seconds\n")
    else:   # resumed: drop rows logged after the checkpoint we resume from (they get re-run)
        rows = progress_file.read_text().splitlines()
        keep = rows[:1] + [r for r in rows[1:] if r and int(r.split(",")[0]) <= start]
        progress_file.write_text("\n".join(keep) + "\n")
    t_prev = time.time()

    for i in range(start, args.iters):
        result = algo.train()
        ret = result.get("env_runners", {}).get("episode_return_mean")
        now = time.time()
        steps = (result.get("num_env_steps_sampled_lifetime")
                 or result.get("env_runners", {}).get("num_env_steps_sampled_lifetime") or 0)
        stop = bool(args.max_steps) and steps >= args.max_steps    # async learners: fixed step budget
        if ret is None or ret != ret:   # no episode finished yet (env runners slow to start)
            with open(progress_file, "a", newline="") as pf:
                csv.writer(pf).writerow([i + 1, "", round(best / REWARD_SCALE, 1) if best > float("-inf") else "",
                                         int(now), round(now - t_prev, 1)])
            t_prev = now
            if args.algo in ("bc", "cql"):
                loss = result.get("learners", {}).get("default_policy", {}).get("total_loss")
                print(f"iter {i + 1:3d}  offline updates, loss {loss}", flush=True)
            else:
                print(f"iter {i + 1:3d}  no finished episodes yet", flush=True)
            if stop:
                break
            if (i + 1) % args.save_every == 0 and (i + 1) < args.iters:
                save_latest(i + 1)
            continue
        with open(progress_file, "a", newline="") as pf:
            csv.writer(pf).writerow([i + 1, round(ret / REWARD_SCALE, 1),
                                     round(max(best, ret) / REWARD_SCALE, 1),
                                     int(now), round(now - t_prev, 1)])
        t_prev = now
        marker = ""
        if ret > best:
            best = ret
            _save(algo, best_dir)
            marker = "  <- best (checkpointed)"
        if best_k_dir is not None and i + 1 <= args.best_until and ret > best_k:
            best_k = ret
            _save(algo, best_k_dir)
        if args.snapshot_every and (i + 1) % args.snapshot_every == 0:
            _save(algo, out_dir / "snap" / f"it{i + 1:03d}")
        print(f"iter {i + 1:3d}  episode_return_mean ${ret / REWARD_SCALE:,.0f}{marker}", flush=True)
        if stop:
            print(f"step budget reached: {steps:,} environment steps", flush=True)
            break
        if (i + 1) % args.save_every == 0 and (i + 1) < args.iters:
            save_latest(i + 1)

    _save(algo, final_dir)
    if args.algo in ("bc", "cql"):   # offline: no online returns to select by, so best = final (§16.7)
        _save(algo, best_dir)
    print(f"best checkpoint -> {best_dir}  (${best / REWARD_SCALE:,.0f})")
    print(f"final checkpoint -> {final_dir}")


if __name__ == "__main__":
    main()
