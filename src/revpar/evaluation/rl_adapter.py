"""Adapter exposing an RLlib checkpoint as a Step C policy.

Lazy-imports ray/torch so the rest of the evaluation stack runs without the
RL stack installed (RL training lives in WSL — see scripts/train_calibrated.py).

Uses the CORRECT greedy-action extraction (`action_dist_inputs[:action_dim]`
= the Gaussian mean for PPO), fixing the legacy rl_evaluate.py bug where the
full [mean, log_std] vector was passed as the action.
"""

from __future__ import annotations

import numpy as np


class RLGreedyPolicy:
    """Greedy (deterministic) policy from an RLlib new-API checkpoint."""

    def __init__(self, checkpoint_path: str):
        from pathlib import Path  # noqa: PLC0415

        import torch  # noqa: PLC0415 - lazy
        from ray.rllib.core.rl_module import RLModule  # noqa: PLC0415

        root = Path(checkpoint_path).resolve()
        # Accept either an RLModule checkpoint directly or a full Algorithm
        # checkpoint (module nested under learner_group/.../default_policy).
        nested = root / "learner_group" / "learner" / "rl_module" / "default_policy"
        module_path = nested if nested.is_dir() else root

        self._torch = torch
        self.module = RLModule.from_checkpoint(str(module_path))

    def reset(self, obs, info):  # noqa: ARG002 - uniform policy interface
        pass

    def act(self, env, obs, info) -> float:  # noqa: ARG002
        torch = self._torch
        batch = {"obs": torch.from_numpy(np.asarray(obs)[None].astype(np.float32))}
        with torch.no_grad():
            out = self.module.forward_inference(batch)
        dist_inputs = out["action_dist_inputs"][0].cpu().numpy()

        if hasattr(env.action_space, "n"):  # discrete: argmax over logits
            idx = int(np.argmax(dist_inputs))
            return float(env.price_grid[idx])

        action_dim = env.action_space.shape[0]
        mean = dist_inputs[:action_dim]  # NOT the full [mean, log_std] vector
        a = float(np.clip(mean[0], -1.0, 1.0))
        return env.min_price + 0.5 * (a + 1.0) * (env.max_price - env.min_price)
