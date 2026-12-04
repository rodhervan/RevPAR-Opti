"""PPO with a tanh-squashed Gaussian policy (pre-registration §29, advisor item R4).

The default PPO policy is a diagonal Gaussian whose samples the environment clips to [-1, 1]; every sample beyond a
bound becomes the same price. Here the Gaussian sample is squashed by tanh, so every action is inside the bounds and
the log-likelihood used by the gradient is that of the action actually posted (change of variables).

RLlib's TorchSquashedGaussian (used by SAC) leaves entropy and KL undefined, and PPO needs both:
  - KL between two squashed Gaussians with the same bijection equals the KL of the underlying Gaussians (exact);
  - entropy is estimated by -log p of one reparameterised sample (unbiased; as in Stable-Baselines3).
Greedy action at evaluation: tanh(mean), as for SAC (revpar.market.benchmark.MarketRLPolicy).
"""

from __future__ import annotations

import torch
from ray.rllib.algorithms.ppo.torch.default_ppo_torch_rl_module import DefaultPPOTorchRLModule
from ray.rllib.core.distribution.torch.torch_distribution import TorchSquashedGaussian


class TorchSquashedGaussianPPO(TorchSquashedGaussian):
    def entropy(self) -> torch.Tensor:
        return -self.logp(self.rsample())

    def kl(self, other: "TorchSquashedGaussianPPO") -> torch.Tensor:
        return torch.distributions.kl.kl_divergence(self._dist, other._dist).sum(-1)


class SquashedPPOTorchRLModule(DefaultPPOTorchRLModule):
    def get_train_action_dist_cls(self):
        return TorchSquashedGaussianPPO

    def get_exploration_action_dist_cls(self):
        return TorchSquashedGaussianPPO

    def get_inference_action_dist_cls(self):
        return TorchSquashedGaussianPPO
