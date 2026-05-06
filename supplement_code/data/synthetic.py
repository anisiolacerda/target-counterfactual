"""Synthetic confounded sequential treatment simulator.

A linear-Gaussian state-space model designed to expose how a single
hidden-confounder strength parameter `gamma` shifts the rank ordering
of counterfactual planners.

Dynamics (per item, t = 0, ..., T-1):
    U      ~ Normal(0, 1)                       # hidden confounder
    A_t    = clip(beta_a * Y_t + gamma * U + eps_a, 0, 1)
    Y_{t+1} = alpha * Y_t - delta * A_t + gamma * U + eps_y

The training set records (Y, A) but *not* U. At evaluation time we
roll out two counterfactual trajectories per item:

    treated:  A_t ≡ a_high
    control:  A_t ≡ 0

and we expose both the observed-action trajectory and the two
counterfactual rollouts, plus the oracle (true) terminal contrast.
This is enough to exercise both directional probes.

Larger gamma => stronger hidden confounding => larger gap between the
biased "predict A from Y" model and the true causal effect.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import numpy as np


@dataclass
class SyntheticConfoundedSim:
    horizon: int = 8                # T (history) + tau (rollout)
    history_length: int = 4         # observed history T
    alpha: float = 0.92             # autoregressive coefficient on Y
    delta: float = 0.6              # treatment effect (positive = lowers Y)
    beta_a: float = 0.5             # outcome -> treatment feedback (selection bias)
    treatment_high: float = 1.0     # value for the "treated" rollout
    sigma_y: float = 0.2            # outcome noise
    sigma_a: float = 0.1            # treatment noise

    def rollout(self, n: int, gamma: float, rng: np.random.Generator) -> Dict[str, np.ndarray]:
        T = self.history_length
        tau = self.horizon - T
        u = rng.standard_normal(n)

        y = np.zeros((n, T + 1), dtype=np.float64)
        a = np.zeros((n, T), dtype=np.float64)
        y[:, 0] = 1.5 + 0.5 * u + self.sigma_y * rng.standard_normal(n)
        for t in range(T):
            eps_a = self.sigma_a * rng.standard_normal(n)
            a[:, t] = np.clip(
                self.beta_a * y[:, t] + gamma * u + eps_a,
                0.0,
                1.0,
            )
            eps_y = self.sigma_y * rng.standard_normal(n)
            y[:, t + 1] = self.alpha * y[:, t] - self.delta * a[:, t] + gamma * u + eps_y

        # Oracle counterfactual rollouts beyond the history (using the
        # same hidden confounder draws so the contrast is item-specific).
        def _oracle(action_value: float) -> np.ndarray:
            yc = np.zeros((n, tau + 1), dtype=np.float64)
            yc[:, 0] = y[:, T]
            for s in range(tau):
                eps_y = self.sigma_y * rng.standard_normal(n)
                yc[:, s + 1] = (
                    self.alpha * yc[:, s]
                    - self.delta * action_value
                    + gamma * u
                    + eps_y
                )
            return yc

        oracle_treated = _oracle(self.treatment_high)
        oracle_control = _oracle(0.0)

        return {
            "history_state": y[:, : T + 1],   # (n, T+1)
            "history_action": a,              # (n, T)
            "oracle_treated": oracle_treated,    # (n, tau+1)
            "oracle_control": oracle_control,    # (n, tau+1)
            "horizon": np.int64(self.horizon),
            "history_length": np.int64(T),
            "tau": np.int64(tau),
            "gamma": np.float64(gamma),
        }


def generate_dataset(
    n_train: int,
    n_eval: int,
    gamma: float,
    seed: int,
    sim: SyntheticConfoundedSim | None = None,
) -> Dict[str, Dict[str, np.ndarray]]:
    """Generate train + eval splits at a given gamma."""
    sim = sim or SyntheticConfoundedSim()
    rng_train = np.random.default_rng(seed)
    rng_eval = np.random.default_rng(seed + 7919)
    return {
        "train": sim.rollout(n_train, gamma, rng_train),
        "eval": sim.rollout(n_eval, gamma, rng_eval),
        "sim": sim,
    }
