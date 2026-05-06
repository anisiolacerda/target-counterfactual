"""Minimal counterfactual predictors for the demo.

Three architectures with different inductive biases. They differ in how
they model the relation between past outcomes and future ones, which is
exactly the lever the hidden confounder gamma pulls — so their *rank
ordering* under either directional probe is gamma-dependent.

  * `ObservationalRegressor` — purely associational; learns
    Y_{t+1} = f(Y_t, A_t). Suffers under heavy hidden confounding.
  * `LatentVariableRegressor` — variational encoder over the history
    plus a treatment-conditional decoder; partially compensates for
    hidden confounding via a state code z.
  * `ActionOnlyRegressor` — uses only the action; the most robust
    architecture under extreme confounding (because it ignores Y_t,
    which is what drags the observational model into selection bias),
    but the worst at low gamma where Y_t is the dominant signal.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Mapping

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class TrainingConfig:
    epochs: int = 60
    batch_size: int = 128
    lr: float = 5e-3
    z_dim: int = 4
    kl_weight: float = 0.1


# ----------------------------------------------------------------------
# Model architectures
# ----------------------------------------------------------------------

class ToyCounterfactualPredictor(nn.Module):
    """Common interface: predict next state from (current state, action, history)."""

    def predict_step(self, y: torch.Tensor, a: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def encode_history(self, history_y: torch.Tensor, history_a: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError


class ObservationalRegressor(ToyCounterfactualPredictor):
    """Y_{t+1} = MLP(Y_t, A_t). No latent, no history beyond the last step."""

    name = "observational"

    def __init__(self, hidden: int = 32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, 1),
        )

    def encode_history(self, history_y, history_a):
        return torch.zeros(history_y.size(0), 1, device=history_y.device)

    def predict_step(self, y, a, h):
        x = torch.stack([y, a], dim=-1)
        return self.net(x).squeeze(-1)


class ActionOnlyRegressor(ToyCounterfactualPredictor):
    """Y_{t+1} = MLP(A_t) + per-item bias from history mean. Ignores Y_t."""

    name = "action_only"

    def __init__(self, hidden: int = 32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(1, hidden), nn.ReLU(),
            nn.Linear(hidden, 1),
        )
        self.history_proj = nn.Linear(2, 1)

    def encode_history(self, history_y, history_a):
        feats = torch.stack([history_y.mean(dim=1), history_a.mean(dim=1)], dim=-1)
        return self.history_proj(feats)

    def predict_step(self, y, a, h):
        return self.net(a.unsqueeze(-1)).squeeze(-1) + h.squeeze(-1)


class LatentVariableRegressor(ToyCounterfactualPredictor):
    """Variational encoder over the history + treatment-conditional decoder.

    Encoder q(z | history_y, history_a) -> N(mu, sigma).
    Decoder predicts Y_{t+1} from (Y_t, A_t, z). Trained with an ELBO
    on observed (Y_{t+1}; Y_t, A_t, history) tuples.
    """

    name = "latent_vae"

    def __init__(self, history_length: int, z_dim: int = 4, hidden: int = 32):
        super().__init__()
        self.z_dim = z_dim
        self.history_length = history_length
        flat = 2 * history_length + 1  # ys (history_length+1) + actions (history_length)? we use just T each
        # Encoder takes history_y[:, :T] and history_a[:, :T] -> 2T features
        self.encoder = nn.Sequential(
            nn.Linear(2 * history_length, hidden), nn.ReLU(),
            nn.Linear(hidden, 2 * z_dim),
        )
        self.decoder = nn.Sequential(
            nn.Linear(2 + z_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, 1),
        )

    def encode_posterior(self, history_y, history_a):
        # Use the first `history_length` entries of each.
        T = self.history_length
        feats = torch.cat([history_y[:, :T], history_a[:, :T]], dim=-1)
        out = self.encoder(feats)
        mu, logvar = torch.chunk(out, 2, dim=-1)
        return mu, logvar

    def encode_history(self, history_y, history_a):
        mu, logvar = self.encode_posterior(history_y, history_a)
        # At eval time we use the posterior mean (deterministic).
        return mu

    def predict_step(self, y, a, h):
        x = torch.cat([y.unsqueeze(-1), a.unsqueeze(-1), h], dim=-1)
        return self.decoder(x).squeeze(-1)


# ----------------------------------------------------------------------
# Training
# ----------------------------------------------------------------------

def _to_tensor(arr, device):
    return torch.as_tensor(arr, dtype=torch.float32, device=device)


def train_predictor(
    model: ToyCounterfactualPredictor,
    train_data: Mapping[str, np.ndarray],
    cfg: TrainingConfig | None = None,
    device: str = "cpu",
) -> ToyCounterfactualPredictor:
    """Train a predictor on observational (history, transition) tuples.

    The training target for each item is Y_{T} (the last observed state)
    given Y_{T-1}, A_{T-1}, and the history up to T-1. This mirrors the
    teacher-forcing regime used by sequential counterfactual planners.
    """
    cfg = cfg or TrainingConfig()
    model = model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)

    y = _to_tensor(train_data["history_state"], device)  # (n, T+1)
    a = _to_tensor(train_data["history_action"], device)  # (n, T)
    n, Tp1 = y.shape
    T = Tp1 - 1

    history_y = y[:, :T]
    history_a = a[:, :T]
    target_y = y[:, T]
    last_y = y[:, T - 1]
    last_a = a[:, T - 1]

    is_vae = isinstance(model, LatentVariableRegressor)

    for epoch in range(cfg.epochs):
        perm = torch.randperm(n, device=device)
        for i in range(0, n, cfg.batch_size):
            idx = perm[i : i + cfg.batch_size]
            hy = history_y[idx]
            ha = history_a[idx]
            ly = last_y[idx]
            la = last_a[idx]
            ty = target_y[idx]

            if is_vae:
                mu, logvar = model.encode_posterior(hy, ha)
                std = torch.exp(0.5 * logvar)
                z = mu + std * torch.randn_like(std)
                pred = model.predict_step(ly, la, z)
                recon = F.mse_loss(pred, ty)
                kl = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())
                loss = recon + cfg.kl_weight * kl
            else:
                h = model.encode_history(hy, ha)
                pred = model.predict_step(ly, la, h)
                loss = F.mse_loss(pred, ty)

            opt.zero_grad()
            loss.backward()
            opt.step()
    model.eval()
    return model


# ----------------------------------------------------------------------
# Counterfactual rollout
# ----------------------------------------------------------------------

@torch.no_grad()
def predict_counterfactuals(
    model: ToyCounterfactualPredictor,
    eval_data: Mapping[str, np.ndarray],
    treatment_high: float = 1.0,
    device: str = "cpu",
) -> Dict[str, np.ndarray]:
    """Roll out treated and control counterfactual trajectories.

    Returns a dict consumable by both directional probes.
    """
    y = _to_tensor(eval_data["history_state"], device)  # (n, T+1)
    a = _to_tensor(eval_data["history_action"], device)  # (n, T)
    T = int(eval_data["history_length"])
    tau = int(eval_data["tau"])
    history_y = y[:, :T]
    history_a = a[:, :T]
    h = model.encode_history(history_y, history_a)

    def _rollout(action_value: float) -> torch.Tensor:
        n = y.size(0)
        traj = torch.zeros(n, tau + 1, device=device)
        traj[:, 0] = y[:, T]
        action = torch.full((n,), action_value, device=device)
        for s in range(tau):
            traj[:, s + 1] = model.predict_step(traj[:, s], action, h)
        return traj

    treated = _rollout(treatment_high)
    control = _rollout(0.0)

    treatment_traj = np.full((y.size(0), tau), treatment_high, dtype=np.float32)
    cum_treatment_traj = np.cumsum(treatment_traj, axis=1)

    return {
        "state_trajectory": treated.cpu().numpy(),
        "treatment_trajectory": cum_treatment_traj,
        "predicted_treated": treated[:, -1].cpu().numpy(),
        "predicted_control": control[:, -1].cpu().numpy(),
        "oracle_treated": eval_data["oracle_treated"][:, -1],
        "oracle_control": eval_data["oracle_control"][:, -1],
    }
