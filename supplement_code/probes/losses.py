"""Training-time loss components for counterfactual planners.

These losses are model-agnostic helpers used during training of the
underlying counterfactual predictor. They are *not* part of the probe
itself — included here as a reference for how the disentanglement
regularizer described in the paper is implemented in practice.

  * `compute_disentanglement_loss` — KL between posteriors under the
    observed action and a permuted (counterfactual) action; encourages
    the latent code to capture state rather than treatment.
  * `compute_weighted_reg_loss` — weighted sum of terminal and
    intermediate reconstruction losses.
"""

from __future__ import annotations

from typing import Callable, List, Optional, Tuple

import torch


def kl_divergence_diag_gaussian(
    q_mu: torch.Tensor,
    q_logvar: torch.Tensor,
    p_mu: torch.Tensor,
    p_logvar: torch.Tensor,
) -> torch.Tensor:
    """KL(q || p) for diagonal Gaussians, summed over last dim."""
    return 0.5 * torch.sum(
        p_logvar
        - q_logvar
        - 1
        + (q_logvar.exp() + (q_mu - p_mu).pow(2)) / p_logvar.exp()
    )


def compute_disentanglement_loss(
    posterior_fn: Callable[[torch.Tensor, torch.Tensor], Tuple[torch.Tensor, torch.Tensor]],
    latent_input: torch.Tensor,
    action_observed: torch.Tensor,
    action_alternative: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute the disentanglement KL at one timestep.

    Args:
        posterior_fn: Callable mapping (latent_input, action) to
            (q_mu, q_logvar). Must be deterministic given inputs.
        latent_input: Conditioning state for the posterior, shape
            (batch, latent_dim).
        action_observed: Observed action encoding, shape (batch, dim).
        action_alternative: Action encoding under a counterfactual
            (e.g. randomly permuted across the batch). If None, a random
            within-batch permutation of `action_observed` is used.

    Returns:
        disent_loss: Scalar KL divergence between observed and
            alternative posteriors.
        q_mu, q_logvar: Posterior under the observed action (so callers
            can keep using it for the main loss path without recomputing).
    """
    q_mu, q_logvar = posterior_fn(latent_input, action_observed)

    if action_alternative is None:
        perm = torch.randperm(action_observed.size(0), device=action_observed.device)
        action_alternative = action_observed[perm]

    q_mu_alt, q_logvar_alt = posterior_fn(latent_input, action_alternative)
    disent_loss = kl_divergence_diag_gaussian(q_mu, q_logvar, q_mu_alt, q_logvar_alt)
    return disent_loss, q_mu, q_logvar


def compute_weighted_reg_loss(
    reg_losses: List[torch.Tensor],
    lambda_terminal: float = 1.0,
    lambda_intermediate: float = 0.0,
) -> torch.Tensor:
    """Weighted sum of per-step reconstruction losses.

    Args:
        reg_losses: List of scalar tensors, one per timestep. The last
            entry is the terminal step.
        lambda_terminal: Weight on the terminal step.
        lambda_intermediate: Weight on the mean of intermediate steps.

    Returns:
        Scalar weighted loss.
    """
    terminal_loss = reg_losses[-1]
    if len(reg_losses) > 1 and lambda_intermediate > 0:
        intermediate_loss = torch.stack(reg_losses[:-1]).mean()
        return lambda_terminal * terminal_loss + lambda_intermediate * intermediate_loss
    return lambda_terminal * terminal_loss
