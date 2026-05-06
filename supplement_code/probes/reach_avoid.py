"""Reach-avoid scoring functions.

Differentiable soft indicators and composite reach-avoid score J_RA for
ranking counterfactual intervention sequences.

Given a trajectory Y_{t:t+tau} and a cumulative treatment dosage trajectory
A_{t:t+tau-1}, the reach-avoid score is

    J_RA = log[ g_T(Y_{t+tau}) * prod_s g_S(Y_s) * prod_s g_C(A_s) ]

where g_T, g_S, g_C are soft (sigmoid) indicators of membership in the
target set T, the safety set S (state), and the safety set on cumulative
treatment, respectively. The verdict is `J_RA > log(0.5)` after clamping.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import torch

from .base import DirectionalProbe, Verdict


def soft_indicator_interval(y, lower, upper, kappa: float = 10.0):
    """Differentiable approximation to 1{y in [lower, upper]}.

    Uses sigmoid gates: sigma(kappa*(y - lower)) * sigma(kappa*(upper - y)).
    Works element-wise; returns same shape as y.
    """
    if isinstance(y, torch.Tensor):
        return torch.sigmoid(kappa * (y - lower)) * torch.sigmoid(kappa * (upper - y))
    else:
        def _sigmoid(x):
            return 1.0 / (1.0 + np.exp(-np.clip(x, -500, 500)))
        return _sigmoid(kappa * (y - lower)) * _sigmoid(kappa * (upper - y))


def soft_indicator_upper(y, upper, kappa: float = 10.0):
    """Differentiable approximation to 1{y <= upper}."""
    if isinstance(y, torch.Tensor):
        return torch.sigmoid(kappa * (upper - y))
    else:
        def _sigmoid(x):
            return 1.0 / (1.0 + np.exp(-np.clip(x, -500, 500)))
        return _sigmoid(kappa * (upper - y))


def compute_reach_avoid_score(
    state_trajectory,
    treatment_trajectory,
    target_upper: float,
    safety_state_upper: float,
    safety_treatment_upper: Optional[float] = None,
    kappa: float = 10.0,
):
    """Compute reach-avoid score J_RA for a batch of trajectories.

    Args:
        state_trajectory: shape (N, tau+1). State values from current step
            t to t+tau (inclusive).
        treatment_trajectory: shape (N, tau). Cumulative treatment dosage
            from t to t+tau-1. May be ignored if `safety_treatment_upper`
            is None.
        target_upper: upper bound for target set T at terminal step.
        safety_state_upper: upper bound for safety set S (state, all steps).
        safety_treatment_upper: upper bound for cumulative treatment safety.
            If None, treatment is unconstrained.
        kappa: sigmoid hardness parameter.

    Returns:
        ra_scores: shape (N,) — log J_RA per item.
        ra_details: dict with per-component soft indicator products.
    """
    terminal_state = state_trajectory[:, -1]
    g_target = soft_indicator_upper(terminal_state, target_upper, kappa)

    g_safety_state = soft_indicator_upper(state_trajectory, safety_state_upper, kappa)
    if isinstance(g_safety_state, np.ndarray):
        g_safety_state_prod = g_safety_state.prod(axis=1)
    else:
        g_safety_state_prod = g_safety_state.prod(dim=1)

    if safety_treatment_upper is not None and treatment_trajectory is not None:
        g_safety_t = soft_indicator_upper(
            treatment_trajectory, safety_treatment_upper, kappa
        )
        if isinstance(g_safety_t, np.ndarray):
            g_safety_t_prod = g_safety_t.prod(axis=1)
        else:
            g_safety_t_prod = g_safety_t.prod(dim=1)
    else:
        g_safety_t_prod = 1.0

    combined = g_target * g_safety_state_prod * g_safety_t_prod
    if isinstance(combined, np.ndarray):
        ra_scores = np.log(np.clip(combined, 1e-30, None))
    else:
        ra_scores = torch.log(torch.clamp(combined, min=1e-30))

    ra_details = {
        "g_target": g_target,
        "g_safety_state_prod": g_safety_state_prod,
        "g_safety_treatment_prod": g_safety_t_prod,
        "combined": combined,
    }
    return ra_scores, ra_details


class ReachAvoidProbe(DirectionalProbe):
    """Directional probe: reach-avoid feasibility verdict.

    Verdict is True iff J_RA > log(threshold). Default threshold of 0.5
    corresponds to "more likely than not feasible" under the soft
    indicators.
    """

    name = "reach_avoid"

    def __init__(
        self,
        target_upper: float,
        safety_state_upper: float,
        safety_treatment_upper: Optional[float] = None,
        kappa: float = 10.0,
        threshold: float = 0.5,
    ):
        self.target_upper = target_upper
        self.safety_state_upper = safety_state_upper
        self.safety_treatment_upper = safety_treatment_upper
        self.kappa = kappa
        self.log_threshold = float(np.log(threshold))

    def score(self, prediction):
        state = prediction["state_trajectory"]
        treatment = prediction.get("treatment_trajectory")
        scores, _ = compute_reach_avoid_score(
            state,
            treatment,
            self.target_upper,
            self.safety_state_upper,
            self.safety_treatment_upper,
            self.kappa,
        )
        return scores

    def verdict(self, score) -> Verdict:
        if isinstance(score, torch.Tensor):
            return (score > self.log_threshold).cpu().numpy().astype(bool)
        return np.asarray(score > self.log_threshold, dtype=bool)
