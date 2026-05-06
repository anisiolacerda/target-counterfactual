"""Directional probes for counterfactual planning.

This package implements two binary-valued directional probes under a
common set-coarsening abstraction:

  * `reach_avoid` — reach-avoid feasibility verdict (J_RA score)
  * `signed_effect` — signed effect-size ratio (sign-correctness verdict)

Both probes coarsen continuous model predictions into discrete verdicts
that are robust to variational approximation error (Theorem on verdict
preservation in the paper) and admit a Rosenbaum-style sensitivity bound
under sequential hidden confounding.
"""

from .base import DirectionalProbe, Verdict
from .reach_avoid import (
    compute_reach_avoid_score,
    soft_indicator_interval,
    soft_indicator_upper,
    ReachAvoidProbe,
)
from .signed_effect import SignedEffectProbe, compute_signed_effect

__all__ = [
    "DirectionalProbe",
    "Verdict",
    "ReachAvoidProbe",
    "SignedEffectProbe",
    "compute_reach_avoid_score",
    "compute_signed_effect",
    "soft_indicator_interval",
    "soft_indicator_upper",
]
