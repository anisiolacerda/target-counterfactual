"""Cross-gamma audit utilities.

Provides the audit driver that the paper's experiments use to surface
ranking permutations across confounding levels, plus a numerical
Rosenbaum-style sensitivity bound on directional verdicts.
"""

from .cross_gamma import AuditResult, run_cross_gamma_audit, ranking_permutation_score
from .sensitivity import rosenbaum_gamma_bound, verdict_p_value

__all__ = [
    "AuditResult",
    "run_cross_gamma_audit",
    "ranking_permutation_score",
    "rosenbaum_gamma_bound",
    "verdict_p_value",
]
