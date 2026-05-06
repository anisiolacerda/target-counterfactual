"""Rosenbaum-style sensitivity bound for directional verdicts.

The paper proves a bounded-confounding sensitivity result (Theorem
"sensitivity") for binary-valued probes: under sequential hidden
confounding bounded by an odds-ratio Gamma >= 1, the probability that
the verdict flips is bounded by an explicit function of Gamma and the
verdict's marginal positive rate.

This module implements the *numerical* counterpart used in practice:

  * `verdict_p_value(verdicts, gamma)` — upper-bound p-value for the
    sharp null "verdict is uninformative" under sensitivity Gamma.
  * `rosenbaum_gamma_bound(verdicts, alpha)` — largest Gamma at which
    the verdict is still significant at level `alpha`.

Both routines treat the per-item verdicts as paired Bernoulli draws and
follow the standard Rosenbaum bound for matched pairs.
"""

from __future__ import annotations

from typing import Iterable

import numpy as np


def _binom_sf(k: int, n: int, p: float) -> float:
    """Survival function P(X >= k) for Binomial(n, p) without scipy."""
    if k <= 0:
        return 1.0
    if k > n:
        return 0.0
    # Cumulate from k upwards; n is small in practice.
    log_pmf = np.zeros(n + 1)
    log_p = np.log(max(p, 1e-300))
    log_q = np.log(max(1.0 - p, 1e-300))
    log_choose = 0.0
    log_pmf[0] = n * log_q
    for i in range(1, n + 1):
        log_choose += np.log((n - i + 1) / i)
        log_pmf[i] = log_choose + i * log_p + (n - i) * log_q
    pmf = np.exp(log_pmf - log_pmf.max())
    pmf /= pmf.sum()
    return float(pmf[k:].sum())


def verdict_p_value(verdicts: Iterable[bool], gamma: float = 1.0) -> float:
    """Upper-bound p-value for directional verdicts under sensitivity Gamma.

    Treats each verdict as a paired Bernoulli outcome with p = Gamma /
    (1 + Gamma) under the worst-case confounder. Returns the survival
    function of the binomial at the observed positive count.

    Args:
        verdicts: 1-d iterable of booleans, one per item.
        gamma: sensitivity parameter (>= 1). Gamma=1 is the
            no-confounding baseline.

    Returns:
        p-value upper bound in [0, 1].
    """
    v = np.asarray(list(verdicts), dtype=bool)
    n = int(v.size)
    k = int(v.sum())
    if n == 0:
        return 1.0
    p = gamma / (1.0 + gamma)
    return _binom_sf(k, n, p)


def rosenbaum_gamma_bound(
    verdicts: Iterable[bool],
    alpha: float = 0.05,
    gamma_max: float = 20.0,
    tol: float = 1e-3,
) -> float:
    """Largest Gamma at which the verdict remains significant at level `alpha`.

    Bisects the worst-case p-value as a function of Gamma. Returns 1.0
    if the verdict is not significant at Gamma=1, and `gamma_max` if
    the verdict survives all the way out to the search bound.
    """
    v = list(verdicts)
    if verdict_p_value(v, gamma=1.0) > alpha:
        return 1.0
    lo, hi = 1.0, float(gamma_max)
    if verdict_p_value(v, gamma=hi) <= alpha:
        return hi
    while hi - lo > tol:
        mid = 0.5 * (lo + hi)
        if verdict_p_value(v, gamma=mid) <= alpha:
            lo = mid
        else:
            hi = mid
    return lo
