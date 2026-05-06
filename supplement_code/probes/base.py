"""Set-coarsening framework for directional probes.

Contribution 1 of the paper formalizes a `directional probe` as a
score-and-coarsen pipeline:

    score:     prediction  ->  R               (continuous, model-derived)
    verdict:   R           ->  {0,1}           (set membership / sign)
    coarsen:   verdicts    ->  ranking         (across candidates)

This abstraction unifies the reach-avoid feasibility probe and the
signed effect-size ratio probe as instances of one framework. The
verdict step is the *set coarsening*: many continuous trajectories map
to the same binary outcome, which is what makes the probe robust to
small variational errors in the underlying counterfactual model.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Iterable, List, Mapping

import numpy as np

Verdict = np.ndarray  # 1-d array of bool, one per candidate


class DirectionalProbe(ABC):
    """Abstract base class for binary-valued directional probes.

    Concrete probes implement `score` (model prediction -> real-valued
    statistic) and `verdict` (statistic -> bool). The default coarsening
    operator counts the fraction of items with a positive verdict, which
    induces a ranking when applied to several candidate models.
    """

    name: str = "abstract"

    @abstractmethod
    def score(self, prediction: Mapping):
        """Map a model prediction to a real-valued probe statistic.

        `prediction` is a dict-like with whatever keys the concrete probe
        needs (e.g. `state_trajectory`, `treated_outcome`, `control_outcome`).
        Returns a tensor or array of shape (N,).
        """

    @abstractmethod
    def verdict(self, score) -> Verdict:
        """Coarsen a score array to a per-item boolean verdict."""

    def evaluate(self, prediction: Mapping) -> Verdict:
        return self.verdict(self.score(prediction))

    def positive_rate(self, prediction: Mapping) -> float:
        """Fraction of items with a positive verdict (the coarsening)."""
        v = self.evaluate(prediction)
        return float(np.mean(v))


def rank_models(
    probe: DirectionalProbe, predictions_by_model: Mapping[str, Mapping]
) -> List[str]:
    """Rank model names by the probe's positive rate, descending."""
    rates = {m: probe.positive_rate(p) for m, p in predictions_by_model.items()}
    return sorted(rates, key=lambda m: rates[m], reverse=True)


def ranking_to_positions(ranking: Iterable[str]) -> dict:
    """Convert a ranking (best -> worst) to {name: position} (1-indexed)."""
    return {name: i + 1 for i, name in enumerate(ranking)}
