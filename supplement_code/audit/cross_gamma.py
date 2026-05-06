"""Cross-gamma audit driver.

The audit fits the same family of counterfactual planners on data
generated at multiple confounding levels (gamma in {1, 2, 3, 4} by
default), evaluates them with one or more directional probes, and
reports how the architecture *ranking* changes across gamma.

Contribution 3 of the paper: rankings *permute* across gamma, so any
single-gamma benchmark is misleading. The audit is the procedure that
exposes this.

The driver is deliberately model-agnostic: callers pass in a model
factory and a data factory, both keyed by gamma and seed. We wire up
the loop, evaluate the probes, and return a structured `AuditResult`.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from itertools import combinations
from pathlib import Path
from typing import Callable, Dict, List, Mapping, Sequence

import numpy as np

from probes.base import DirectionalProbe, ranking_to_positions

ModelFactory = Callable[[int, int], object]  # (gamma, seed) -> trained model
DataFactory = Callable[[int, int], object]   # (gamma, seed) -> evaluation data
PredictFn = Callable[[object, object], Mapping]  # (model, data) -> prediction dict


@dataclass
class AuditResult:
    """Structured output of one cross-gamma audit run.

    `positive_rates[probe_name][gamma][model_name]` is a list (across
    seeds) of the probe's positive rate. `rankings[probe_name][gamma]`
    is the seed-averaged ranking, best to worst.
    """

    gammas: List[int]
    seeds: List[int]
    model_names: List[str]
    probe_names: List[str]
    positive_rates: Dict[str, Dict[int, Dict[str, List[float]]]] = field(default_factory=dict)
    rankings: Dict[str, Dict[int, List[str]]] = field(default_factory=dict)
    permutation_scores: Dict[str, float] = field(default_factory=dict)

    def to_json(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(asdict(self), indent=2, default=str))


def _seed_averaged_ranking(
    rates_by_seed: Dict[str, List[float]],
) -> List[str]:
    means = {m: float(np.mean(r)) for m, r in rates_by_seed.items()}
    return sorted(means, key=lambda m: means[m], reverse=True)


def ranking_permutation_score(rankings_by_gamma: Mapping[int, Sequence[str]]) -> float:
    """Average pairwise Kendall-tau *distance* between gamma-specific rankings.

    Returns a value in [0, 1] where 0 = all rankings identical and 1 =
    every pair is a full reversal. This is the headline statistic used
    in the paper to argue rankings are not stable across gamma.
    """
    gammas = list(rankings_by_gamma.keys())
    if len(gammas) < 2:
        return 0.0
    distances = []
    for g1, g2 in combinations(gammas, 2):
        r1 = list(rankings_by_gamma[g1])
        r2 = list(rankings_by_gamma[g2])
        common = [m for m in r1 if m in r2]
        if len(common) < 2:
            continue
        p1 = {m: i for i, m in enumerate(r1) if m in common}
        p2 = {m: i for i, m in enumerate(r2) if m in common}
        n = len(common)
        denom = n * (n - 1) / 2
        discordant = 0
        for a, b in combinations(common, 2):
            if (p1[a] - p1[b]) * (p2[a] - p2[b]) < 0:
                discordant += 1
        distances.append(discordant / denom)
    return float(np.mean(distances)) if distances else 0.0


def run_cross_gamma_audit(
    model_factories: Mapping[str, ModelFactory],
    data_factory: DataFactory,
    predict_fn: PredictFn,
    probes: Sequence[DirectionalProbe],
    gammas: Sequence[int] = (1, 2, 3, 4),
    seeds: Sequence[int] = (0, 1, 2),
    verbose: bool = True,
) -> AuditResult:
    """Run the cross-gamma audit and return a structured result.

    Args:
        model_factories: dict of `model_name -> (gamma, seed) -> model`.
            The factory is responsible for any training needed.
        data_factory: `(gamma, seed) -> evaluation data`. Called once
            per (gamma, seed) and shared across models.
        predict_fn: callable that produces the dict consumed by the
            probes (with keys like `state_trajectory`, etc.) given a
            model and a batch of evaluation data.
        probes: one or more `DirectionalProbe` instances.
        gammas: confounding levels to sweep.
        seeds: random seeds per cell.

    Returns:
        AuditResult with per-cell positive rates, seed-averaged
        rankings per (gamma, probe), and permutation scores per probe.
    """
    model_names = list(model_factories.keys())
    probe_names = [p.name for p in probes]

    positive_rates: Dict[str, Dict[int, Dict[str, List[float]]]] = {
        pn: {int(g): {mn: [] for mn in model_names} for g in gammas}
        for pn in probe_names
    }

    for gamma in gammas:
        for seed in seeds:
            data = data_factory(int(gamma), int(seed))
            for mn, factory in model_factories.items():
                if verbose:
                    print(f"[audit] gamma={gamma} seed={seed} model={mn}")
                model = factory(int(gamma), int(seed))
                prediction = predict_fn(model, data)
                for probe in probes:
                    rate = probe.positive_rate(prediction)
                    positive_rates[probe.name][int(gamma)][mn].append(float(rate))

    rankings: Dict[str, Dict[int, List[str]]] = {}
    permutation_scores: Dict[str, float] = {}
    for probe in probes:
        rankings[probe.name] = {
            int(g): _seed_averaged_ranking(positive_rates[probe.name][int(g)])
            for g in gammas
        }
        permutation_scores[probe.name] = ranking_permutation_score(
            rankings[probe.name]
        )

    result = AuditResult(
        gammas=[int(g) for g in gammas],
        seeds=[int(s) for s in seeds],
        model_names=model_names,
        probe_names=probe_names,
        positive_rates=positive_rates,
        rankings=rankings,
        permutation_scores=permutation_scores,
    )

    if verbose:
        print("\n=== Cross-gamma audit summary ===")
        for pn, score in permutation_scores.items():
            print(f"probe={pn}  permutation_score={score:.3f}")
        for pn, by_gamma in rankings.items():
            print(f"\nprobe={pn} rankings:")
            for g, r in by_gamma.items():
                positions = ranking_to_positions(r)
                print(f"  gamma={g}: " + ", ".join(f"{m}={p}" for m, p in positions.items()))

    return result
