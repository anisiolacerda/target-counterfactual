"""End-to-end synthetic cross-gamma audit.

Trains three toy counterfactual planners across gamma in {1, 2, 3, 4}
and three seeds each, applies the reach-avoid and signed-effect
probes, and prints + saves a structured AuditResult that exposes the
ranking permutation across confounding levels.

Run from the supplement_code/ root:

    python -m demo.run_synthetic_audit

Outputs `audit_results.json` next to this script.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from audit.cross_gamma import run_cross_gamma_audit
from audit.sensitivity import rosenbaum_gamma_bound
from data.synthetic import SyntheticConfoundedSim, generate_dataset
from models.toy_vae import (
    ActionOnlyRegressor,
    LatentVariableRegressor,
    ObservationalRegressor,
    TrainingConfig,
    predict_counterfactuals,
    train_predictor,
)
from probes.reach_avoid import ReachAvoidProbe
from probes.signed_effect import SignedEffectProbe


def _load_config(config_path: Path) -> dict:
    return yaml.safe_load(config_path.read_text())


def _set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


def build_demo(config_path: Path):
    cfg = _load_config(config_path)
    ra_cfg = cfg["reach_avoid"]

    sim = SyntheticConfoundedSim(
        horizon=8,
        history_length=4,
        alpha=0.92,
        delta=0.6,
        beta_a=0.5,
        treatment_high=1.0,
        sigma_y=0.2,
        sigma_a=0.1,
    )

    # Per-gamma data factory; cached so all models in a (gamma, seed)
    # cell evaluate against the same eval set.
    cache = {}

    def data_factory(gamma: int, seed: int):
        key = (gamma, seed)
        if key not in cache:
            cache[key] = generate_dataset(
                n_train=2000,
                n_eval=400,
                gamma=float(gamma),
                seed=seed,
                sim=sim,
            )
        return cache[key]

    train_cfg = TrainingConfig(epochs=40, batch_size=128, lr=5e-3)

    def make_factory(model_cls):
        def factory(gamma: int, seed: int):
            _set_seed(seed)
            data = data_factory(gamma, seed)
            if model_cls is LatentVariableRegressor:
                model = LatentVariableRegressor(history_length=sim.history_length)
            else:
                model = model_cls()
            return train_predictor(model, data["train"], cfg=train_cfg)
        return factory

    model_factories = {
        ObservationalRegressor.name: make_factory(ObservationalRegressor),
        LatentVariableRegressor.name: make_factory(LatentVariableRegressor),
        ActionOnlyRegressor.name: make_factory(ActionOnlyRegressor),
    }

    def predict_fn(model, data):
        return predict_counterfactuals(model, data["eval"])

    probes = [
        ReachAvoidProbe(
            target_upper=ra_cfg["target_upper"],
            safety_state_upper=ra_cfg["safety_state_upper"],
            safety_treatment_upper=ra_cfg["safety_treatment_upper"],
            kappa=ra_cfg["kappa"],
            threshold=ra_cfg["threshold"],
        ),
        SignedEffectProbe(),
    ]

    return model_factories, data_factory, predict_fn, probes


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        type=Path,
        default=ROOT / "configs" / "reach_avoid.yaml",
    )
    parser.add_argument("--gammas", type=int, nargs="+", default=[1, 2, 3, 4])
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--output", type=Path, default=ROOT / "audit_results.json")
    args = parser.parse_args()

    model_factories, data_factory, predict_fn, probes = build_demo(args.config)

    result = run_cross_gamma_audit(
        model_factories=model_factories,
        data_factory=data_factory,
        predict_fn=predict_fn,
        probes=probes,
        gammas=args.gammas,
        seeds=args.seeds,
        verbose=True,
    )
    result.to_json(args.output)
    print(f"\nAudit result written to {args.output}")

    # Per-gamma sensitivity bounds (per probe) on the *best* model's verdicts.
    print("\n=== Rosenbaum sensitivity bounds (best model per gamma) ===")
    for probe in probes:
        for gamma in args.gammas:
            ranking = result.rankings[probe.name][int(gamma)]
            best = ranking[0]
            data = data_factory(int(gamma), args.seeds[0])
            model = model_factories[best](int(gamma), args.seeds[0])
            prediction = predict_fn(model, data)
            verdicts = probe.evaluate(prediction)
            gamma_bound = rosenbaum_gamma_bound(verdicts)
            print(
                f"probe={probe.name}  gamma={gamma}  best={best}  "
                f"verdict_rate={verdicts.mean():.3f}  "
                f"sensitivity_Gamma<= {gamma_bound:.2f}"
            )


if __name__ == "__main__":
    main()
