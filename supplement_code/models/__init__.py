"""Toy counterfactual planners used by the cross-gamma audit demo.

We ship two minimal architectures that differ in how they model the
relation between observed treatments and outcomes. Their *rankings*
under each directional probe permute across gamma — which is the
phenomenon the audit is designed to expose.
"""

from .toy_vae import (
    ToyCounterfactualPredictor,
    ObservationalRegressor,
    LatentVariableRegressor,
    train_predictor,
    predict_counterfactuals,
)

__all__ = [
    "ToyCounterfactualPredictor",
    "ObservationalRegressor",
    "LatentVariableRegressor",
    "train_predictor",
    "predict_counterfactuals",
]
