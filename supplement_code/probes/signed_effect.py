"""Signed effect-size ratio probe.

For each item we observe (or predict) two terminal outcomes:

    Y_treated   under a positive treatment sequence
    Y_control   under a null treatment sequence (e.g. zero-dose)

The probe's continuous statistic is the *signed* contrast:

    rho_signed = sign(predicted_contrast) * |contrast|

The verdict is True iff the predicted contrast has the same sign as the
oracle contrast — i.e. the model gets the *direction* of the treatment
effect right. Coarsening to sign drops magnitude information, which is
what makes the verdict insensitive to variational error in absolute
outcome levels.

This is the second canonical instance of the set-coarsening framework
(Contribution 1 of the paper) and the basis of the per-item
"wrong-sign fraction" reported in the cross-gamma audit.
"""

from __future__ import annotations

from typing import Mapping

import numpy as np
import torch

from .base import DirectionalProbe, Verdict


def _to_numpy(x):
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def compute_signed_effect(
    predicted_treated,
    predicted_control,
    oracle_treated,
    oracle_control,
):
    """Compute per-item signed contrasts and a verdict array.

    Args:
        predicted_treated, predicted_control: shape (N,). Model-predicted
            terminal outcomes under treated and control regimes.
        oracle_treated, oracle_control: shape (N,). Ground-truth
            counterfactual terminal outcomes (from the simulator).

    Returns:
        details: dict with `predicted_contrast`, `oracle_contrast`,
            `correct_sign` (per-item bool), `wrong_sign_fraction`
            (scalar in [0, 1]).
    """
    pt = _to_numpy(predicted_treated)
    pc = _to_numpy(predicted_control)
    ot = _to_numpy(oracle_treated)
    oc = _to_numpy(oracle_control)

    pred_contrast = pt - pc
    oracle_contrast = ot - oc

    # An item with zero oracle effect is excluded from the verdict (it
    # has no ground-truth sign). We mark it as `correct_sign=True` to
    # avoid penalizing the model for noise in flat regimes.
    nonzero = np.abs(oracle_contrast) > 1e-8
    correct_sign = np.ones_like(pred_contrast, dtype=bool)
    correct_sign[nonzero] = np.sign(pred_contrast[nonzero]) == np.sign(
        oracle_contrast[nonzero]
    )

    wrong = ~correct_sign
    return {
        "predicted_contrast": pred_contrast,
        "oracle_contrast": oracle_contrast,
        "correct_sign": correct_sign,
        "wrong_sign_fraction": float(np.mean(wrong)),
    }


class SignedEffectProbe(DirectionalProbe):
    """Directional probe: predicted treatment effect has correct sign.

    Verdict is True iff the model's predicted contrast points in the
    same direction as the oracle contrast for that item.
    """

    name = "signed_effect"

    def score(self, prediction: Mapping):
        return compute_signed_effect(
            prediction["predicted_treated"],
            prediction["predicted_control"],
            prediction["oracle_treated"],
            prediction["oracle_control"],
        )

    def verdict(self, score) -> Verdict:
        # `score` here is the dict returned by `compute_signed_effect`.
        return np.asarray(score["correct_sign"], dtype=bool)

    def positive_rate(self, prediction: Mapping) -> float:
        details = self.score(prediction)
        return 1.0 - details["wrong_sign_fraction"]
