"""Tests for the directional probe primitives."""

import numpy as np
import torch

from probes.reach_avoid import (
    compute_reach_avoid_score,
    soft_indicator_interval,
    soft_indicator_upper,
    ReachAvoidProbe,
)
from probes.signed_effect import SignedEffectProbe, compute_signed_effect


# ----------------------------------------------------------------------
# Soft indicators
# ----------------------------------------------------------------------

class TestSoftIndicatorUpper:
    def test_numpy_well_below_upper(self):
        y = np.array([1.0, 2.0, 3.0])
        result = soft_indicator_upper(y, upper=10.0, kappa=10.0)
        np.testing.assert_allclose(result, np.ones(3), atol=1e-6)

    def test_numpy_well_above_upper(self):
        y = np.array([20.0, 30.0])
        result = soft_indicator_upper(y, upper=10.0, kappa=10.0)
        np.testing.assert_allclose(result, np.zeros(2), atol=1e-6)

    def test_numpy_at_boundary(self):
        y = np.array([5.0])
        result = soft_indicator_upper(y, upper=5.0, kappa=10.0)
        np.testing.assert_allclose(result, np.array([0.5]), atol=1e-6)

    def test_torch_at_boundary(self):
        y = torch.tensor([5.0])
        result = soft_indicator_upper(y, upper=5.0, kappa=10.0)
        assert torch.allclose(result, torch.tensor([0.5]), atol=1e-6)

    def test_high_kappa_sharpens(self):
        y = np.array([4.9, 5.1])
        soft = soft_indicator_upper(y, upper=5.0, kappa=10.0)
        sharp = soft_indicator_upper(y, upper=5.0, kappa=100.0)
        assert sharp[0] > soft[0]
        assert sharp[1] < soft[1]

    def test_torch_gradient_flows(self):
        y = torch.tensor([5.0], requires_grad=True)
        soft_indicator_upper(y, upper=5.0, kappa=10.0).backward()
        assert y.grad is not None and y.grad.item() != 0


class TestSoftIndicatorInterval:
    def test_inside_interval(self):
        y = np.array([5.0])
        result = soft_indicator_interval(y, lower=0.0, upper=10.0, kappa=10.0)
        np.testing.assert_allclose(result, np.array([1.0]), atol=1e-3)

    def test_outside_below(self):
        y = np.array([-5.0])
        np.testing.assert_allclose(
            soft_indicator_interval(y, lower=0.0, upper=10.0, kappa=10.0),
            np.array([0.0]),
            atol=1e-6,
        )

    def test_outside_above(self):
        y = np.array([20.0])
        np.testing.assert_allclose(
            soft_indicator_interval(y, lower=0.0, upper=10.0, kappa=10.0),
            np.array([0.0]),
            atol=1e-6,
        )


# ----------------------------------------------------------------------
# Reach-avoid composite score
# ----------------------------------------------------------------------

class TestReachAvoidScore:
    def test_all_safe_and_on_target(self):
        N, tau = 3, 4
        cv = np.ones((N, tau + 1)) * 1.0
        cd = np.ones((N, tau)) * 0.5
        scores, _ = compute_reach_avoid_score(
            cv, cd, target_upper=5.0, safety_state_upper=10.0,
            safety_treatment_upper=3.0, kappa=10.0,
        )
        assert scores.shape == (N,)
        np.testing.assert_allclose(scores, np.zeros(N), atol=0.1)

    def test_all_unsafe(self):
        N, tau = 2, 3
        cv = np.ones((N, tau + 1)) * 50.0
        cd = np.ones((N, tau)) * 0.5
        scores, _ = compute_reach_avoid_score(
            cv, cd, target_upper=5.0, safety_state_upper=10.0, kappa=10.0,
        )
        assert np.all(scores < -10)

    def test_target_violation_only(self):
        cv = np.ones((1, 4)) * 1.0
        cv[0, -1] = 50.0
        cd = np.ones((1, 3)) * 0.5
        scores, _ = compute_reach_avoid_score(
            cv, cd, target_upper=5.0, safety_state_upper=100.0, kappa=10.0,
        )
        assert scores[0] < -5

    def test_torch_gradient_flows(self):
        cv = torch.tensor([[4.5, 4.5, 4.5, 4.5]], requires_grad=True)
        cd = torch.tensor([[2.8, 2.8, 2.8]])
        scores, _ = compute_reach_avoid_score(
            cv, cd, target_upper=5.0, safety_state_upper=10.0,
            safety_treatment_upper=3.0, kappa=10.0,
        )
        scores.sum().backward()
        assert cv.grad is not None and cv.grad.abs().sum().item() > 0

    def test_ranking_order(self):
        cv = np.array([[1.0] * 5, [8.0] * 5])
        cd = np.ones((2, 4)) * 0.5
        scores, _ = compute_reach_avoid_score(
            cv, cd, target_upper=5.0, safety_state_upper=10.0, kappa=10.0,
        )
        assert scores[0] > scores[1]


# ----------------------------------------------------------------------
# Probe interfaces
# ----------------------------------------------------------------------

class TestReachAvoidProbe:
    def test_verdict_array_shape_and_dtype(self):
        probe = ReachAvoidProbe(
            target_upper=5.0, safety_state_upper=10.0,
            safety_treatment_upper=3.0,
        )
        prediction = {
            "state_trajectory": np.ones((4, 5)) * 1.0,
            "treatment_trajectory": np.ones((4, 4)) * 0.5,
        }
        verdicts = probe.evaluate(prediction)
        assert verdicts.shape == (4,)
        assert verdicts.dtype == bool
        assert verdicts.all()

    def test_positive_rate_zero_when_unsafe(self):
        probe = ReachAvoidProbe(
            target_upper=5.0, safety_state_upper=10.0,
            safety_treatment_upper=3.0,
        )
        prediction = {
            "state_trajectory": np.ones((4, 5)) * 50.0,
            "treatment_trajectory": np.ones((4, 4)) * 0.5,
        }
        assert probe.positive_rate(prediction) == 0.0


class TestSignedEffectProbe:
    def test_all_correct_sign(self):
        probe = SignedEffectProbe()
        pred_t = np.array([0.5, 1.5, 2.5])
        pred_c = np.array([1.0, 2.0, 3.0])
        oracle_t = np.array([0.4, 1.4, 2.4])
        oracle_c = np.array([1.0, 2.0, 3.0])
        prediction = {
            "predicted_treated": pred_t,
            "predicted_control": pred_c,
            "oracle_treated": oracle_t,
            "oracle_control": oracle_c,
        }
        assert probe.positive_rate(prediction) == 1.0

    def test_wrong_sign_detected(self):
        prediction = {
            "predicted_treated": np.array([2.0]),
            "predicted_control": np.array([1.0]),
            "oracle_treated": np.array([0.5]),
            "oracle_control": np.array([1.0]),
        }
        details = compute_signed_effect(**prediction)
        assert not details["correct_sign"][0]
        assert details["wrong_sign_fraction"] == 1.0

    def test_zero_oracle_effect_excluded(self):
        prediction = {
            "predicted_treated": np.array([0.5]),
            "predicted_control": np.array([1.0]),
            "oracle_treated": np.array([1.0]),
            "oracle_control": np.array([1.0]),
        }
        details = compute_signed_effect(**prediction)
        assert details["correct_sign"][0]
