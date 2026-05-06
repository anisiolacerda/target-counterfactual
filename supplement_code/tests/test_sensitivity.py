"""Tests for the Rosenbaum sensitivity bound and cross-gamma audit driver."""

import numpy as np

from audit.cross_gamma import ranking_permutation_score
from audit.sensitivity import rosenbaum_gamma_bound, verdict_p_value


class TestVerdictPValue:
    def test_all_positive_at_gamma_one(self):
        # 20/20 positives under gamma=1 (p=0.5) is significant.
        v = [True] * 20
        p = verdict_p_value(v, gamma=1.0)
        assert p < 1e-5

    def test_balanced_at_gamma_one(self):
        v = [True] * 10 + [False] * 10
        # p-value at the median should be ~0.5
        p = verdict_p_value(v, gamma=1.0)
        assert 0.4 < p < 0.7

    def test_pvalue_increases_with_gamma(self):
        v = [True] * 18 + [False] * 2
        p_low = verdict_p_value(v, gamma=1.0)
        p_high = verdict_p_value(v, gamma=4.0)
        assert p_high > p_low

    def test_empty_returns_one(self):
        assert verdict_p_value([], gamma=1.0) == 1.0


class TestRosenbaumBound:
    def test_strong_signal_high_gamma(self):
        v = [True] * 25
        bound = rosenbaum_gamma_bound(v, alpha=0.05)
        assert bound > 5.0

    def test_no_signal_returns_one(self):
        v = [True] * 5 + [False] * 5
        bound = rosenbaum_gamma_bound(v, alpha=0.05)
        assert bound == 1.0

    def test_bound_monotone_in_signal(self):
        weak = [True] * 12 + [False] * 8
        strong = [True] * 18 + [False] * 2
        assert rosenbaum_gamma_bound(strong) > rosenbaum_gamma_bound(weak)


class TestRankingPermutationScore:
    def test_identical_rankings_zero_score(self):
        rankings = {
            1: ["a", "b", "c"],
            2: ["a", "b", "c"],
            3: ["a", "b", "c"],
        }
        assert ranking_permutation_score(rankings) == 0.0

    def test_reversed_rankings_full_score(self):
        rankings = {
            1: ["a", "b", "c"],
            2: ["c", "b", "a"],
        }
        # 3 pairs, all discordant
        assert ranking_permutation_score(rankings) == 1.0

    def test_partial_permutation(self):
        rankings = {
            1: ["a", "b", "c"],
            2: ["b", "a", "c"],
        }
        # 1 of 3 pairs flipped
        np.testing.assert_allclose(ranking_permutation_score(rankings), 1 / 3)

    def test_single_gamma_returns_zero(self):
        assert ranking_permutation_score({1: ["a", "b"]}) == 0.0
