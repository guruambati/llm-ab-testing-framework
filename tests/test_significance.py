"""test_significance.py — 18 tests for statistical methods."""

import pytest
from src.stats.significance import (
    WilcoxonSignedRank, BootstrapCI, CohensD, PowerAnalysis, BayesianAB
)


class TestWilcoxon:

    def test_clearly_different_is_significant(self, wilcoxon, clearly_different_scores):
        a, b   = clearly_different_scores
        result = wilcoxon.test(a, b)
        assert result.significant
        assert result.p_value < 0.05

    def test_identical_not_significant(self, wilcoxon, identical_scores):
        a, b   = identical_scores
        result = wilcoxon.test(a, b)
        assert not result.significant

    def test_noisy_similar_not_significant(self, wilcoxon, noisy_similar_scores):
        a, b   = noisy_similar_scores
        result = wilcoxon.test(a, b)
        # Small noise difference should not reach significance
        assert result.p_value > 0.01

    def test_mismatched_lengths_raises(self, wilcoxon):
        with pytest.raises(ValueError, match="same length"):
            wilcoxon.test([0.5, 0.6], [0.5])

    def test_too_few_samples_raises(self, wilcoxon):
        with pytest.raises(ValueError, match="at least 5"):
            wilcoxon.test([0.5, 0.6], [0.7, 0.8])

    def test_p_value_in_range(self, wilcoxon, clearly_different_scores):
        a, b   = clearly_different_scores
        result = wilcoxon.test(a, b)
        assert 0.0 <= result.p_value <= 1.0

    def test_result_has_interpretation(self, wilcoxon, clearly_different_scores):
        a, b   = clearly_different_scores
        result = wilcoxon.test(a, b)
        assert result.interpretation


class TestBootstrapCI:

    def test_returns_three_values(self, bootstrap, clearly_different_scores):
        a, b = clearly_different_scores
        result = bootstrap.compute(a, b)
        assert len(result) == 3

    def test_ci_brackets_mean(self, bootstrap, clearly_different_scores):
        a, b = clearly_different_scores
        mean_delta, lo, hi = bootstrap.compute(a, b)
        assert lo <= mean_delta <= hi

    def test_positive_delta_for_better_b(self, bootstrap, clearly_different_scores):
        a, b = clearly_different_scores
        mean_delta, _, _ = bootstrap.compute(a, b)
        assert mean_delta > 0

    def test_ci_excludes_zero_for_clear_difference(self, bootstrap,
                                                    clearly_different_scores):
        a, b = clearly_different_scores
        _, lo, hi = bootstrap.compute(a, b)
        # Clear difference — CI should not include 0
        assert lo > 0


class TestCohensD:

    def test_large_effect_for_clear_difference(self, clearly_different_scores):
        a, b = clearly_different_scores
        d    = CohensD.compute(a, b)
        assert abs(d) > 0.8   # large effect

    def test_negligible_effect_for_identical(self, identical_scores):
        a, b = identical_scores
        d    = CohensD.compute(a, b)
        assert abs(d) < 0.2

    def test_interpret_returns_label(self):
        assert CohensD.interpret(0.1) == "negligible"
        assert CohensD.interpret(0.3) == "small"
        assert CohensD.interpret(0.6) == "medium"
        assert CohensD.interpret(1.2) == "large"


class TestPowerAnalysis:

    def test_larger_effect_needs_fewer_samples(self):
        small = PowerAnalysis.min_sample_size(effect_size=0.2)
        large = PowerAnalysis.min_sample_size(effect_size=0.8)
        assert large < small

    def test_returns_positive_int(self):
        n = PowerAnalysis.min_sample_size(effect_size=0.5)
        assert isinstance(n, int)
        assert n > 0


class TestBayesian:

    def test_b_better_high_prob_for_clear_win(self, bayesian,
                                               clearly_different_scores):
        a, b = clearly_different_scores
        prob = bayesian.probability_b_better(a, b)
        assert prob > 0.9

    def test_prob_around_half_for_identical(self, bayesian, identical_scores):
        a, b = identical_scores
        prob = bayesian.probability_b_better(a, b)
        assert 0.3 <= prob <= 0.7
