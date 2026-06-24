"""test_ab_runner.py — 12 tests for ABTestRunner and ABReporter."""

import json
import pytest
from src.runner.ab_runner import ABTestRunner, Variant, ExperimentResult
from src.reporter.ab_reporter import ABReporter


class TestABRunner:

    def test_compare_clear_difference_prefers_b(self, ab_runner,
                                                 clearly_different_scores):
        a, b   = clearly_different_scores
        result = ab_runner.compare(a, b, name_a="A", name_b="B")
        assert result.recommendation == "prefer_B"

    def test_compare_identical_no_difference(self, ab_runner, identical_scores):
        a, b   = identical_scores
        result = ab_runner.compare(a, b)
        assert result.recommendation == "no_difference"

    def test_comparison_has_means(self, ab_runner, clearly_different_scores):
        a, b   = clearly_different_scores
        result = ab_runner.compare(a, b)
        assert result.mean_b > result.mean_a

    def test_delta_calculated(self, ab_runner, clearly_different_scores):
        a, b   = clearly_different_scores
        result = ab_runner.compare(a, b)
        assert result.delta > 0

    def test_effect_size_attached(self, ab_runner, clearly_different_scores):
        a, b   = clearly_different_scores
        result = ab_runner.compare(a, b)
        assert result.significance.effect_size is not None

    def test_ci_attached(self, ab_runner, clearly_different_scores):
        a, b   = clearly_different_scores
        result = ab_runner.compare(a, b)
        assert result.significance.ci_lower is not None
        assert result.significance.ci_upper is not None

    def test_bayesian_confidence_in_range(self, ab_runner, clearly_different_scores):
        a, b   = clearly_different_scores
        result = ab_runner.compare(a, b)
        assert 0.0 <= result.confidence <= 1.0

    def test_run_with_variants(self, ab_runner):
        inputs    = [f"input-{i}" for i in range(15)]
        variant_a = Variant("weak",   lambda x: 0.5)
        variant_b = Variant("strong", lambda x: 0.9)
        result    = ab_runner.run(inputs, variant_a, variant_b, metric="quality")
        assert isinstance(result, ExperimentResult)
        assert result.comparison.recommendation == "prefer_B"

    def test_run_produces_correct_sample_count(self, ab_runner):
        inputs = [f"x-{i}" for i in range(20)]
        result = ab_runner.run(
            inputs,
            Variant("a", lambda x: 0.6),
            Variant("b", lambda x: 0.7),
        )
        assert result.comparison.n_samples == 20


class TestABReporter:

    def test_to_dict_structure(self, ab_runner, clearly_different_scores):
        a, b     = clearly_different_scores
        result   = ABTestRunner().run(
            [f"x{i}" for i in range(len(a))],
            Variant("A", lambda x: 0.5),
            Variant("B", lambda x: 0.85),
        )
        reporter = ABReporter(result)
        d        = reporter.to_dict()
        assert "significance" in d
        assert "recommendation" in d
        assert "bayesian_prob_b_better" in d

    def test_save_json(self, ab_runner, tmp_path):
        result   = ab_runner.run(
            [f"x{i}" for i in range(15)],
            Variant("A", lambda x: 0.5),
            Variant("B", lambda x: 0.85),
        )
        reporter = ABReporter(result)
        path     = reporter.save_json(str(tmp_path / "ab.json"))
        assert path.exists()
        data = json.loads(path.read_text())
        assert data["recommendation"] == "prefer_B"

    def test_json_includes_significance(self, ab_runner, tmp_path):
        result   = ab_runner.run(
            [f"x{i}" for i in range(15)],
            Variant("A", lambda x: 0.6),
            Variant("B", lambda x: 0.6),
        )
        reporter = ABReporter(result)
        path     = reporter.save_json(str(tmp_path / "ab.json"))
        data     = json.loads(path.read_text())
        assert "p_value" in data["significance"]
