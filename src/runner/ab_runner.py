"""
ab_runner.py
============
ABTestRunner — runs an A/B experiment comparing two LLM variants
across a set of evaluation cases, then applies statistical testing.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Callable

from src.stats.significance import (
    WilcoxonSignedRank, BootstrapCI, CohensD, BayesianAB,
    ABComparison, SignificanceResult,
)


@dataclass
class Variant:
    """One side of the A/B test — a named scoring function."""
    name:     str
    score_fn: Callable[[str], float]   # maps an input → quality score [0,1]


@dataclass
class ExperimentResult:
    metric:      str
    scores_a:    list[float]
    scores_b:    list[float]
    comparison:  ABComparison


class ABTestRunner:
    """
    Runs an A/B experiment comparing two variants over a list of inputs.

    Usage:
        runner = ABTestRunner(alpha=0.05)
        result = runner.run(
            inputs    = test_prompts,
            variant_a = Variant("gpt-3.5", score_fn_a),
            variant_b = Variant("gpt-4o",  score_fn_b),
            metric    = "answer_quality",
        )
    """

    def __init__(self, alpha: float = 0.05, seed: int = 42):
        self.alpha     = alpha
        self._wilcoxon = WilcoxonSignedRank(alpha=alpha)
        self._bootstrap = BootstrapCI(seed=seed)
        self._bayesian = BayesianAB(seed=seed)

    def run(self, inputs: list[str],
            variant_a: Variant,
            variant_b: Variant,
            metric: str = "quality") -> ExperimentResult:
        """Score every input with both variants and run statistical comparison."""
        scores_a = [variant_a.score_fn(x) for x in inputs]
        scores_b = [variant_b.score_fn(x) for x in inputs]

        comparison = self.compare(
            scores_a, scores_b,
            metric=metric,
            name_a=variant_a.name,
            name_b=variant_b.name,
        )

        return ExperimentResult(
            metric     = metric,
            scores_a   = scores_a,
            scores_b   = scores_b,
            comparison = comparison,
        )

    def compare(self, scores_a: list[float],
                scores_b: list[float],
                metric: str = "quality",
                name_a: str = "A",
                name_b: str = "B") -> ABComparison:
        """Run full statistical comparison on two pre-computed score sets."""
        from src.stats.significance import _mean

        mean_a = round(_mean(scores_a), 4)
        mean_b = round(_mean(scores_b), 4)
        delta  = round(mean_b - mean_a, 4)

        # Significance test
        sig = self._wilcoxon.test(scores_a, scores_b)

        # Effect size
        d   = CohensD.compute(scores_a, scores_b)
        sig.effect_size = d

        # Confidence interval
        _, ci_lo, ci_hi = self._bootstrap.compute(scores_a, scores_b)
        sig.ci_lower = ci_lo
        sig.ci_upper = ci_hi

        # Bayesian probability
        prob_b = self._bayesian.probability_b_better(scores_a, scores_b)

        # Recommendation
        if sig.significant and delta > 0:
            recommendation = "prefer_B"
        elif sig.significant and delta < 0:
            recommendation = "prefer_A"
        else:
            recommendation = "no_difference"

        return ABComparison(
            metric         = metric,
            model_a        = name_a,
            model_b        = name_b,
            n_samples      = len(scores_a),
            mean_a         = mean_a,
            mean_b         = mean_b,
            delta          = delta,
            significance   = sig,
            recommendation = recommendation,
            confidence     = prob_b,
        )
