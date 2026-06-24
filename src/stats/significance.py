"""
significance.py
===============
Statistical significance testing for LLM A/B experiments.

Why this matters:
  Without statistical testing, an LLM A/B result is anecdotal.
  "Model B scored 0.73 vs Model A's 0.71" — is that signal or noise?
  With n=20 samples, probably noise. With n=200 and p<0.05, it's real.

Implements:
  WilcoxonSignedRank : non-parametric paired test (preferred for LLM scores)
  BootstrapCI        : confidence intervals via resampling
  CohensD            : effect size measurement
  PowerAnalysis      : minimum sample size calculator
  BayesianAB         : Bayesian posterior probability that B > A
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass


# ── Statistical helpers ────────────────────────────────────────

def _mean(data: list[float]) -> float:
    return sum(data) / len(data) if data else 0.0


def _std(data: list[float]) -> float:
    if len(data) < 2:
        return 0.0
    m   = _mean(data)
    var = sum((x - m) ** 2 for x in data) / (len(data) - 1)
    return math.sqrt(var)


def _normal_cdf(z: float) -> float:
    """Approximation of the standard normal CDF."""
    # Abramowitz & Stegun approximation
    sign = 1 if z >= 0 else -1
    z    = abs(z)
    t    = 1.0 / (1.0 + 0.2316419 * z)
    poly = t * (0.319381530 + t * (
           -0.356563782 + t * (
            1.781477937 + t * (
           -1.821255978 + t * 1.330274429))))
    p = 1.0 - (1.0 / math.sqrt(2 * math.pi)) * math.exp(-0.5 * z * z) * poly
    return p if sign == 1 else 1.0 - p


# ── Results ────────────────────────────────────────────────────

@dataclass
class SignificanceResult:
    test_name:      str
    statistic:      float
    p_value:        float
    significant:    bool
    alpha:          float
    interpretation: str
    effect_size:    float | None = None
    ci_lower:       float | None = None
    ci_upper:       float | None = None


@dataclass
class ABComparison:
    metric:          str
    model_a:         str
    model_b:         str
    n_samples:       int
    mean_a:          float
    mean_b:          float
    delta:           float          # mean_b - mean_a
    significance:    SignificanceResult
    recommendation:  str            # "prefer_B" | "prefer_A" | "no_difference"
    confidence:      float          # probability that B > A (Bayesian)


# ── Wilcoxon Signed-Rank Test (non-parametric) ─────────────────

class WilcoxonSignedRank:
    """
    Non-parametric paired test for comparing two sets of LLM scores.
    Preferred over t-test because LLM quality scores are not normally distributed.

    H0: median(B - A) = 0
    H1: median(B - A) ≠ 0
    """

    def __init__(self, alpha: float = 0.05):
        self.alpha = alpha

    def test(self, scores_a: list[float],
              scores_b: list[float]) -> SignificanceResult:
        if len(scores_a) != len(scores_b):
            raise ValueError("scores_a and scores_b must have the same length")
        if len(scores_a) < 5:
            raise ValueError("Need at least 5 paired samples for Wilcoxon test")

        # Compute differences
        diffs = [b - a for a, b in zip(scores_a, scores_b)]

        # Remove zeros
        nonzero = [(i, d) for i, d in enumerate(diffs) if d != 0]
        if not nonzero:
            return SignificanceResult(
                test_name     = "wilcoxon_signed_rank",
                statistic     = 0.0,
                p_value       = 1.0,
                significant   = False,
                alpha         = self.alpha,
                interpretation = "No differences between A and B",
            )

        n       = len(nonzero)
        abs_d   = sorted(abs(d) for _, d in nonzero)
        ranks   = {val: i + 1 for i, val in enumerate(abs_d)}

        W_plus  = sum(ranks[abs(d)] for _, d in nonzero if d > 0)
        W_minus = sum(ranks[abs(d)] for _, d in nonzero if d < 0)
        W       = min(W_plus, W_minus)

        # Normal approximation (valid for n >= 10)
        mu_W  = n * (n + 1) / 4
        sig_W = math.sqrt(n * (n + 1) * (2 * n + 1) / 24)
        z     = (W - mu_W) / sig_W if sig_W > 0 else 0.0
        p     = 2 * (1 - _normal_cdf(abs(z)))   # two-tailed

        significant = p < self.alpha
        mean_diff   = _mean(diffs)

        return SignificanceResult(
            test_name   = "wilcoxon_signed_rank",
            statistic   = round(W, 4),
            p_value     = round(p, 6),
            significant = significant,
            alpha       = self.alpha,
            interpretation = (
                f"B is significantly {'better' if mean_diff > 0 else 'worse'} "
                f"than A (p={p:.4f} < α={self.alpha})"
                if significant else
                f"No significant difference (p={p:.4f} ≥ α={self.alpha})"
            ),
        )


# ── Bootstrap Confidence Interval ─────────────────────────────

class BootstrapCI:
    """
    Bootstrap resampling to compute a confidence interval for the
    mean difference between two models.
    """

    def __init__(self, n_bootstrap: int = 1000, ci: float = 0.95,
                 seed: int = 42):
        self.n_bootstrap = n_bootstrap
        self.ci          = ci
        self._rng        = random.Random(seed)

    def compute(self, scores_a: list[float],
                 scores_b: list[float]) -> tuple[float, float, float]:
        """
        Returns (mean_delta, ci_lower, ci_upper).
        mean_delta = mean(B) - mean(A)
        """
        diffs    = [b - a for a, b in zip(scores_a, scores_b)]
        n        = len(diffs)
        boot_means = []

        for _ in range(self.n_bootstrap):
            sample = [self._rng.choice(diffs) for _ in range(n)]
            boot_means.append(_mean(sample))

        boot_means.sort()
        lo_idx = int((1 - self.ci) / 2 * self.n_bootstrap)
        hi_idx = int((1 + self.ci) / 2 * self.n_bootstrap)

        return (
            round(_mean(diffs), 6),
            round(boot_means[lo_idx], 6),
            round(boot_means[min(hi_idx, len(boot_means) - 1)], 6),
        )


# ── Cohen's d (Effect Size) ───────────────────────────────────

class CohensD:
    """
    Standardised effect size for comparing two groups.
    |d| < 0.2  = negligible, 0.2–0.5 = small, 0.5–0.8 = medium, > 0.8 = large
    """

    @staticmethod
    def compute(scores_a: list[float],
                 scores_b: list[float]) -> float:
        pooled_std = math.sqrt(
            ((_std(scores_a) ** 2) + (_std(scores_b) ** 2)) / 2
        )
        if pooled_std == 0:
            return 0.0
        return round((_mean(scores_b) - _mean(scores_a)) / pooled_std, 4)

    @staticmethod
    def interpret(d: float) -> str:
        abs_d = abs(d)
        if abs_d < 0.2:
            return "negligible"
        if abs_d < 0.5:
            return "small"
        if abs_d < 0.8:
            return "medium"
        return "large"


# ── Power Analysis ─────────────────────────────────────────────

class PowerAnalysis:
    """
    Minimum sample size to detect an effect with given power.
    Essential for designing valid A/B experiments.
    """

    @staticmethod
    def min_sample_size(effect_size: float,
                         alpha: float = 0.05,
                         power: float = 0.80) -> int:
        """
        Approximate minimum n per group for detecting effect_size
        with given alpha and power (one-sample approximation).
        """
        if effect_size <= 0:
            return 999999
        z_alpha = 1.96    # two-tailed, alpha=0.05
        z_power = 0.842   # power=0.80
        n = ((z_alpha + z_power) / effect_size) ** 2
        return math.ceil(n)


# ── Bayesian A/B ──────────────────────────────────────────────

class BayesianAB:
    """
    Estimates P(B > A) using Monte Carlo sampling from Beta posteriors.
    Works well for quality scores treated as success rates.
    """

    def __init__(self, n_samples: int = 10000, seed: int = 42):
        self.n_samples = n_samples
        self._rng      = random.Random(seed)

    def probability_b_better(self, scores_a: list[float],
                               scores_b: list[float]) -> float:
        """
        Treat scores as continuous [0,1] success rates.
        Returns P(mean_B > mean_A) estimated via Monte Carlo.
        """
        # Use Beta(successes+1, failures+1) as conjugate prior
        # Approximate by treating score as bernoulli probability
        n     = min(len(scores_a), len(scores_b))
        count = 0

        for _ in range(self.n_samples):
            # Sample from posterior predictive
            a_sample = self._beta_sample(scores_a[:n])
            b_sample = self._beta_sample(scores_b[:n])
            if b_sample > a_sample:
                count += 1

        return round(count / self.n_samples, 4)

    def _beta_sample(self, scores: list[float]) -> float:
        """Sample from a Beta posterior given observed scores."""
        mu    = _mean(scores)
        # Approximate Beta(α, β) with α = mu*n, β = (1-mu)*n, n=len(scores)
        n     = len(scores)
        alpha = mu * n + 1
        beta  = (1 - mu) * n + 1
        return self._sample_beta(alpha, beta)

    def _sample_beta(self, alpha: float, beta: float) -> float:
        """Sample from Beta(alpha, beta) using the Gamma method."""
        x = self._sample_gamma(alpha)
        y = self._sample_gamma(beta)
        return x / (x + y) if (x + y) > 0 else 0.5

    def _sample_gamma(self, shape: float) -> float:
        """Approximate Gamma sample via rejection (Marsaglia & Tsang)."""
        if shape < 1:
            return self._sample_gamma(shape + 1) * (self._rng.random() ** (1 / shape))
        d = shape - 1 / 3
        c = 1 / math.sqrt(9 * d)
        while True:
            x = self._rng.gauss(0, 1)
            v = (1 + c * x) ** 3
            if v > 0 and math.log(self._rng.random()) < 0.5 * x * x + d - d * v + d * math.log(v):
                return d * v
