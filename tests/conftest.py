"""conftest.py — shared fixtures for A/B testing framework."""

import pytest
import random
from src.stats.significance import (
    WilcoxonSignedRank, BootstrapCI, CohensD, PowerAnalysis, BayesianAB
)
from src.runner.ab_runner import ABTestRunner, Variant


@pytest.fixture
def wilcoxon():
    return WilcoxonSignedRank(alpha=0.05)

@pytest.fixture
def bootstrap():
    return BootstrapCI(n_bootstrap=500, seed=42)

@pytest.fixture
def bayesian():
    return BayesianAB(n_samples=2000, seed=42)

@pytest.fixture
def ab_runner():
    return ABTestRunner(alpha=0.05, seed=42)


@pytest.fixture
def identical_scores():
    """Two identical score sets — no real difference."""
    scores = [0.7, 0.8, 0.75, 0.72, 0.78, 0.81, 0.69, 0.74, 0.77, 0.73]
    return scores, list(scores)

@pytest.fixture
def clearly_different_scores():
    """B is clearly better than A across all samples."""
    a = [0.50, 0.52, 0.48, 0.51, 0.49, 0.53, 0.47, 0.50, 0.52, 0.48,
         0.51, 0.49, 0.50, 0.52, 0.48]
    b = [0.85, 0.87, 0.83, 0.86, 0.84, 0.88, 0.82, 0.85, 0.87, 0.83,
         0.86, 0.84, 0.85, 0.87, 0.83]
    return a, b

@pytest.fixture
def noisy_similar_scores():
    """A and B differ only by noise — should not be significant."""
    rng = random.Random(42)
    a = [0.70 + rng.gauss(0, 0.05) for _ in range(15)]
    b = [0.71 + rng.gauss(0, 0.05) for _ in range(15)]
    return a, b
