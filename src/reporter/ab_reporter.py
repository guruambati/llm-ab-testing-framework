"""
ab_reporter.py
==============
Generates console and JSON reports from A/B experiment results.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING

from src.stats.significance import CohensD

if TYPE_CHECKING:
    from src.runner.ab_runner import ExperimentResult


class ABReporter:

    def __init__(self, result: "ExperimentResult"):
        self._result = result

    def print_summary(self) -> None:
        c = self._result.comparison
        s = c.significance
        print(f"\n{'='*62}")
        print(f"  LLM A/B Test Report — {c.metric}")
        print(f"{'='*62}")
        print(f"  {c.model_a:<20} mean = {c.mean_a:.4f}")
        print(f"  {c.model_b:<20} mean = {c.mean_b:.4f}")
        print(f"  Delta (B - A)        = {c.delta:+.4f}")
        print(f"  Samples              = {c.n_samples}")
        print(f"{'-'*62}")
        print(f"  Test                 : {s.test_name}")
        print(f"  p-value              : {s.p_value:.6f}")
        print(f"  Significant (α={s.alpha}) : {'YES' if s.significant else 'NO'}")
        if s.effect_size is not None:
            print(f"  Effect size (Cohen d): {s.effect_size:+.4f} "
                  f"({CohensD.interpret(s.effect_size)})")
        if s.ci_lower is not None:
            print(f"  95% CI of delta      : [{s.ci_lower:+.4f}, {s.ci_upper:+.4f}]")
        print(f"  P(B > A) Bayesian    : {c.confidence:.1%}")
        print(f"{'-'*62}")
        print(f"  RECOMMENDATION       : {c.recommendation.upper()}")
        print(f"{'='*62}\n")

    def to_dict(self) -> dict:
        c = self._result.comparison
        s = c.significance
        return {
            "timestamp":      datetime.now(timezone.utc).isoformat(),
            "metric":         c.metric,
            "model_a":        c.model_a,
            "model_b":        c.model_b,
            "n_samples":      c.n_samples,
            "mean_a":         c.mean_a,
            "mean_b":         c.mean_b,
            "delta":          c.delta,
            "significance": {
                "test":        s.test_name,
                "p_value":     s.p_value,
                "significant": s.significant,
                "alpha":       s.alpha,
                "effect_size": s.effect_size,
                "ci_lower":    s.ci_lower,
                "ci_upper":    s.ci_upper,
                "interpretation": s.interpretation,
            },
            "bayesian_prob_b_better": c.confidence,
            "recommendation":         c.recommendation,
        }

    def save_json(self, path: str = "reports/ab_test.json") -> Path:
        output = Path(path)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(self.to_dict(), indent=2))
        return output
