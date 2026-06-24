# LLM A/B Testing Framework

![CI](https://github.com/guruambati/llm-ab-testing-framework/actions/workflows/ci.yml/badge.svg)
![Python](https://img.shields.io/badge/python-3.11-blue)
![Type](https://img.shields.io/badge/type-Advanced%20AI%20QA-red)
![Stats](https://img.shields.io/badge/statistics-from%20scratch-yellow)

A **statistical A/B testing framework** for comparing LLM variants with
rigour. Most LLM comparisons are anecdotal — "Model B scored higher." This
framework answers the real question: **is that difference statistically
significant, or is it noise?**

> **Why this is senior/staff level:** Comparing two models requires hypothesis
> testing, effect size, confidence intervals, and power analysis. This framework
> implements all of them from scratch — no scipy — proving genuine understanding
> of the statistics, not just library calls.

## What It Does

| Method | Question It Answers |
|--------|--------------------|
| Wilcoxon Signed-Rank | Is the score difference significant? (non-parametric, paired) |
| Bootstrap CI | What's the confidence interval of the difference? |
| Cohen's d | How large is the effect? (negligible/small/medium/large) |
| Power Analysis | How many samples do I need to detect this effect? |
| Bayesian A/B | What's the probability that B is actually better than A? |

## Why Wilcoxon Instead of a t-test?

LLM quality scores are **not normally distributed** — they cluster near
the top of the scale and have hard bounds at 0 and 1. The t-test assumes
normality. The Wilcoxon signed-rank test is non-parametric and makes no
distributional assumption, making it the correct choice for paired LLM
score comparisons.

## Architecture

```mermaid
flowchart TD
    A[Test Inputs] --> B[ABTestRunner]
    C[Variant A\nscore_fn] --> B
    D[Variant B\nscore_fn] --> B
    B --> E[scores_a]
    B --> F[scores_b]
    E & F --> G[Statistical Engine]
    G --> H[Wilcoxon Signed-Rank\np-value]
    G --> I[Bootstrap CI\n95% interval]
    G --> J[Cohen's d\neffect size]
    G --> K[Bayesian\nP-B-greater-than-A]
    H & I & J & K --> L[ABComparison]
    L --> M{Recommendation}
    M --> N[prefer_A / prefer_B / no_difference]
```

## Quick Example

```python
from src.runner.ab_runner import ABTestRunner, Variant
from src.reporter.ab_reporter import ABReporter

runner = ABTestRunner(alpha=0.05)
result = runner.run(
    inputs    = test_prompts,
    variant_a = Variant("gpt-3.5", score_with_gpt35),
    variant_b = Variant("gpt-4o",  score_with_gpt4o),
    metric    = "answer_quality",
)

ABReporter(result).print_summary()
# Recommendation: PREFER_B  (p=0.003, Cohen's d=1.42 large, P(B>A)=98.7%)
```

## Setup

```bash
pip install -r requirements.txt
pytest
```
