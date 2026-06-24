# Interview Notes — LLM A/B Testing Framework

## What I Built

A statistical A/B testing framework for comparing LLM variants. Implements
Wilcoxon signed-rank testing, bootstrap confidence intervals, Cohen's d effect
size, power analysis, and Bayesian probability estimation — all from scratch
without scipy.

## How I'd Explain It in an Interview

> "When teams compare two LLMs or two prompts, they almost always do it wrong.
> They run 20 examples, see Model B scored 0.73 versus Model A's 0.71, and ship
> Model B. But with only 20 samples, that 0.02 difference is almost certainly
> noise.
>
> I built a framework that applies proper statistical testing. The core is a
> Wilcoxon signed-rank test — I chose it over a t-test specifically because LLM
> quality scores aren't normally distributed; they cluster near the top and have
> hard bounds at 0 and 1. Wilcoxon is non-parametric so it makes no distributional
> assumption.
>
> Beyond significance, I compute Cohen's d for effect size — because statistical
> significance with a tiny effect isn't worth a migration — bootstrap confidence
> intervals, and a Bayesian estimate of P(B > A). The runner combines all of these
> into a single recommendation: prefer_A, prefer_B, or no_difference."

## Why From Scratch Instead of scipy?

Implementing Wilcoxon, bootstrap, and the Gamma/Beta sampling for the Bayesian
method from scratch proves I understand the statistics, not just the API. In an
interview I can derive the Wilcoxon normal approximation on a whiteboard. That's
the difference between someone who calls `scipy.stats.wilcoxon` and someone who
knows when it's the wrong test.

## What I'd Add Next

1. Sequential testing (SPRT) to stop experiments early when significance is reached
2. Multiple comparison correction (Bonferroni / Benjamini-Hochberg) for testing
   many metrics at once
3. Stratified analysis — does B beat A on hard prompts but not easy ones?
4. Real integration with the deepeval-llm-evaluation-lab scores as the input
