# Budgeted Reasoning

**Test-time compute is a budget, not a free parameter.**

A reproducible testbed for allocating a global pool of generated tokens across a
set of reasoning problems, with a complete small-model reference run and an
open audit trail.

[![tests](https://github.com/alijalali81/budgeted-reasoning/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/alijalali81/budgeted-reasoning/actions/workflows/tests.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-3776ab.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

[Research report](docs/research_report.md) ·
[Benchmark card](docs/benchmark_card.md) ·
[Reproducibility guide](docs/reproducibility.md) ·
[Result artifacts](results/qwen3-0.6b/)

<img src="figures/budget_accuracy.png" alt="Accuracy versus total generated tokens for budget policies and baselines on GSM8K-50 and ProceduralMath-60" width="100%">

## The question

Self-consistency spends the same number of samples on every problem. Adaptive
sampling saves tokens per problem, but does not answer a test-set-level
question: **when a single pool of generated tokens must cover an entire
evaluation, where should the next sample go?**

This repository makes that question concrete:

- **Global budget.** Every policy starts with the same two samples per problem
  and may spend the remaining generated tokens one sample at a time, on any
  problem whose next sample fits.
- **Paired evaluation.** All methods are simulated on the same pre-generated
  sample streams, so budget sweeps need no extra model calls and policy
  differences are not confounded by re-sampling noise.
- **Swing acquisition (ours).** Spend the next sample where it is most likely
  to change the plurality winner per expected generated token, using
  Dirichlet-smoothed answer counts (`alpha = 0.5`) and half credit for a
  tie-creating vote.
- **Ablations and baselines.** Entropy, vote margin, and random budget policies;
  single-sample, uniform self-consistency (`N = 1..K`), and per-problem
  adaptive consensus.
- **Reference run.** `Qwen/Qwen3-0.6B` (non-thinking mode), 8 sampled chains for
  each of 110 problems: 50 GSM8K test problems and 60 deterministic procedural
  problems. Every chain, parsed answer, token count, table, and figure is
  committed.

## What the reference run found

`Qwen/Qwen3-0.6B` in non-thinking mode produced 880 completions (110 problems ×
8 samples) totaling 187,516 generated tokens on an Apple M3 with MLX. The
headline numbers are below; every curve, interval, and diagnostic is in
[`results/qwen3-0.6b/summary.json`](results/qwen3-0.6b/summary.json) and the
[research report](docs/research_report.md#5-results).

| Benchmark | Single | Uniform N=8 | Pass@8 | Uniform AUC | Best budget policy | Best budget AUC |
| --- | ---: | ---: | ---: | ---: | --- | ---: |
| GSM8K-50 | 62.0% | 70.0% | 78.0% | 0.667 | swing | 0.684 |
| ProceduralMath-60 | 85.0% | 91.7% | 100.0% | 0.907 | entropy | 0.922 |

| Budget policy | GSM8K-50 AUC | ProceduralMath-60 AUC | Mean AUC |
| --- | ---: | ---: | ---: |
| Uniform self-consistency | 0.667 | 0.907 | 0.787 |
| **Budgeted swing (ours)** | **0.684** | 0.915 | **0.800** |
| Budgeted entropy | 0.675 | **0.922** | 0.798 |
| Budgeted margin | 0.682 | 0.914 | 0.798 |
| Budgeted random | 0.665 | 0.902 | 0.784 |

AUC is the trapezoidal area under accuracy versus normalized budget fraction
`f ∈ [0, 1]` (allowed-token limits for budget policies, achieved-token
fractions for uniform self-consistency); it is descriptive, not a significance
test.

- **Swing works as designed on GSM8K-50.** At half the residual budget
  (55.5k tokens) swing reaches 69.8% accuracy, versus 65.3% for five-sample
  uniform self-consistency at the same cost and 70.0% for full eight-sample
  self-consistency at 88.1k. It sends **75.8% of extra samples** to the 48% of
  problems whose first two answers disagree, lifting their accuracy from 29.2%
  to 45.5% (full-stream: 45.8%) while leaving initially unanimous problems
  unchanged at 92.3%.
- **Entropy, not swing, wins on ProceduralMath-60.** Entropy reaches 93.0% at
  43.7k tokens (`f = 0.25`) and 93.3% at 62.2k (`f = 0.50`), versus 91.5% for
  uniform N=5 at 62.3k and 91.7% for full N=8 at 99.5k. Swing scores 91.7% and
  92.1% at those budgets. On 60 problems, 1.67 points is one problem.
- **Adaptive consensus is comparably token-efficient.** Its best GSM8K
  configuration scores 70.0% at 49.9k tokens; on ProceduralMath-60 it reaches
  91.6% at 30.7k tokens and a best of 92.2% at 49.7k. Swing does not dominate
  adaptive stopping, and its 0.0014 mean-AUC edge over entropy is negligible.

<img src="figures/allocation_behavior.png" alt="Where extra samples go at half budget and how accuracy changes for initially unanimous versus contested problems" width="100%">

These are small evaluation sets with wide bootstrap intervals: accuracy
intervals at the 50% budget span roughly 54-82% on GSM8K-50 and 83-98% on
ProceduralMath-60. Treat policy rankings as descriptive and read
[what this does and does not show](#what-this-does-and-does-not-show) before
reusing them.

## Method in one screen

For problem *i*, let `n_a` be the number of valid answers equal to `a`, `V` the
number of valid answers, `U` the number of distinct valid answers, and `l` the
current plurality leader (ties go to the earliest-seen answer). With
`alpha = 0.5`, define the smoothed next-answer distribution

```text
p(a)   = (n_a + alpha) / (V + alpha (U + 1))     for each observed answer a
p_unseen = alpha / (V + alpha (U + 1))
```

and the one-sample **swing probability**

```text
q_i = sum over a != l of p(a) * [ 1    if n_a + 1 >  n_l
                                  0.5  if n_a + 1 == n_l
                                  0    otherwise ]
```

The acquisition score is `q_i / mean_generated_tokens_i`. Each budget policy
consumes the highest-scoring affordable next sample until no eligible sample
fits in the remaining budget. Scores use only observable answers and token
costs; gold answers are never consulted. Full definitions, baselines, bootstrap
procedure, and AUC conventions are in the [research report](docs/research_report.md).

## Quickstart

```bash
# Analysis only: pure Python, NumPy, matplotlib; no model download needed.
pip install -e ".[analysis]"

# Re-simulate every policy from the committed streams (a few seconds).
python -m budgeted_reasoning.cli analyze \
  --streams results/qwen3-0.6b/streams.jsonl \
  --output-dir results/qwen3-0.6b \
  --figures-dir figures \
  --replicates 25 --bootstrap 1000 --seed 2026

# Print the tables used in this README and the research report.
python scripts/summarize_results.py \
  --streams results/qwen3-0.6b/streams.jsonl \
  --summary results/qwen3-0.6b/summary.json \
  --per-problem results/qwen3-0.6b/per_problem.csv

# Run the test suite (no GPU or model weights required).
python -m unittest discover -s tests -v
```

To generate new streams from scratch, install a sampling backend
(`pip install -e ".[mlx]"` on Apple silicon or `pip install -e ".[hf]"` on
CPU/CUDA/MPS) and follow the [reproducibility guide](docs/reproducibility.md).
The reference sampling run is resumable and skips completed problems.

## What is in the repository

```text
benchmarks/
  procedural_math_v1.jsonl     60 template-generated math problems (computed gold answers)
  gsm8k_subset_50.jsonl         50 stratified GSM8K test problems with upstream indices
configs/qwen3_0.6b.toml       generation configuration for the reference run
docs/
  research_report.md           formulation, related work, results, limitations
  benchmark_card.md            dataset provenance, metrics, known limitations
  reproducibility.md           environment, commands, determinism, audit trail
figures/
  budget_accuracy.png          accuracy vs total generated tokens
  allocation_behavior.png      where extra tokens go, by initial agreement
results/qwen3-0.6b/
  streams.jsonl                every sampled chain, parsed answer, token count, seed
  run_metadata.json            generation fingerprint and runtime versions
  summary.json                 all curves, intervals, tables, diagnostics
  curves.csv                   flat curve table for all methods
  table_budget.csv             selected-budget comparison table
  per_problem.csv              per-problem audit table (votes, budget use)
  analysis_metadata.json       input SHA-256 and analysis configuration
  generate.log                 progress log of the reference sampling run
scripts/
  reproduce.sh                 end-to-end command sequence
  build_gsm8k_subset.py        rebuilds the fixed GSM8K subset from upstream
  summarize_results.py         prints Markdown tables from the saved artifacts
src/budgeted_reasoning/
  answers.py                   answer extraction, canonicalization, plurality voting
  streams.py                   stream/problem dataclasses, JSONL schema, validation
  policies.py                  budget policies, adaptive consensus, uniform baselines
  evaluate.py                  paired simulation, bootstrap CIs, AUC, CSV/JSON export
  procedural.py                deterministic ProceduralMath-60 generator
  prompts.py                   prompt template and tokenizer chat-template helper
  generation.py                resumable MLX and Hugging Face sampling backends
  plotting.py                  publication-style figures
  cli.py                       generate-benchmark / generate / analyze commands
tests/                         unittest suite covering every module and committed artifact
```

## What this does and does not show

**It does show** that a global budget can be simulated exactly from a finite set
of pre-generated sample streams, that the shared-prior/per-token formulation
cleanly separates allocation from sampling randomness, and that the full
experiment is reproducible from raw JSONL on a laptop.

**It does not show** that budgeted swing is universally better than
self-consistency or adaptive sampling. This is one 0.6B model in one mode with
one prompt, 8 samples per problem, and a 110-problem evaluation with wide
confidence intervals. Allocation scores are answer-count heuristics, not
correctness predictors. The simulation can only redistribute the eight
pre-generated chains per problem. See
[limitations](docs/research_report.md#7-limitations-and-threats-to-validity)
and the [benchmark card](docs/benchmark_card.md) before reusing these results.

## Citation

```bibtex
@software{jalali2026budgetedreasoning,
  author  = {Ali Jalali},
  title   = {Budgeted Reasoning: A Testbed for Allocating Inference-Time Compute to LLM Reasoning},
  year    = {2026},
  version = {0.1.0},
  license = {MIT},
  url     = {https://github.com/alijalali81/budgeted-reasoning}
}
```

A machine-readable citation is in [`CITATION.cff`](CITATION.cff).

## References

Key background: Wang et al. (2022), self-consistency; Wei et al. (2022),
chain-of-thought prompting; Aggarwal et al. (2023), adaptive consistency; Snell
et al. (2024) and Brown et al. (2024), scaling test-time compute; Cobbe et al.
(2021), GSM8K; Qwen Team (2025), Qwen3. The full list with links to arXiv is in
the [research report](docs/research_report.md#references).

## License and acknowledgments

Code, documentation, and ProceduralMath-60 are released under the [MIT
License](LICENSE). The 50 GSM8K problems are redistributed from the GSM8K test
split (MIT license; Cobbe et al., 2021) with upstream indices retained in each
record. `Qwen/Qwen3-0.6B` is used through its public Hugging Face weights and is
not redistributed here.
