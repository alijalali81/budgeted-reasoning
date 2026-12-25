#!/usr/bin/env bash
set -euo pipefail

# Materialize the deterministic procedural benchmark.
python -m budgeted_reasoning.cli generate-benchmark \
  --output benchmarks/procedural_math_v1.jsonl

# Optional: regenerate the GSM8K subset from the upstream test split.
# curl -L "https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/test.jsonl" \
#   -o /tmp/gsm8k_test.jsonl
# python scripts/build_gsm8k_subset.py --raw /tmp/gsm8k_test.jsonl \
#   --output benchmarks/gsm8k_subset_50.jsonl --n 50 --seed 2026

# Sample 8 chains for each of the 110 problems (resumable).
# Uses MLX on Apple silicon when installed, otherwise Hugging Face Transformers.
python -m budgeted_reasoning.cli generate \
  --config configs/qwen3_0.6b.toml \
  --benchmarks benchmarks/gsm8k_subset_50.jsonl benchmarks/procedural_math_v1.jsonl \
  --output results/qwen3-0.6b/streams.jsonl

# Simulate every policy, write CSV/JSON artifacts and figures.
python -m budgeted_reasoning.cli analyze \
  --streams results/qwen3-0.6b/streams.jsonl \
  --output-dir results/qwen3-0.6b \
  --figures-dir figures \
  --replicates 25 --bootstrap 1000 --seed 2026

# Human-readable Markdown tables from the saved artifacts.
python scripts/summarize_results.py \
  --streams results/qwen3-0.6b/streams.jsonl \
  --summary results/qwen3-0.6b/summary.json \
  --per-problem results/qwen3-0.6b/per_problem.csv
