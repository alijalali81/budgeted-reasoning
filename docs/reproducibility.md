# Reproducibility guide

This page lists everything needed to regenerate the benchmark suite, sample the
reasoning chains, and rebuild every number and figure in the README.

## Frozen reference run

| Item | Value |
| --- | --- |
| Model | `Qwen/Qwen3-0.6B` (non-thinking mode) |
| Backend | `mlx-lm` on Apple M3 GPU (the `hf` backend is supported too) |
| Samples per problem | 8 |
| Max new tokens per sample | 384 |
| Sampling | temperature 0.7, top-p 0.8, top-k 20 |
| Generation seed | 2026 |
| Prompt | `math-cot-boxed-v1` (`"Put the final answer in \\boxed{}."`) |
| Benchmarks | 50 GSM8K test problems + 60 ProceduralMath problems = 110 |
| Simulation replicates | 25 sample-order permutations after the first 2 samples |
| Bootstrap resamples | 1000 problem-level resamples (percentile 95% CI) |
| Analysis seed | 2026 |

A complete manifest written by the run (with Python/library versions and file
counts) is stored in `results/qwen3-0.6b/run_metadata.json`. The hash of the
input stream file at analysis time is recorded in
`results/qwen3-0.6b/analysis_metadata.json`.

## Environment

- Python 3.10 or newer (the reference run used 3.12).
- Analysis only: `pip install -e ".[analysis]"` (NumPy + matplotlib).
- To sample with Hugging Face Transformers: `pip install -e ".[hf]"`.
- Fast sampling on Apple silicon: `pip install -e ".[mlx]"`.

The package is pure Python; model weights and the heavy backends are optional
and lazily imported, so the simulator, tests, and benchmark generation work
without downloading any model.

## Commands

```bash
# 1. Install (editable) with simulation dependencies.
pip install -e ".[analysis]"

# 2. Regenerate the deterministic procedural suite (bit-identical JSONL).
python -m budgeted_reasoning.cli generate-benchmark \
  --output benchmarks/procedural_math_v1.jsonl

# 3. (Optional) Rebuild the GSM8K evaluation subset from the upstream test split.
curl -L https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/test.jsonl \
  -o /tmp/gsm8k_test.jsonl
python scripts/build_gsm8k_subset.py \
  --raw /tmp/gsm8k_test.jsonl --output benchmarks/gsm8k_subset_50.jsonl --n 50 --seed 2026

# 4. Sample 8 reasoning chains per problem. Resumable; re-run to fill gaps.
#    Requires either the [mlx] or [hf] extra.
python -m budgeted_reasoning.cli generate \
  --config configs/qwen3_0.6b.toml \
  --benchmarks benchmarks/gsm8k_subset_50.jsonl benchmarks/procedural_math_v1.jsonl \
  --output results/qwen3-0.6b/streams.jsonl

# 5. Simulate all policies and write CSV/JSON + figures.
python -m budgeted_reasoning.cli analyze \
  --streams results/qwen3-0.6b/streams.jsonl \
  --output-dir results/qwen3-0.6b \
  --figures-dir figures \
  --replicates 25 --bootstrap 1000 --seed 2026
```

`scripts/reproduce.sh` wraps steps 2, 4, and 5. The analysis is fully
deterministic given `streams.jsonl` and the seeds: it uses only Python's
`random.Random` and NumPy's `default_rng`, never global RNG state or wall-clock
data. Re-running `analyze` on the committed `streams.jsonl` reproduces
`summary.json`, the CSV files, and both PNG figures bit-for-bit on the same
matplotlib version.

## What is and is not bit-reproducible

- **Fully deterministic:** benchmark generation, prompt strings, answer
  extraction, voting, policy simulation, bootstrap intervals, tables, and
  figures given the stream file.
- **Deterministic given the same backend:** sampling is seeded per problem and
  the seed is recorded with every sample. Exact token-for-token reproduction of
  sampling across different hardware, BLAS libraries, or MLX/Transformers
  versions is not guaranteed; expect small floating-point differences.
- **One-time sampling artifact:** `results/qwen3-0.6b/streams.jsonl` is
  committed so that reviewers can rerun the analysis in seconds and so that
  every reported number has a fixed audit trail.

## Costs and runtime

The reference sampling run produced 880 completions totaling roughly
0.2 million generated tokens on a single Apple M3 (no external API calls). The
simulation step (25 permutations x 21 budgets x 4 policies x 110 problems,
plus baselines) runs in a few seconds on a laptop CPU and needs no GPU. The
wall-clock printed in `run_metadata.json` is elapsed process time and includes
a laptop suspend during the original run; throughput while active was roughly
50-90 generated tokens/second with batched MLX decoding.

## Common pitfalls

- **Tokenizer chat templates.** Qwen3 tokenizers accept `enable_thinking=False`
  to disable the thinking prefix. Prompt formatting and the resulting
  `prompt_version` are recorded in the stream file; changing the system prompt
  changes the experiment.
- **Answer extraction.** `extract_answer` prefers the last `\\boxed{...}`, then
  the last explicit `final answer is ...` / `answer:` marker (numeric only),
  then the last number in the completion. Echoed placeholder text such as
  `<number>` is treated as unparseable, never as a correct answer.
- **Top-k units.** `mlx-lm` and Transformers both interpret `top_k=20` as the
  same integer cutoff, but their sampling kernels are separate implementations.
- **Resuming.** Use the same config; the loader refuses to append to a file
  whose recorded generation settings differ. A truncated final line is
  detected, dropped, and regenerated.
- **Percentiles.** Confidence intervals are 2.5/97.5 percentiles of 1000
  problem-level bootstrap resamples, so they resample problems, not individual
  samples.

## Audit trail

| Artifact | What it contains |
| --- | --- |
| `results/qwen3-0.6b/run_metadata.json` | Fingerprint, runtime versions, totals |
| `results/qwen3-0.6b/generate.log` | Progress log of the reference sampling run |
| `results/qwen3-0.6b/analysis_metadata.json` | Input SHA-256, seeds, output list |
| `results/qwen3-0.6b/streams.jsonl` | Every sampled chain, parsed answer, token count |
| `results/qwen3-0.6b/summary.json` | Full curves, intervals, tables, diagnostics |
| `results/qwen3-0.6b/curves.csv` | Flat curve points for all methods |
| `results/qwen3-0.6b/table_budget.csv` | Selected-budget comparison table |
| `results/qwen3-0.6b/per_problem.csv` | Per-problem audit table (votes, budget use) |
| `figures/budget_accuracy.png` | Accuracy vs total generated tokens |
| `figures/allocation_behavior.png` | Allocation and accuracy by initial agreement |

## License notes

The code and procedural benchmark are MIT licensed. The GSM8K subset is
derived from the GSM8K test split (Cobbe et al., 2021), which is distributed
under the MIT license; each record keeps its upstream index in `source`.
Model weights are governed by the Qwen3-0.6B license and are not redistributed
in this repository.
