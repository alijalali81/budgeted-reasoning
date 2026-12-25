"""Budget curves, bootstrap intervals, and result artifacts.

The evaluation is a paired simulation over pre-generated sample streams.  For
each benchmark we:

1. fix the first two samples of every problem (the shared prior);
2. build replicate streams by permuting each problem's remaining samples;
3. simulate every policy on the same replicate streams;
4. average accuracy over replicates and bootstrap over problems for intervals.
"""

from __future__ import annotations

import csv
import json
import math
import random
from collections import OrderedDict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from .answers import majority_vote
from .policies import (
    ADAPTIVE_CONFIGS,
    PolicyResult,
    permute_problem_streams,
    run_adaptive_consensus,
    run_budget_policy,
    run_uniform,
)
from .streams import ProblemStream

__all__ = [
    "BUDGET_FRACTIONS",
    "BUDGET_POLICIES",
    "POLICY_LABELS",
    "TABLE_FRACTIONS",
    "analyze_streams",
    "write_curve_csv",
    "write_per_problem_csv",
    "write_summary",
    "write_table_csv",
]

BUDGET_POLICIES = ("swing", "entropy", "margin", "random")
BUDGET_FRACTIONS: tuple[float, ...] = tuple(round(i / 20, 2) for i in range(21))
TABLE_FRACTIONS: tuple[float, ...] = (0.0, 0.25, 0.5, 0.75, 1.0)
POLICY_LABELS = {
    "single": "Single sample",
    "uniform": "Uniform self-consistency",
    "adaptive": "Adaptive consensus",
    "swing": "Budgeted swing (ours)",
    "entropy": "Budgeted entropy",
    "margin": "Budgeted margin",
    "random": "Budgeted random",
}
_TABLE_INDEX = {round(fraction, 10): index for index, fraction in enumerate(BUDGET_FRACTIONS)}

try:  # NumPy 2.x
    _trapezoid = np.trapezoid
except AttributeError:  # pragma: no cover - NumPy 1.x fallback
    _trapezoid = np.trapz


def _group_by_benchmark(
    streams: Sequence[ProblemStream],
) -> OrderedDict[str, list[ProblemStream]]:
    groups: OrderedDict[str, list[ProblemStream]] = OrderedDict()
    for stream in streams:
        groups.setdefault(stream.benchmark, []).append(stream)
    if not groups:
        raise ValueError("No streams supplied")
    for benchmark, problems in groups.items():
        counts = {len(problem.samples) for problem in problems}
        if len(counts) != 1:
            raise ValueError(
                f"Benchmark {benchmark!r} has unequal sample counts per problem: {sorted(counts)}"
            )
        if next(iter(counts)) < 2:
            raise ValueError(f"Benchmark {benchmark!r} needs at least 2 samples per problem")
    return groups


def _display_name(benchmark: str) -> str:
    if benchmark == "gsm8k":
        return "GSM8K subset"
    if benchmark == "procedural_math_v1":
        return "ProceduralMath-60"
    return benchmark


def _correctness(result: PolicyResult, gold: Sequence[str]) -> np.ndarray:
    return np.fromiter(
        (prediction == answer for prediction, answer in zip(result.predictions, gold)),
        dtype=bool,
        count=len(gold),
    )


def _bootstrap_metrics(
    correct: np.ndarray,
    bootstrap_indices: np.ndarray,
) -> dict[str, float]:
    """Aggregate correctness of shape ``(replicates, problems)``."""
    if correct.ndim != 2:
        raise ValueError("correct must have shape (replicates, problems)")
    per_rep = correct.mean(axis=1)
    per_problem = correct.mean(axis=0)
    boot = per_problem[bootstrap_indices].mean(axis=1)
    ci_low, ci_high = np.percentile(boot, [2.5, 97.5])
    return {
        "accuracy": float(per_rep.mean()),
        "ci_low": float(ci_low),
        "ci_high": float(ci_high),
        "shuffle_sd": float(per_rep.std(ddof=1)) if len(per_rep) > 1 else 0.0,
    }


def _safe_mean_std(values: np.ndarray) -> tuple[float, float]:
    flat = np.asarray(values, dtype=float).ravel()
    mean = float(flat.mean())
    std = float(flat.std(ddof=1)) if len(flat) > 1 else 0.0
    return mean, std


def _curve_auc(fractions: Sequence[float], accuracies: Sequence[float]) -> float:
    return float(_trapezoid(np.asarray(accuracies), np.asarray(fractions)))


def _initial_group(problem: ProblemStream) -> str:
    first_two = problem.samples[:2]
    if all(sample.answer is not None for sample in first_two) and first_two[0].answer == first_two[1].answer:
        return "unanimous"
    return "contested"


def _evaluate_benchmark(
    benchmark: str,
    problems: Sequence[ProblemStream],
    *,
    n_replicates: int,
    seed: int,
    n_bootstrap: int,
) -> tuple[dict[str, Any], dict[str, Any]]:
    n_problems = len(problems)
    n_samples = len(problems[0].samples)
    gold = [problem.gold for problem in problems]
    base_tokens = sum(sample.tokens for problem in problems for sample in problem.samples[:2])
    max_tokens = sum(sample.tokens for problem in problems for sample in problem.samples)
    budgets = [
        round(base_tokens + fraction * (max_tokens - base_tokens))
        for fraction in BUDGET_FRACTIONS
    ]
    if n_replicates < 1:
        raise ValueError("n_replicates must be at least 1")
    if n_bootstrap < 1:
        raise ValueError("n_bootstrap must be at least 1")

    token_counts = np.asarray(
        [sample.tokens for problem in problems for sample in problem.samples], dtype=float
    )
    token_stats = {
        "mean": float(token_counts.mean()),
        "median": float(np.median(token_counts)),
        "min": int(token_counts.min()),
        "max": int(token_counts.max()),
    }

    replicate_rng = random.Random(seed)
    replicates = [
        permute_problem_streams(problems, replicate_rng, keep_first=2)
        for _ in range(n_replicates)
    ]
    bootstrap_rng = np.random.default_rng(seed + 17)
    bootstrap_indices = bootstrap_rng.integers(0, n_problems, size=(n_bootstrap, n_problems))

    single_correct = np.zeros((n_replicates, n_problems), dtype=bool)
    uniform_correct = np.zeros((n_replicates, n_samples + 1, n_problems), dtype=bool)
    uniform_tokens = np.zeros((n_replicates, n_samples + 1), dtype=float)
    adaptive_correct = np.zeros(
        (len(ADAPTIVE_CONFIGS), n_replicates, n_problems), dtype=bool
    )
    adaptive_tokens = np.zeros((len(ADAPTIVE_CONFIGS), n_replicates), dtype=float)
    budget_correct = {
        policy: np.zeros(
            (len(BUDGET_FRACTIONS), n_replicates, n_problems), dtype=bool
        )
        for policy in BUDGET_POLICIES
    }
    budget_tokens = {
        policy: np.zeros((len(BUDGET_FRACTIONS), n_replicates), dtype=float)
        for policy in BUDGET_POLICIES
    }
    budget_used = {
        policy: np.zeros(
            (len(BUDGET_FRACTIONS), n_replicates, n_problems), dtype=np.int16
        )
        for policy in BUDGET_POLICIES
    }

    for replicate_index, replicate in enumerate(replicates):
        for n in range(1, n_samples + 1):
            result = run_uniform(replicate, n)
            uniform_correct[replicate_index, n] = _correctness(result, gold)
            uniform_tokens[replicate_index, n] = float(result.tokens)
        single_correct[replicate_index] = uniform_correct[replicate_index, 1]

        for config_index, (threshold, min_votes) in enumerate(ADAPTIVE_CONFIGS):
            result = run_adaptive_consensus(replicate, threshold, min_votes)
            adaptive_correct[config_index, replicate_index] = _correctness(result, gold)
            adaptive_tokens[config_index, replicate_index] = float(result.tokens)

        for fraction_index, budget in enumerate(budgets):
            for policy_index, policy in enumerate(BUDGET_POLICIES):
                policy_rng = random.Random(
                    seed * 1_000_003
                    + replicate_index * 1_009
                    + fraction_index * 31
                    + policy_index
                )
                result = run_budget_policy(
                    replicate,
                    budget,
                    policy,
                    min_samples=2,
                    rng=policy_rng,
                )
                budget_correct[policy][fraction_index, replicate_index] = _correctness(
                    result, gold
                )
                budget_tokens[policy][fraction_index, replicate_index] = float(result.tokens)
                budget_used[policy][fraction_index, replicate_index] = np.asarray(
                    result.used_samples, dtype=np.int16
                )

    single_tokens = float(sum(problem.samples[0].tokens for problem in problems))
    single = {
        "tokens": single_tokens,
        **_bootstrap_metrics(single_correct, bootstrap_indices),
    }

    uniform_points: list[dict[str, Any]] = []
    for n in range(1, n_samples + 1):
        mean_tokens, tokens_sd = _safe_mean_std(uniform_tokens[:, n])
        uniform_points.append(
            {
                "n": n,
                "setting": f"n={n}",
                "tokens": mean_tokens,
                "tokens_sd": tokens_sd,
                **_bootstrap_metrics(uniform_correct[:, n, :], bootstrap_indices),
            }
        )

    adaptive_points: list[dict[str, Any]] = []
    for config_index, (threshold, min_votes) in enumerate(ADAPTIVE_CONFIGS):
        mean_tokens, tokens_sd = _safe_mean_std(adaptive_tokens[config_index])
        adaptive_points.append(
            {
                "threshold": threshold,
                "min_votes": min_votes,
                "setting": f"tau={threshold:.2f},m={min_votes}",
                "tokens": mean_tokens,
                "tokens_sd": tokens_sd,
                **_bootstrap_metrics(adaptive_correct[config_index], bootstrap_indices),
            }
        )

    budget_curves: dict[str, list[dict[str, Any]]] = {}
    for policy in BUDGET_POLICIES:
        points: list[dict[str, Any]] = []
        for fraction_index, fraction in enumerate(BUDGET_FRACTIONS):
            mean_tokens, tokens_sd = _safe_mean_std(budget_tokens[policy][fraction_index])
            points.append(
                {
                    "policy": policy,
                    "setting": f"f={fraction:.2f}",
                    "budget_fraction": fraction,
                    "limit_tokens": int(budgets[fraction_index]),
                    "tokens": mean_tokens,
                    "tokens_sd": tokens_sd,
                    **_bootstrap_metrics(
                        budget_correct[policy][fraction_index], bootstrap_indices
                    ),
                }
            )
        budget_curves[policy] = points

    auc: dict[str, float] = {
        policy: _curve_auc(
            BUDGET_FRACTIONS, [point["accuracy"] for point in budget_curves[policy]]
        )
        for policy in BUDGET_POLICIES
    }
    uniform_x = [
        (point["tokens"] - base_tokens) / max(max_tokens - base_tokens, 1)
        for point in uniform_points[1:]
    ]
    uniform_y = [point["accuracy"] for point in uniform_points[1:]]
    order = np.argsort(uniform_x)
    uniform_auc = _curve_auc(np.asarray(uniform_x)[order], np.asarray(uniform_y)[order])

    # Table at selected budget fractions: all budget policies and uniform-N.
    table: list[dict[str, Any]] = []
    for table_fraction in TABLE_FRACTIONS:
        fraction_index = _TABLE_INDEX[round(table_fraction, 10)]
        budget = budgets[fraction_index]
        for policy in BUDGET_POLICIES:
            point = budget_curves[policy][fraction_index]
            table.append(
                {
                    "budget_fraction": table_fraction,
                    "limit_tokens": int(budget),
                    "policy": policy,
                    "setting": f"f={table_fraction:.2f}",
                    "tokens": point["tokens"],
                    "accuracy": point["accuracy"],
                    "ci_low": point["ci_low"],
                    "ci_high": point["ci_high"],
                }
            )
        fitting = [point for point in uniform_points[1:] if point["tokens"] <= budget + 1e-9]
        uniform_choice = fitting[-1] if fitting else uniform_points[1]
        table.append(
            {
                "budget_fraction": table_fraction,
                "limit_tokens": int(budget),
                "policy": "uniform",
                "setting": uniform_choice["setting"],
                "tokens": uniform_choice["tokens"],
                "accuracy": uniform_choice["accuracy"],
                "ci_low": uniform_choice["ci_low"],
                "ci_high": uniform_choice["ci_high"],
            }
        )

    # Allocation diagnostics for the best budget policy at half the budget range.
    best_policy = max(BUDGET_POLICIES, key=lambda policy: (auc[policy], -BUDGET_POLICIES.index(policy)))
    half_fraction = 0.5
    half_fraction_index = _TABLE_INDEX[round(half_fraction, 10)]
    groups = np.asarray([_initial_group(problem) for problem in problems])
    group_labels = ("unanimous", "contested")
    problem_share: dict[str, float] = {}
    sample_share: dict[str, float] = {}
    extra_share: dict[str, float] = {}
    base_accuracy: dict[str, float | None] = {}
    half_accuracy: dict[str, float | None] = {}
    gain_points: dict[str, float | None] = {}

    mean_used = budget_used[best_policy][half_fraction_index].mean(axis=0)
    base_correct = uniform_correct[:, 2, :]
    half_correct = budget_correct[best_policy][half_fraction_index]
    total_used = float(mean_used.sum())
    total_extra = float(np.maximum(mean_used - 2.0, 0.0).sum())

    for group in group_labels:
        mask = groups == group
        count = int(mask.sum())
        problem_share[group] = count / n_problems
        sample_share[group] = (
            float(mean_used[mask].sum() / total_used) if total_used > 0 else None
        )
        extra_share[group] = (
            float(np.maximum(mean_used[mask] - 2.0, 0.0).sum() / total_extra)
            if total_extra > 0
            else None
        )
        if count == 0:
            base_accuracy[group] = None
            half_accuracy[group] = None
            gain_points[group] = None
        else:
            base_value = float(base_correct[:, mask].mean())
            half_value = float(half_correct[:, mask].mean())
            base_accuracy[group] = base_value
            half_accuracy[group] = half_value
            gain_points[group] = (half_value - base_value) * 100.0

    allocation = {
        "policy": best_policy,
        "budget_fraction": half_fraction,
        "limit_tokens": int(budgets[half_fraction_index]),
        "groups": {
            "unanimous_first_two": "both of the first two samples give the same valid answer",
            "contested": "the first two samples disagree or at least one is unparseable",
        },
        "problem_counts": {
            group: int((groups == group).sum()) for group in group_labels
        },
        "problem_share": problem_share,
        "used_sample_share": sample_share,
        "extra_sample_share": extra_share,
        "base_accuracy": base_accuracy,
        "half_budget_accuracy": half_accuracy,
        "gain_points": gain_points,
    }

    uniform_half = next(
        row
        for row in table
        if math.isclose(row["budget_fraction"], half_fraction) and row["policy"] == "uniform"
    )
    uniform_half_n = int(uniform_half["setting"].split("=")[1])

    benchmark_result: dict[str, Any] = {
        "display_name": _display_name(benchmark),
        "n_problems": n_problems,
        "samples_per_problem": n_samples,
        "base_tokens": int(base_tokens),
        "max_tokens": int(max_tokens),
        "sample_token_stats": token_stats,
        "single": single,
        "uniform": uniform_points,
        "adaptive": adaptive_points,
        "budget": budget_curves,
        "auc": auc,
        "uniform_auc": uniform_auc,
        "table": table,
        "allocation": allocation,
        "best_policy": best_policy,
    }
    diagnostics = {
        "uniform_correct": uniform_correct,
        "uniform_tokens": uniform_tokens,
        "budget_correct": budget_correct,
        "budget_used": budget_used,
        "half_index": half_fraction_index,
        "best_policy": best_policy,
        "uniform_half_n": uniform_half_n,
    }
    return benchmark_result, diagnostics


def analyze_streams(
    streams: Sequence[ProblemStream],
    *,
    n_replicates: int = 25,
    seed: int = 2026,
    n_bootstrap: int = 1000,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run the full budget-allocation analysis.

    Returns ``(summary, diagnostics)``.  ``summary`` is JSON-serializable and is
    what the CLI writes to ``summary.json``.  ``diagnostics`` holds per-problem
    arrays used by :func:`write_per_problem_csv`.
    """
    groups = _group_by_benchmark(streams)
    summary: dict[str, Any] = {
        "schema_version": "1.0",
        "config": {
            "n_replicates": n_replicates,
            "seed": seed,
            "n_bootstrap": n_bootstrap,
            "budget_fractions": list(BUDGET_FRACTIONS),
            "table_fractions": list(TABLE_FRACTIONS),
            "budget_policies": list(BUDGET_POLICIES),
            "adaptive_configs": [
                {"threshold": threshold, "min_votes": min_votes}
                for threshold, min_votes in ADAPTIVE_CONFIGS
            ],
            "prior_samples_per_problem": 2,
            "dirichlet_alpha": 0.5,
        },
        "benchmarks": {},
        "overall": {},
    }
    diagnostics: dict[str, Any] = {"benchmarks": {}}

    for benchmark, problems in groups.items():
        result, bench_diagnostics = _evaluate_benchmark(
            benchmark,
            problems,
            n_replicates=n_replicates,
            seed=seed,
            n_bootstrap=n_bootstrap,
        )
        summary["benchmarks"][benchmark] = result
        diagnostics["benchmarks"][benchmark] = {
            **bench_diagnostics,
            "problems": list(problems),
        }

    policies = BUDGET_POLICIES
    summary["overall"] = {
        "mean_auc": {
            policy: float(
                np.mean([summary["benchmarks"][name]["auc"][policy] for name in groups])
            )
            for policy in policies
        },
        "mean_uniform_auc": float(
            np.mean([summary["benchmarks"][name]["uniform_auc"] for name in groups])
        ),
    }
    summary["overall"]["best_policy_by_mean_auc"] = max(
        policies, key=lambda policy: summary["overall"]["mean_auc"][policy]
    )
    return summary, diagnostics


def write_summary(summary: dict[str, Any], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, ensure_ascii=False)
        handle.write("\n")


def write_curve_csv(summary: dict[str, Any], path: str | Path) -> None:
    """Write all curve points (uniform, adaptive, budget policies) to CSV."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "benchmark",
        "family",
        "policy",
        "setting",
        "budget_fraction",
        "limit_tokens",
        "tokens",
        "tokens_sd",
        "accuracy",
        "ci_low",
        "ci_high",
        "shuffle_sd",
    ]
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for benchmark, result in summary["benchmarks"].items():
            base_tokens, max_tokens = result["base_tokens"], result["max_tokens"]
            span = max(max_tokens - base_tokens, 1)
            for point in result["uniform"]:
                writer.writerow(
                    {
                        "benchmark": benchmark,
                        "family": "uniform",
                        "policy": "uniform",
                        "setting": point["setting"],
                        "budget_fraction": (point["tokens"] - base_tokens) / span,
                        "limit_tokens": "",
                        "tokens": point["tokens"],
                        "tokens_sd": point["tokens_sd"],
                        "accuracy": point["accuracy"],
                        "ci_low": point["ci_low"],
                        "ci_high": point["ci_high"],
                        "shuffle_sd": point["shuffle_sd"],
                    }
                )
            for point in result["adaptive"]:
                writer.writerow(
                    {
                        "benchmark": benchmark,
                        "family": "adaptive",
                        "policy": "adaptive",
                        "setting": point["setting"],
                        "budget_fraction": (point["tokens"] - base_tokens) / span,
                        "limit_tokens": "",
                        "tokens": point["tokens"],
                        "tokens_sd": point["tokens_sd"],
                        "accuracy": point["accuracy"],
                        "ci_low": point["ci_low"],
                        "ci_high": point["ci_high"],
                        "shuffle_sd": point["shuffle_sd"],
                    }
                )
            for policy in BUDGET_POLICIES:
                for point in result["budget"][policy]:
                    writer.writerow(
                        {
                            "benchmark": benchmark,
                            "family": "budget",
                            "policy": policy,
                            "setting": point["setting"],
                            "budget_fraction": point["budget_fraction"],
                            "limit_tokens": point["limit_tokens"],
                            "tokens": point["tokens"],
                            "tokens_sd": point["tokens_sd"],
                            "accuracy": point["accuracy"],
                            "ci_low": point["ci_low"],
                            "ci_high": point["ci_high"],
                            "shuffle_sd": point["shuffle_sd"],
                        }
                    )


def write_table_csv(summary: dict[str, Any], path: str | Path) -> None:
    """Write the fixed-budget comparison table (selected fractions) to CSV."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "benchmark",
        "budget_fraction",
        "limit_tokens",
        "policy",
        "setting",
        "tokens",
        "accuracy",
        "ci_low",
        "ci_high",
    ]
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for benchmark, result in summary["benchmarks"].items():
            for row in result["table"]:
                writer.writerow({"benchmark": benchmark, **row})


def write_per_problem_csv(
    summary: dict[str, Any],
    diagnostics: dict[str, Any],
    path: str | Path,
) -> None:
    """Write one audit row per problem with predictions, votes, and allocation."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "benchmark",
        "problem_id",
        "category",
        "level",
        "gold",
        "first_answer",
        "first_correct",
        "two_sample_answer",
        "two_sample_correct",
        "full_sc_answer",
        "full_sc_correct",
        "pass_at_k",
        "correct_samples",
        "valid_samples",
        "n_samples",
        "mean_tokens",
        "total_tokens",
        "first_two_group",
        "best_budget_policy",
        "best_half_budget_samples_mean",
        "best_half_budget_correct_rate",
        "uniform_half_budget_n",
        "uniform_half_budget_correct_rate",
    ]
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for benchmark, bench_diag in diagnostics["benchmarks"].items():
            problems: list[ProblemStream] = bench_diag["problems"]
            best_policy: str = bench_diag["best_policy"]
            half_index: int = bench_diag["half_index"]
            uniform_n: int = bench_diag["uniform_half_n"]
            mean_used = bench_diag["budget_used"][best_policy][half_index].mean(axis=0)
            half_correct_rate = bench_diag["budget_correct"][best_policy][half_index].mean(
                axis=0
            )
            uniform_half_rate = bench_diag["uniform_correct"][:, uniform_n, :].mean(axis=0)
            for index, problem in enumerate(problems):
                samples = problem.samples
                answers = [sample.answer for sample in samples]
                first_answer = answers[0]
                two_answer = majority_vote(answers[:2])
                full_answer = majority_vote(answers)
                writer.writerow(
                    {
                        "benchmark": benchmark,
                        "problem_id": problem.problem_id,
                        "category": problem.category,
                        "level": problem.level,
                        "gold": problem.gold,
                        "first_answer": first_answer or "",
                        "first_correct": first_answer == problem.gold,
                        "two_sample_answer": two_answer or "",
                        "two_sample_correct": two_answer == problem.gold,
                        "full_sc_answer": full_answer or "",
                        "full_sc_correct": full_answer == problem.gold,
                        "pass_at_k": any(sample.correct for sample in samples),
                        "correct_samples": sum(sample.correct for sample in samples),
                        "valid_samples": sum(answer is not None for answer in answers),
                        "n_samples": len(samples),
                        "mean_tokens": sum(sample.tokens for sample in samples) / len(samples),
                        "total_tokens": sum(sample.tokens for sample in samples),
                        "first_two_group": _initial_group(problem),
                        "best_budget_policy": best_policy,
                        "best_half_budget_samples_mean": float(mean_used[index]),
                        "best_half_budget_correct_rate": float(half_correct_rate[index]),
                        "uniform_half_budget_n": uniform_n,
                        "uniform_half_budget_correct_rate": float(uniform_half_rate[index]),
                    }
                )
