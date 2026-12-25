#!/usr/bin/env python3
"""Print Markdown summary tables from the analyzed result artifacts.

Usage:
    python scripts/summarize_results.py \
        --streams results/qwen3-0.6b/streams.jsonl \
        --summary results/qwen3-0.6b/summary.json \
        --per-problem results/qwen3-0.6b/per_problem.csv
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any


def pct(value: float | None) -> str:
    return "n/a" if value is None else f"{100.0 * value:.1f}"


def load_json(path: Path) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--streams", required=True)
    parser.add_argument("--summary", required=True)
    parser.add_argument("--per-problem", required=True)
    args = parser.parse_args()

    summary = load_json(Path(args.summary))
    with open(args.streams, "r", encoding="utf-8") as handle:
        streams = [json.loads(line) for line in handle if line.strip()]
    with open(args.per_problem, "r", encoding="utf-8", newline="") as handle:
        per_problem = list(csv.DictReader(handle))

    print("## Stream overview\n")
    print(
        "| Benchmark | Problems | Samples | Valid parse | Hit 384-token cap | "
        "Mean tokens/sample | First-two unanimous | Single | Pass@K | 2-sample vote | K-sample vote |"
    )
    print("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    by_benchmark: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in streams:
        by_benchmark[row["benchmark"]].append(row)
    for benchmark, rows in by_benchmark.items():
        result = summary["benchmarks"][benchmark]
        samples = [sample for row in rows for sample in row["samples"]]
        valid = sum(sample["answer"] is not None for sample in samples) / len(samples)
        capped = sum(sample["tokens"] >= 384 for sample in samples) / len(samples)
        mean_tokens = sum(sample["tokens"] for sample in samples) / len(samples)
        unanimous = sum(
            row["samples"][0]["answer"] is not None
            and row["samples"][0]["answer"] == row["samples"][1]["answer"]
            for row in rows
        ) / len(rows)
        pass_at_k = sum(any(sample["correct"] for sample in row["samples"]) for row in rows) / len(rows)
        uniform = result["uniform"]
        print(
            f"| {result['display_name']} | {len(rows)} | {len(samples)} | {pct(valid)}% | "
            f"{pct(capped)}% | {mean_tokens:.0f} | {pct(unanimous)}% | "
            f"{pct(result['single']['accuracy'])}% | {pct(pass_at_k)}% | "
            f"{pct(uniform[1]['accuracy'])}% | {pct(uniform[-1]['accuracy'])}% |"
        )

    print("\n## Budget comparison: exact-match accuracy % (mean tokens)\n")
    print(
        "| Benchmark | Fraction | Uniform | Swing | Entropy | Margin | Random |"
    )
    print("| --- | ---: | --- | --- | --- | --- | --- |")
    for benchmark, result in summary["benchmarks"].items():
        by_fraction: dict[float, dict[str, dict[str, Any]]] = defaultdict(dict)
        for row in result["table"]:
            by_fraction[row["budget_fraction"]][row["policy"]] = row
        for fraction in sorted(by_fraction):
            rows = by_fraction[fraction]
            uniform = rows["uniform"]
            uniform_cell = f"{pct(uniform['accuracy'])} ({uniform['setting']}, {uniform['tokens']:.0f})"
            cells = [uniform_cell]
            for policy in ("swing", "entropy", "margin", "random"):
                row = rows[policy]
                cells.append(f"{pct(row['accuracy'])} ({row['tokens']:.0f})")
            print(f"| {result['display_name']} | {fraction:.2f} | " + " | ".join(cells) + " |")

    print("\n## AUC and diagnostics\n")
    print("| Benchmark | Uniform AUC | Swing AUC | Entropy AUC | Margin AUC | Random AUC | Best |")
    print("| --- | ---: | ---: | ---: | ---: | ---: | --- |")
    for benchmark, result in summary["benchmarks"].items():
        cells = [f"{result['uniform_auc']:.4f}"]
        cells += [f"{result['auc'][policy]:.4f}" for policy in ("swing", "entropy", "margin", "random")]
        print(f"| {result['display_name']} | " + " | ".join(cells) + f" | {result['best_policy']} |")
    print(
        "\nOverall mean AUC (budget policies): "
        + ", ".join(f"{key}={value:.4f}" for key, value in summary["overall"]["mean_auc"].items())
        + f"; uniform={summary['overall']['mean_uniform_auc']:.4f}; "
        + f"best={summary['overall']['best_policy_by_mean_auc']}"
    )

    for benchmark, result in summary["benchmarks"].items():
        allocation = result["allocation"]
        print(f"\n### {result['display_name']} allocation at 50% budget ({allocation['policy']})\n")
        print("| First two samples | Problems | Share of problems | Share of extra samples | Base acc | 50% acc | Gain (pp) |")
        print("| --- | ---: | ---: | ---: | ---: | ---: | ---: |")
        for group in ("unanimous", "contested"):
            print(
                f"| {group} | {allocation['problem_counts'][group]} | "
                f"{pct(allocation['problem_share'][group])}% | "
                f"{pct(allocation['extra_sample_share'][group])}% | "
                f"{pct(allocation['base_accuracy'][group])}% | "
                f"{pct(allocation['half_budget_accuracy'][group])}% | "
                f"{allocation['gain_points'][group]:+.1f} |"
            )

    print("\n## Adaptive consensus (best accuracy and lowest-token config)\n")
    print("| Benchmark | Best accuracy config | Accuracy % | Tokens | Lowest-token config | Accuracy % | Tokens |")
    print("| --- | --- | ---: | ---: | --- | --- | ---: |")
    for benchmark, result in summary["benchmarks"].items():
        adaptive = result["adaptive"]
        best = max(adaptive, key=lambda point: (point["accuracy"], -point["tokens"]))
        cheap = min(adaptive, key=lambda point: (point["tokens"], -point["accuracy"]))
        print(
            f"| {result['display_name']} | {best['setting']} | {pct(best['accuracy'])} | {best['tokens']:.0f} | "
            f"{cheap['setting']} | {pct(cheap['accuracy'])} | {cheap['tokens']:.0f} |"
        )

    print("\n## Procedural categories\n")
    categories: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in per_problem:
        if row["benchmark"] == "procedural_math_v1":
            categories[row["category"]].append(row)
    if categories:
        print("| Category | N | Single correct | Full-stream vote correct | Pass@K |")
        print("| --- | ---: | ---: | ---: | ---: |")
        for category in sorted(categories):
            rows = categories[category]
            single = sum(row["first_correct"] == "True" for row in rows) / len(rows)
            full = sum(row["full_sc_correct"] == "True" for row in rows) / len(rows)
            pass_k = sum(row["pass_at_k"] == "True" for row in rows) / len(rows)
            print(
                f"| {category} | {len(rows)} | {pct(single)}% | {pct(full)}% | {pct(pass_k)}% |"
            )


if __name__ == "__main__":
    main()
