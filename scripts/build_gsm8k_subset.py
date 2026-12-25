#!/usr/bin/env python3
"""Build the fixed 50-problem GSM8K evaluation subset used in this repo.

Usage:
    curl -L https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/test.jsonl \
        -o /tmp/gsm8k_test.jsonl
    python scripts/build_gsm8k_subset.py --raw /tmp/gsm8k_test.jsonl \
        --output benchmarks/gsm8k_subset_50.jsonl --n 50 --seed 2026

The subset is stratified by the number of calculator annotations (``<<...>>``)
in the reference solution, a simple proxy for reasoning depth.  All questions
and answers are from the GSM8K test split (Cobbe et al., 2021; MIT license).
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

LEVEL_NAMES = {1: "easy", 2: "medium", 3: "hard"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", required=True, help="Path to the upstream test.jsonl.")
    parser.add_argument("--output", required=True, help="Output benchmark JSONL path.")
    parser.add_argument("--n", type=int, default=50)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    raw_path = Path(args.raw)
    items = []
    with open(raw_path, "r", encoding="utf-8") as handle:
        for index, line in enumerate(handle):
            if not line.strip():
                continue
            row = json.loads(line)
            full_answer = str(row.get("answer", ""))
            final_answer = full_answer.rsplit("####", 1)[-1].strip().replace(",", "")
            steps = full_answer.count("<<")
            items.append(
                {
                    "index": index,
                    "question": str(row["question"]).strip(),
                    "answer": final_answer,
                    "steps": steps,
                }
            )
    if not items:
        raise SystemExit(f"No records found in {raw_path}")
    if args.n > len(items):
        raise SystemExit(f"Requested {args.n} problems but only {len(items)} are available")

    ordered = sorted(items, key=lambda item: (item["steps"], item["index"]))
    total = len(ordered)
    tiers: dict[int, list[dict]] = {1: [], 2: [], 3: []}
    for rank, item in enumerate(ordered):
        if rank < total / 3:
            level = 1
        elif rank < 2 * total / 3:
            level = 2
        else:
            level = 3
        tiers[level].append(item)

    base, remainder = divmod(args.n, 3)
    quotas = {1: base, 2: base, 3: base}
    for level in (2, 3, 1)[:remainder]:
        quotas[level] += 1

    rng = random.Random(args.seed)
    selected: list[dict] = []
    for level in (1, 2, 3):
        pool = tiers[level]
        chosen = rng.sample(pool, quotas[level])
        for item in chosen:
            selected.append({**item, "level": level})
    selected.sort(key=lambda item: item["index"])

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as handle:
        for item in selected:
            row = {
                "problem_id": f"gsm8k-{item['index']:04d}",
                "benchmark": "gsm8k",
                "category": "gsm8k",
                "level": item["level"],
                "question": item["question"],
                "answer": item["answer"],
                "solution_steps": item["steps"],
                "source": f"openai/grade-school-math test[{item['index']}]",
            }
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    counts = {level: sum(1 for item in selected if item["level"] == level) for level in (1, 2, 3)}
    print(f"Wrote {len(selected)} problems to {output_path}")
    print(
        "Levels: "
        + ", ".join(f"{LEVEL_NAMES[level]}={counts[level]}" for level in (1, 2, 3))
    )
    for level in (1, 2, 3):
        steps = [item["steps"] for item in selected if item["level"] == level]
        print(f"  level {level}: solution steps {min(steps)}-{max(steps)}")


if __name__ == "__main__":
    main()
