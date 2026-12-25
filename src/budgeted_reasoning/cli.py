"""Command-line interface for Budgeted Reasoning."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

try:  # Python 3.11+
    import tomllib
except ModuleNotFoundError:  # pragma: no cover - Python 3.10
    import tomli as tomllib  # type: ignore[no-redef]

from .answers import normalize_answer
from .generation import DEFAULT_GENERATION
from .procedural import (
    PROCEDURAL_BENCHMARK,
    generate_procedural_benchmark,
    procedural_to_benchmark_records,
)
from .streams import file_sha256, load_benchmark, load_streams, write_jsonl

__all__ = ["main"]


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="budgeted-reasoning",
        description="Generate, simulate, and analyze budgeted test-time compute for LLM reasoning.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    benchmark_parser = subparsers.add_parser(
        "generate-benchmark", help="Write the deterministic procedural math benchmark."
    )
    benchmark_parser.add_argument(
        "--output", default="benchmarks/procedural_math_v1.jsonl", help="Output JSONL path."
    )
    benchmark_parser.add_argument("--seed", type=int, default=2026)
    benchmark_parser.add_argument("--per-category", type=int, default=10)
    benchmark_parser.set_defaults(func=_cmd_generate_benchmark)

    generate_parser = subparsers.add_parser(
        "generate", help="Sample reasoning chains from a Hugging Face model."
    )
    generate_parser.add_argument(
        "--benchmarks",
        nargs="+",
        required=True,
        help="Benchmark JSONL file(s); problems are processed in the order given.",
    )
    generate_parser.add_argument(
        "--output",
        default="results/qwen3-0.6b/streams.jsonl",
        help="Output stream JSONL path.",
    )
    generate_parser.add_argument(
        "--config", default="configs/qwen3_0.6b.toml", help="Generation TOML config."
    )
    generate_parser.add_argument("--model-id", default=None)
    generate_parser.add_argument("--backend", default=None, choices=["auto", "hf", "mlx"])
    generate_parser.add_argument("--device", default=None, choices=["auto", "cpu", "mps", "cuda"])
    generate_parser.add_argument("--dtype", default=None, choices=["auto", "float32", "float16", "bfloat16"])
    generate_parser.add_argument("--num-samples", type=int, default=None)
    generate_parser.add_argument("--max-new-tokens", type=int, default=None)
    generate_parser.add_argument("--temperature", type=float, default=None)
    generate_parser.add_argument("--top-p", type=float, default=None)
    generate_parser.add_argument("--top-k", type=int, default=None)
    generate_parser.add_argument("--seed", type=int, default=None)
    generate_parser.add_argument("--generation-batch-size", type=int, default=None)
    generate_parser.add_argument("--enable-thinking", action="store_true", default=None)
    generate_parser.add_argument("--limit", type=int, default=None, help="Only generate first N problems.")
    generate_parser.add_argument(
        "--metadata", default=None, help="Metadata path (default: run_metadata.json next to output)."
    )
    generate_parser.add_argument(
        "--overwrite", action="store_true", help="Delete an existing output file before generating."
    )
    generate_parser.add_argument(
        "--no-resume", action="store_true", help="Fail if the output file already exists."
    )
    generate_parser.set_defaults(func=_cmd_generate)

    analyze_parser = subparsers.add_parser(
        "analyze", help="Simulate policies on sampled streams and write results + figures."
    )
    analyze_parser.add_argument(
        "--streams", default="results/qwen3-0.6b/streams.jsonl", help="Stream JSONL(.gz) path."
    )
    analyze_parser.add_argument(
        "--output-dir", default="results/qwen3-0.6b", help="Directory for CSV/JSON artifacts."
    )
    analyze_parser.add_argument(
        "--figures-dir", default="figures", help="Directory for PNG figures."
    )
    analyze_parser.add_argument("--replicates", type=int, default=25)
    analyze_parser.add_argument("--bootstrap", type=int, default=1000)
    analyze_parser.add_argument("--seed", type=int, default=2026)
    analyze_parser.add_argument(
        "--no-figures", action="store_true", help="Skip matplotlib figure generation."
    )
    analyze_parser.set_defaults(func=_cmd_analyze)
    return parser


def _load_config(path: str | None) -> dict[str, Any]:
    if not path:
        return {}
    path_obj = Path(path)
    if not path_obj.exists():
        raise FileNotFoundError(f"Config file not found: {path}")
    with open(path_obj, "rb") as handle:
        return tomllib.load(handle)


def _flatten_generation_config(config: dict[str, Any]) -> dict[str, Any]:
    flat: dict[str, Any] = {}
    model = config.get("model", {})
    if "id" in model:
        flat["model_id"] = model["id"]
    for key in ("device", "dtype"):
        if key in model:
            flat[key] = model[key]
    generation = config.get("generation", {})
    for key, value in generation.items():
        flat[key] = value
    return flat


def _cmd_generate_benchmark(args: argparse.Namespace) -> int:
    records = generate_procedural_benchmark(seed=args.seed, per_category=args.per_category)
    count = write_jsonl(args.output, procedural_to_benchmark_records(records))
    categories: dict[str, int] = {}
    for record in records:
        categories[record["category"]] = categories.get(record["category"], 0) + 1
    print(f"Wrote {count} {PROCEDURAL_BENCHMARK} problems to {args.output}")
    print("Categories: " + ", ".join(f"{name}={count}" for name, count in categories.items()))
    return 0


def _cmd_generate(args: argparse.Namespace) -> int:
    from .generation import generate_streams

    config = _flatten_generation_config(_load_config(args.config))
    allowed = {
        "model_id",
        "backend",
        "device",
        "dtype",
        "num_samples",
        "max_new_tokens",
        "temperature",
        "top_p",
        "top_k",
        "seed",
        "enable_thinking",
        "prompt_version",
    }
    kwargs: dict[str, Any] = {
        "model_id": DEFAULT_GENERATION["model_id"],
        "backend": DEFAULT_GENERATION["backend"],
        "device": "auto",
        "dtype": "auto",
        "num_samples": DEFAULT_GENERATION["num_samples"],
        "max_new_tokens": DEFAULT_GENERATION["max_new_tokens"],
        "temperature": DEFAULT_GENERATION["temperature"],
        "top_p": DEFAULT_GENERATION["top_p"],
        "top_k": DEFAULT_GENERATION["top_k"],
        "seed": DEFAULT_GENERATION["seed"],
        "enable_thinking": DEFAULT_GENERATION["enable_thinking"],
        "prompt_version": DEFAULT_GENERATION["prompt_version"],
    }
    for key, value in config.items():
        if key not in allowed:
            raise ValueError(f"Unknown generation config key: {key!r}")
        kwargs[key] = value

    overrides = {
        "model_id": args.model_id,
        "backend": args.backend,
        "device": args.device,
        "dtype": args.dtype,
        "num_samples": args.num_samples,
        "max_new_tokens": args.max_new_tokens,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "top_k": args.top_k,
        "seed": args.seed,
        "enable_thinking": args.enable_thinking,
    }
    for key, value in overrides.items():
        if value is not None:
            kwargs[key] = value

    benchmarks: list[dict[str, Any]] = []
    for benchmark_path in args.benchmarks:
        records = load_benchmark(benchmark_path)
        for record in records:
            gold = normalize_answer(record["answer"])
            if gold is None:
                raise ValueError(
                    f"Problem {record['problem_id']!r} has an unparseable answer {record['answer']!r}"
                )
        benchmarks.extend(records)

    output_path = Path(args.output)
    metadata_path = Path(args.metadata) if args.metadata else output_path.parent / "run_metadata.json"
    if args.overwrite and output_path.exists():
        output_path.unlink()
    if args.no_resume and output_path.exists():
        raise FileExistsError(f"Output already exists: {output_path}")

    def report_progress(event: dict[str, Any]) -> None:
        print(
            f"[{event['position']:>3}/{event['total']}] {event['problem_id']}  "
            f"correct={event['correct']}/{event['samples']}  tokens={event['tokens']}  "
            f"elapsed={event['elapsed_seconds']:.0f}s  "
            f"total_tokens={event['cumulative_tokens']}",
            flush=True,
        )

    metadata = generate_streams(
        benchmarks,
        output_path,
        metadata_path=metadata_path,
        limit=args.limit,
        resume=not args.no_resume,
        generation_batch_size=args.generation_batch_size,
        progress=report_progress,
        **kwargs,
    )
    totals = metadata["totals"]
    print(
        f"Generated {totals['problems_generated_this_run']} problem(s) this run; "
        f"file now has {totals['problems']} problems, {totals['samples']} samples, "
        f"{totals['generated_tokens']} completion tokens."
    )
    print(f"Streams:  {output_path}")
    print(f"Metadata: {metadata_path}")
    print(f"Elapsed:  {totals['elapsed_seconds_this_run']:.1f}s this run")
    return 0


def _cmd_analyze(args: argparse.Namespace) -> int:
    from .evaluate import (
        analyze_streams,
        write_curve_csv,
        write_per_problem_csv,
        write_summary,
        write_table_csv,
    )

    streams = load_streams(args.streams)
    summary, diagnostics = analyze_streams(
        streams,
        n_replicates=args.replicates,
        seed=args.seed,
        n_bootstrap=args.bootstrap,
    )
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    figures_dir = Path(args.figures_dir)
    figures_dir.mkdir(parents=True, exist_ok=True)

    write_summary(summary, output_dir / "summary.json")
    write_curve_csv(summary, output_dir / "curves.csv")
    write_table_csv(summary, output_dir / "table_budget.csv")
    write_per_problem_csv(summary, diagnostics, output_dir / "per_problem.csv")

    figures: list[str] = []
    if not args.no_figures:
        from .plotting import plot_allocation_diagnostics, plot_benchmark_curves

        curves_path = plot_benchmark_curves(summary, figures_dir / "budget_accuracy.png")
        allocation_path = plot_allocation_diagnostics(
            summary, figures_dir / "allocation_behavior.png"
        )
        figures = [str(curves_path), str(allocation_path)]

    analysis_metadata = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "input_streams": str(args.streams),
        "input_sha256": file_sha256(args.streams),
        "output_dir": str(output_dir),
        "figures": figures,
        "config": summary["config"],
        "totals": {
            "problems": len(streams),
            "benchmarks": {
                name: result["n_problems"]
                for name, result in summary["benchmarks"].items()
            },
        },
    }
    with open(output_dir / "analysis_metadata.json", "w", encoding="utf-8") as handle:
        json.dump(analysis_metadata, handle, indent=2, ensure_ascii=False)
        handle.write("\n")

    print(f"Analyzed {len(streams)} problems across {len(summary['benchmarks'])} benchmark(s).")
    for benchmark, result in summary["benchmarks"].items():
        auc_text = ", ".join(
            f"{policy}={result['auc'][policy]:.4f}" for policy in result["budget"]
        )
        print(
            f"  {benchmark}: single={result['single']['accuracy']:.3f}, "
            f"uniform@K={result['uniform'][-1]['accuracy']:.3f}, "
            f"uniform_auc={result['uniform_auc']:.4f}, auc({auc_text})"
        )
    print(f"Artifacts: {output_dir}")
    if figures:
        print("Figures:   " + ", ".join(figures))
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except (ValueError, FileNotFoundError, FileExistsError, ImportError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
