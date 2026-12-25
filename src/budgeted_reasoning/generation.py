"""Generation backends for sampling reasoning chains.

Two optional local backends are supported:

* ``mlx``: Apple-silicon GPU inference through ``mlx-lm`` (fastest on a Mac);
* ``hf``: ``transformers`` inference on MPS, CUDA, or CPU.

Heavy dependencies are imported lazily inside :func:`generate_streams`, so the
analysis and simulation code can be used and tested without them.
"""

from __future__ import annotations

import gzip
import importlib.util
import json
import os
import platform
import time
from collections.abc import Callable, Sequence
from datetime import datetime, timezone
from importlib import metadata as importlib_metadata
from pathlib import Path
from typing import Any

from .answers import extract_answer
from .prompts import PROMPT_VERSION, format_prompt
from .streams import SCHEMA_VERSION, canonical_gold

__all__ = [
    "DEFAULT_GENERATION",
    "completion_from_ids",
    "generate_streams",
]

DEFAULT_GENERATION: dict[str, Any] = {
    "model_id": "Qwen/Qwen3-0.6B",
    "backend": "auto",
    "num_samples": 8,
    "max_new_tokens": 384,
    "temperature": 0.7,
    "top_p": 0.8,
    "top_k": 20,
    "seed": 2026,
    "enable_thinking": False,
    "prompt_version": PROMPT_VERSION,
}

ProgressCallback = Callable[[dict[str, Any]], None]


def completion_from_ids(
    token_ids: Sequence[int],
    eos_ids: set[int],
    pad_ids: set[int],
) -> tuple[list[int], int, str]:
    """Trim a generated token sequence at its first stop token.

    Returns ``(content_ids, completion_tokens, finish_reason)``.  An EOS token
    counts as a generated completion token; padding does not.
    """
    for position, token in enumerate(token_ids):
        if token in eos_ids:
            return list(token_ids[:position]), position + 1, "stop"
        if token in pad_ids:
            return list(token_ids[:position]), position, "stop"
    return list(token_ids), len(token_ids), "length"


def _as_int_set(value: object) -> set[int]:
    if value is None:
        return set()
    if isinstance(value, (list, tuple, set)):
        return {int(item) for item in value}
    return {int(value)}


def _package_version(package: str) -> str | None:
    try:
        return importlib_metadata.version(package)
    except importlib_metadata.PackageNotFoundError:
        return None


def _resolve_backend(requested: str) -> str:
    if requested in {"hf", "mlx"}:
        return requested
    if requested != "auto":
        raise ValueError("backend must be one of 'auto', 'hf', or 'mlx'")
    is_apple_silicon = platform.system() == "Darwin" and platform.machine() == "arm64"
    if is_apple_silicon and importlib.util.find_spec("mlx_lm") is not None:
        return "mlx"
    return "hf"


def _set_seed(torch: Any, seed: int) -> None:
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _resolve_device(torch: Any, requested: str) -> str:
    if requested == "auto":
        if torch.backends.mps.is_available():
            return "mps"
        if torch.cuda.is_available():
            return "cuda"
        return "cpu"
    if requested not in {"cpu", "mps", "cuda"}:
        raise ValueError("device must be one of 'auto', 'cpu', 'mps', or 'cuda'")
    return requested


def _resolve_dtype(torch: Any, requested: str, device: str) -> Any:
    choices = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}
    if requested == "auto":
        return torch.bfloat16 if device in {"mps", "cuda"} else torch.float32
    if requested not in choices:
        raise ValueError("dtype must be one of 'auto', 'float32', 'float16', or 'bfloat16'")
    return choices[requested]


def _open_text(path: Path, mode: str):
    """Open a plain or gzip-compressed JSONL path for text I/O."""
    if str(path).endswith(".gz"):
        return gzip.open(path, mode + "t", encoding="utf-8")
    return open(path, mode, encoding="utf-8")


def _load_existing(path: Path) -> tuple[dict[str, dict[str, Any]], bool]:
    """Load existing JSONL records, tolerating a truncated final line."""
    if not path.exists():
        return {}, False
    records: dict[str, dict[str, Any]] = {}
    needs_rewrite = False
    with _open_text(path, "r") as handle:
        for line in handle:
            stripped = line.strip()
            if not stripped:
                continue
            try:
                record = json.loads(stripped)
            except json.JSONDecodeError:
                needs_rewrite = True
                continue
            if "problem_id" in record:
                records[str(record["problem_id"])] = record
            else:
                needs_rewrite = True
    return records, needs_rewrite


def _rewrite_records(path: Path, records: dict[str, dict[str, Any]]) -> None:
    with _open_text(path, "w") as handle:
        for record in records.values():
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def _append_record(path: Path, record: dict[str, Any]) -> None:
    with _open_text(path, "a") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        handle.flush()
        if hasattr(handle, "fileno"):
            os.fsync(handle.fileno())


def _make_row(
    record: dict[str, Any],
    samples: list[dict[str, Any]],
    *,
    model_id: str,
    fingerprint: dict[str, Any],
) -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "problem_id": str(record["problem_id"]),
        "benchmark": str(record["benchmark"]),
        "category": str(record.get("category", "unknown")),
        "level": int(record.get("level", 0)),
        "question": str(record["question"]),
        "gold": canonical_gold(record["answer"]),
        "source": str(record.get("source", "")),
        "model_id": model_id,
        "generation_config": dict(fingerprint),
        "samples": samples,
    }


def _sample_dict(
    index: int,
    seed_value: int,
    text: str,
    gold: str,
    tokens: int,
    finish_reason: str,
) -> dict[str, Any]:
    answer = extract_answer(text)
    return {
        "index": int(index),
        "seed": int(seed_value),
        "text": text,
        "answer": answer,
        "correct": answer is not None and answer == gold,
        "tokens": int(tokens),
        "finish_reason": finish_reason,
    }


def _generate_pending_mlx(
    pending: Sequence[dict[str, Any]],
    indexed: dict[str, int],
    output_path: Path,
    existing: dict[str, dict[str, Any]],
    *,
    model_id: str,
    fingerprint: dict[str, Any],
    num_samples: int,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    top_k: int,
    seed: int,
    enable_thinking: bool,
    progress: ProgressCallback | None,
) -> dict[str, Any]:
    try:
        import mlx.core as mx
        from mlx_lm import batch_generate, load
        from mlx_lm.sample_utils import make_sampler
    except ImportError as exc:  # pragma: no cover - depends on optional extras
        raise ImportError(
            "The MLX backend requires 'mlx-lm'. Install it with: pip install 'mlx-lm>=0.28'"
        ) from exc

    model, tokenizer = load(model_id)
    sampler = make_sampler(
        temp=temperature,
        top_p=top_p,
        top_k=max(0, top_k),
    )
    started = time.time()
    generated_tokens = 0

    for position, record in enumerate(pending, start=1):
        problem_id = str(record["problem_id"])
        problem_index = indexed[problem_id]
        gold = canonical_gold(record["answer"])
        prompt = format_prompt(tokenizer, str(record["question"]), enable_thinking=enable_thinking)
        prompt_ids = tokenizer.encode(prompt, add_special_tokens=False)
        seed_value = seed + problem_index * 10_000
        mx.random.seed(seed_value)
        batch = batch_generate(
            model,
            tokenizer,
            [prompt_ids] * num_samples,
            max_tokens=max_new_tokens,
            sampler=sampler,
            return_token_ids=True,
            completion_batch_size=max(32, min(num_samples, 64)),
            prefill_batch_size=8,
        )
        samples: list[dict[str, Any]] = []
        for sample_index, (text, token_ids) in enumerate(zip(batch.texts, batch.token_ids)):
            cleaned = text.strip()
            hit_limit = len(token_ids) >= max_new_tokens
            tokens = len(token_ids) + (0 if hit_limit else 1)
            samples.append(
                _sample_dict(
                    sample_index,
                    seed_value,
                    cleaned,
                    gold,
                    tokens,
                    "length" if hit_limit else "stop",
                )
            )
        _append_record(
            output_path,
            _make_row(record, samples, model_id=model_id, fingerprint=fingerprint),
        )
        existing[problem_id] = _make_row(
            record, samples, model_id=model_id, fingerprint=fingerprint
        )
        problem_tokens = sum(sample["tokens"] for sample in samples)
        generated_tokens += problem_tokens
        if progress is not None:
            progress(
                {
                    "backend": "mlx",
                    "position": position,
                    "total": len(pending),
                    "problem_id": problem_id,
                    "correct": sum(sample["correct"] for sample in samples),
                    "samples": num_samples,
                    "tokens": problem_tokens,
                    "cumulative_tokens": generated_tokens,
                    "elapsed_seconds": time.time() - started,
                }
            )

    return {
        "backend": "mlx",
        "device": "apple-silicon-gpu",
        "mlx": _package_version("mlx"),
        "mlx_lm": _package_version("mlx-lm"),
    }


def _generate_pending_hf(
    pending: Sequence[dict[str, Any]],
    indexed: dict[str, int],
    output_path: Path,
    existing: dict[str, dict[str, Any]],
    *,
    model_id: str,
    fingerprint: dict[str, Any],
    num_samples: int,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    top_k: int,
    seed: int,
    enable_thinking: bool,
    device: str,
    dtype: str,
    batch_size: int,
    progress: ProgressCallback | None,
) -> dict[str, Any]:
    try:
        import torch
        import transformers
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:  # pragma: no cover - depends on optional extras
        raise ImportError(
            "The HF backend requires torch and transformers. Install them with: "
            "pip install -e '.[hf]'"
        ) from exc

    device_used = _resolve_device(torch, device)
    torch_dtype = _resolve_dtype(torch, dtype, device_used)
    tokenizer = AutoTokenizer.from_pretrained(model_id, padding_side="left")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    try:
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            dtype=torch_dtype,
            low_cpu_mem_usage=True,
        )
    except TypeError:  # pragma: no cover - compatibility with older transformers
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            torch_dtype=torch_dtype,
            low_cpu_mem_usage=True,
        )
    model = model.to(device_used)
    model.eval()
    eos_ids = _as_int_set(tokenizer.eos_token_id)
    pad_ids = _as_int_set(tokenizer.pad_token_id)
    if not eos_ids:
        raise ValueError("Tokenizer has no eos_token_id")

    started = time.time()
    generated_tokens = 0
    for position, record in enumerate(pending, start=1):
        problem_id = str(record["problem_id"])
        problem_index = indexed[problem_id]
        gold = canonical_gold(record["answer"])
        prompt = format_prompt(tokenizer, str(record["question"]), enable_thinking=enable_thinking)
        inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(device_used)
        prompt_len = int(inputs["input_ids"].shape[1])
        samples: list[dict[str, Any]] = []
        for start in range(0, num_samples, batch_size):
            chunk_count = min(batch_size, num_samples - start)
            sample_seed = seed + problem_index * 10_000 + start
            _set_seed(torch, sample_seed)
            generate_kwargs: dict[str, Any] = {
                "max_new_tokens": max_new_tokens,
                "do_sample": True,
                "temperature": temperature,
                "top_p": top_p,
                "num_return_sequences": chunk_count,
                "pad_token_id": tokenizer.pad_token_id,
                "eos_token_id": tokenizer.eos_token_id,
            }
            if top_k > 0:
                generate_kwargs["top_k"] = top_k
            with torch.inference_mode():
                output_ids = model.generate(**inputs, **generate_kwargs)
            generated = output_ids[:, prompt_len:]
            for offset in range(chunk_count):
                token_ids = [int(token) for token in generated[offset].tolist()]
                content_ids, token_count, finish_reason = completion_from_ids(
                    token_ids, eos_ids, pad_ids
                )
                text = tokenizer.decode(content_ids, skip_special_tokens=True).strip()
                samples.append(
                    _sample_dict(
                        start + offset,
                        sample_seed,
                        text,
                        gold,
                        token_count,
                        finish_reason,
                    )
                )
        row = _make_row(record, samples, model_id=model_id, fingerprint=fingerprint)
        _append_record(output_path, row)
        existing[problem_id] = row
        problem_tokens = sum(sample["tokens"] for sample in samples)
        generated_tokens += problem_tokens
        if progress is not None:
            progress(
                {
                    "backend": "hf",
                    "position": position,
                    "total": len(pending),
                    "problem_id": problem_id,
                    "correct": sum(sample["correct"] for sample in samples),
                    "samples": num_samples,
                    "tokens": problem_tokens,
                    "cumulative_tokens": generated_tokens,
                    "elapsed_seconds": time.time() - started,
                }
            )

    return {
        "backend": "hf",
        "device": device_used,
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "dtype": str(torch_dtype),
        "mps_available": bool(torch.backends.mps.is_available()),
        "cuda_available": bool(torch.cuda.is_available()),
    }


def generate_streams(
    benchmarks: Sequence[dict[str, Any]],
    output_path: str | Path,
    *,
    model_id: str = DEFAULT_GENERATION["model_id"],
    backend: str = DEFAULT_GENERATION["backend"],
    num_samples: int = DEFAULT_GENERATION["num_samples"],
    max_new_tokens: int = DEFAULT_GENERATION["max_new_tokens"],
    temperature: float = DEFAULT_GENERATION["temperature"],
    top_p: float = DEFAULT_GENERATION["top_p"],
    top_k: int = DEFAULT_GENERATION["top_k"],
    seed: int = DEFAULT_GENERATION["seed"],
    enable_thinking: bool = DEFAULT_GENERATION["enable_thinking"],
    prompt_version: str = DEFAULT_GENERATION["prompt_version"],
    device: str = "auto",
    dtype: str = "auto",
    limit: int | None = None,
    resume: bool = True,
    generation_batch_size: int | None = None,
    metadata_path: str | Path | None = None,
    progress: ProgressCallback | None = None,
) -> dict[str, Any]:
    """Sample ``num_samples`` completions per benchmark problem and save JSONL.

    Records are appended after each problem, so an interrupted run can resume.
    Sampling seeds are derived from the problem's index in the supplied
    benchmark sequence, which keeps them stable across resumes.
    """
    if num_samples < 1:
        raise ValueError("num_samples must be at least 1")
    if max_new_tokens < 1:
        raise ValueError("max_new_tokens must be at least 1")
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    if not 0.0 < top_p <= 1.0:
        raise ValueError("top_p must be in (0, 1]")
    if top_k < 0:
        raise ValueError("top_k must be non-negative")
    if limit is not None and limit < 1:
        raise ValueError("limit must be positive when provided")
    if prompt_version != PROMPT_VERSION:
        raise ValueError(
            f"Unsupported prompt_version {prompt_version!r}; current is {PROMPT_VERSION!r}"
        )
    batch_size = generation_batch_size or num_samples
    if batch_size < 1:
        raise ValueError("generation_batch_size must be at least 1")

    resolved_backend = _resolve_backend(backend)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path = Path(metadata_path) if metadata_path else output_path.parent / "run_metadata.json"

    fingerprint = {
        "model_id": model_id,
        "backend": backend,
        "num_samples": int(num_samples),
        "max_new_tokens": int(max_new_tokens),
        "temperature": float(temperature),
        "top_p": float(top_p),
        "top_k": int(top_k),
        "seed": int(seed),
        "enable_thinking": bool(enable_thinking),
        "prompt_version": prompt_version,
    }

    existing: dict[str, dict[str, Any]] = {}
    if output_path.exists():
        if not resume:
            raise FileExistsError(f"Output exists and resume=False: {output_path}")
        existing, needs_rewrite = _load_existing(output_path)
        for problem_id, record in existing.items():
            stored = record.get("generation_config", {})
            mismatch = {
                key: (stored.get(key), value)
                for key, value in fingerprint.items()
                if stored.get(key) != value
            }
            if mismatch:
                raise ValueError(
                    f"Existing record {problem_id!r} uses different generation settings: {mismatch}"
                )
        if needs_rewrite:
            _rewrite_records(output_path, existing)

    selected = list(benchmarks[:limit] if limit is not None else benchmarks)
    indexed = {str(record["problem_id"]): index for index, record in enumerate(selected)}
    pending = [record for record in selected if str(record["problem_id"]) not in existing]
    started = time.time()
    runtime: dict[str, Any]

    if pending:
        if resolved_backend == "mlx":
            runtime = _generate_pending_mlx(
                pending,
                indexed,
                output_path,
                existing,
                model_id=model_id,
                fingerprint=fingerprint,
                num_samples=num_samples,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                seed=seed,
                enable_thinking=enable_thinking,
                progress=progress,
            )
        else:
            runtime = _generate_pending_hf(
                pending,
                indexed,
                output_path,
                existing,
                model_id=model_id,
                fingerprint=fingerprint,
                num_samples=num_samples,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                seed=seed,
                enable_thinking=enable_thinking,
                device=device,
                dtype=dtype,
                batch_size=batch_size,
                progress=progress,
            )
    else:
        runtime = {"backend": resolved_backend, "device": "not-loaded"}

    all_records, needs_rewrite = _load_existing(output_path)
    if needs_rewrite:
        _rewrite_records(output_path, all_records)
    records_in_file = list(all_records.values())
    elapsed = time.time() - started
    benchmark_counts: dict[str, int] = {}
    for record in records_in_file:
        benchmark = str(record.get("benchmark", "unknown"))
        benchmark_counts[benchmark] = benchmark_counts.get(benchmark, 0) + 1

    base_runtime: dict[str, Any] = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "backend": resolved_backend,
    }
    for package in ("torch", "transformers", "mlx", "mlx-lm", "numpy"):
        base_runtime[package] = _package_version(package)
    base_runtime.update(runtime)
    metadata = {
        "schema_version": SCHEMA_VERSION,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "generation_config": fingerprint,
        "resolved_backend": resolved_backend,
        "runtime": base_runtime,
        "totals": {
            "problems": len(records_in_file),
            "samples": sum(len(record.get("samples", [])) for record in records_in_file),
            "generated_tokens": sum(
                int(sample["tokens"])
                for record in records_in_file
                for sample in record.get("samples", [])
            ),
            "problems_generated_this_run": len(pending),
            "elapsed_seconds_this_run": round(elapsed, 2),
        },
        "benchmark_counts": benchmark_counts,
        "output_file": str(output_path),
        "output_bytes": output_path.stat().st_size if output_path.exists() else 0,
    }
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    with open(metadata_path, "w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2, ensure_ascii=False)
        handle.write("\n")
    return metadata
