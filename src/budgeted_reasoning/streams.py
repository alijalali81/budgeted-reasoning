"""Data structures and JSONL I/O for benchmark problems and sampled streams."""

from __future__ import annotations

import gzip
import hashlib
import json
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .answers import normalize_answer

__all__ = [
    "SCHEMA_VERSION",
    "ProblemStream",
    "Sample",
    "canonical_gold",
    "file_sha256",
    "load_benchmark",
    "load_streams",
    "save_streams",
    "write_jsonl",
]

SCHEMA_VERSION = "1.0"


@dataclass(frozen=True)
class Sample:
    """One sampled reasoning chain and its parsed outcome."""

    index: int
    text: str
    answer: str | None
    correct: bool
    tokens: int
    seed: int | None = None
    finish_reason: str = "stop"

    def to_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "seed": self.seed,
            "text": self.text,
            "answer": self.answer,
            "correct": self.correct,
            "tokens": self.tokens,
            "finish_reason": self.finish_reason,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Sample:
        return cls(
            index=int(data.get("index", 0)),
            text=str(data.get("text", "")),
            answer=data.get("answer"),
            correct=bool(data.get("correct", False)),
            tokens=int(data["tokens"]),
            seed=data.get("seed"),
            finish_reason=str(data.get("finish_reason", "stop")),
        )


@dataclass
class ProblemStream:
    """A problem together with an ordered stream of sampled chains."""

    problem_id: str
    benchmark: str
    question: str
    gold: str
    samples: list[Sample]
    category: str = "unknown"
    level: int = 0
    source: str = ""
    model_id: str = ""
    generation_config: dict[str, Any] = field(default_factory=dict)

    def to_record(self) -> dict[str, Any]:
        return {
            "schema_version": SCHEMA_VERSION,
            "problem_id": self.problem_id,
            "benchmark": self.benchmark,
            "category": self.category,
            "level": self.level,
            "question": self.question,
            "gold": self.gold,
            "source": self.source,
            "model_id": self.model_id,
            "generation_config": self.generation_config,
            "samples": [sample.to_dict() for sample in self.samples],
        }

    @classmethod
    def from_record(cls, data: dict[str, Any]) -> ProblemStream:
        return cls(
            problem_id=str(data["problem_id"]),
            benchmark=str(data["benchmark"]),
            question=str(data["question"]),
            gold=str(data["gold"]),
            samples=[Sample.from_dict(row) for row in data["samples"]],
            category=str(data.get("category", "unknown")),
            level=int(data.get("level", 0)),
            source=str(data.get("source", "")),
            model_id=str(data.get("model_id", "")),
            generation_config=dict(data.get("generation_config", {})),
        )


def canonical_gold(answer: object) -> str:
    """Canonicalize a benchmark answer, raising if it is not parseable."""
    canonical = normalize_answer(answer)
    if canonical is None:
        raise ValueError(f"Could not canonicalize gold answer: {answer!r}")
    return canonical


def _open_maybe_gzip(path: Path, mode: str):
    if str(path).endswith(".gz"):
        return gzip.open(path, mode + "t", encoding="utf-8")
    return open(path, mode, encoding="utf-8")


def _iter_jsonl(path: Path) -> Iterator[dict[str, Any]]:
    with _open_maybe_gzip(path, "r") as handle:
        for line_number, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON on {path}:{line_number}: {exc}") from exc


def write_jsonl(path: str | Path, records: Iterable[dict[str, Any]]) -> int:
    """Write records as JSONL (gzip when the path ends in ``.gz``)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with _open_maybe_gzip(path, "w") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            count += 1
    return count


def load_benchmark(path: str | Path) -> list[dict[str, Any]]:
    """Load a benchmark JSONL file and validate required fields."""
    path = Path(path)
    records: list[dict[str, Any]] = []
    seen: set[str] = set()
    for row in _iter_jsonl(path):
        for key in ("problem_id", "benchmark", "question", "answer"):
            if key not in row:
                raise ValueError(f"Benchmark record missing {key!r} in {path}")
        if row["problem_id"] in seen:
            raise ValueError(f"Duplicate problem_id {row['problem_id']!r} in {path}")
        seen.add(row["problem_id"])
        records.append(row)
    if not records:
        raise ValueError(f"Benchmark file contains no records: {path}")
    return records


def save_streams(path: str | Path, streams: Iterable[ProblemStream]) -> int:
    return write_jsonl(path, (stream.to_record() for stream in streams))


def load_streams(path: str | Path, *, validate: bool = True) -> list[ProblemStream]:
    """Load stream records and optionally validate internal consistency."""
    path = Path(path)
    streams: list[ProblemStream] = []
    seen: set[str] = set()
    for row in _iter_jsonl(path):
        stream = ProblemStream.from_record(row)
        if stream.problem_id in seen:
            raise ValueError(f"Duplicate problem_id {stream.problem_id!r} in {path}")
        seen.add(stream.problem_id)
        if not stream.samples:
            raise ValueError(f"Problem {stream.problem_id!r} has no samples")
        if validate:
            for index, sample in enumerate(stream.samples):
                if sample.tokens <= 0:
                    raise ValueError(
                        f"Problem {stream.problem_id!r} sample {index} has non-positive tokens"
                    )
                if sample.correct != (sample.answer == stream.gold):
                    raise ValueError(
                        f"Problem {stream.problem_id!r} sample {index} correctness mismatch"
                    )
                if sample.answer is not None and normalize_answer(sample.answer) != sample.answer:
                    raise ValueError(
                        f"Problem {stream.problem_id!r} sample {index} answer is not canonical"
                    )
        streams.append(stream)
    if not streams:
        raise ValueError(f"Stream file contains no records: {path}")
    return streams


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()
