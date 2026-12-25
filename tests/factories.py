"""Shared test factories."""

from __future__ import annotations

from budgeted_reasoning.answers import normalize_answer
from budgeted_reasoning.streams import ProblemStream, Sample


def make_problem(
    problem_id: str,
    answers: list[str | None],
    tokens: list[int] | None = None,
    *,
    gold: str = "1",
    benchmark: str = "toy",
    category: str = "toy",
    level: int = 1,
    texts: list[str] | None = None,
) -> ProblemStream:
    """Build a ProblemStream with canonical answers and correctness labels."""
    tokens = tokens or [10] * len(answers)
    if len(tokens) != len(answers):
        raise ValueError("answers and tokens must have equal length")
    canonical_gold = normalize_answer(gold)
    assert canonical_gold is not None
    samples = []
    for index, answer in enumerate(answers):
        canonical = normalize_answer(answer) if answer is not None else None
        samples.append(
            Sample(
                index=index,
                text=(texts[index] if texts else (answer or "")),
                answer=canonical,
                correct=canonical == canonical_gold,
                tokens=tokens[index],
                seed=1000 + index,
                finish_reason="stop",
            )
        )
    return ProblemStream(
        problem_id=problem_id,
        benchmark=benchmark,
        question=f"Question for {problem_id}?",
        gold=canonical_gold,
        samples=samples,
        category=category,
        level=level,
        source="test",
        model_id="test-model",
        generation_config={"test": True},
    )
