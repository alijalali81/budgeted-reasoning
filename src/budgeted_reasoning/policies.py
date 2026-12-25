"""Inference-time compute allocation policies.

Every policy is a deterministic function of per-problem sample streams.  A
sample stream is the ordered list of chains a model generated once for that
problem.  Simulating policies over the same streams makes accuracy comparisons
at different token budgets paired and cheap; no additional model calls are
needed to sweep budgets.
"""

from __future__ import annotations

import heapq
import math
import random
from collections.abc import Sequence
from dataclasses import dataclass, replace

from .answers import majority_vote, vote_counts
from .streams import ProblemStream, Sample

__all__ = [
    "ADAPTIVE_CONFIGS",
    "SCORE_METHODS",
    "PolicyResult",
    "acquisition_score",
    "permute_problem_streams",
    "run_adaptive_consensus",
    "run_budget_policy",
    "run_uniform",
]

SCORE_METHODS = ("entropy", "margin", "swing")

# (leader-share threshold, minimum leader votes) for the adaptive baseline.
ADAPTIVE_CONFIGS: tuple[tuple[float, int], ...] = (
    (0.60, 2),
    (0.75, 2),
    (0.90, 2),
    (1.00, 2),
    (0.60, 3),
    (0.75, 3),
    (0.90, 3),
    (1.00, 3),
)


@dataclass(frozen=True)
class PolicyResult:
    """Output of a policy on a benchmark at one token budget."""

    predictions: tuple[str | None, ...]
    used_samples: tuple[int, ...]
    tokens: int
    policy: str = ""
    setting: str = ""


def _validate_method(method: str) -> None:
    if method not in SCORE_METHODS:
        raise ValueError(f"Unknown acquisition method {method!r}; expected one of {SCORE_METHODS}")


def _acquisition_score(
    counts: dict[str, int],
    first_positions: dict[str, int],
    valid: int,
    mean_tokens: float,
    method: str,
    alpha: float,
) -> float:
    """Score a problem's next sample per expected generated token.

    All acquisition functions are non-negative heuristics that use only the
    observed answers and token counts.  They never inspect correctness.
    """
    mean_tokens = max(float(mean_tokens), 1.0)
    if valid == 0:
        return 1.0 / mean_tokens

    if method == "entropy":
        count_values = list(counts.values())
        denominator = valid + alpha * (len(count_values) + 1)
        entropy = 0.0
        for count in count_values:
            probability = (count + alpha) / denominator
            entropy -= probability * math.log(probability)
        unseen_probability = alpha / denominator
        if unseen_probability > 0:
            entropy -= unseen_probability * math.log(unseen_probability)
        return entropy / mean_tokens

    if method == "margin":
        ordered = sorted(counts.values(), reverse=True)
        leader = ordered[0]
        runner_up = ordered[1] if len(ordered) > 1 else 0
        return (1.0 - (leader - runner_up) / valid) / mean_tokens

    if method == "swing":
        leader = min(counts, key=lambda answer: (-counts[answer], first_positions[answer]))
        leader_count = counts[leader]
        denominator = valid + alpha * (len(counts) + 1)
        swing_probability = 0.0
        for answer, count in counts.items():
            if answer == leader:
                continue
            new_count = count + 1
            probability = (count + alpha) / denominator
            if new_count > leader_count:
                swing_probability += probability
            elif new_count == leader_count:
                # A tie for the lead is an unresolved race; count it as half a flip.
                swing_probability += 0.5 * probability
        return swing_probability / mean_tokens

    raise ValueError(f"Unknown acquisition method {method!r}")


def acquisition_score(
    answers: Sequence[str | None],
    method: str,
    *,
    alpha: float = 0.5,
    mean_tokens: float = 1.0,
) -> float:
    """Public helper returning the acquisition score for an answer history."""
    _validate_method(method)
    counts: dict[str, int] = {}
    first_positions: dict[str, int] = {}
    valid = 0
    for answer in answers:
        if answer is None:
            continue
        if answer not in counts:
            counts[answer] = 0
            first_positions[answer] = valid
        counts[answer] += 1
        valid += 1
    return _acquisition_score(counts, first_positions, valid, mean_tokens, method, alpha)


class _ProblemState:
    __slots__ = (
        "counts",
        "first_positions",
        "history",
        "problem",
        "token_counts",
        "token_sum",
        "valid",
    )

    def __init__(self, problem: ProblemStream) -> None:
        self.problem = problem
        self.counts: dict[str, int] = {}
        self.first_positions: dict[str, int] = {}
        self.valid = 0
        self.history: list[Sample] = []
        self.token_counts: list[int] = []
        self.token_sum = 0

    def consume(self, sample: Sample) -> None:
        self.history.append(sample)
        self.token_counts.append(sample.tokens)
        self.token_sum += sample.tokens
        if sample.answer is not None:
            if sample.answer not in self.counts:
                self.counts[sample.answer] = 0
                self.first_positions[sample.answer] = self.valid
            self.counts[sample.answer] += 1
            self.valid += 1

    @property
    def mean_tokens(self) -> float:
        return self.token_sum / len(self.token_counts) if self.token_counts else 1.0

    @property
    def prediction(self) -> str | None:
        return majority_vote(sample.answer for sample in self.history)

    def next_sample(self) -> Sample | None:
        index = len(self.history)
        if index >= len(self.problem.samples):
            return None
        return self.problem.samples[index]

    def score(self, method: str, alpha: float) -> float:
        return _acquisition_score(
            self.counts,
            self.first_positions,
            self.valid,
            self.mean_tokens,
            method,
            alpha,
        )


def _finish_result(states: Sequence[_ProblemState], tokens: int, policy: str, setting: str) -> PolicyResult:
    return PolicyResult(
        predictions=tuple(state.prediction for state in states),
        used_samples=tuple(len(state.history) for state in states),
        tokens=tokens,
        policy=policy,
        setting=setting,
    )


def run_budget_policy(
    problems: Sequence[ProblemStream],
    budget_tokens: int,
    acquisition: str,
    *,
    min_samples: int = 2,
    alpha: float = 0.5,
    rng: random.Random | None = None,
) -> PolicyResult:
    """Simulate a global token-budget allocation policy.

    Every problem first receives ``min_samples`` samples (the shared prior).
    Remaining tokens are spent one sample at a time:

    * ``entropy``, ``margin`` and ``swing`` choose the affordable problem with
      the highest acquisition score per expected sample token;
    * ``random`` chooses uniformly among affordable eligible problems.

    A sample is skipped if its token cost exceeds the remaining budget.  The
    run stops when no eligible sample fits.
    """
    if not problems:
        raise ValueError("problems must not be empty")
    if min_samples < 1:
        raise ValueError("min_samples must be at least 1")
    if acquisition not in (*SCORE_METHODS, "random"):
        raise ValueError(f"Unknown acquisition method {acquisition!r}")

    states: list[_ProblemState] = []
    tokens_used = 0
    for problem in problems:
        if len(problem.samples) < min_samples:
            raise ValueError(
                f"Problem {problem.problem_id!r} has {len(problem.samples)} samples; "
                f"need at least {min_samples}"
            )
        state = _ProblemState(problem)
        for sample in problem.samples[:min_samples]:
            state.consume(sample)
        states.append(state)
        tokens_used += state.token_sum

    if tokens_used > budget_tokens:
        raise ValueError(
            f"Budget {budget_tokens} is below the {tokens_used}-token cost of the "
            f"{min_samples}-sample-per-problem prior"
        )
    remaining = budget_tokens - tokens_used
    setting = f"budget={budget_tokens}"
    if remaining <= 0:
        return _finish_result(states, tokens_used, acquisition, setting)

    if acquisition == "random":
        generator = rng if rng is not None else random.Random(0)
        while True:
            eligible = [
                index
                for index, state in enumerate(states)
                if (sample := state.next_sample()) is not None and sample.tokens <= remaining
            ]
            if not eligible:
                break
            index = generator.choice(eligible)
            state = states[index]
            sample = state.next_sample()
            assert sample is not None
            state.consume(sample)
            remaining -= sample.tokens
            tokens_used += sample.tokens
        return _finish_result(states, tokens_used, acquisition, setting)

    _validate_method(acquisition)
    versions = [0] * len(states)
    heap: list[tuple[float, int, int]] = []

    def push(index: int) -> None:
        state = states[index]
        heapq.heappush(heap, (-state.score(acquisition, alpha), index, versions[index]))

    for index in range(len(states)):
        push(index)

    while heap:
        held: list[tuple[float, int, int]] = []
        chosen: tuple[int, Sample, int] | None = None
        while heap:
            neg_score, index, version = heapq.heappop(heap)
            if version != versions[index]:
                continue
            state = states[index]
            sample = state.next_sample()
            if sample is None:
                continue
            if sample.tokens <= remaining:
                chosen = (index, sample, neg_score)
                break
            held.append((neg_score, index, version))
        for item in held:
            heapq.heappush(heap, item)
        if chosen is None:
            break

        index, sample, _ = chosen
        state = states[index]
        state.consume(sample)
        remaining -= sample.tokens
        tokens_used += sample.tokens
        versions[index] += 1
        if state.next_sample() is not None:
            push(index)

    return _finish_result(states, tokens_used, acquisition, setting)


def run_uniform(problems: Sequence[ProblemStream], n: int) -> PolicyResult:
    """Run fixed-N self-consistency: exactly ``n`` samples for every problem."""
    if not problems:
        raise ValueError("problems must not be empty")
    if n < 1:
        raise ValueError("n must be at least 1")
    predictions: list[str | None] = []
    total_tokens = 0
    for problem in problems:
        if len(problem.samples) < n:
            raise ValueError(
                f"Problem {problem.problem_id!r} has {len(problem.samples)} samples; need {n}"
            )
        prefix = problem.samples[:n]
        predictions.append(majority_vote(sample.answer for sample in prefix))
        total_tokens += sum(sample.tokens for sample in prefix)
    return PolicyResult(
        predictions=tuple(predictions),
        used_samples=tuple(n for _ in problems),
        tokens=total_tokens,
        policy="uniform",
        setting=f"n={n}",
    )


def run_adaptive_consensus(
    problems: Sequence[ProblemStream],
    threshold: float,
    min_votes: int,
    *,
    max_samples: int | None = None,
) -> PolicyResult:
    """Per-problem sequential stopping on leader vote share.

    Each problem is sampled until the leading answer has at least
    ``min_votes`` votes and at least ``threshold`` of the valid votes, or until
    the sample stream is exhausted.  This baseline is adaptive per problem but
    has no global budget awareness.
    """
    if not problems:
        raise ValueError("problems must not be empty")
    if not 0.0 < threshold <= 1.0:
        raise ValueError("threshold must be in (0, 1]")
    if min_votes < 1:
        raise ValueError("min_votes must be at least 1")
    if max_samples is not None and max_samples < min_votes:
        raise ValueError("max_samples must be at least min_votes")

    predictions: list[str | None] = []
    used: list[int] = []
    total_tokens = 0
    for problem in problems:
        limit = len(problem.samples)
        if max_samples is not None:
            limit = min(limit, max_samples)
        history: list[Sample] = []
        for sample in problem.samples[:limit]:
            history.append(sample)
            counts = vote_counts(item.answer for item in history)
            if not counts:
                continue
            leader = majority_vote(item.answer for item in history)
            assert leader is not None
            valid = sum(counts.values())
            leader_count = counts[leader]
            if leader_count >= min_votes and leader_count / valid >= threshold - 1e-12:
                break
        predictions.append(majority_vote(item.answer for item in history))
        used.append(len(history))
        total_tokens += sum(item.tokens for item in history)
    return PolicyResult(
        predictions=tuple(predictions),
        used_samples=tuple(used),
        tokens=total_tokens,
        policy="adaptive",
        setting=f"tau={threshold:.2f},m={min_votes}",
    )


def permute_problem_streams(
    problems: Sequence[ProblemStream],
    rng: random.Random,
    *,
    keep_first: int = 2,
) -> list[ProblemStream]:
    """Shuffle each stream after its fixed prefix.

    The first ``keep_first`` samples stay in place because every global
    budget policy starts from that shared prefix.  Permuting the remaining
    samples gives replicate ``PolicyResult`` draws that expose how sensitive a
    policy is to the arbitrary order in which extra samples become available.
    """
    if keep_first < 0:
        raise ValueError("keep_first must be non-negative")
    shuffled: list[ProblemStream] = []
    for problem in problems:
        fixed = list(problem.samples[:keep_first])
        rest = list(problem.samples[keep_first:])
        rng.shuffle(rest)
        shuffled.append(replace(problem, samples=fixed + rest))
    return shuffled
