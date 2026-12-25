"""Budgeted Reasoning: test-time compute allocation for LLM reasoning."""

from .answers import extract_answer, majority_vote, normalize_answer
from .policies import (
    ADAPTIVE_CONFIGS,
    SCORE_METHODS,
    PolicyResult,
    acquisition_score,
    run_adaptive_consensus,
    run_budget_policy,
    run_uniform,
)
from .streams import ProblemStream, Sample, load_benchmark, load_streams, save_streams

__version__ = "0.1.0"

__all__ = [
    "ADAPTIVE_CONFIGS",
    "SCORE_METHODS",
    "PolicyResult",
    "ProblemStream",
    "Sample",
    "__version__",
    "acquisition_score",
    "extract_answer",
    "load_benchmark",
    "load_streams",
    "majority_vote",
    "normalize_answer",
    "run_adaptive_consensus",
    "run_budget_policy",
    "run_uniform",
    "save_streams",
]
