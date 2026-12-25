"""Prompt templates for sampling mathematical reasoning chains."""

from __future__ import annotations

from typing import Any

__all__ = ["PROMPT_VERSION", "SYSTEM_PROMPT", "build_messages", "format_prompt"]

PROMPT_VERSION = "math-cot-boxed-v1"

SYSTEM_PROMPT = (
    "You are a helpful math assistant. Solve the problem step by step. "
    "Put the final answer in \\boxed{}."
)


def build_messages(question: str) -> list[dict[str, str]]:
    """Build the chat messages for one math problem."""
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Problem:\n{question.strip()}"},
    ]


def format_prompt(tokenizer: Any, question: str, *, enable_thinking: bool = False) -> str:
    """Apply a tokenizer's chat template to the math-reasoning prompt.

    ``enable_thinking`` is passed for hybrid reasoning tokenizers such as
    Qwen3.  If a tokenizer does not accept the keyword, it is formatted with
    the plain chat template instead.
    """
    messages = build_messages(question)
    try:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=enable_thinking,
        )
    except TypeError:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
