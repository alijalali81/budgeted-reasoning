"""Answer extraction, canonicalization, and plurality voting.

The extraction rules are intentionally simple and deterministic so that every
accuracy number in this repository can be audited.  The benchmark answers are
numeric; a conservative symbolic fallback is included for completeness.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from decimal import Decimal, InvalidOperation
from fractions import Fraction

__all__ = [
    "extract_answer",
    "format_fraction",
    "majority_vote",
    "normalize_answer",
    "plurality_trace",
    "vote_counts",
]

_FRAC_RE = re.compile(r"\\frac\s*\{\s*([-+]?\d+)\s*\}\s*\{\s*([-+]?\d+)\s*\}")
_MARKER_PATTERNS = (
    re.compile(r"final\s+answer\s*(?:is|[:=])\s*([^\n]+)", re.IGNORECASE),
    re.compile(r"(?:the\s+)?answer\s*(?:is|[:=])\s*([^\n]+)", re.IGNORECASE),
)
_NUMBER_RE = re.compile(r"[-+]?\d[\d,]*(?:\.\d+)?(?:\s*/\s*\d+)?")
_FRACTION_RE = re.compile(r"([-+]?\d[\d,]*)\s*/\s*(\d[\d,]*)")
_SYMBOL_STRIP = re.compile(r"^[\s$€£¥*_`~<>\"'()\[\]{}.,;:!?]+|[\s$€£¥*_`~<>\"'()\[\]{}.,;:!?]+$")


def format_fraction(value: Fraction) -> str:
    """Return a canonical string for a rational number.

    Terminating decimals are rendered in base 10 (``0.125`` rather than
    ``1/8``); non-terminating rationals are rendered as reduced fractions.
    """
    if value.denominator == 1:
        return str(value.numerator)

    denominator = value.denominator
    twos = fives = 0
    while denominator % 2 == 0:
        denominator //= 2
        twos += 1
    while denominator % 5 == 0:
        denominator //= 5
        fives += 1
    if denominator == 1:
        places = max(twos, fives)
        scaled = Decimal(value.numerator) / Decimal(value.denominator)
        text = format(scaled.quantize(Decimal(1).scaleb(-places)), "f")
        if "." in text:
            text = text.rstrip("0").rstrip(".")
        return text
    return f"{value.numerator}/{value.denominator}"


def _parse_number(token: str) -> Fraction | None:
    token = token.strip().replace("−", "-").replace("–", "-")
    fraction_match = _FRACTION_RE.fullmatch(token)
    try:
        if fraction_match:
            numerator = int(fraction_match.group(1).replace(",", ""))
            denominator = int(fraction_match.group(2).replace(",", ""))
            if denominator == 0:
                return None
            return Fraction(numerator, denominator)
        decimal = Decimal(token.replace(",", ""))
        if not decimal.is_finite():
            return None
        return Fraction(decimal)
    except (InvalidOperation, ValueError, ZeroDivisionError):
        return None


def normalize_answer(raw: object) -> str | None:
    """Canonicalize a raw answer string.

    Numeric answers are converted to a reduced rational and rendered in a
    canonical way, so ``"$1,234.50"``, ``"1234.5"`` and ``"2469/2"`` all become
    ``"1234.5"``.  If no number can be found, a conservative lowercased text
    fallback is returned; empty or placeholder-only inputs return ``None``.
    """
    if raw is None:
        return None
    text = str(raw).strip()
    if not text:
        return None

    text = text.replace("\u2212", "-").replace("\u2013", "-")
    frac = _FRAC_RE.search(text)
    if frac:
        numerator, denominator = int(frac.group(1)), int(frac.group(2))
        if denominator != 0:
            text = text[: frac.start()] + f" {numerator}/{denominator} " + text[frac.end() :]

    match = _NUMBER_RE.search(text)
    if match:
        value = _parse_number(match.group(0))
        if value is not None:
            return format_fraction(value)

    cleaned = _SYMBOL_STRIP.sub("", text)
    cleaned = re.sub(r"\s+", " ", cleaned).strip().lower()
    return cleaned or None


def _extract_boxed_contents(text: str) -> list[str]:
    """Return brace-balanced contents of every ``\\boxed{...}`` expression."""
    contents: list[str] = []
    search_from = 0
    while True:
        marker = text.find("\\boxed", search_from)
        if marker == -1:
            break
        opening = text.find("{", marker)
        if opening == -1:
            break
        depth = 0
        for position in range(opening, len(text)):
            character = text[position]
            if character == "{":
                depth += 1
            elif character == "}":
                depth -= 1
                if depth == 0:
                    contents.append(text[opening + 1 : position])
                    search_from = position + 1
                    break
        else:
            break
    return contents


def _numeric_candidate(raw: str) -> str | None:
    """Return a numeric canonicalization, ignoring echoed placeholder text."""
    candidate = normalize_answer(raw)
    if candidate is None or not any(character.isdigit() for character in candidate):
        return None
    return candidate


def extract_answer(text: str) -> str | None:
    """Extract a canonical final answer from a model completion.

    Priority order: the last ``\\boxed{...}`` expression, the last explicit
    ``final answer is ...`` / ``answer: ...`` marker, and finally the last
    number in the completion.  This ordering favors explicit answer markers
    while still recovering answers from completions that omit the requested
    final line.
    """
    if not text:
        return None
    text = text.replace("\u2212", "-").replace("\u2013", "-")

    boxed = _extract_boxed_contents(text)
    if boxed:
        candidate = _numeric_candidate(boxed[-1])
        return candidate

    markers: list[tuple[int, str]] = []
    for pattern in _MARKER_PATTERNS:
        for match in pattern.finditer(text):
            markers.append((match.end(), match.group(1)))
    if markers:
        # The last explicit answer line wins.  If it merely echoes the prompt
        # placeholder (e.g. "<number>"), the completion is unparseable rather
        # than falling back to a number mentioned earlier in the reasoning.
        return _numeric_candidate(max(markers, key=lambda item: item[0])[1])

    numbers = _NUMBER_RE.findall(text)
    if numbers:
        candidate = _parse_number(numbers[-1])
        if candidate is not None:
            return format_fraction(candidate)
    return None


def majority_vote(answers: Iterable[str | None]) -> str | None:
    """Plurality vote with deterministic earliest-answer tie-breaking.

    ``None`` values (unparseable answers) are ignored.  Ties are resolved in
    favor of the answer that appeared first in the stream, which makes the
    policy simulations deterministic.
    """
    counts: dict[str, int] = {}
    best: str | None = None
    best_count = 0
    for answer in answers:
        if answer is None:
            continue
        counts[answer] = counts.get(answer, 0) + 1
        if counts[answer] > best_count:
            best = answer
            best_count = counts[answer]
    if best is None:
        return None
    # ``counts`` preserves first-seen order, so this resolves a late tie in
    # favor of the answer that appeared earliest in the stream.
    for answer, count in counts.items():
        if count == best_count:
            return answer
    return best  # pragma: no cover - unreachable, defensive only


def vote_counts(answers: Iterable[str | None]) -> dict[str, int]:
    """Return vote counts for valid (non-``None``) answers in first-seen order."""
    counts: dict[str, int] = {}
    for answer in answers:
        if answer is None:
            continue
        counts[answer] = counts.get(answer, 0) + 1
    return counts


def plurality_trace(answers: Sequence[str | None]) -> list[str | None]:
    """Return the running plurality prediction after each prefix."""
    return [majority_vote(answers[: i + 1]) for i in range(len(answers))]
