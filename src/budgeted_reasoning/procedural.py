"""Deterministic procedural math benchmark.

The suite contains six categories of word and arithmetic problems whose gold
answers are computed by construction.  It is small, contamination-resistant,
and deliberately reproducible; it complements, rather than replaces, the
GSM8K evaluation subset.
"""

from __future__ import annotations

import random
from collections.abc import Callable
from decimal import Decimal
from typing import Any

__all__ = [
    "PROCEDURAL_BENCHMARK",
    "PROCEDURAL_CATEGORIES",
    "generate_procedural_benchmark",
    "procedural_to_benchmark_records",
]

PROCEDURAL_BENCHMARK = "procedural_math_v1"
PROCEDURAL_CATEGORIES = (
    "shopping",
    "rate",
    "linear",
    "percent",
    "remainder",
    "sequence",
)
Generator = Callable[[random.Random, int], dict[str, Any]]


def _fmt_decimal(value: Decimal) -> str:
    text = format(value.quantize(Decimal("0.01")), "f")
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    return text


def _ordinal(n: int) -> str:
    if 10 <= n % 100 <= 20:
        suffix = "th"
    else:
        suffix = {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    return f"{n}{suffix}"


def _shopping(rng: random.Random, subtype: int) -> dict[str, Any]:
    item_pool = [
        ("notebooks", 4, "pens", 3),
        ("muffins", 3, "juices", 2),
        ("pencils", 2, "erasers", 1),
        ("books", 9, "bookmarks", 4),
        ("t-shirts", 12, "caps", 8),
    ]
    names = ["Maya", "Liam", "Sofia", "Noah", "Ava"]
    while True:
        items, p1, items2, p2 = rng.choice(item_pool)
        q1 = rng.randint(4, 12)
        q2 = rng.randint(3, 11)
        name = rng.choice(names)
        budget = rng.choice([50, 60, 80, 100, 120])
        coupon = 0 if subtype == 0 else rng.choice([5, 10])
        cost = p1 * q1 + p2 * q2
        paid = cost - coupon
        change = budget - paid
        if 0 < paid < budget and change > 1:
            break
    if subtype == 0:
        question = (
            f"At a store, {items} cost ${p1} each and {items2} cost ${p2} each. "
            f"{name} buys {q1} {items} and {q2} {items2} and pays with a ${budget} bill. "
            f"How much change does {name} receive?"
        )
        solution = (
            f"Cost = {q1}*{p1} + {q2}*{p2} = {cost}. "
            f"Change = {budget} - {cost} = {change}."
        )
        level = 2
    else:
        question = (
            f"At a store, {items} cost ${p1} each and {items2} cost ${p2} each. "
            f"{name} buys {q1} {items} and {q2} {items2}. The cashier applies a ${coupon} "
            f"coupon to the total before payment, and {name} pays with a ${budget} bill. "
            f"How much change does {name} receive?"
        )
        solution = (
            f"Cost = {q1}*{p1} + {q2}*{p2} = {cost}. "
            f"After the coupon the total is {paid}. Change = {budget} - {paid} = {change}."
        )
        level = 3
    return {"question": question, "answer": str(change), "solution": solution, "level": level}


def _rate(rng: random.Random, subtype: int) -> dict[str, Any]:
    if subtype == 0:
        a = rng.randint(5, 15)
        b = rng.randint(5, 15)
        t1 = rng.randint(4, 15)
        t2 = rng.randint(4, 15)
        answer = a * t1 + b * t2
        question = (
            f"Machine A produces {a} parts per minute and runs for {t1} minutes. "
            f"Machine B produces {b} parts per minute and runs for {t2} minutes. "
            "How many parts do the two machines produce in total?"
        )
        solution = f"Parts = {a}*{t1} + {b}*{t2} = {a * t1} + {b * t2} = {answer}."
        level = 2
    else:
        while True:
            initial = rng.randint(10, 50)
            inflow = rng.randint(6, 20)
            t1 = rng.randint(4, 12)
            drain = rng.randint(2, inflow - 1)
            t2 = rng.randint(3, 10)
            answer = initial + inflow * t1 - drain * t2
            if answer > 0:
                break
        question = (
            f"A tank initially contains {initial} liters of water. A pipe adds {inflow} liters "
            f"per minute for {t1} minutes. Then a drain removes {drain} liters per minute for "
            f"{t2} minutes while the pipe is closed. How many liters of water are in the tank "
            "at the end?"
        )
        solution = (
            f"Water = {initial} + {inflow}*{t1} - {drain}*{t2} = "
            f"{initial} + {inflow * t1} - {drain * t2} = {answer}."
        )
        level = 3
    return {"question": question, "answer": str(answer), "solution": solution, "level": level}


def _linear(rng: random.Random, subtype: int) -> dict[str, Any]:
    if subtype == 0:
        smaller = rng.randint(4, 22)
        multiplier = rng.choice([2, 3])
        offset = rng.randint(2, 9)
        larger = multiplier * smaller + offset
        total = larger + smaller
        question = (
            f"The sum of two numbers is {total}. The larger number is {offset} more than "
            f"{multiplier} times the smaller number. What is the larger number?"
        )
        solution = (
            f"Let the smaller number be x. Then x + ({multiplier}x + {offset}) = {total}, "
            f"so {multiplier + 1}x = {total - offset} and x = {smaller}. "
            f"The larger number is {multiplier}*{smaller} + {offset} = {larger}."
        )
        level = 2
    else:
        multiplier = rng.choice([2, 3])
        smaller = rng.choice([4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24])
        transfer = (multiplier - 1) * smaller // 2
        larger = multiplier * smaller
        question = (
            f"Maria has {multiplier} times as many stickers as Sam. After Maria gives Sam "
            f"{transfer} stickers, they have the same number. How many stickers did Maria have "
            "at the beginning?"
        )
        solution = (
            f"Let Sam have s stickers. Maria has {multiplier}s. After the transfer, "
            f"{multiplier}s - {transfer} = s + {transfer}, so {multiplier - 1}s = "
            f"{2 * transfer} and s = {smaller}. Maria started with "
            f"{multiplier}*{smaller} = {larger}."
        )
        level = 3
    return {"question": question, "answer": str(larger), "solution": solution, "level": level}


def _percent(rng: random.Random, subtype: int) -> dict[str, Any]:
    price = rng.choice([40, 60, 80, 100, 120, 140, 160, 180, 200])
    discount = rng.choice([10, 20, 25, 30, 50])
    if subtype == 0:
        final = Decimal(price) * (Decimal(100 - discount) / Decimal(100))
        answer = _fmt_decimal(final)
        question = (
            f"A jacket costs ${price}. It is on sale for {discount}% off. "
            "What is the sale price in dollars?"
        )
        solution = f"Sale price = {price}*(1 - {discount}/100) = {answer}."
        level = 2
    else:
        tax = rng.choice([5, 8, 10])
        final = (
            Decimal(price)
            * (Decimal(100 - discount) / Decimal(100))
            * (Decimal(100 + tax) / Decimal(100))
        )
        answer = _fmt_decimal(final)
        question = (
            f"A jacket costs ${price}. It is discounted by {discount}%, and then a {tax}% "
            "sales tax is added to the discounted price. What is the final price in dollars?"
        )
        solution = (
            f"Final price = {price}*(1 - {discount}/100)*(1 + {tax}/100) = {answer}."
        )
        level = 3
    return {"question": question, "answer": answer, "solution": solution, "level": level}


def _remainder(rng: random.Random, subtype: int) -> dict[str, Any]:
    del subtype  # All remainder problems are at the harder level.
    base = rng.randint(2, 13)
    exponent = rng.randint(9, 45)
    modulus = rng.choice([3, 4, 5, 7, 9, 11])
    offset = rng.randint(0, 25)
    power_mod = pow(base, exponent, modulus)
    answer = (power_mod + offset) % modulus
    question = (
        f"What is the remainder when {base}^{exponent} + {offset} is divided by {modulus}?"
    )
    solution = (
        f"By modular exponentiation, {base}^{exponent} mod {modulus} = {power_mod}. "
        f"Thus ({power_mod} + {offset}) mod {modulus} = {answer}."
    )
    return {"question": question, "answer": str(answer), "solution": solution, "level": 3}


def _sequence(rng: random.Random, subtype: int) -> dict[str, Any]:
    first = rng.randint(2, 15)
    difference = rng.randint(2, 9)
    n = rng.randint(10, 25)
    if subtype == 0:
        answer = first + (n - 1) * difference
        question = (
            f"The first term of an arithmetic sequence is {first} and the common difference is "
            f"{difference}. What is the {_ordinal(n)} term?"
        )
        solution = f"a_{n} = {first} + ({n} - 1)*{difference} = {answer}."
        level = 2
    else:
        answer = n * (2 * first + (n - 1) * difference) // 2
        question = (
            f"What is the sum of the first {n} terms of an arithmetic sequence whose first term "
            f"is {first} and whose common difference is {difference}?"
        )
        solution = (
            f"S_{n} = {n}/2 * (2*{first} + ({n} - 1)*{difference}) = {answer}."
        )
        level = 3
    return {"question": question, "answer": str(answer), "solution": solution, "level": level}


_GENERATORS: dict[str, Generator] = {
    "shopping": _shopping,
    "rate": _rate,
    "linear": _linear,
    "percent": _percent,
    "remainder": _remainder,
    "sequence": _sequence,
}


def generate_procedural_benchmark(
    *, seed: int = 2026, per_category: int = 10
) -> list[dict[str, Any]]:
    """Generate the deterministic procedural math suite.

    Each category contributes ``per_category`` unique questions.  Within a
    category, generator calls alternate between two templates (or levels), so
    with the default even count both templates appear equally often.
    """
    if per_category < 2:
        raise ValueError("per_category must be at least 2")
    rng = random.Random(seed)
    records: list[dict[str, Any]] = []
    for category in PROCEDURAL_CATEGORIES:
        generator = _GENERATORS[category]
        seen: set[str] = set()
        produced = 0
        attempts = 0
        while produced < per_category:
            attempts += 1
            if attempts > per_category * 200:
                raise RuntimeError(f"Could not generate enough unique {category} problems")
            candidate = generator(rng, produced % 2)
            if candidate["question"] in seen:
                continue
            seen.add(candidate["question"])
            produced += 1
            records.append(
                {
                    "problem_id": f"proc-{category}-{produced:02d}",
                    "benchmark": PROCEDURAL_BENCHMARK,
                    "category": category,
                    "level": candidate["level"],
                    "question": candidate["question"],
                    "answer": candidate["answer"],
                    "solution": candidate["solution"],
                    "source": "generated by budgeted_reasoning.procedural",
                }
            )
    return records


def procedural_to_benchmark_records(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return JSONL-ready benchmark rows (drops empty fields, preserves solutions)."""
    out: list[dict[str, Any]] = []
    for row in records:
        out.append({key: row[key] for key in row if row[key] is not None})
    return out
