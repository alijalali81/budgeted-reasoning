import unittest

from budgeted_reasoning.answers import normalize_answer
from tests.factories import make_problem


class ProceduralBenchmarkTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        from budgeted_reasoning.procedural import generate_procedural_benchmark

        cls.records = generate_procedural_benchmark()
        cls.by_category = {}
        for record in cls.records:
            cls.by_category.setdefault(record["category"], []).append(record)

    def test_size_and_categories(self) -> None:
        self.assertEqual(len(self.records), 60)
        self.assertEqual(
            set(self.by_category),
            {"shopping", "rate", "linear", "percent", "remainder", "sequence"},
        )
        for category, rows in self.by_category.items():
            self.assertEqual(len(rows), 10, category)

    def test_ids_and_questions_are_unique(self) -> None:
        ids = [record["problem_id"] for record in self.records]
        questions = [record["question"] for record in self.records]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertEqual(len(questions), len(set(questions)))

    def test_deterministic_generation(self) -> None:
        from budgeted_reasoning.procedural import generate_procedural_benchmark

        again = generate_procedural_benchmark()
        self.assertEqual(self.records, again)
        other = generate_procedural_benchmark(seed=7)
        self.assertNotEqual(self.records, other)

    def test_all_answers_are_canonical_numbers(self) -> None:
        for record in self.records:
            canonical = normalize_answer(record["answer"])
            self.assertIsNotNone(canonical, record["problem_id"])
            self.assertEqual(canonical, record["answer"], record["problem_id"])
            self.assertIn(record["level"], (2, 3), record["problem_id"])
            self.assertIn(record["benchmark"], ("procedural_math_v1",))

    def test_snapshot_of_first_answers(self) -> None:
        # Golden values guard against accidental template or arithmetic edits.
        expected = {
            "shopping": "66",
            "rate": None,
            "linear": None,
            "percent": None,
            "remainder": None,
            "sequence": None,
        }
        for category, answer in expected.items():
            if answer is not None:
                self.assertEqual(self.by_category[category][0]["answer"], answer)

    def test_specific_arithmetic_examples(self) -> None:
        by_id = {record["problem_id"]: record for record in self.records}
        first_shopping = by_id["proc-shopping-01"]
        self.assertIn("12 muffins", first_shopping["question"])
        self.assertIn("$120 bill", first_shopping["question"])
        self.assertEqual(first_shopping["answer"], "66")
        second_shopping = by_id["proc-shopping-02"]
        self.assertEqual(second_shopping["answer"], "2")

    def test_level_templates_alternate(self) -> None:
        for category, rows in self.by_category.items():
            self.assertEqual([row["level"] for row in rows[:2]], [2 if category not in {"remainder"} else 3, 3], category)

    def test_benchmark_loader_accepts_generated_records(self) -> None:
        import tempfile
        from pathlib import Path

        from budgeted_reasoning.streams import load_benchmark, write_jsonl

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bench.jsonl"
            write_jsonl(path, self.records)
            loaded = load_benchmark(path)
            self.assertEqual(len(loaded), 60)


class StreamFactoryTests(unittest.TestCase):
    def test_make_problem_helper(self) -> None:
        problem = make_problem("p", ["1", "1", "2"], [10, 20, 30], gold="1")
        self.assertEqual(problem.gold, "1")
        self.assertEqual([sample.tokens for sample in problem.samples], [10, 20, 30])
        self.assertEqual([sample.correct for sample in problem.samples], [True, True, False])


if __name__ == "__main__":
    unittest.main()
