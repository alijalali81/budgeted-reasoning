import unittest
from collections import Counter
from pathlib import Path

from budgeted_reasoning.answers import normalize_answer
from budgeted_reasoning.procedural import generate_procedural_benchmark
from budgeted_reasoning.streams import load_benchmark, load_streams

REPO_ROOT = Path(__file__).resolve().parents[1]


class CommittedBenchmarkTests(unittest.TestCase):
    def test_procedural_benchmark_matches_generator(self) -> None:
        committed = load_benchmark(REPO_ROOT / "benchmarks" / "procedural_math_v1.jsonl")
        self.assertEqual(committed, generate_procedural_benchmark())

    def test_gsm8k_subset_schema(self) -> None:
        rows = load_benchmark(REPO_ROOT / "benchmarks" / "gsm8k_subset_50.jsonl")
        self.assertEqual(len(rows), 50)
        self.assertEqual(Counter(row["level"] for row in rows), {1: 16, 2: 17, 3: 17})
        self.assertEqual(len({row["question"] for row in rows}), 50)
        self.assertEqual(len({row["problem_id"] for row in rows}), 50)
        for row in rows:
            self.assertEqual(row["benchmark"], "gsm8k")
            self.assertEqual(normalize_answer(row["answer"]), row["answer"], row["problem_id"])
            self.assertTrue(row["source"].startswith("openai/grade-school-math test["))
            self.assertGreater(row["solution_steps"], 0)
        steps_by_level = {
            level: [row["solution_steps"] for row in rows if row["level"] == level]
            for level in (1, 2, 3)
        }
        # Annotation-count tertiles should be ordered even though sampling is random within them.
        self.assertLessEqual(max(steps_by_level[1]), min(steps_by_level[2]))
        self.assertLessEqual(max(steps_by_level[2]), min(steps_by_level[3]))


class ReferenceRunTests(unittest.TestCase):
    def test_reference_streams_are_complete_and_valid(self) -> None:
        streams = load_streams(REPO_ROOT / "results" / "qwen3-0.6b" / "streams.jsonl")
        self.assertEqual(
            Counter(stream.benchmark for stream in streams),
            {"gsm8k": 50, "procedural_math_v1": 60},
        )
        for stream in streams:
            self.assertEqual(len(stream.samples), 8, stream.problem_id)
            self.assertEqual([sample.index for sample in stream.samples], list(range(8)))
            self.assertEqual(stream.model_id, "Qwen/Qwen3-0.6B")
            self.assertGreater(sum(sample.tokens for sample in stream.samples), 0)
        config = streams[0].generation_config
        self.assertEqual(config["model_id"], "Qwen/Qwen3-0.6B")
        self.assertEqual(config["num_samples"], 8)
        self.assertEqual(config["max_new_tokens"], 384)
        self.assertEqual(config["temperature"], 0.7)
        self.assertEqual(config["top_p"], 0.8)
        self.assertEqual(config["top_k"], 20)
        self.assertEqual(config["seed"], 2026)
        self.assertFalse(config["enable_thinking"])
        self.assertEqual(config["prompt_version"], "math-cot-boxed-v1")


if __name__ == "__main__":
    unittest.main()
