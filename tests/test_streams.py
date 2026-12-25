import json
import tempfile
import unittest
from pathlib import Path

from budgeted_reasoning.streams import (
    ProblemStream,
    Sample,
    canonical_gold,
    file_sha256,
    load_benchmark,
    load_streams,
    save_streams,
    write_jsonl,
)
from tests.factories import make_problem


class StreamIOTests(unittest.TestCase):
    def test_plain_roundtrip(self) -> None:
        problems = [
            make_problem("a", ["1", "2", "1"], [10, 20, 30], gold="1", benchmark="toy"),
            make_problem("b", [None, "4"], [5, 6], gold="4", benchmark="toy"),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "streams.jsonl"
            self.assertEqual(save_streams(path, problems), 2)
            loaded = load_streams(path)
            self.assertEqual([p.problem_id for p in loaded], ["a", "b"])
            self.assertEqual(loaded[0].samples[1].tokens, 20)
            self.assertEqual(loaded[1].samples[0].answer, None)
            self.assertEqual(loaded[0].model_id, "test-model")
            self.assertEqual(loaded[0].level, 1)
            self.assertTrue(path.exists())

    def test_gzip_roundtrip(self) -> None:
        problems = [make_problem("a", ["1", "2"], [10, 10], gold="1")]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "streams.jsonl.gz"
            save_streams(path, problems)
            loaded = load_streams(path)
            self.assertEqual(len(loaded), 1)
            self.assertEqual(loaded[0].gold, "1")

    def test_validation_catches_inconsistency(self) -> None:
        problem = make_problem("a", ["1", "2"], [10, 10], gold="1")
        record = problem.to_record()
        record["samples"][1]["correct"] = True
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.jsonl"
            write_jsonl(path, [record])
            with self.assertRaises(ValueError):
                load_streams(path)
            # Loading without validation is allowed for forensic inspection.
            loaded = load_streams(path, validate=False)
            self.assertEqual(len(loaded), 1)

    def test_validation_catches_noncanonical_answer(self) -> None:
        problem = make_problem("a", ["1", "2"], [10, 10], gold="1")
        record = problem.to_record()
        record["samples"][0]["answer"] = "01"
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.jsonl"
            write_jsonl(path, [record])
            with self.assertRaises(ValueError):
                load_streams(path)

    def test_duplicate_ids_rejected(self) -> None:
        problem = make_problem("a", ["1", "2"], [10, 10], gold="1")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "dup.jsonl"
            write_jsonl(path, [problem.to_record(), problem.to_record()])
            with self.assertRaises(ValueError):
                load_streams(path)

    def test_empty_and_nonpositive_tokens_rejected(self) -> None:
        problem = make_problem("a", ["1", "2"], [0, 10], gold="1")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.jsonl"
            write_jsonl(path, [problem.to_record()])
            with self.assertRaises(ValueError):
                load_streams(path)
            empty = Path(tmp) / "empty.jsonl"
            empty.write_text("")
            with self.assertRaises(ValueError):
                load_streams(empty)


class BenchmarkIOTests(unittest.TestCase):
    def test_load_benchmark(self) -> None:
        rows = [
            {
                "problem_id": "p1",
                "benchmark": "demo",
                "question": "What is 2+2?",
                "answer": "4",
            }
        ]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bench.jsonl"
            write_jsonl(path, rows)
            loaded = load_benchmark(path)
            self.assertEqual(loaded, rows)

    def test_benchmark_requires_fields_and_unique_ids(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            missing = Path(tmp) / "missing.jsonl"
            write_jsonl(missing, [{"problem_id": "p1", "benchmark": "x"}])
            with self.assertRaises(ValueError):
                load_benchmark(missing)
            duplicate = Path(tmp) / "dup.jsonl"
            row = {"problem_id": "p1", "benchmark": "x", "question": "q", "answer": "1"}
            write_jsonl(duplicate, [row, row])
            with self.assertRaises(ValueError):
                load_benchmark(duplicate)

    def test_canonical_gold(self) -> None:
        self.assertEqual(canonical_gold("$1,000.50"), "1000.5")
        with self.assertRaises(ValueError):
            canonical_gold("   ")

    def test_file_sha256(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "x.txt"
            path.write_text("abc")
            self.assertEqual(
                file_sha256(path),
                "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
            )

    def test_problem_stream_roundtrip_from_record(self) -> None:
        problem = make_problem("a", ["1", "2"], [10, 12], gold="1")
        record = problem.to_record()
        self.assertEqual(record["schema_version"], "1.0")
        json.dumps(record)  # must be JSON-serializable
        restored = ProblemStream.from_record(record)
        self.assertEqual(restored.samples[1].tokens, 12)
        self.assertIsInstance(restored.samples[0], Sample)


if __name__ == "__main__":
    unittest.main()
