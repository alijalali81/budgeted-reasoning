import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from budgeted_reasoning import generation
from budgeted_reasoning.streams import load_streams
from tests.factories import make_problem

BENCHMARKS = [
    {
        "problem_id": f"toy-{index}",
        "benchmark": "toy",
        "category": "toy",
        "level": 1,
        "question": f"What is {index} + 1?",
        "answer": str(index + 1),
        "source": "unit test",
    }
    for index in range(3)
]


def fake_backend(
    pending,
    indexed,
    output_path,
    existing,
    *,
    model_id,
    fingerprint,
    num_samples,
    progress=None,
    **kwargs,
):
    """Stand in for a model backend by writing deterministic fake samples."""
    for position, record in enumerate(pending, start=1):
        gold = generation.canonical_gold(record["answer"])
        samples = []
        for sample_index in range(num_samples):
            # The first sample is always correct so streams remain valid data.
            answer = gold if sample_index == 0 or sample_index % 2 == 0 else "0"
            samples.append(
                {
                    "index": sample_index,
                    "seed": 7,
                    "text": f"Reasoning. \\boxed{{{answer}}}",
                    "answer": answer,
                    "correct": answer == gold,
                    "tokens": 10 + sample_index,
                    "finish_reason": "stop",
                }
            )
        row = generation._make_row(record, samples, model_id=model_id, fingerprint=fingerprint)
        generation._append_record(output_path, row)
        existing[record["problem_id"]] = row
        if progress is not None:
            progress({"position": position, "total": len(pending)})
    return {"backend": "hf", "device": "fake-cpu"}


class GenerationTests(unittest.TestCase):
    def _run(self, output, **overrides):
        kwargs = {
            "model_id": "fake/model",
            "backend": "hf",
            "num_samples": 4,
            "max_new_tokens": 16,
            "seed": 11,
        }
        kwargs.update(overrides)
        with patch.object(generation, "_resolve_backend", return_value="hf"), patch.object(
            generation, "_generate_pending_hf", side_effect=fake_backend
        ) as backend:
            metadata = generation.generate_streams(BENCHMARKS, output, **kwargs)
        return metadata, backend

    def test_writes_valid_streams_and_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "streams.jsonl"
            events = []
            kwargs = {"progress": events.append}
            metadata, backend = self._run(output, **kwargs)
            self.assertEqual(backend.call_count, 1)
            streams = load_streams(output)
            self.assertEqual([stream.problem_id for stream in streams], ["toy-0", "toy-1", "toy-2"])
            self.assertEqual([len(stream.samples) for stream in streams], [4, 4, 4])
            self.assertEqual(streams[0].samples[0].answer, streams[0].gold)
            self.assertEqual(metadata["totals"]["problems"], 3)
            self.assertEqual(metadata["totals"]["samples"], 12)
            self.assertEqual(metadata["totals"]["generated_tokens"], 3 * (10 + 11 + 12 + 13))
            self.assertEqual(metadata["generation_config"]["num_samples"], 4)
            self.assertEqual(metadata["benchmark_counts"], {"toy": 3})
            self.assertTrue((Path(tmp) / "run_metadata.json").exists())
            self.assertEqual([event["position"] for event in events], [1, 2, 3])

    def test_resume_skips_completed_problems(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "streams.jsonl"
            self._run(output)
            before = output.read_text()
            metadata, backend = self._run(output)
            self.assertEqual(backend.call_count, 0)
            self.assertEqual(output.read_text(), before)
            self.assertEqual(metadata["totals"]["problems_generated_this_run"], 0)
            self.assertEqual(metadata["runtime"]["device"], "not-loaded")

    def test_limit_then_extend_with_resume(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "streams.jsonl"
            first, _ = self._run(output, limit=2)
            self.assertEqual(first["totals"]["problems"], 2)
            second, backend = self._run(output, limit=3)
            self.assertEqual(second["totals"]["problems_generated_this_run"], 1)
            self.assertEqual(backend.call_count, 1)
            self.assertEqual(len(load_streams(output)), 3)

    def test_resume_rejects_changed_generation_settings(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "streams.jsonl"
            self._run(output)
            with self.assertRaises(ValueError):
                self._run(output, num_samples=3)
            with self.assertRaises(ValueError):
                self._run(output, temperature=0.9)

    def test_no_resume_rejects_existing_output(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "streams.jsonl"
            self._run(output)
            with self.assertRaises(FileExistsError):
                self._run(output, resume=False)

    def test_truncated_final_line_is_repaired_and_regenerated(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "streams.jsonl"
            self._run(output)
            text = output.read_text()
            truncated = text[: len(text) - 25]
            output.write_text(truncated)
            metadata, backend = self._run(output)
            self.assertEqual(backend.call_count, 1)
            self.assertEqual(metadata["totals"]["problems_generated_this_run"], 1)
            streams = load_streams(output)
            self.assertEqual(len(streams), 3)
            # The rewritten file must not contain the corrupt prefix line twice.
            self.assertEqual(output.read_text().count("toy-2"), 1)

    def test_gzip_output(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "streams.jsonl.gz"
            metadata, _ = self._run(output)
            self.assertEqual(metadata["totals"]["problems"], 3)
            self.assertEqual(len(load_streams(output)), 3)

    def test_validation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "streams.jsonl"
            with self.assertRaises(ValueError):
                self._run(output, num_samples=0)
            with self.assertRaises(ValueError):
                self._run(output, max_new_tokens=0)
            with self.assertRaises(ValueError):
                self._run(output, temperature=0.0)
            with self.assertRaises(ValueError):
                self._run(output, top_p=0.0)
            with self.assertRaises(ValueError):
                self._run(output, top_k=-1)
            with self.assertRaises(ValueError):
                self._run(output, limit=0)
            with self.assertRaises(ValueError):
                self._run(output, prompt_version="unknown")
            self.assertFalse(output.exists())

    def test_load_existing_ignores_blank_and_corrupt_lines(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "x.jsonl"
            row = make_problem("a", ["1", "2"], [3, 4], gold="1").to_record()
            path.write_text(json.dumps(row) + "\n\n{not json}\n")
            records, needs_rewrite = generation._load_existing(path)
            self.assertTrue(needs_rewrite)
            self.assertEqual(list(records), ["a"])
            generation._rewrite_records(path, records)
            self.assertEqual(path.read_text(), json.dumps(row) + "\n")


if __name__ == "__main__":
    unittest.main()
