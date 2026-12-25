import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

from budgeted_reasoning import cli
from budgeted_reasoning.streams import load_streams, save_streams, write_jsonl
from tests.factories import make_problem
from tests.test_generation import BENCHMARKS


class BenchmarkCommandTests(unittest.TestCase):
    def test_generate_benchmark_writes_60_problems(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "procedural.jsonl"
            with redirect_stdout(io.StringIO()) as stdout:
                code = cli.main(["generate-benchmark", "--output", str(output)])
            self.assertEqual(code, 0)
            lines = [json.loads(line) for line in output.read_text().splitlines()]
            self.assertEqual(len(lines), 60)
            self.assertIn("Wrote 60 procedural_math_v1 problems", stdout.getvalue())
            self.assertIn("shopping=10", stdout.getvalue())


class GenerateCommandTests(unittest.TestCase):
    def _write_inputs(self, tmp: Path) -> tuple[Path, Path, Path]:
        benchmarks = tmp / "bench.jsonl"
        write_jsonl(benchmarks, BENCHMARKS)
        config = tmp / "config.toml"
        config.write_text(
            "[model]\n"
            'id = "fake/model"\n'
            'backend = "hf"\n'
            "\n"
            "[generation]\n"
            'backend = "hf"\n'
            "num_samples = 3\n"
            "max_new_tokens = 32\n"
            "seed = 99\n"
        )
        return benchmarks, config, tmp / "streams.jsonl"

    def test_generate_passes_config_and_overrides(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            benchmarks, config, output = self._write_inputs(tmp_path)
            metadata = {"totals": {
                "problems_generated_this_run": 3,
                "problems": 3,
                "samples": 9,
                "generated_tokens": 270,
                "elapsed_seconds_this_run": 1.5,
            }}
            with (
                patch(
                    "budgeted_reasoning.generation.generate_streams", return_value=metadata
                ) as run,
                redirect_stdout(io.StringIO()) as stdout,
            ):
                code = cli.main(
                    [
                        "generate",
                        "--benchmarks",
                        str(benchmarks),
                        "--output",
                        str(output),
                        "--config",
                        str(config),
                        "--temperature",
                        "0.3",
                        "--limit",
                        "2",
                        "--no-resume",
                    ]
                )
            self.assertEqual(code, 0)
            self.assertIn("Generated 3 problem(s)", stdout.getvalue())
            args, kwargs = run.call_args
            self.assertEqual(args[0], BENCHMARKS)
            self.assertEqual(args[1], output)
            self.assertEqual(kwargs["model_id"], "fake/model")
            self.assertEqual(kwargs["backend"], "hf")
            self.assertEqual(kwargs["num_samples"], 3)
            self.assertEqual(kwargs["max_new_tokens"], 32)
            self.assertEqual(kwargs["seed"], 99)
            self.assertEqual(kwargs["temperature"], 0.3)
            self.assertEqual(kwargs["limit"], 2)
            self.assertFalse(kwargs["resume"])
            self.assertEqual(kwargs["metadata_path"], tmp_path / "run_metadata.json")
            self.assertTrue(callable(kwargs["progress"]))

    def test_unknown_config_key_is_reported(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            benchmarks, config, output = self._write_inputs(tmp_path)
            config.write_text("[generation]\nnot_a_real_key = 1\n")
            with redirect_stderr(io.StringIO()) as stderr:
                code = cli.main(
                    ["generate", "--benchmarks", str(benchmarks), "--output", str(output), "--config", str(config)]
                )
            self.assertEqual(code, 2)
            self.assertIn("Unknown generation config key", stderr.getvalue())

    def test_missing_config_is_reported(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            benchmarks, _, output = self._write_inputs(Path(tmp))
            with redirect_stderr(io.StringIO()):
                code = cli.main(
                    ["generate", "--benchmarks", str(benchmarks), "--output", str(output), "--config", "/missing/config.toml"]
                )
            self.assertEqual(code, 2)

    def test_unparseable_gold_answer_is_rejected_before_loading_model(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            _, config, output = self._write_inputs(tmp_path)
            bad = tmp_path / "bad.jsonl"
            write_jsonl(bad, [{**BENCHMARKS[0], "answer": "   "}])
            with redirect_stderr(io.StringIO()) as stderr:
                code = cli.main(
                    ["generate", "--benchmarks", str(bad), "--output", str(output), "--config", str(config)]
                )
            self.assertEqual(code, 2)
            self.assertIn("unparseable answer", stderr.getvalue())
            self.assertFalse(output.exists())


class AnalyzeCommandTests(unittest.TestCase):
    def test_analyze_writes_all_artifacts(self) -> None:
        streams = []
        for index in range(4):
            streams.append(
                make_problem(
                    f"p{index}",
                    ["1", "1", "2", "1", "1", "2"],
                    [10, 12, 14, 16, 18, 20],
                    gold="1",
                    benchmark="toy",
                )
            )
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            streams_path = tmp_path / "streams.jsonl"
            save_streams(streams_path, streams)
            out = tmp_path / "results"
            figures = tmp_path / "figures"
            with redirect_stdout(io.StringIO()) as stdout:
                code = cli.main(
                    [
                        "analyze",
                        "--streams",
                        str(streams_path),
                        "--output-dir",
                        str(out),
                        "--figures-dir",
                        str(figures),
                        "--replicates",
                        "2",
                        "--bootstrap",
                        "20",
                        "--seed",
                        "1",
                    ]
                )
            self.assertEqual(code, 0)
            for name in (
                "summary.json",
                "curves.csv",
                "table_budget.csv",
                "per_problem.csv",
                "analysis_metadata.json",
            ):
                self.assertTrue((out / name).exists(), name)
            self.assertTrue((figures / "budget_accuracy.png").exists())
            self.assertTrue((figures / "allocation_behavior.png").exists())
            analysis_metadata = json.loads((out / "analysis_metadata.json").read_text())
            self.assertEqual(analysis_metadata["totals"]["problems"], 4)
            self.assertEqual(analysis_metadata["input_sha256"], __import__("hashlib").sha256(streams_path.read_bytes()).hexdigest())
            self.assertIn("Analyzed 4 problems", stdout.getvalue())
            # Loading the saved streams must pass validation.
            self.assertEqual(len(load_streams(streams_path)), 4)

    def test_analyze_no_figures_and_missing_input(self) -> None:
        problem = make_problem("a", ["1", "2", "1"], [10, 10, 10], gold="1")
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            streams_path = tmp_path / "streams.jsonl"
            save_streams(streams_path, [problem])
            out = tmp_path / "results"
            with redirect_stdout(io.StringIO()):
                code = cli.main(
                    [
                        "analyze",
                        "--streams",
                        str(streams_path),
                        "--output-dir",
                        str(out),
                        "--replicates",
                        "1",
                        "--bootstrap",
                        "5",
                        "--no-figures",
                    ]
                )
            self.assertEqual(code, 0)
            self.assertFalse((tmp_path / "figures").exists())
            with redirect_stderr(io.StringIO()) as stderr, redirect_stdout(io.StringIO()):
                missing = cli.main(
                    ["analyze", "--streams", str(tmp_path / "nope.jsonl"), "--no-figures"]
                )
            self.assertEqual(missing, 2)
            self.assertIn("error:", stderr.getvalue())


class ConfigParsingTests(unittest.TestCase):
    def test_flatten_generation_config(self) -> None:
        config = {
            "model": {"id": "m", "device": "cpu", "dtype": "float32"},
            "generation": {"num_samples": 5, "seed": 3},
        }
        flat = cli._flatten_generation_config(config)
        self.assertEqual(
            flat,
            {"model_id": "m", "device": "cpu", "dtype": "float32", "num_samples": 5, "seed": 3},
        )
        self.assertEqual(cli._flatten_generation_config({}), {})
        self.assertEqual(cli._load_config(None), {})


if __name__ == "__main__":
    unittest.main()
