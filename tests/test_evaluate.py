import csv
import json
import tempfile
import unittest
from pathlib import Path

from budgeted_reasoning.evaluate import (
    BUDGET_FRACTIONS,
    BUDGET_POLICIES,
    TABLE_FRACTIONS,
    analyze_streams,
    write_curve_csv,
    write_per_problem_csv,
    write_summary,
    write_table_csv,
)
from budgeted_reasoning.policies import ADAPTIVE_CONFIGS
from tests.factories import make_problem


def make_benchmark(benchmark: str, n_problems: int = 6):
    problems = []
    for index in range(n_problems):
        pid = f"{benchmark}-{index:02d}"
        if index % 2 == 0:
            # Unanimous and already correct: additional samples mostly cannot help.
            answers = ["1", "1", "1", "1", "1", "1"]
            gold = "1"
        else:
            # Contested and initially wrong: the first two samples tie, so the
            # earliest (wrong) answer wins; one extra sample resolves it to 1.
            answers = ["2", "1", "1", "1", "1", "1"]
            gold = "1"
        tokens = [8 + index + 2 * position for position in range(len(answers))]
        problems.append(
            make_problem(
                pid,
                answers,
                tokens,
                gold=gold,
                benchmark=benchmark,
                category="easy" if index % 2 == 0 else "hard",
                level=1 if index % 2 == 0 else 3,
            )
        )
    return problems


class EvaluateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.streams = make_benchmark("alpha", 6) + make_benchmark("beta", 4)
        cls.summary, cls.diagnostics = analyze_streams(
            cls.streams, n_replicates=3, seed=11, n_bootstrap=30
        )

    def test_top_level_structure(self) -> None:
        self.assertEqual(set(self.summary["benchmarks"]), {"alpha", "beta"})
        self.assertEqual(self.summary["benchmarks"]["alpha"]["n_problems"], 6)
        self.assertEqual(self.summary["benchmarks"]["beta"]["n_problems"], 4)
        self.assertEqual(self.summary["config"]["n_replicates"], 3)
        self.assertEqual(self.summary["config"]["budget_fractions"], list(BUDGET_FRACTIONS))
        self.assertIn("mean_auc", self.summary["overall"])
        self.assertIn("best_policy_by_mean_auc", self.summary["overall"])
        json.dumps(self.summary)

    def test_uniform_and_single_points(self) -> None:
        result = self.summary["benchmarks"]["alpha"]
        self.assertEqual([point["n"] for point in result["uniform"]], [1, 2, 3, 4, 5, 6])
        self.assertEqual(result["single"]["accuracy"], result["uniform"][0]["accuracy"])
        self.assertEqual(result["single"]["tokens"], result["uniform"][0]["tokens"])
        for point in result["uniform"]:
            self.assertGreaterEqual(point["accuracy"], 0.0)
            self.assertLessEqual(point["accuracy"], 1.0)
            self.assertLessEqual(point["ci_low"], point["ci_high"])
            self.assertGreaterEqual(point["shuffle_sd"], 0.0)
        # With these toy streams, 6-sample self-consistency should be perfect.
        self.assertEqual(result["uniform"][-1]["accuracy"], 1.0)

    def test_adaptive_points_shape(self) -> None:
        result = self.summary["benchmarks"]["alpha"]
        self.assertEqual(len(result["adaptive"]), len(ADAPTIVE_CONFIGS))
        for point in result["adaptive"]:
            self.assertIn("threshold", point)
            self.assertIn("min_votes", point)
            self.assertGreaterEqual(point["tokens"], 6)  # at least one sample per problem
            self.assertLessEqual(point["tokens"], result["max_tokens"])
            self.assertLessEqual(point["ci_low"], point["ci_high"])

    def test_budget_curves(self) -> None:
        result = self.summary["benchmarks"]["alpha"]
        self.assertEqual(set(result["budget"]), set(BUDGET_POLICIES))
        base = result["base_tokens"]
        maximum = result["max_tokens"]
        zero_accuracy = result["uniform"][1]["accuracy"]
        full_accuracy = result["uniform"][-1]["accuracy"]
        for policy in BUDGET_POLICIES:
            points = result["budget"][policy]
            self.assertEqual(len(points), len(BUDGET_FRACTIONS))
            self.assertAlmostEqual(points[0]["tokens"], base)
            self.assertAlmostEqual(points[-1]["tokens"], maximum)
            self.assertAlmostEqual(points[0]["accuracy"], zero_accuracy)
            self.assertAlmostEqual(points[-1]["accuracy"], full_accuracy)
            for fraction, point in zip(BUDGET_FRACTIONS, points):
                self.assertEqual(point["budget_fraction"], fraction)
                self.assertLessEqual(point["tokens"], point["limit_tokens"] + 1e-6)
                self.assertGreaterEqual(point["tokens"], base - 1e-6)
                self.assertLessEqual(point["ci_low"], point["ci_high"])
                self.assertGreaterEqual(point["accuracy"], 0.0)
                self.assertLessEqual(point["accuracy"], 1.0)
            self.assertGreaterEqual(result["auc"][policy], 0.0)
            self.assertLessEqual(result["auc"][policy], 1.0)

    def test_uniform_auc(self) -> None:
        result = self.summary["benchmarks"]["alpha"]
        self.assertGreaterEqual(result["uniform_auc"], 0.0)
        self.assertLessEqual(result["uniform_auc"], 1.0)

    def test_table_structure(self) -> None:
        result = self.summary["benchmarks"]["alpha"]
        self.assertEqual(len(result["table"]), len(TABLE_FRACTIONS) * (len(BUDGET_POLICIES) + 1))
        at_zero = [row for row in result["table"] if row["budget_fraction"] == 0.0]
        uniform_zero = next(row for row in at_zero if row["policy"] == "uniform")
        self.assertEqual(uniform_zero["setting"], "n=2")
        self.assertAlmostEqual(uniform_zero["tokens"], result["base_tokens"])
        at_full = [row for row in result["table"] if row["budget_fraction"] == 1.0]
        uniform_full = next(row for row in at_full if row["policy"] == "uniform")
        self.assertAlmostEqual(uniform_full["tokens"], result["max_tokens"])

    def test_allocation_diagnostics(self) -> None:
        result = self.summary["benchmarks"]["alpha"]
        allocation = result["allocation"]
        self.assertEqual(allocation["policy"], result["best_policy"])
        self.assertEqual(allocation["budget_fraction"], 0.5)
        self.assertEqual(sum(allocation["problem_counts"].values()), 6)
        self.assertEqual(set(allocation["problem_counts"]), {"unanimous", "contested"})
        self.assertAlmostEqual(sum(allocation["problem_share"].values()), 1.0)
        self.assertAlmostEqual(sum(allocation["extra_sample_share"].values()), 1.0)
        self.assertAlmostEqual(sum(allocation["used_sample_share"].values()), 1.0)
        self.assertGreater(
            allocation["extra_sample_share"]["contested"],
            allocation["problem_share"]["contested"],
        )

    def test_determinism(self) -> None:
        again, _ = analyze_streams(self.streams, n_replicates=3, seed=11, n_bootstrap=30)
        self.assertEqual(again, self.summary)

    def test_empty_input_rejected(self) -> None:
        with self.assertRaises(ValueError):
            analyze_streams([], n_replicates=1, n_bootstrap=5)

    def test_requires_two_samples(self) -> None:
        too_short = [make_problem("a", ["1"], [10], gold="1")]
        with self.assertRaises(ValueError):
            analyze_streams(too_short, n_replicates=1, n_bootstrap=5)


class ArtifactWriterTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.streams = make_benchmark("alpha", 4)
        cls.summary, cls.diagnostics = analyze_streams(
            cls.streams, n_replicates=2, seed=5, n_bootstrap=20
        )

    def test_write_artifacts(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            write_summary(self.summary, out / "summary.json")
            write_curve_csv(self.summary, out / "curves.csv")
            write_table_csv(self.summary, out / "table_budget.csv")
            write_per_problem_csv(self.summary, self.diagnostics, out / "per_problem.csv")

            self.assertEqual(json.loads((out / "summary.json").read_text())["benchmarks"].keys(), {"alpha"})
            with open(out / "curves.csv", newline="") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(len(rows), 6 + len(ADAPTIVE_CONFIGS) + len(BUDGET_POLICIES) * 21)
            self.assertEqual({row["family"] for row in rows}, {"uniform", "adaptive", "budget"})

            with open(out / "table_budget.csv", newline="") as handle:
                table_rows = list(csv.DictReader(handle))
            self.assertEqual(len(table_rows), len(TABLE_FRACTIONS) * (len(BUDGET_POLICIES) + 1))

            with open(out / "per_problem.csv", newline="") as handle:
                per_problem = list(csv.DictReader(handle))
            self.assertEqual(len(per_problem), 4)
            self.assertEqual(per_problem[0]["first_two_group"], "unanimous")
            self.assertEqual(per_problem[1]["first_two_group"], "contested")
            self.assertEqual(per_problem[0]["full_sc_answer"], "1")
            self.assertEqual(per_problem[1]["full_sc_answer"], "1")
            self.assertEqual(per_problem[1]["first_correct"], "False")
            self.assertEqual(per_problem[1]["two_sample_correct"], "False")
            self.assertEqual(per_problem[0]["best_budget_policy"], self.summary["benchmarks"]["alpha"]["best_policy"])
            self.assertGreaterEqual(float(per_problem[0]["best_half_budget_samples_mean"]), 2.0)


if __name__ == "__main__":
    unittest.main()
