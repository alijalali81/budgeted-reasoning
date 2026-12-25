import random
import unittest

from budgeted_reasoning.policies import (
    PolicyResult,
    acquisition_score,
    permute_problem_streams,
    run_adaptive_consensus,
    run_budget_policy,
    run_uniform,
)
from tests.factories import make_problem


def accuracy(result: PolicyResult, gold: list[str]) -> float:
    return sum(prediction == answer for prediction, answer in zip(result.predictions, gold)) / len(gold)


class AcquisitionScoreTests(unittest.TestCase):
    def test_unanimous_has_zero_swing_and_margin(self) -> None:
        self.assertEqual(acquisition_score(["54", "54"], "swing"), 0.0)
        self.assertEqual(acquisition_score(["54", "54"], "margin"), 0.0)
        self.assertGreater(acquisition_score(["54", "54"], "entropy"), 0.0)

    def test_split_vote_scores(self) -> None:
        # 1-1: only a vote for the runner-up (later tie-break) flips the lead.
        self.assertAlmostEqual(acquisition_score(["54", "55"], "swing"), 1.5 / 3.5)
        self.assertEqual(acquisition_score(["54", "55"], "margin"), 1.0)
        # 2-1: a runner-up vote ties the lead, counted as half a flip.
        self.assertAlmostEqual(
            acquisition_score(["54", "55", "54"], "swing"),
            0.5 * 1.5 / 4.5,
        )
        self.assertAlmostEqual(acquisition_score(["54", "55", "54"], "margin"), 2.0 / 3.0)
        # A 3-1 lead cannot be tied by one additional vote.
        self.assertEqual(acquisition_score(["54", "55", "54", "54"], "swing"), 0.0)

    def test_per_token_normalization(self) -> None:
        answers = ["54", "55"]
        base = acquisition_score(answers, "swing", mean_tokens=10.0)
        self.assertAlmostEqual(base, acquisition_score(answers, "swing", mean_tokens=20.0) * 2.0)

    def test_none_answers_are_ignored(self) -> None:
        self.assertEqual(acquisition_score([None, None], "swing"), 1.0)
        self.assertEqual(acquisition_score(["54", "54", None], "swing"), 0.0)

    def test_unknown_method(self) -> None:
        with self.assertRaises(ValueError):
            acquisition_score(["1"], "oracle")


class UniformPolicyTests(unittest.TestCase):
    def test_uniform_predictions_and_tokens(self) -> None:
        problems = [
            make_problem("a", ["1", "2", "1"], [10, 10, 10], gold="1"),
            make_problem("b", ["3", "2", "2"], [5, 6, 7], gold="2"),
        ]
        result = run_uniform(problems, 3)
        self.assertEqual(result.predictions, ("1", "2"))
        self.assertEqual(result.used_samples, (3, 3))
        self.assertEqual(result.tokens, 48)
        self.assertEqual(accuracy(result, ["1", "2"]), 1.0)

    def test_uniform_rejects_short_streams(self) -> None:
        with self.assertRaises(ValueError):
            run_uniform([make_problem("a", ["1", "2"])], 3)


class AdaptiveConsensusTests(unittest.TestCase):
    def test_stops_on_agreement(self) -> None:
        problem = make_problem("a", ["1", "1", "2", "2"], tokens=[10, 10, 10, 10], gold="1")
        result = run_adaptive_consensus([problem], 0.75, 2)
        self.assertEqual(result.used_samples, (2,))
        self.assertEqual(result.tokens, 20)
        self.assertEqual(result.predictions, ("1",))

    def test_continues_after_split(self) -> None:
        problem = make_problem("a", ["1", "2", "2", "2"], tokens=[10, 10, 10, 10], gold="2")
        result = run_adaptive_consensus([problem], 0.6, 2)
        self.assertEqual(result.used_samples, (3,))
        self.assertEqual(result.tokens, 30)
        self.assertEqual(result.predictions, ("2",))
        # At a stricter 0.75 threshold, 2/3 is not enough and a fourth sample is needed.
        stricter = run_adaptive_consensus([problem], 0.75, 2)
        self.assertEqual(stricter.used_samples, (4,))

    def test_unanimity_threshold_runs_to_limit(self) -> None:
        problem = make_problem("a", ["1", "2", "2", "2"], tokens=[10, 10, 10, 10], gold="2")
        result = run_adaptive_consensus([problem], 1.0, 2)
        self.assertEqual(result.used_samples, (4,))
        self.assertEqual(result.predictions, ("2",))

    def test_min_votes(self) -> None:
        problem = make_problem("a", ["1", "1", "1", "2"], gold="1")
        result = run_adaptive_consensus([problem], 0.5, 3)
        self.assertEqual(result.used_samples, (3,))

    def test_none_answers_do_not_stop(self) -> None:
        problem = make_problem("a", [None, None, "1", "1"], gold="1")
        result = run_adaptive_consensus([problem], 0.6, 2)
        self.assertEqual(result.used_samples, (4,))
        self.assertEqual(result.predictions, ("1",))

    def test_validation(self) -> None:
        problem = make_problem("a", ["1", "1"])
        with self.assertRaises(ValueError):
            run_adaptive_consensus([problem], 0.0, 2)
        with self.assertRaises(ValueError):
            run_adaptive_consensus([problem], 0.6, 0)
        with self.assertRaises(ValueError):
            run_adaptive_consensus([problem], 0.6, 2, max_samples=1)


class BudgetPolicyTests(unittest.TestCase):
    def _problems(self):
        unanimous = make_problem(
            "unanimous", ["1", "1", "1", "1"], [10, 10, 10, 10], gold="1"
        )
        contested = make_problem(
            "contested", ["2", "1", "2", "1"], [10, 10, 10, 10], gold="2"
        )
        return [unanimous, contested]

    def test_base_prior_and_spend(self) -> None:
        problems = self._problems()
        for method in ("swing", "margin", "entropy"):
            result = run_budget_policy(problems, 50, method)
            self.assertEqual(result.tokens, 50)
            self.assertEqual(result.used_samples[0], 2)
            self.assertEqual(result.used_samples[1], 3)
            self.assertEqual(result.predictions, ("1", "2"))
            self.assertEqual(accuracy(result, ["1", "2"]), 1.0)

    def test_budget_limits_are_respected(self) -> None:
        problems = self._problems()
        base = run_budget_policy(problems, 40, "swing")
        self.assertEqual(base.tokens, 40)
        self.assertEqual(base.used_samples, (2, 2))
        tight = run_budget_policy(problems, 49, "swing")
        self.assertEqual(tight.tokens, 40)

    def test_full_budget_consumes_everything(self) -> None:
        problems = self._problems()
        result = run_budget_policy(problems, 80, "swing")
        self.assertEqual(result.tokens, 80)
        self.assertEqual(result.used_samples, (4, 4))
        self.assertEqual(result.predictions, ("1", "2"))

    def test_budget_below_prior_raises(self) -> None:
        with self.assertRaises(ValueError):
            run_budget_policy(self._problems(), 39, "swing")

    def test_skips_sample_that_does_not_fit(self) -> None:
        expensive = make_problem("expensive", ["2", "1", "2", "1"], [10, 10, 50, 10], gold="2")
        cheap = make_problem("cheap", ["1", "1", "1", "1"], [10, 10, 10, 10], gold="1")
        # Base cost is 40. Only 10 tokens remain: expensive's next sample costs 50,
        # so the policy falls through to cheap even though expensive scores higher.
        result = run_budget_policy([expensive, cheap], 50, "margin")
        self.assertEqual(result.used_samples, (2, 3))
        self.assertEqual(result.tokens, 50)

    def test_random_policy_is_deterministic_and_affordable(self) -> None:
        problems = self._problems()
        first = run_budget_policy(problems, 60, "random", rng=random.Random(7))
        second = run_budget_policy(problems, 60, "random", rng=random.Random(7))
        self.assertEqual(first, second)
        self.assertEqual(first.tokens, 60)
        self.assertLessEqual(sum(first.used_samples), sum(second.used_samples))
        full = run_budget_policy(problems, 80, "random", rng=random.Random(7))
        self.assertEqual(full.used_samples, (4, 4))
        self.assertEqual(full.tokens, 80)

    def test_invalid_arguments(self) -> None:
        with self.assertRaises(ValueError):
            run_budget_policy(self._problems(), 80, "unknown")
        with self.assertRaises(ValueError):
            run_budget_policy([make_problem("x", ["1"])], 10, "swing")
        with self.assertRaises(ValueError):
            run_budget_policy([], 10, "swing")

    def test_none_answers_can_receive_samples(self) -> None:
        problems = [
            make_problem("a", [None, None, "1", "1"], [10, 10, 10, 10], gold="1"),
            make_problem("b", ["1", "1", "1", "1"], [10, 10, 10, 10], gold="1"),
        ]
        result = run_budget_policy(problems, 50, "swing")
        self.assertEqual(result.used_samples[0], 3)
        self.assertEqual(result.predictions, ("1", "1"))


class PermutationTests(unittest.TestCase):
    def test_first_two_fixed_and_rest_permuted(self) -> None:
        problem = make_problem("a", ["1", "2", "3", "4", "5", "6"], tokens=[1, 2, 3, 4, 5, 6])
        shuffled = permute_problem_streams([problem], random.Random(3), keep_first=2)[0]
        self.assertEqual([sample.index for sample in shuffled.samples[:2]], [0, 1])
        self.assertEqual(sorted(sample.index for sample in shuffled.samples), list(range(6)))
        self.assertEqual([sample.tokens for sample in shuffled.samples[:2]], [1, 2])

    def test_short_stream_unchanged(self) -> None:
        problem = make_problem("a", ["1", "1"])
        shuffled = permute_problem_streams([problem], random.Random(3))[0]
        self.assertEqual(shuffled.samples, problem.samples)


if __name__ == "__main__":
    unittest.main()
