import unittest

from src.audit import (
    answers_equal,
    blind_teacher_strata,
    exact_chair,
    extract_answer,
    interpolate_state_dict,
    paired_accuracy,
    paired_bootstrap_difference,
    stratified_paired_accuracy,
)


class ExtractionTests(unittest.TestCase):
    def test_last_explicit_choice_is_used_not_earlier_reasoning_mention(self):
        text = "Maybe A is plausible. After checking, the answer is (B)."
        self.assertEqual(extract_answer(text), "B")

    def test_boxed_answer_and_forced_conclusion(self):
        self.assertEqual(extract_answer("work... \\boxed{Two}"), "2")

    def test_freeform_uses_last_boxed_or_last_number(self):
        self.assertEqual(extract_answer("try 3 then 4; final \\boxed{5.20}", freeform=True), "5.20")
        self.assertEqual(extract_answer("calculation 12, then 15", freeform=True), "15")

    def test_substring_is_not_answer_match(self):
        self.assertFalse(answers_equal("reasoning mentions 1 then concludes 10", "1", numeric=True))
        self.assertTrue(answers_equal("1,234.50", "1234.5", numeric=True))


class EvaluationTests(unittest.TestCase):
    def test_paired_accuracy_tracks_discordant_items(self):
        result = paired_accuracy([True, True, False, False], [True, False, True, False])
        self.assertEqual((result.base_only, result.student_only), (1, 1))
        self.assertEqual(result.difference_points, 0.0)

    def test_paired_bootstrap_is_deterministic_and_contains_observed_mean(self):
        base, student = [False] * 8, [True] * 8
        first = paired_bootstrap_difference(base, student, resamples=100, seed=7)
        second = paired_bootstrap_difference(base, student, resamples=100, seed=7)
        self.assertEqual(first, second)
        self.assertEqual(first, (100.0, 100.0, 100.0))

    def test_blind_teacher_strata_and_decomposition(self):
        strata = blind_teacher_strata([True, False, True, False])
        result = stratified_paired_accuracy([True, True, False, False], [True, False, True, False], strata)
        self.assertEqual(result["text-solvable"].n, 2)
        self.assertEqual(result["image-requiring"].n, 2)

    def test_exact_chair_does_not_forgive_similar_but_different_object(self):
        score = exact_chair([{"dog", "cat"}], [{"dog"}], [{"cat"}])
        self.assertEqual(score, 50.0)

    def test_interpolation_endpoints_and_midpoint(self):
        base = {"w": [0.0, 2.0]}
        student = {"w": [4.0, 2.0]}
        self.assertEqual(interpolate_state_dict(base, student, 0.0), base)
        self.assertEqual(interpolate_state_dict(base, student, 1.0), {"w": [4.0, 2.0]})
        self.assertEqual(interpolate_state_dict(base, student, 0.75), {"w": [3.0, 2.0]})

    def test_mismatch_and_invalid_inputs_fail(self):
        with self.assertRaises(ValueError):
            paired_accuracy([], [])
        with self.assertRaises(ValueError):
            interpolate_state_dict({"w": [1]}, {"x": [1]}, 0.5)


if __name__ == "__main__":
    unittest.main()
