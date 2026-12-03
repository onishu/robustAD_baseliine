"""The coreset rule is fixed before seed 1 is read. No dataset and no model."""

from __future__ import annotations

import inspect
import unittest

from robustad.theme_a.jspe_bootstrap import evaluate_capacity
from robustad.theme_a.jspe_seed1_capacity import (
    SENTENCE_DEPENDS,
    SENTENCE_HOLDS,
    judgment_paragraph,
    rule_parts,
)
from robustad.theme_a.run_jspe_cap3 import OUTPUT_BY_SEED, OUTPUT_NAME


class Seed1CapacityTests(unittest.TestCase):
    def test_seed0_numbers_satisfy_both_parts(self) -> None:
        parts = rule_parts(9, 12, 81, 81, 69, 66)
        self.assertTrue(parts["a"])
        self.assertTrue(parts["b"])

    def test_both_seeds_use_the_holds_sentence(self) -> None:
        held = {"a": True, "b": True, "a_m5": True, "a_p5": True}
        self.assertEqual(judgment_paragraph(held, held), SENTENCE_HOLDS)

    def test_a_failure_names_the_broken_part(self) -> None:
        held = {"a": True, "b": True, "a_m5": True, "a_p5": True}
        broken = {"a": False, "b": True, "a_m5": False, "a_p5": True}
        text = judgment_paragraph(held, broken)
        self.assertIn("(a)", text)
        self.assertNotIn("(b)", text)
        self.assertIn(SENTENCE_DEPENDS, text)
        self.assertNotIn(SENTENCE_HOLDS, text)

    def test_b_failure_is_separate_from_a(self) -> None:
        held = {"a": True, "b": True, "a_m5": True, "a_p5": True}
        broken = {"a": True, "b": False, "a_m5": True, "a_p5": True}
        text = judgment_paragraph(held, broken)
        self.assertIn("(b)", text)
        self.assertNotIn("(a)", text)
        self.assertIn(SENTENCE_DEPENDS, text)

    def test_equal_anomaly_count_satisfies_b(self) -> None:
        parts = rule_parts(9, 12, 81, 81, 66, 66)
        self.assertTrue(parts["a"])
        self.assertTrue(parts["b"])

    def test_equal_normal_count_does_not_satisfy_a(self) -> None:
        parts = rule_parts(81, 12, 81, 81, 69, 66)
        self.assertFalse(parts["a"])
        self.assertFalse(parts["a_m5"])
        self.assertTrue(parts["a_p5"])

    def test_seed_directories_stay_apart(self) -> None:
        self.assertEqual(OUTPUT_BY_SEED[0], OUTPUT_NAME)
        self.assertEqual(OUTPUT_BY_SEED[0], "results_jspe41_cap3")
        self.assertEqual(OUTPUT_BY_SEED[1], "results_jspe41_seed1_cap3")

    def test_capacity_interval_family_keeps_the_old_default(self) -> None:
        default = inspect.signature(evaluate_capacity).parameters["family"].default
        self.assertEqual(default, "176947 − 58982の3向き")


if __name__ == "__main__":
    unittest.main()
