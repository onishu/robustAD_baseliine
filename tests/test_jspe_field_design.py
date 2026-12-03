"""Label-free angle rule. No dataset and no model."""

from __future__ import annotations

import unittest
from pathlib import Path

from robustad.theme_a.jspe_field_design import (
    SENTENCE_DROPS,
    SENTENCE_STAYS,
    adaptation_angles,
    angle_within_limit,
    coreset_count,
    decisions_conflict,
    design_angle,
    design_decision,
    design_views,
    minimum_margin,
    round_half_up_tenth,
    split_by_filename,
    split_rotation,
)
from robustad.theme_a.jspe_field_restore import SENTENCE_ANGLE, SENTENCE_REMAINS


class FieldDesignTests(unittest.TestCase):
    def test_even_positions_are_adaptation(self) -> None:
        adaptation, evaluation = split_by_filename(["c", "a", "b"])
        self.assertEqual(adaptation, ["a", "c"])
        self.assertEqual(evaluation, ["b"])

    def test_labels_are_split_separately(self) -> None:
        stems = {
            0: [path.stem for path in (Path("n2.png"), Path("n0.png"), Path("n1.png"), Path("n3.png"))],
            1: [path.stem for path in (Path("a2.png"), Path("a0.png"), Path("a1.png"))],
        }
        split = split_rotation(stems)
        self.assertEqual(split["adaptation"], ["n0", "n2", "a0", "a2"])
        self.assertEqual(split["evaluation"], ["n1", "n3", "a1"])

    def test_evaluation_angles_are_not_read(self) -> None:
        rows = [
            {"source_id": "a", "condition": "field", "failed": "False", "estimated_degrees": "10"},
            {"source_id": "b", "condition": "field", "failed": "True", "estimated_degrees": "80"},
            {"source_id": "e", "condition": "field", "failed": "False", "estimated_degrees": "40"},
            {"source_id": "a", "condition": "synthetic", "failed": "False", "estimated_degrees": "30"},
        ]
        self.assertEqual(adaptation_angles(rows, ["a", "b"]), [10.0])

    def test_rounding_is_half_up_to_one_decimal(self) -> None:
        self.assertEqual(round_half_up_tenth(12.24), 12.2)
        self.assertEqual(round_half_up_tenth(12.25), 12.3)
        self.assertEqual(round_half_up_tenth(12.253), 12.3)
        chosen = design_angle([0.1, 12.25])
        self.assertAlmostEqual(chosen["p90"], 11.035)
        self.assertEqual(chosen["angle"], 11.0)

    def test_twenty_degrees_is_the_limit(self) -> None:
        self.assertTrue(angle_within_limit(20.0))
        self.assertFalse(angle_within_limit(20.1))

    def test_margin_is_the_smallest_passing_integer(self) -> None:
        def probe(angles, margin):
            return margin >= 7

        self.assertEqual(minimum_margin(12.0, probe), 7)

        def rising(angles, margin):
            return margin >= 50

        self.assertEqual(minimum_margin(12.0, rising), 50)

    def test_views_are_zero_and_both_signs(self) -> None:
        views = design_views(12.3)
        self.assertEqual([view["angle_degrees"] for view in views], [0.0, -12.3, 12.3])
        self.assertEqual([view["reflect_pad"] for view in views], [False, True, True])

    def test_half_the_reference_median_is_the_cutoff(self) -> None:
        self.assertEqual(design_decision(0.40, 0.80), SENTENCE_DROPS)
        self.assertEqual(design_decision(0.41, 0.80), SENTENCE_STAYS)

    def test_conflict_is_only_the_opposite_pair(self) -> None:
        self.assertTrue(decisions_conflict(SENTENCE_REMAINS, SENTENCE_DROPS))
        self.assertTrue(decisions_conflict(SENTENCE_ANGLE, SENTENCE_STAYS))
        self.assertFalse(decisions_conflict(SENTENCE_REMAINS, SENTENCE_STAYS))
        self.assertFalse(decisions_conflict("undecided", SENTENCE_DROPS))

    def test_coreset_is_one_tenth_of_three_views(self) -> None:
        self.assertEqual(coreset_count(), 176947)


if __name__ == "__main__":
    unittest.main()
