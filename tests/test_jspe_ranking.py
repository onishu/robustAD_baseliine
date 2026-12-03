"""Operating point versus image AUROC. No dataset and no model."""

from __future__ import annotations

import unittest

from robustad.theme_a.jspe_ranking import (
    SENTENCE_AGREES,
    SENTENCE_HIDES,
    SENTENCE_OPPOSES,
    axis_paragraph,
    relation,
    summary_sentence,
)


class RankingRelationTests(unittest.TestCase):
    def test_a_large_count_change_inside_the_band_is_hidden(self) -> None:
        self.assertEqual(relation(-12, 0.004, lower_count_is_better=False), "hides")
        self.assertEqual(relation(69, -0.009, lower_count_is_better=True), "hides")

    def test_the_band_edge_is_outside(self) -> None:
        self.assertNotEqual(relation(-12, -0.01, lower_count_is_better=False), "hides")

    def test_fewer_false_alarms_and_higher_auroc_agree(self) -> None:
        self.assertEqual(relation(-70, 0.05, lower_count_is_better=True), "agrees")

    def test_fewer_detections_and_lower_auroc_agree(self) -> None:
        self.assertEqual(relation(-12, -0.04, lower_count_is_better=False), "agrees")

    def test_fewer_false_alarms_and_lower_auroc_oppose(self) -> None:
        self.assertEqual(relation(-70, -0.05, lower_count_is_better=True), "opposes")

    def test_summary_uses_only_the_changed_cells(self) -> None:
        self.assertEqual(summary_sentence(["hides", "still"]), SENTENCE_HIDES)
        self.assertEqual(summary_sentence(["agrees", "agrees"]), SENTENCE_AGREES)
        self.assertEqual(summary_sentence(["opposes"]), SENTENCE_OPPOSES)
        self.assertEqual(summary_sentence(["hides", "agrees"]), "mixed")

    def test_axis_paragraph_requires_the_split_pattern(self) -> None:
        misses = {
            "seed": "seed0",
            "contrast": "3向き 58982 − 0°だけ",
            "measure": "未変換の異常件数",
            "relation": "hides",
            "count_left": 66,
            "count_right": 54,
            "count_n": 75,
            "auroc_left": 0.959,
            "auroc_right": 0.964,
            "auroc_delta": 0.005,
        }
        alarm = {"measure": "−5°の正常件数", "relation": "agrees"}
        environment = {
            "seed": "seed0",
            "angle": "−5°",
            "relation": "hides",
            "normal_left": 12,
            "normal_right": 81,
            "normal_n": 120,
            "auroc_left": 0.959,
            "auroc_right": 0.953,
        }
        plus = {"seed": "seed0", "angle": "+5°", "relation": "agrees"}
        text = axis_paragraph([misses, alarm], [environment, plus])
        self.assertIsNotNone(text)
        assert text is not None
        self.assertIn("66/75", text)
        self.assertIn("54/75", text)
        self.assertIsNone(axis_paragraph([{**misses, "relation": "agrees"}, alarm], [environment, plus]))


if __name__ == "__main__":
    unittest.main()
