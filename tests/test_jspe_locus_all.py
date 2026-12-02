"""Decision rule for on-defect image counts. No dataset and no model."""

from __future__ import annotations

import unittest

import numpy as np

from robustad.theme_a.decision_locus import OFF_DEFECT, ON_DEFECT, classify_case
from robustad.theme_a.jspe_locus_all import (
    SENTENCE_OUTSIDE,
    SENTENCE_SOMETIMES,
    argmax_hit,
    at_least_half,
    component_values,
    decision_paragraph,
    forbidden_words,
    known_field_ok,
    pcb_decision,
    render_report,
    subject_paragraph,
    summarize_labels,
)


def _row(memory: str, condition: str, detected: int, on_defect: int, group: str = "pcb") -> dict[str, object]:
    return {
        "group": group,
        "memory": memory,
        "condition": condition,
        "anomaly": 75,
        "anomaly_detected": detected,
        "on_defect": on_defect,
        "off_defect": detected - on_defect,
        "without_component": 0,
        "local_only": 0,
        "local_lost": 75 - detected,
        "nonfinite": 0,
        "argmax_hits": on_defect,
    }


class LocusDecisionTests(unittest.TestCase):
    def test_all_below_half_uses_the_outside_sentence(self) -> None:
        decision = pcb_decision(
            [
                _row("A", "sd_original", 66, 10),
                _row("A", "series_m5", 75, 37),
            ]
        )
        self.assertEqual(decision["sentence"], SENTENCE_OUTSIDE)
        self.assertEqual(decision["above"], [])
        self.assertEqual(decision_paragraph(decision), SENTENCE_OUTSIDE)

    def test_half_names_the_condition(self) -> None:
        decision = pcb_decision(
            [
                _row("A", "sd_original", 75, 38),
                _row("B", "series_m5", 10, 1),
            ]
        )
        self.assertEqual(decision["sentence"], SENTENCE_SOMETIMES)
        self.assertEqual(decision["above"], ["A/sd_original"])
        text = decision_paragraph(decision)
        self.assertIn("A/sd_original", text)
        self.assertIn(SENTENCE_SOMETIMES, text)

    def test_exact_half_is_at_least_half(self) -> None:
        self.assertTrue(at_least_half(30, 60))
        self.assertFalse(at_least_half(29, 60))

    def test_zero_detected_is_left_out(self) -> None:
        decision = pcb_decision(
            [
                _row("A", "empty", 0, 0),
                _row("A", "sd_original", 4, 1),
            ]
        )
        self.assertEqual(decision["sentence"], SENTENCE_OUTSIDE)
        self.assertEqual(decision["n_conditions"], 1)
        with self.assertRaises(ValueError):
            at_least_half(0, 0)

    def test_metal_sentence_is_separate(self) -> None:
        text = subject_paragraph("金属部品", [_row("M", "sd_original", 10, 9, group="metal")])
        self.assertNotIn(SENTENCE_OUTSIDE, text)
        self.assertNotIn("見ていない", text)
        self.assertIn("1 条件のすべて", text)
        mixed = subject_paragraph(
            "金属部品",
            [
                _row("M", "sd_original", 10, 9, group="metal"),
                _row("M", "series_m5", 10, 1, group="metal"),
            ],
        )
        self.assertIn("M/sd_original", mixed)
        self.assertIn("残りの条件は半分未満", mixed)

    def test_known_field_values(self) -> None:
        self.assertTrue(known_field_ok("control", {"normal_detected": 80, "normal": 80, "fpr_text": "0.942"}))
        self.assertFalse(known_field_ok("control", {"normal_detected": 80, "normal": 80, "fpr_text": "0.941"}))
        self.assertTrue(known_field_ok("augment", {"normal_detected": 56, "normal": 80, "fpr_text": "0.925"}))
        self.assertFalse(known_field_ok("augment", {"normal_detected": 55, "normal": 80, "fpr_text": "0.925"}))

    def test_forbidden_words_and_padim_phrase(self) -> None:
        self.assertEqual(forbidden_words("差は 1 枚である"), [])
        self.assertEqual(forbidden_words("有意に優れる"), ["有意", "優れる"])
        payload = {
            "arms": [_row("PaDiM canonical", "sd_original", 75, 0, group="padim")],
            "field": [
                {
                    "memory": "実撮影 0°だけ",
                    "arm": "control",
                    "normal_detected": 80,
                    "normal": 80,
                    "fpr_text": "0.942",
                    "matches_known": True,
                }
            ],
            "padim_original": {"hits": 0, "detected": 75},
            "decision_paragraph": SENTENCE_OUTSIDE,
            "metal_paragraph": "金属部品では、画像しきい値以上の異常画像のうち欠陥上で合否は、どの条件でも半分未満である。",
            "padim_paragraph": subject_paragraph(
                "PaDiM",
                [_row("PaDiM canonical", "sd_original", 75, 0, group="padim")],
            ),
            "known_failures": [],
        }
        text = render_report(payload)
        self.assertIn(SENTENCE_OUTSIDE, text)
        self.assertNotIn("見ていない", text)
        self.assertEqual(forbidden_words(text), [])

    def test_labels_sum_to_the_detected_count(self) -> None:
        labeled = [
            {"condition": "sd_original", "label": ON_DEFECT, "image_detected": True, "argmax_on_defect": True},
            {"condition": "sd_original", "label": OFF_DEFECT, "image_detected": True, "argmax_on_defect": False},
        ]
        rows = summarize_labels(labeled)
        self.assertEqual(rows[0]["anomaly_detected"], 2)
        self.assertEqual(rows[0]["on_defect"], 1)
        self.assertEqual(rows[0]["off_defect"], 1)

    def test_classify_case_is_the_count_definition(self) -> None:
        self.assertEqual(
            classify_case(image_detected=True, argmax_on_defect=True, component_above=True),
            ON_DEFECT,
        )
        self.assertEqual(
            classify_case(image_detected=True, argmax_on_defect=False, component_above=True),
            OFF_DEFECT,
        )

    def test_argmax_cell_uses_the_mask_block(self) -> None:
        grid = np.zeros((4, 4), dtype=np.float32)
        grid[1, 2] = 5.0
        mask = np.zeros((32, 32), dtype=bool)
        mask[8:16, 16:24] = True
        self.assertEqual(argmax_hit(grid, mask), (1, 2, "True"))
        grid[1, 2] = 0.0
        grid[0, 0] = 9.0
        self.assertEqual(argmax_hit(grid, mask), (0, 0, "False"))
        self.assertEqual(argmax_hit(grid, None)[2], "")

    def test_component_values_follow_component_patch_maximum(self) -> None:
        grid = np.zeros((4, 4), dtype=np.float32)
        grid[1, 2] = 6.5
        mask = np.zeros((32, 32), dtype=bool)
        mask[8:16, 16:24] = True
        components = [{"component_id": 3}, {"component_id": 4}]
        values = component_values(grid, components, {3: mask})
        self.assertEqual(values[0], 6.5)
        self.assertTrue(np.isnan(values[1]))


if __name__ == "__main__":
    unittest.main()
