"""Fixed sentences for the corrected field patch rate. No dataset and no model."""

from __future__ import annotations

import unittest

from robustad.theme_a.jspe_field_restore import (
    SENTENCE_ANGLE,
    SENTENCE_REMAINS,
    decision_paragraph,
    forbidden_words,
    plan_correction,
    render_report,
    restore_decision,
)


class FieldRestoreTests(unittest.TestCase):
    def test_failed_and_large_angles_stay_uncorrected(self) -> None:
        self.assertFalse(plan_correction("True", "3.0")["apply"])
        self.assertEqual(plan_correction("True", "3.0")["status"], "failed")
        self.assertFalse(plan_correction("False", "")["apply"])
        over = plan_correction("False", "45.1")
        self.assertFalse(over["apply"])
        self.assertEqual(over["status"], "over_limit")
        edge = plan_correction("False", "-45")
        self.assertTrue(edge["apply"])
        self.assertEqual(edge["degrees"], 45.0)
        inverse = plan_correction("False", "-12.25")
        self.assertEqual(inverse["degrees"], 12.25)
        self.assertEqual(inverse["status"], "corrected")

    def test_cutoffs_were_fixed_at_one_half_and_one_fifth(self) -> None:
        self.assertEqual(restore_decision(0.5), SENTENCE_REMAINS)
        self.assertEqual(restore_decision(0.942), SENTENCE_REMAINS)
        self.assertEqual(restore_decision(0.2), SENTENCE_ANGLE)
        self.assertEqual(restore_decision(0.0), SENTENCE_ANGLE)
        self.assertEqual(restore_decision(0.499), "undecided")
        self.assertEqual(restore_decision(0.201), "undecided")

    def test_undecided_lists_the_median_without_either_sentence(self) -> None:
        text = decision_paragraph(0.35)
        self.assertIn("未判定", text)
        self.assertNotIn(SENTENCE_REMAINS, text)
        self.assertNotIn(SENTENCE_ANGLE, text)
        self.assertEqual(decision_paragraph(0.5), SENTENCE_REMAINS)

    def test_report_keeps_the_three_view_result_out_of_the_sentence(self) -> None:
        row = {
            "memory": "0°だけ",
            "scoring": "補正あり",
            "normal_detected": 80,
            "normal": 80,
            "anomaly_detected": 60,
            "anomaly": 60,
            "n": 80,
            "median": 0.8,
            "p10": 0.7,
            "p90": 0.9,
            "text": "0.800",
            "components_above": 10,
            "components": 20,
        }
        other = dict(row)
        other["memory"] = "3向き 176947"
        other["text"] = "0.100"
        payload = {
            "decision_paragraph": SENTENCE_REMAINS,
            "rows": [row, other],
            "splits": [
                {
                    "memory": "0°だけ",
                    "status": "補正した",
                    "normal_detected": 70,
                    "normal": 70,
                    "anomaly_detected": 50,
                    "anomaly": 50,
                    "n": 70,
                    "text": "0.700",
                }
            ],
        }
        text = render_report(payload)
        self.assertIn(SENTENCE_REMAINS, text)
        self.assertIn("3向きのメモリは、この判定文には使っていない。", text)
        self.assertIn("0.064 から 0.114", text)
        self.assertEqual(forbidden_words(text), [])


if __name__ == "__main__":
    unittest.main()
