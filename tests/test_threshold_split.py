"""Threshold-shift labels. No dataset and no model."""

from __future__ import annotations

import unittest

from robustad.theme_a.threshold_split import (
    SENTENCE_SCORE,
    SENTENCE_SEED,
    SENTENCE_THRESHOLD,
    drop_split,
    judgment_paragraphs,
    known_pcb0_problems,
    majority_threshold_shift,
    opposite_anomaly_signs,
    paired_delta,
    sentence_for,
)


class ThresholdSplitTests(unittest.TestCase):
    def test_majority_is_strict_and_empty_is_undecided(self) -> None:
        self.assertIsNone(majority_threshold_shift(0, 0))
        self.assertTrue(majority_threshold_shift(7, 13))
        self.assertFalse(majority_threshold_shift(6, 13))
        self.assertFalse(majority_threshold_shift(1, 2))

    def test_split_separates_threshold_move_from_score_drop(self) -> None:
        control = {"a": 10.0, "b": 10.0, "c": 1.0}
        augment = {"a": 6.0, "b": 4.0, "c": 8.0}
        split = drop_split(control, augment, control_threshold=5.0, augment_threshold=7.0)
        self.assertEqual(split["threshold_shift_ids"], ["a"])
        self.assertEqual(split["score_drop_ids"], ["b"])
        self.assertEqual(split["gained"], 1)
        self.assertFalse(split["majority_threshold_shift"])
        self.assertEqual(sentence_for(split["majority_threshold_shift"]), SENTENCE_SCORE)
        stayed = drop_split({"a": 10.0}, {"a": 10.0}, 5.0, 7.0)
        self.assertIsNone(stayed["majority_threshold_shift"])
        self.assertIsNone(sentence_for(stayed["majority_threshold_shift"]))

    def test_threshold_sentence_requires_a_strict_majority(self) -> None:
        control = {"a": 10.0, "b": 10.0, "c": 10.0}
        above = {"a": 6.0, "b": 6.0, "c": 4.0}
        split = drop_split(control, above, 5.0, 7.0)
        self.assertEqual(sentence_for(split["majority_threshold_shift"]), SENTENCE_THRESHOLD)
        tied = drop_split({"a": 10.0, "b": 10.0}, {"a": 6.0, "b": 4.0}, 5.0, 7.0)
        self.assertEqual(sentence_for(tied["majority_threshold_shift"]), SENTENCE_SCORE)

    def test_opposite_seed_signs_ignore_a_zero_change(self) -> None:
        self.assertTrue(opposite_anomaly_signs(-12, 4))
        self.assertFalse(opposite_anomaly_signs(-12, -1))
        self.assertFalse(opposite_anomaly_signs(0, 4))
        self.assertIn("seed に依存する", SENTENCE_SEED)

    def test_paired_delta_is_augment_minus_control(self) -> None:
        delta = paired_delta({"a": 1.0, "b": 3.0}, {"a": 2.0, "b": 3.0})
        self.assertEqual(delta["n"], 2)
        self.assertEqual(delta["median"], 0.5)

    def test_judgment_uses_the_fixed_sentences(self) -> None:
        subjects = [
            {
                "key": "pcb_seed0",
                "title": "PCB seed 0",
                "conditions": [
                    {
                        "condition": "sd_original",
                        "dropped": 12,
                        "threshold_shift": 11,
                        "majority_threshold_shift": True,
                        "control_anomaly": (66, 75),
                        "augment_anomaly": (54, 75),
                    }
                ],
            },
            {
                "key": "pcb_seed1",
                "title": "PCB seed 1",
                "conditions": [
                    {
                        "condition": "sd_original",
                        "dropped": 0,
                        "threshold_shift": 0,
                        "majority_threshold_shift": None,
                        "control_anomaly": (62, 75),
                        "augment_anomaly": (66, 75),
                    }
                ],
            },
        ]
        text = "\n".join(judgment_paragraphs(subjects))
        self.assertIn(SENTENCE_SEED, text)
        self.assertIn(SENTENCE_THRESHOLD, text)
        self.assertIn("11/12", text)
        self.assertNotIn("改善", text)
        self.assertNotIn("同等", text)

    def test_known_pcb0_accepts_the_recorded_counts(self) -> None:
        cross = {
            ("sd_original", "normal"): (15, 120),
            ("sd_original", "anomaly"): (73, 75),
            ("series_m5", "normal"): (9, 120),
            ("series_m5", "anomaly"): (72, 75),
            ("series_p5", "normal"): (12, 120),
            ("series_p5", "anomaly"): (75, 75),
        }
        self.assertEqual(known_pcb0_problems(36.3252592086792, 38.28927421569824, cross), [])
        self.assertTrue(known_pcb0_problems(36.0, 38.28927421569824, cross))


if __name__ == "__main__":
    unittest.main()
