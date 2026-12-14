"""Rules for tasks 20 and 21. No dataset and no model."""

from __future__ import annotations

import unittest

import numpy as np

from robustad.theme_a.decision_locus import LOCAL_LOST, LOCAL_ONLY, OFF_DEFECT, ON_DEFECT
from robustad.theme_a.jspe_domains import correction_effect, decided_off_defect, overreacts
from robustad.theme_a.jspe_field_recalibrate import (
    VERDICT_KEEP,
    VERDICT_NOT_BACK,
    VERDICT_TRADE,
    classify,
    lost_by_source_class,
    thresholds,
    verdict,
)
from robustad.theme_a.jspe_robustness import cuts, stratified_interval, wilson


class DomainRuleTests(unittest.TestCase):
    def test_overreaction_needs_a_rise_of_half(self) -> None:
        self.assertTrue(overreacts(0.60, 0.10))
        self.assertFalse(overreacts(0.59, 0.10))

    def test_off_defect_majority_is_strictly_below_half_on_defect(self) -> None:
        self.assertTrue(decided_off_defect(2, 5))
        self.assertFalse(decided_off_defect(3, 6))
        self.assertIsNone(decided_off_defect(0, 0))

    def test_correction_effect_names_the_trade(self) -> None:
        self.assertEqual(correction_effect(-3, -2), "誤報が減り、見逃しが増える")
        self.assertEqual(correction_effect(-3, 0), "誤報が減り、検出は減らない")
        self.assertEqual(correction_effect(0, -1), "誤報は減らず、見逃しが増える")
        self.assertEqual(correction_effect(2, 1), "誤報は減らず、検出も減らない")


class SelfnormRuleTests(unittest.TestCase):
    def test_verdicts(self) -> None:
        from robustad.theme_a.jspe_selfnorm import VERDICT_BOTH, VERDICT_NOT_BACK, VERDICT_TRADE, selfnorm_verdict

        self.assertEqual(selfnorm_verdict(0.16, 0.10, 20, 20), VERDICT_NOT_BACK)
        self.assertEqual(selfnorm_verdict(0.15, 0.10, 20, 20), VERDICT_BOTH)
        self.assertEqual(selfnorm_verdict(0.01, 0.10, 19, 20), VERDICT_TRADE)

    def test_a_constant_lift_does_not_move_the_selfnorm_thresholds(self) -> None:
        from robustad.theme_a.jspe_selfnorm import selfnorm_thresholds

        rng = np.random.default_rng(0)
        grids = rng.normal(size=(20, 8, 8)).astype(np.float32)
        scores = grids.reshape(20, -1).max(axis=1) + 0.5
        lift = np.arange(20, dtype=np.float32)[:, None, None]
        base = selfnorm_thresholds(scores, grids)
        lifted = selfnorm_thresholds(scores + lift[:, 0, 0], grids + lift)
        self.assertAlmostEqual(base[0], lifted[0], places=4)
        self.assertAlmostEqual(base[1], lifted[1], places=4)


class SwapRuleTests(unittest.TestCase):
    def test_agreement(self) -> None:
        from robustad.theme_a.jspe_field_recalibrate import VERDICT_KEEP, VERDICT_TRADE
        from robustad.theme_a.jspe_swap import DEPENDS, SAME, agreement

        self.assertEqual(agreement(VERDICT_TRADE, VERDICT_TRADE), SAME)
        self.assertEqual(agreement(VERDICT_TRADE, VERDICT_KEEP), DEPENDS)


class ScaleRuleTests(unittest.TestCase):
    def test_rules(self) -> None:
        from robustad.theme_a.jspe_scale import leans_on_scale, reproduces

        self.assertTrue(reproduces(26.43, 26.43))
        self.assertFalse(reproduces(25.23, 26.43))
        self.assertTrue(leans_on_scale(0.749))
        self.assertFalse(leans_on_scale(0.75))

    def test_shrink_mask_keeps_the_reference_size(self) -> None:
        from robustad.theme_a.run_jspe_task23_scale import shrink_mask
        from robustad.theme_a.warp import REFERENCE_SIZE

        mask = np.zeros((REFERENCE_SIZE, REFERENCE_SIZE), dtype=bool)
        mask[256, 256] = True
        mask[250:262, 250:262] = True
        small = shrink_mask(mask)
        self.assertEqual(small.shape, (REFERENCE_SIZE, REFERENCE_SIZE))
        self.assertTrue(small[256, 256])
        self.assertFalse(small[:51].any())


class RecalibrationRuleTests(unittest.TestCase):
    def test_verdicts(self) -> None:
        self.assertEqual(verdict(0.30, 0.10, 10, 30), VERDICT_NOT_BACK)
        self.assertEqual(verdict(0.15, 0.10, 15, 30), VERDICT_TRADE)
        self.assertEqual(verdict(0.15, 0.10, 16, 30), VERDICT_KEEP)
        self.assertEqual(verdict(0.10, 0.10, 0, 0), VERDICT_KEEP)

    def test_thresholds_use_the_same_alpha_for_images_and_patches(self) -> None:
        scores = np.arange(21, dtype=np.float64)
        patches = np.arange(100, dtype=np.float64).reshape(1, 10, 10)
        image_cut, patch_cut = thresholds(scores, patches)
        self.assertAlmostEqual(image_cut, 19.0)
        self.assertAlmostEqual(patch_cut, 94.05)

    def test_classify_moves_with_the_new_cuts(self) -> None:
        self.assertEqual(classify(10.0, 8.0, True, 9.0, 7.0), ON_DEFECT)
        self.assertEqual(classify(10.0, 8.0, False, 9.0, 7.0), OFF_DEFECT)
        self.assertEqual(classify(8.0, 8.0, True, 9.0, 7.0), LOCAL_ONLY)
        self.assertEqual(classify(8.0, 6.0, True, 9.0, 7.0), LOCAL_LOST)

    def test_lost_detections_are_counted_by_their_source_class(self) -> None:
        source = {"labels": {"a": ON_DEFECT, "b": OFF_DEFECT, "c": OFF_DEFECT, "d": LOCAL_ONLY}}
        field = {"labels": {"a": ON_DEFECT, "b": LOCAL_ONLY, "c": LOCAL_LOST, "d": LOCAL_LOST}}
        self.assertEqual(lost_by_source_class(source, field), {"on_defect": 0, "off_defect": 2, "without_component": 0})


class RobustnessRuleTests(unittest.TestCase):
    def test_cuts_agree_with_the_task21_quantile(self) -> None:
        scores = np.arange(20, dtype=np.float64)
        grids = np.arange(20 * 4, dtype=np.float64).reshape(20, 2, 2)
        self.assertEqual(cuts(scores, grids, 0.05), thresholds(scores, grids))

    def test_wilson_stays_inside_zero_and_one(self) -> None:
        low, high = wilson(0, 120)
        self.assertAlmostEqual(low, 0.0)
        self.assertLess(high, 0.04)
        low, high = wilson(120, 120)
        self.assertGreater(low, 0.96)
        self.assertAlmostEqual(high, 1.0)

    def test_interval_brackets_the_total_and_collapses_for_constant_groups(self) -> None:
        total, low, high = stratified_interval([np.full(10, -1.0), np.zeros(5)])
        self.assertEqual((total, low, high), (-10.0, -10.0, -10.0))
        total, low, high = stratified_interval([np.array([-1.0, 0.0, 0.0, -1.0, 1.0])])
        self.assertEqual(total, -1.0)
        self.assertLessEqual(low, total)
        self.assertGreaterEqual(high, total)


if __name__ == "__main__":
    unittest.main()
