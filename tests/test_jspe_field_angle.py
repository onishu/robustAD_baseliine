"""The field-angle sentence is fixed before any estimate is read."""

from __future__ import annotations

import unittest

import numpy as np

from robustad.theme_a.jspe_field_angle import color_is_clear, judgment


class FieldAngleTests(unittest.TestCase):
    def test_clear_color_needs_a_gap_and_separated_ranges(self) -> None:
        self.assertTrue(color_is_clear(np.full(20, 40.0), np.full(20, 80.0)))
        self.assertFalse(color_is_clear(np.full(20, 80.0), np.full(20, 84.0)))
        overlapping = np.array([50.0] * 10 + [130.0] * 10)
        self.assertFalse(color_is_clear(overlapping, np.full(20, 100.0)))

    def test_large_success_angle_is_a_proposal(self) -> None:
        self.assertEqual(judgment(p90_success=12.0, p90_finite=12.0, n_success=140, n_all=140, color_clear=True), "propose")

    def test_small_angle_without_clear_color_is_undecided(self) -> None:
        self.assertEqual(judgment(p90_success=4.0, p90_finite=4.0, n_success=140, n_all=140, color_clear=False), "undecided")

    def test_capture_sentence_needs_every_image_and_finite_angles(self) -> None:
        self.assertEqual(judgment(p90_success=4.0, p90_finite=4.0, n_success=140, n_all=140, color_clear=True), "capture")
        self.assertEqual(judgment(p90_success=4.0, p90_finite=20.0, n_success=100, n_all=140, color_clear=True), "undecided")


if __name__ == "__main__":
    unittest.main()
