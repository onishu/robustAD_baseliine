"""The 41 px protocol keeps a single canvas and inverse pairs."""

from __future__ import annotations

import unittest

from robustad.theme_a.boundary import fill_is_outside
from robustad.theme_a.jspe41_spec import (
    FEATURE,
    FIT_VIEWS_AUGMENT,
    FIT_VIEWS_CONTROL,
    MARGIN_PX,
    RESTORE,
    SERIES,
    paper_angle_lists,
    restore_is_inverse,
)


class Jspe41SpecTests(unittest.TestCase):
    def test_zero_view_is_not_resampled_and_rotations_are_paired(self) -> None:
        self.assertFalse(FIT_VIEWS_CONTROL[0]["reflect_pad"])
        self.assertFalse(FIT_VIEWS_AUGMENT[0]["reflect_pad"])
        self.assertEqual([view["angle_degrees"] for view in FIT_VIEWS_AUGMENT], [0.0, -5.0, 5.0])
        for _name, angles in RESTORE:
            self.assertTrue(restore_is_inverse(angles))
        for _name, image, feature in FEATURE:
            self.assertEqual(len(image), 1)
            self.assertEqual(len(feature), 1)
            self.assertAlmostEqual(image[0] + feature[0], 0.0)

    def test_margin_41_keeps_fill_out_of_the_center_crop(self) -> None:
        names = [name for name, _angles in SERIES] 
        self.assertEqual(len(names), len(set(names)))
        for angles in paper_angle_lists():
            self.assertTrue(fill_is_outside(angles, MARGIN_PX), angles)


if __name__ == "__main__":
    unittest.main()
