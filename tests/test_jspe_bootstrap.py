"""Paired bootstrap differences. No dataset and no model."""

from __future__ import annotations

import unittest

import numpy as np

from robustad.theme_a.jspe_bootstrap import bootstrap_difference


class BootstrapTests(unittest.TestCase):
    def test_constant_shift_is_a_point(self) -> None:
        left = np.zeros(8)
        right = np.ones(8)
        result = bootstrap_difference(left, right, "sum")
        self.assertEqual(result["point"], 8.0)
        self.assertEqual(result["low"], 8.0)
        self.assertEqual(result["high"], 8.0)
        self.assertFalse(result["includes_zero"])

    def test_identical_samples_include_zero(self) -> None:
        values = np.asarray([1.0, 0.0, 1.0, 0.0, 1.0])
        result = bootstrap_difference(values, values.copy(), "sum")
        self.assertEqual(result["point"], 0.0)
        self.assertTrue(result["includes_zero"])

    def test_median_difference_is_right_minus_left(self) -> None:
        result = bootstrap_difference(np.asarray([0.0, 0.2]), np.asarray([0.1, 0.5]), "median")
        self.assertAlmostEqual(result["point"], 0.2)


if __name__ == "__main__":
    unittest.main()
