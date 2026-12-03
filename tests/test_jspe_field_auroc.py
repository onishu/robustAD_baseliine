"""Field false alarms versus image AUROC. No dataset and no model."""

from __future__ import annotations

import unittest

from robustad.theme_a.jspe_field_auroc import shift_relation


class FieldAurocTests(unittest.TestCase):
    def test_a_full_alarm_rate_with_a_tiny_auroc_change_is_hidden(self) -> None:
        self.assertEqual(shift_relation(0.90, 0.004), "hides")
        self.assertEqual(shift_relation(0.90, -0.009), "hides")

    def test_a_lower_auroc_makes_the_shift_visible(self) -> None:
        self.assertEqual(shift_relation(0.90, -0.05), "agrees")

    def test_a_higher_auroc_opposes_the_alarm_increase(self) -> None:
        self.assertEqual(shift_relation(0.90, 0.02), "opposes")

    def test_a_small_rate_increase_is_not_this_comparison(self) -> None:
        with self.assertRaises(ValueError):
            shift_relation(0.2, -0.05)


if __name__ == "__main__":
    unittest.main()
