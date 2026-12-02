"""The 176,947 coreset is fixed, and the capacity sentence is strict."""

from __future__ import annotations

import unittest

from robustad.theme_a.action import ratio_matching_coreset
from robustad.theme_a.jspe_cap3_report import SENTENCE_CAPACITY, SENTENCE_ORIENTATION, capacity_sentence
from robustad.theme_a.run_jspe_cap3 import CANDIDATES, CORESET_PATCHES


class Cap3Tests(unittest.TestCase):
    def test_saved_count_is_the_fixed_tenth(self) -> None:
        self.assertEqual(CANDIDATES, 1769472)
        self.assertEqual(CORESET_PATCHES, 176947)
        self.assertEqual(int(1769472 * 0.1), 176947)
        self.assertEqual(int(CANDIDATES * ratio_matching_coreset(CANDIDATES, CORESET_PATCHES)), 176947)

    def test_sentence_needs_both_differences_to_shrink(self) -> None:
        self.assertEqual(capacity_sentence(36.325, 38.289, 36.8, 66, 54, 64), SENTENCE_CAPACITY)
        self.assertEqual(capacity_sentence(36.325, 38.289, 39.0, 66, 54, 64), SENTENCE_ORIENTATION)
        self.assertEqual(capacity_sentence(36.325, 38.289, 36.8, 66, 54, 50), SENTENCE_ORIENTATION)
        self.assertEqual(capacity_sentence(36.325, 38.289, 36.325, 66, 54, 54), SENTENCE_ORIENTATION)


if __name__ == "__main__":
    unittest.main()
