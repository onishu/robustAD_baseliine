"""Labels for image decisions versus defect-local response. No dataset and no model."""

from __future__ import annotations

import unittest

from robustad.theme_a.decision_locus import (
    IMAGE_WITHOUT_COMPONENT,
    LOCAL_LOST,
    LOCAL_ONLY,
    NONFINITE,
    OFF_DEFECT,
    ON_DEFECT,
    classify_case,
    component_maximum,
    defect_family,
    proposition2_majority,
)


class DecisionLocusTests(unittest.TestCase):
    def test_labels_cover_the_image_and_component_combinations(self) -> None:
        self.assertEqual(
            classify_case(image_detected=True, argmax_on_defect=True, component_above=True),
            ON_DEFECT,
        )
        self.assertEqual(
            classify_case(image_detected=True, argmax_on_defect=False, component_above=True),
            OFF_DEFECT,
        )
        self.assertEqual(
            classify_case(image_detected=False, argmax_on_defect=False, component_above=True),
            LOCAL_ONLY,
        )
        self.assertEqual(
            classify_case(image_detected=False, argmax_on_defect=True, component_above=False),
            LOCAL_LOST,
        )
        self.assertEqual(
            classify_case(image_detected=True, argmax_on_defect=True, component_above=False),
            IMAGE_WITHOUT_COMPONENT,
        )
        self.assertEqual(
            classify_case(image_detected=True, argmax_on_defect=None, component_above=None),
            NONFINITE,
        )

    def test_majority_is_strict_and_empty_is_undecided(self) -> None:
        self.assertIsNone(proposition2_majority(0, 0))
        self.assertTrue(proposition2_majority(7, 13))
        self.assertFalse(proposition2_majority(6, 13))
        self.assertFalse(proposition2_majority(1, 2))

    def test_family_drops_the_trailing_index(self) -> None:
        self.assertEqual(defect_family("Test_PCB_None_None_Missing Component_1"), "Missing Component")
        self.assertEqual(defect_family("Live_Chipping_&_Porosity_None_None_3"), "Chipping_&_Porosity")
        self.assertEqual(defect_family("Live_Chipping_None_None_10"), "Chipping")
        self.assertEqual(defect_family("Test_PCB_None_None_Soldering Melt_25"), "Soldering Melt")
        self.assertEqual(component_maximum([float("nan"), 3.0, 2.0]), 3.0)
        self.assertNotEqual(component_maximum([float("nan")]), component_maximum([float("nan")]))


if __name__ == "__main__":
    unittest.main()
