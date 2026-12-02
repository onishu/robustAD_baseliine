"""Cell blocks match the component maximum. No dataset and no model."""

from __future__ import annotations

import unittest

import numpy as np

from robustad.prepare.regions import component_patch_maximum
from robustad.theme_a.cell_geometry import cell_meets_mask, component_argmax
from robustad.theme_a.jspe41_report import decision_text


class CellGeometryTests(unittest.TestCase):
    def test_block_is_the_component_support(self) -> None:
        grid = np.zeros((4, 4), dtype=np.float32)
        grid[1, 2] = 5.0
        grid[0, 0] = 9.0
        mask = np.zeros((16, 16), dtype=bool)
        mask[4:8, 8:12] = True
        self.assertTrue(cell_meets_mask(mask, 1, 2, grid.shape))
        self.assertFalse(cell_meets_mask(mask, 0, 0, grid.shape))
        self.assertEqual(component_patch_maximum(grid, mask), 5.0)
        self.assertEqual(component_argmax(grid, mask), (1, 2, 5.0))


class DecisionTextTests(unittest.TestCase):
    def test_pcb_does_not_use_the_metal_caveat(self) -> None:
        text = decision_text(subject="PCB", holds=True, any_dropped=True)
        self.assertIn("PCBでは、画像しきい値を下回った異常画像は、欠陥成分の最大がパッチしきい値以上のままである。", text)
        self.assertNotIn("下回った枚が少ない", text)

    def test_metal_keeps_the_caveat(self) -> None:
        text = decision_text(subject="Metal Parts", holds=True, any_dropped=True)
        self.assertIn("下回った枚が少ない対象では、PCBで見た分離の大きさへ一般化しない。", text)

    def test_no_drop_stays_undecided(self) -> None:
        text = decision_text(subject="PCB", holds=True, any_dropped=False)
        self.assertIn("命題2は判定しない", text)


if __name__ == "__main__":
    unittest.main()
