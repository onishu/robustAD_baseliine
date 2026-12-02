"""Cell-to-mask correspondence shared by the image argmax and the component maximum.

The cell is the non-overlapping block used by ``component_patch_maximum``.
These functions do not choose a shift that increases defect overlap.
"""

from __future__ import annotations

import numpy as np


def cell_stride(mask_shape: tuple[int, int], grid_shape: tuple[int, int]) -> tuple[int, int]:
    if mask_shape[0] % grid_shape[0] or mask_shape[1] % grid_shape[1]:
        raise ValueError(f"刻みが割り切れません: {mask_shape} / {grid_shape}")
    stride_y = mask_shape[0] // grid_shape[0]
    stride_x = mask_shape[1] // grid_shape[1]
    if stride_y < 1 or stride_x < 1:
        raise ValueError("パッチ格子が画像より細かい前提が崩れています。")
    return stride_y, stride_x


def cells_meeting_mask(mask: np.ndarray, grid_shape: tuple[int, int]) -> np.ndarray:
    array = np.asarray(mask, dtype=bool)
    stride_y, stride_x = cell_stride(array.shape, grid_shape)
    return array.reshape(grid_shape[0], stride_y, grid_shape[1], stride_x).any(axis=(1, 3))


def cell_meets_mask(mask: np.ndarray, row: int, col: int, grid_shape: tuple[int, int]) -> bool:
    return bool(cells_meeting_mask(mask, grid_shape)[row, col])


def component_argmax(grid: np.ndarray, mask: np.ndarray) -> tuple[int, int, float]:
    """Maximum cell among cells that meet the mask. The cell is on the mask by construction."""

    patch = np.asarray(grid, dtype=np.float32)
    cells = cells_meeting_mask(mask, patch.shape)
    if not cells.any():
        raise ValueError("欠陥に重なるセルがありません。")
    chosen = np.where(cells, patch, -np.inf)
    row, col = np.unravel_index(int(np.argmax(chosen)), patch.shape)
    return int(row), int(col), float(patch[row, col])


def nearest_defect_px(mask: np.ndarray, row: int, col: int, grid_shape: tuple[int, int]) -> float:
    array = np.asarray(mask, dtype=bool)
    stride_y, stride_x = cell_stride(array.shape, grid_shape)
    points = np.argwhere(array)
    if points.size == 0:
        raise ValueError("欠陥画素がありません。")
    center_y = (row + 0.5) * stride_y
    center_x = (col + 0.5) * stride_x
    return float(np.hypot(points[:, 0] - center_y, points[:, 1] - center_x).min())
