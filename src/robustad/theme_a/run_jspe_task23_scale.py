"""Task 23: is the PCB over-reaction the scale gap between the 2560 set and the rest?

In PCB only the train normals and the SD normals are 2560 x 2560 (file names
carry "resized" and "Normal_Set2"). The SD anomalies and every other folder
are 2048 x 2048, and the board appears larger by about 2560/2048. The factor
0.8 is read from the image sizes, not chosen from test results.

A: crop the SD normals to their central 2048 x 2048, then resize to 512.
B: resize every 2048 image to 410 px (0.8 of 512) and reflect-pad to 512.
   Masks get the same resize with nearest neighbours and zero padding.

Banks and thresholds are the saved ones. Nothing is fit.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision.transforms.v2 import Normalize, Resize

from robustad.benchmark import IMAGE_NET_MEAN, IMAGE_NET_STD
from robustad.theme_a.boundary import _write_csv
from robustad.theme_a.jspe_locus_all import argmax_hit, component_values
from robustad.theme_a.run_jspe41 import BANK_NAME, _load_model
from robustad.theme_a.run_jspe_task13_field import PROTECTED, bank_thresholds, joint_mask
from robustad.theme_a.run_jspe_task20_domains import ARMS, domain_items
from robustad.theme_a.run_synthetic import _components, _score_batch
from robustad.theme_a.warp import REFERENCE_SIZE

LOGGER = logging.getLogger("robustad.theme_a.task23_scale")
OUTPUT_NAME = "results_jspe_task23_source"
SOURCE_SIDE = 2560
FIELD_SIDE = 2048
INNER = 410
PAD = (REFERENCE_SIZE - INNER) // 2


def assert_fresh_output(path: Path) -> None:
    resolved = path.resolve()
    if OUTPUT_NAME not in resolved.parts:
        raise RuntimeError(f"出力先が {OUTPUT_NAME} ではありません: {resolved}")
    if any(part in PROTECTED or part.startswith("results_jspe_task1") or part.startswith("results_jspe_task2") and part != OUTPUT_NAME for part in resolved.parts):
        raise RuntimeError(f"既存の結果を上書きしそうな出力先です: {resolved}")


def _array(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        return np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0


def crop_source(array: np.ndarray, side: int = FIELD_SIDE) -> torch.Tensor:
    if array.shape[:2] != (SOURCE_SIDE, SOURCE_SIDE):
        raise RuntimeError(f"2560 の画像ではありません: {array.shape}")
    start = (SOURCE_SIDE - side) // 2
    tensor = torch.from_numpy(np.ascontiguousarray(array[start : start + side, start : start + side])).permute(2, 0, 1)
    return Resize((REFERENCE_SIZE, REFERENCE_SIZE), antialias=True)(tensor)


def board_width(path: Path) -> float:
    """Board width over image width, from blue saturation at 512. No label is used."""

    with Image.open(path) as image:
        hsv = np.asarray(image.convert("HSV").resize((REFERENCE_SIZE, REFERENCE_SIZE)), dtype=np.float32)
    board = (hsv[..., 1] > 100) & (hsv[..., 2] > 60)
    counts = board.sum(axis=0)
    cols = np.where(counts > 0.15 * counts.max())[0]
    return float(cols.max() - cols.min()) / REFERENCE_SIZE


def measured_side(data_root: Path) -> dict[str, float]:
    """Crop side that matches the train 2560 normals to the train 2048 anomalies."""

    train = data_root / "PCB" / "pcb_data_dir_train"
    source = float(np.median([board_width(path) for path in sorted((train / "normal").glob("*"))]))
    field = float(np.median([board_width(path) for path in sorted((train / "anomaly").glob("*"))]))
    side = int(round(SOURCE_SIDE * source / field))
    return {"source_width": source, "field_width": field, "ratio": field / source, "side": side}


def shrink_field(array: np.ndarray) -> torch.Tensor:
    if array.shape[:2] != (FIELD_SIDE, FIELD_SIDE):
        raise RuntimeError(f"2048 の画像ではありません: {array.shape}")
    tensor = torch.from_numpy(np.ascontiguousarray(array)).permute(2, 0, 1)
    small = Resize((INNER, INNER), antialias=True)(tensor)
    return F.pad(small[None], (PAD, PAD, PAD, PAD), mode="reflect")[0]


def shrink_mask(mask: np.ndarray) -> np.ndarray:
    small = np.asarray(Image.fromarray(np.asarray(mask, dtype=np.uint8) * 255).resize((INNER, INNER), Image.NEAREST)) > 0
    return np.pad(small, PAD, mode="constant", constant_values=False)


def score_items(
    bank_dir: Path,
    items: list[tuple[str, Path, int, str]],
    output_dir: Path,
    transform: str,
    side: int = FIELD_SIDE,
) -> None:
    assert_fresh_output(output_dir)
    table = output_dir / "tables" / "images.csv"
    if table.is_file():
        LOGGER.info("already scored %s", output_dir)
        return
    image_cut, patch_cut = bank_thresholds(bank_dir)
    lightning, capture = _load_model(bank_dir / "bank" / BANK_NAME)
    normalize = Normalize(mean=IMAGE_NET_MEAN, std=IMAGE_NET_STD)
    image_rows, component_rows, fpr_rows, grids = [], [], [], []
    for index, (condition, path, label, mask_path) in enumerate(items):
        array = _array(path)
        prenorm = crop_source(array, side) if transform == "crop" else shrink_field(array)
        if prenorm.shape != (3, REFERENCE_SIZE, REFERENCE_SIZE):
            raise RuntimeError(f"入力の形が違います: {prenorm.shape}")
        predicted, patch = _score_batch(lightning.model, [prenorm], capture, normalize)
        score = float(predicted[0])
        grid = np.asarray(patch[0], dtype=np.float32)
        grids.append(grid.astype(np.float16))
        if label == 1:
            components, alone = _components(mask_path)
            alone = {key: shrink_mask(value) for key, value in alone.items()}
        else:
            components, alone = [], {}
        mask = joint_mask(alone) if label == 1 else None
        row, col, on_defect = argmax_hit(grid, mask)
        image_rows.append(
            {
                "grid_index": index,
                "source_id": path.stem,
                "condition": condition,
                "label": label,
                "reproduction_score": score,
                "detected": bool(score >= image_cut),
                "image_threshold": image_cut,
                "patch_threshold": patch_cut,
                "argmax_row": row,
                "argmax_col": col,
                "argmax_on_defect": on_defect,
            }
        )
        if label == 0:
            hits = int((grid >= patch_cut).sum())
            fpr_rows.append({"source_id": path.stem, "condition": condition, "n_full": int(grid.size), "n_false_full": hits, "fpr_full": hits / int(grid.size)})
        else:
            for component, value in zip(components, component_values(grid, components, alone), strict=True):
                component_rows.append(
                    {
                        "source_id": path.stem,
                        "condition": condition,
                        "component_id": int(component["component_id"]),
                        "statistic_common": value,
                        "detected": bool(np.isfinite(value) and value >= patch_cut),
                    }
                )
        if index % 100 == 0:
            LOGGER.info("%s %d / %d", output_dir, index + 1, len(items))
    output_dir.mkdir(parents=True, exist_ok=True)
    np.save(output_dir / "grids.npy", np.stack(grids))
    (output_dir / "tables").mkdir(parents=True, exist_ok=True)
    if component_rows:
        _write_csv(output_dir / "tables" / "components.csv", component_rows)
    else:
        (output_dir / "tables" / "components.csv").write_text(
            "source_id,condition,component_id,statistic_common,detected\n", encoding="utf-8"
        )
    if fpr_rows:
        _write_csv(output_dir / "tables" / "image_patch_fpr.csv", fpr_rows)
    else:
        (output_dir / "tables" / "image_patch_fpr.csv").write_text(
            "source_id,condition,n_full,n_false_full,fpr_full\n", encoding="utf-8"
        )
    _write_csv(table, image_rows)
    del lightning
    torch.cuda.empty_cache()


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path(r"K:\RobustAD"))
    parser.add_argument("--output-dir", type=Path, default=Path(OUTPUT_NAME))
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    assert_fresh_output(args.output_dir)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA がありません。")
    items = domain_items(args.data_root, "pcb")
    crop = [item for item in items if item[0] == "SD" and item[2] == 0]
    shrink = [item for item in items if not (item[0] == "SD" and item[2] == 0)]
    if len(crop) != 120:
        raise RuntimeError(f"SD の正常が 120 枚ではありません: {len(crop)}")
    measured = measured_side(args.data_root)
    (args.output_dir / "measured.json").write_text(json.dumps(measured, indent=2), encoding="utf-8")
    LOGGER.info("measured %s", measured)
    for name, bank in ARMS["pcb"]:
        score_items(bank, crop, args.output_dir / "crop" / name, "crop")
        score_items(bank, shrink, args.output_dir / "shrink" / name, "shrink")
        score_items(bank, crop, args.output_dir / "crop_measured" / name, "crop", int(measured["side"]))
    print(json.dumps({"crop": len(crop), "shrink": len(shrink), "measured": measured}))


if __name__ == "__main__":
    main()
