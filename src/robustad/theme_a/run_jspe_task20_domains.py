"""Score every real shooting condition with the saved banks and fixed thresholds.

The banks already exist. This does not fit and does not choose a threshold.
Thresholds stay in each bank's thresholds.json, set from the untransformed
calibration 36 images. Images are resized to 512 without padding, the same
path as the task 13 field rescoring. Patch grids are kept so that task 21
can recalibrate from field images without scoring again.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import torch
from torchvision.transforms.v2 import Normalize, Resize

from robustad.benchmark import IMAGE_NET_MEAN, IMAGE_NET_STD
from robustad.catalog import SUBSETS
from robustad.data import find_mask, list_images
from robustad.theme_a.boundary import _write_csv
from robustad.theme_a.jspe_locus_all import argmax_hit, component_values
from robustad.theme_a.run_jspe41 import BANK_NAME, _load_model
from robustad.theme_a.run_jspe_task13_field import PROTECTED, bank_thresholds, joint_mask
from robustad.theme_a.run_synthetic import _components, _load_rgb, _score_batch
from robustad.theme_a.warp import REFERENCE_SIZE

LOGGER = logging.getLogger("robustad.theme_a.task20_domains")
OUTPUT_NAME = "results_jspe_task20_domains"
ARMS = {
    "pcb": (
        ("control", Path("results_jspe41/control")),
        ("augment", Path("results_jspe41/augment")),
        ("cap3", Path("results_jspe41_cap3")),
    ),
    "metal_parts": (
        ("control", Path("results_jspe41_metal/control")),
        ("augment", Path("results_jspe41_metal/augment")),
    ),
}


def assert_fresh_output(path: Path) -> None:
    resolved = path.resolve()
    if OUTPUT_NAME not in resolved.parts:
        raise RuntimeError(f"出力先が {OUTPUT_NAME} ではありません: {resolved}")
    if any(part in PROTECTED or part.startswith("results_jspe_task1") for part in resolved.parts):
        raise RuntimeError(f"既存の結果を上書きしそうな出力先です: {resolved}")


def domain_items(data_root: Path, dataset: str) -> list[tuple[str, Path, int, str]]:
    subset = SUBSETS[dataset]
    items: list[tuple[str, Path, int, str]] = []
    for domain in subset.domains:
        domain_dir = subset.domain_dir(data_root, domain)
        items += [(domain.name, path, 0, "") for path in list_images(domain_dir / "normal")]
        items += [
            (domain.name, path, 1, find_mask(path, domain_dir / "masks"))
            for path in list_images(domain_dir / "anomaly")
        ]
    return items


def score_arm(bank_dir: Path, items: list[tuple[str, Path, int, str]], output_dir: Path) -> None:
    assert_fresh_output(output_dir)
    table = output_dir / "tables" / "images.csv"
    if table.is_file():
        LOGGER.info("already scored %s", output_dir)
        return
    image_cut, patch_cut = bank_thresholds(bank_dir)
    lightning, capture = _load_model(bank_dir / "bank" / BANK_NAME)
    model = lightning.model
    normalize = Normalize(mean=IMAGE_NET_MEAN, std=IMAGE_NET_STD)
    resize = Resize((REFERENCE_SIZE, REFERENCE_SIZE), antialias=True)
    image_rows: list[dict[str, object]] = []
    component_rows: list[dict[str, object]] = []
    fpr_rows: list[dict[str, object]] = []
    grids: list[np.ndarray] = []
    for index, (condition, path, label, mask_path) in enumerate(items):
        capture.clear()
        predicted, patch = _score_batch(model, [_load_rgb(path, resize)], capture, normalize)
        score = float(predicted[0])
        grid = np.asarray(patch[0], dtype=np.float32)
        grids.append(grid.astype(np.float16))
        components, alone = _components(mask_path) if label == 1 else ([], {})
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
            fpr_rows.append(
                {
                    "source_id": path.stem,
                    "condition": condition,
                    "n_full": int(grid.size),
                    "n_false_full": hits,
                    "fpr_full": hits / int(grid.size),
                }
            )
        else:
            values = component_values(grid, components, alone)
            for component, value in zip(components, values, strict=True):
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
    _write_csv(output_dir / "tables" / "components.csv", component_rows)
    _write_csv(output_dir / "tables" / "image_patch_fpr.csv", fpr_rows)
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
    counts: dict[str, dict[str, list[int]]] = {}
    for dataset, arms in ARMS.items():
        items = domain_items(args.data_root, dataset)
        counts[dataset] = {}
        for condition, _path, label, _mask in items:
            counts[dataset].setdefault(condition, [0, 0])[label] += 1
        LOGGER.info("%s %s", dataset, counts[dataset])
        for name, bank in arms:
            score_arm(bank, items, args.output_dir / dataset / name)
    (args.output_dir / "counts.json").write_text(json.dumps(counts, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(counts, ensure_ascii=False))


if __name__ == "__main__":
    main()
