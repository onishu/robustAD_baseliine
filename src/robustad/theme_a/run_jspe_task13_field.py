"""Rescore the real PCB Rotation folder so the argmax cell is kept.

The three banks already exist. This does not fit, and it does not write into
results_jspe41 or results_jspe41_cap3. Thresholds stay in each bank's
thresholds.json. Masks are resized to 512 with nearest neighbors and are not
rotated. Filenames that contain ±5% are not read as degrees.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import torch
from torchvision.transforms.v2 import Normalize, Resize

from robustad.benchmark import IMAGE_NET_MEAN, IMAGE_NET_STD
from robustad.theme_a.boundary import _write_csv
from robustad.theme_a.jspe_locus_all import argmax_hit, component_values, write_report
from robustad.theme_a.run_jspe41 import BANK_NAME, _load_model
from robustad.theme_a.run_jspe_field import _rotation_items
from robustad.theme_a.run_synthetic import _components, _load_rgb, _score_batch
from robustad.theme_a.threshold_split import read_table
from robustad.theme_a.warp import REFERENCE_SIZE

LOGGER = logging.getLogger("robustad.theme_a.task13_field")
OUTPUT_NAME = "results_jspe_task13_field"
CONDITION = "rotation_folder"
PROTECTED = {
    "results_jspe41",
    "results_jspe41_seed1",
    "results_jspe41_metal",
    "results_jspe41_cap3",
    "results_jspe_padim",
    "results_jspe_task11_angle",
    "results_jspe_task7_calibration",
    "results_a0",
    "results_a0_control0",
    "results_a0_augment",
    "results_a0_boundary",
    "results_a0_feature",
    "results_a1",
    "results_p0",
    "results_b0",
}
ARMS = (
    ("control", Path("results_jspe41/control")),
    ("augment", Path("results_jspe41/augment")),
    ("cap3", Path("results_jspe41_cap3")),
)


def assert_fresh_output(path: Path) -> None:
    resolved = path.resolve()
    if OUTPUT_NAME not in resolved.parts:
        raise RuntimeError(f"出力先が {OUTPUT_NAME} ではありません: {resolved}")
    if any(part in PROTECTED for part in resolved.parts):
        raise RuntimeError(f"既存の結果を上書きしそうな出力先です: {resolved}")


def bank_thresholds(bank_dir: Path) -> tuple[float, float]:
    payload = json.loads((bank_dir / "thresholds.json").read_text(encoding="utf-8"))
    image_cut = float(payload["image"]["threshold"])
    patch_cut = float(payload["patch"]["threshold"])
    for row in read_table(bank_dir / "tables" / "images.csv"):
        if abs(float(row["image_threshold"]) - image_cut) > 1e-6:
            raise RuntimeError(f"画像しきい値が表と違います: {bank_dir} {row['image_threshold']}")
        if abs(float(row["patch_threshold"]) - patch_cut) > 1e-6:
            raise RuntimeError(f"パッチしきい値が表と違います: {bank_dir} {row['patch_threshold']}")
    return image_cut, patch_cut


def joint_mask(alone: dict[int, np.ndarray]) -> np.ndarray | None:
    if not alone:
        return None
    joint = np.zeros((REFERENCE_SIZE, REFERENCE_SIZE), dtype=bool)
    for piece in alone.values():
        joint |= np.asarray(piece, dtype=bool)
    return joint


def score_arm(
    bank_dir: Path,
    items: list[tuple[Path, int, str]],
    output_dir: Path,
) -> None:
    assert_fresh_output(output_dir)
    table = output_dir / "tables" / "images.csv"
    if table.is_file():
        LOGGER.info("already scored %s", output_dir)
        return
    normals = sum(label == 0 for _path, label, _mask in items)
    anomalies = sum(label == 1 for _path, label, _mask in items)
    if (normals, anomalies) != (80, 60):
        raise RuntimeError(f"実撮影 Rotation が 80 と 60 ではありません: {normals} / {anomalies}")
    image_cut, patch_cut = bank_thresholds(bank_dir)
    lightning, capture = _load_model(bank_dir / "bank" / BANK_NAME)
    model = lightning.model
    normalize = Normalize(mean=IMAGE_NET_MEAN, std=IMAGE_NET_STD)
    resize = Resize((REFERENCE_SIZE, REFERENCE_SIZE), antialias=True)
    image_rows: list[dict[str, object]] = []
    component_rows: list[dict[str, object]] = []
    fpr_rows: list[dict[str, object]] = []
    for index, (path, label, mask_path) in enumerate(items):
        capture.clear()
        predicted, patch = _score_batch(model, [_load_rgb(path, resize)], capture, normalize)
        score = float(predicted[0])
        grid = np.asarray(patch[0], dtype=np.float32)
        components, alone = _components(mask_path) if label == 1 else ([], {})
        mask = joint_mask(alone) if label == 1 else None
        row, col, on_defect = argmax_hit(grid, mask)
        image_rows.append(
            {
                "source_id": path.stem,
                "condition": CONDITION,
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
                    "condition": CONDITION,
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
                        "condition": CONDITION,
                        "component_id": int(component["component_id"]),
                        "statistic_common": value,
                        "detected": bool(np.isfinite(value) and value >= patch_cut),
                    }
                )
        if index % 25 == 0:
            LOGGER.info("%s %d / %d", output_dir.name, index + 1, len(items))
    _write_csv(output_dir / "tables" / "images.csv", image_rows)
    _write_csv(output_dir / "tables" / "components.csv", component_rows)
    _write_csv(output_dir / "tables" / "image_patch_fpr.csv", fpr_rows)
    del lightning
    torch.cuda.empty_cache()


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path(r"K:\RobustAD"))
    parser.add_argument("--output-dir", type=Path, default=Path(OUTPUT_NAME))
    parser.add_argument("--report-dir", type=Path, default=Path("reports/jspe_task13_locus_all"))
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    assert_fresh_output(args.output_dir)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA がありません。")
    items = _rotation_items(args.data_root)
    for name, bank in ARMS:
        score_arm(bank, items, args.output_dir / name)
    summary = write_report(args.report_dir)
    print(json.dumps({"known_ok": summary["known_ok"], "decision": summary["decision_paragraph"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
