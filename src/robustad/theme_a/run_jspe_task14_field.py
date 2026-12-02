"""Score the real PCB Rotation folder after undoing the saved angle estimate.

No new fit. Thresholds stay in each bank. An estimate is not recomputed.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import torch
from torchvision.transforms.v2 import Normalize, Resize

from robustad.benchmark import IMAGE_NET_MEAN, IMAGE_NET_STD
from robustad.theme_a.boundary import _write_csv, fill_is_outside
from robustad.theme_a.jspe_field_restore import plan_correction, write_report
from robustad.theme_a.jspe_locus_all import argmax_hit, component_values
from robustad.theme_a.run_jspe41 import BANK_NAME, _load_model
from robustad.theme_a.run_jspe_field import _rotation_items
from robustad.theme_a.run_jspe_task13_field import bank_thresholds, joint_mask
from robustad.theme_a.run_synthetic import _components, _load_rgb, _score_batch
from robustad.theme_a.threshold_split import read_table
from robustad.theme_a.warp import REFERENCE_SIZE
from robustad.theme_b.correct import correction_mask, correction_rgb
from robustad.theme_b.geometry import CORRECTION_MARGIN

LOGGER = logging.getLogger("robustad.theme_a.task14_field")
OUTPUT_NAME = "results_jspe_task14_field_restore"
CONDITION = "rotation_restored"
PROTECTED = {
    "results_jspe41",
    "results_jspe41_seed1",
    "results_jspe41_metal",
    "results_jspe41_cap3",
    "results_jspe_padim",
    "results_jspe_task11_angle",
    "results_jspe_task13_field",
    "results_jspe_task7_calibration",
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


def load_plans(estimates_path: Path, items: list[tuple[Path, int, str]]) -> list[dict[str, object]]:
    rows = [row for row in read_table(estimates_path) if row["condition"] == "field"]
    if len(rows) != len(items):
        raise RuntimeError(f"field の推定が画像数と違います: {len(rows)} / {len(items)}")
    by_id: dict[str, dict[str, object]] = {}
    for row in rows:
        if row["source_id"] in by_id:
            raise RuntimeError(f"推定が重複しています: {row['source_id']}")
        by_id[row["source_id"]] = plan_correction(row["failed"], row["estimated_degrees"])
    plans = []
    for path, label, mask_path in items:
        if path.stem not in by_id:
            raise RuntimeError(f"推定がありません: {path.stem}")
        plans.append({"path": path, "label": label, "mask_path": mask_path, **by_id[path.stem]})
    failed = sum(plan["status"] == "failed" for plan in plans)
    if failed != 20:
        raise RuntimeError(f"推定失敗が 20 枚ではありません: {failed}")
    return plans


def assert_fill(plans: list[dict[str, object]]) -> None:
    applied = [float(plan["degrees"]) for plan in plans if plan["apply"]]
    if not applied:
        raise RuntimeError("補正する角度がありません。")
    blocked = [angle for angle in applied if not fill_is_outside((angle,), CORRECTION_MARGIN)]
    if blocked:
        raise RuntimeError(f"補正角に fill が中央へ入るものがあります: {blocked[:8]} / {len(blocked)}")
    if CORRECTION_MARGIN != 106:
        raise RuntimeError(f"補正余白が 106 px ではありません: {CORRECTION_MARGIN}")


def _prepare(plan: dict[str, object], resize: Resize) -> tuple[torch.Tensor, np.ndarray | None, dict[int, np.ndarray], list[dict[str, object]]]:
    rgb = _load_rgb(plan["path"], resize)
    label = int(plan["label"])
    components, alone = _components(str(plan["mask_path"])) if label == 1 else ([], {})
    if not plan["apply"]:
        return rgb, joint_mask(alone) if label == 1 else None, alone, components
    degrees = float(plan["degrees"])
    image, _steps = correction_rgb(rgb, degrees)
    warped = {}
    for component_id, mask in alone.items():
        tensor = torch.from_numpy(np.ascontiguousarray(mask.astype(np.float32)))
        warped[component_id] = (correction_mask(tensor, degrees) > 0).numpy()
    return image, joint_mask(warped) if label == 1 else None, warped, components


def score_arm(bank_dir: Path, plans: list[dict[str, object]], output_dir: Path) -> None:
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
    for index, plan in enumerate(plans):
        image, mask, alone, components = _prepare(plan, resize)
        capture.clear()
        predicted, patch = _score_batch(model, [image], capture, normalize)
        score = float(predicted[0])
        grid = np.asarray(patch[0], dtype=np.float32)
        row, col, on_defect = argmax_hit(grid, mask)
        image_rows.append(
            {
                "source_id": plan["path"].stem,
                "condition": CONDITION,
                "label": int(plan["label"]),
                "reproduction_score": score,
                "detected": bool(score >= image_cut),
                "image_threshold": image_cut,
                "patch_threshold": patch_cut,
                "argmax_row": row,
                "argmax_col": col,
                "argmax_on_defect": on_defect,
                "correction_status": plan["status"],
                "correction_degrees": "" if plan["degrees"] is None else plan["degrees"],
            }
        )
        if int(plan["label"]) == 0:
            hits = int((grid >= patch_cut).sum())
            fpr_rows.append(
                {
                    "source_id": plan["path"].stem,
                    "condition": CONDITION,
                    "correction_status": plan["status"],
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
                        "source_id": plan["path"].stem,
                        "condition": CONDITION,
                        "component_id": int(component["component_id"]),
                        "statistic_common": value,
                        "detected": bool(np.isfinite(value) and value >= patch_cut),
                    }
                )
        if index % 25 == 0:
            LOGGER.info("%s %d / %d", output_dir.name, index + 1, len(plans))
    _write_csv(output_dir / "tables" / "images.csv", image_rows)
    _write_csv(output_dir / "tables" / "components.csv", component_rows)
    _write_csv(output_dir / "tables" / "image_patch_fpr.csv", fpr_rows)
    del lightning
    torch.cuda.empty_cache()


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path(r"K:\RobustAD"))
    parser.add_argument("--estimates", type=Path, default=Path("results_jspe_task11_angle/estimates.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path(OUTPUT_NAME))
    parser.add_argument("--unchanged-dir", type=Path, default=Path("results_jspe_task13_field"))
    parser.add_argument("--report-dir", type=Path, default=Path("reports/jspe_task14_field_restore"))
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    assert_fresh_output(args.output_dir)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA がありません。")
    items = _rotation_items(args.data_root)
    plans = load_plans(args.estimates, items)
    applied = sum(bool(plan["apply"]) for plan in plans)
    LOGGER.info("correction plans %d, applied %d", len(plans), applied)
    try:
        assert_fill(plans)
    except RuntimeError as exc:
        args.report_dir.mkdir(parents=True, exist_ok=True)
        text = "\n".join(
            [
                "# タスク14 実撮影 Rotation を推定角で戻す",
                "",
                "状態: 補正角の fill を確認した時点で止めた。採点はしていない。",
                "",
                "## 判定",
                "",
                str(exc),
                "",
            ]
        )
        (args.report_dir / "REPORT.md").write_text(text, encoding="utf-8")
        raise
    for name, bank in ARMS:
        score_arm(bank, plans, args.output_dir / name)
    payload = write_report(args.report_dir, args.output_dir, args.unchanged_dir)
    print(json.dumps({"decision": payload["decision"], "median": payload["control_median"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
