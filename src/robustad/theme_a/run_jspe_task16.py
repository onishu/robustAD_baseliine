"""Fit one memory whose angles come from adaptation images only.

Evaluation images, their estimates, and every detection score stay out of the
choice of angle, margin, and coreset size.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import torch
from torchvision.transforms.v2 import Normalize, Resize

from robustad.benchmark import IMAGE_NET_MEAN, IMAGE_NET_STD
from robustad.prepare.calibration import fpr_report, image_threshold, patch_threshold, pool_patch_scores
from robustad.prepare.spec import TARGET_IMAGE_FPR, TARGET_PATCH_FPR
from robustad.theme_a.boundary import _write_csv, fill_is_outside
from robustad.theme_a.jspe_field_design import (
    SENTENCE_DROPS,
    SENTENCE_STAYS,
    adaptation_angles,
    angle_within_limit,
    coreset_count,
    decisions_conflict,
    design_angle,
    design_decision,
    design_views,
    margin_angles,
    minimum_margin,
    opening_text,
    split_rotation,
)
from robustad.theme_a.jspe_locus_all import (
    argmax_hit,
    component_values,
    forbidden_words,
    labeled_anomalies,
    summarize_labels,
)
from robustad.theme_a.run_jspe41 import (
    BANK_NAME,
    _fit,
    _items,
    _load_model,
    _split_paths,
    _warp_image,
    _warp_mask,
)
from robustad.theme_a.run_jspe_cap3 import blocked, resources
from robustad.theme_a.run_jspe_field import _rotation_items
from robustad.theme_a.run_jspe_task13_field import joint_mask
from robustad.theme_a.run_synthetic import _components, _load_rgb, _score_batch
from robustad.theme_a.threshold_split import read_table
from robustad.theme_a.warp import REFERENCE_SIZE

LOGGER = logging.getLogger("robustad.theme_a.task16")
OUTPUT_NAME = "results_jspe_task16_design"
PROTECTED = {
    "results_jspe41",
    "results_jspe41_seed1",
    "results_jspe41_metal",
    "results_jspe41_cap3",
    "results_jspe41_seed1_cap3",
    "results_jspe_padim",
    "results_jspe_task11_angle",
    "results_jspe_task13_field",
    "results_jspe_task14_field_restore",
}
REFERENCE_SENTENCE = {
    "normal": (12, 120),
    "anomaly": (66, 75),
}


def assert_fresh_output(path: Path) -> None:
    resolved = path.resolve()
    if OUTPUT_NAME not in resolved.parts:
        raise RuntimeError(f"出力先が {OUTPUT_NAME} ではありません: {resolved}")
    if any(part in PROTECTED for part in resolved.parts):
        raise RuntimeError(f"既存の結果を上書きしそうな出力先です: {resolved}")


def _stems(items: list[tuple[Path, int, str]]) -> dict[int, list[str]]:
    found = {0: [], 1: []}
    for path, label, _mask in items:
        found[int(label)].append(path.stem)
    return found


def _stop(report_dir: Path, opening: str, reason: str) -> None:
    text = "\n".join(
        [
            "# タスク16 ラベルを見ずに角度を決めたメモリ",
            "",
            "状態: 角度 a を決めたあとで止めた。fit はしていない。",
            "",
            opening,
            "",
            "## 判定",
            "",
            reason,
            "",
        ]
    )
    found = forbidden_words(text)
    if found:
        raise RuntimeError(f"使わない語が入っています: {found}")
    report_dir.mkdir(parents=True, exist_ok=True)
    (report_dir / "REPORT.md").write_text(text, encoding="utf-8")


def _conditions(angle: float) -> tuple[tuple[str, tuple[float, ...]], ...]:
    value = float(angle)
    return (
        ("sd_original", ()),
        ("series_m5", (-5.0,)),
        ("series_p5", (5.0,)),
        ("design_m", (-value,)),
        ("design_p", (value,)),
    )


def _prepare(path: Path, label: int, mask_path: str, angles: tuple[float, ...], margin_px: int, resize: Resize):
    image = _warp_image(_load_rgb(path, resize), angles, margin_px)
    if label != 1:
        return image, None, {}, []
    components, alone = _components(mask_path)
    warped = {int(component_id): _warp_mask(mask, angles, margin_px) for component_id, mask in alone.items()}
    return image, joint_mask(warped), warped, components


def _record(
    path: Path,
    label: int,
    name: str,
    score: float,
    grid: np.ndarray,
    image_cut: float,
    patch_cut: float,
    mask: np.ndarray | None,
    components: list[dict[str, object]],
    alone: dict[int, np.ndarray],
    image_rows: list[dict[str, object]],
    component_rows: list[dict[str, object]],
    fpr_rows: list[dict[str, object]],
) -> None:
    row, col, on_defect = argmax_hit(grid, mask)
    image_rows.append(
        {
            "source_id": path.stem,
            "condition": name,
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
                "condition": name,
                "n_full": int(grid.size),
                "n_false_full": hits,
                "fpr_full": hits / int(grid.size),
            }
        )
        return
    for component, value in zip(components, component_values(grid, components, alone), strict=True):
        component_rows.append(
            {
                "source_id": path.stem,
                "condition": name,
                "component_id": int(component["component_id"]),
                "statistic_common": value,
                "detected": bool(np.isfinite(value) and value >= patch_cut),
            }
        )


def score_saved(
    bank_dir: Path,
    sd_items: list[tuple[Path, int, str]],
    field_items: list[tuple[Path, int, str]],
    calibration_paths: list[Path],
    angle: float,
    margin_px: int,
) -> None:
    sd_table = bank_dir / "sd" / "tables" / "images.csv"
    field_table = bank_dir / "field" / "tables" / "images.csv"
    if sd_table.is_file() and field_table.is_file():
        LOGGER.info("scores exist, scoring skipped")
        return
    lightning, capture = _load_model(bank_dir / "bank" / BANK_NAME)
    model = lightning.model
    normalize = Normalize(mean=IMAGE_NET_MEAN, std=IMAGE_NET_STD)
    resize = Resize((REFERENCE_SIZE, REFERENCE_SIZE), antialias=True)
    image_scores = []
    patch_maps = []
    for path in calibration_paths:
        score, patch = _score_batch(model, [_load_rgb(path, resize)], capture, normalize)
        image_scores.append(float(score[0]))
        patch_maps.append(patch[0])
    image_values = np.asarray(image_scores, dtype=np.float32)
    image_cut = float(image_threshold(image_values, TARGET_IMAGE_FPR))
    patch_cut = float(patch_threshold(pool_patch_scores(patch_maps), TARGET_PATCH_FPR))
    (bank_dir / "thresholds.json").write_text(
        json.dumps(
            {
                "recomputed": True,
                "recalibrated_per_condition": False,
                "calibration": "untransformed_36",
                "alpha": 0.05,
                "margin_px": margin_px,
                "angle": angle,
                "image": fpr_report(image_values.astype(np.float64), image_cut, TARGET_IMAGE_FPR),
                "patch": fpr_report(pool_patch_scores(patch_maps), patch_cut, TARGET_PATCH_FPR),
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    groups = (
        (bank_dir / "sd", sd_items, _conditions(angle)),
        (bank_dir / "field", field_items, (("rotation_folder", ()),)),
    )
    for directory, items, conditions in groups:
        image_rows: list[dict[str, object]] = []
        component_rows: list[dict[str, object]] = []
        fpr_rows: list[dict[str, object]] = []
        for index, (path, label, mask_path) in enumerate(items):
            for name, angles in conditions:
                image, mask, alone, components = _prepare(path, label, mask_path, angles, margin_px, resize)
                predicted, patch = _score_batch(model, [image], capture, normalize)
                _record(
                    path,
                    label,
                    name,
                    float(predicted[0]),
                    np.asarray(patch[0], dtype=np.float32),
                    image_cut,
                    patch_cut,
                    mask,
                    components,
                    alone,
                    image_rows,
                    component_rows,
                    fpr_rows,
                )
            if index % 25 == 0:
                LOGGER.info("%s %d / %d", directory.name, index + 1, len(items))
        _write_csv(directory / "tables" / "images.csv", image_rows)
        _write_csv(directory / "tables" / "components.csv", component_rows)
        _write_csv(directory / "tables" / "image_patch_fpr.csv", fpr_rows)
    del lightning
    torch.cuda.empty_cache()


def _median_for(directory: Path, source_ids: set[str], condition: str) -> float:
    values = [
        float(row["fpr_full"])
        for row in read_table(directory / "tables" / "image_patch_fpr.csv")
        if row["source_id"] in source_ids and row["condition"] == condition
    ]
    if not values:
        raise RuntimeError(f"正常パッチFPRがありません: {directory} {condition}")
    return float(np.median(np.asarray(values, dtype=np.float64)))


def _counts(directory: Path, source_ids: set[str] | None, condition: str) -> dict[str, int]:
    rows = [
        row
        for row in read_table(directory / "tables" / "images.csv")
        if row["condition"] == condition and (source_ids is None or row["source_id"] in source_ids)
    ]
    normal = [row for row in rows if row["label"] in {"0", "False"}]
    anomaly = [row for row in rows if row["label"] in {"1", "True"}]
    return {
        "normal_detected": sum(row["detected"] == "True" for row in normal),
        "normal": len(normal),
        "anomaly_detected": sum(row["detected"] == "True" for row in anomaly),
        "anomaly": len(anomaly),
    }


def _locus(directory: Path, source_ids: set[str] | None, condition: str) -> dict[str, object]:
    labeled = labeled_anomalies(directory)
    if source_ids is not None:
        labeled = [row for row in labeled if row["source_id"] in source_ids]
    labeled = [row for row in labeled if row["condition"] == condition]
    rows = summarize_labels(labeled)
    if len(rows) != 1:
        raise RuntimeError(f"四分類の条件が1つではありません: {directory} {condition}")
    return rows[0]


def write_report(report_dir: Path, root: Path, design: dict[str, object], evaluation: list[str]) -> dict[str, object]:
    eval_ids = set(evaluation)
    normal_ids = {
        row["source_id"]
        for row in read_table(root / "field" / "tables" / "images.csv")
        if row["label"] in {"0", "False"}
    }
    design_median = _median_for(root / "field", normal_ids, "rotation_folder")
    cap3_median = _median_for(Path("results_jspe_task13_field/cap3"), normal_ids, "rotation_folder")
    control_median = _median_for(Path("results_jspe_task13_field/control"), normal_ids, "rotation_folder")
    sentence = design_decision(design_median, cap3_median)
    task14 = json.loads(Path("reports/jspe_task14_field_restore/summary.json").read_text(encoding="utf-8"))
    conflict = decisions_conflict(str(task14["decision"]), sentence)
    sd = {name: _counts(root / "sd", None, name) for name, _angles in _conditions(float(design["angle"]))}
    field_rows = [
        ("このメモリ", root / "field", "rotation_folder", design_median),
        ("0°だけ", Path("results_jspe_task13_field/control"), "rotation_folder", control_median),
        ("3向き 176947", Path("results_jspe_task13_field/cap3"), "rotation_folder", cap3_median),
    ]
    lines = [
        "# タスク16 ラベルを見ずに角度を決めたメモリ",
        "",
        "状態: 実撮影 Rotation を、正常と異常のそれぞれでファイル名順に並べ、偶数番目を適応用、奇数番目を評価用にした。角度 a は適応用のうち推定に成功した絶対角の 90% 分位点を、小数1桁に四捨五入した値である。評価用の推定角、ラベル、検出スコアは、角度にも余白にも保存パッチ数にも使っていない。fit は seed 0、3向き、保存パッチ 176,947 の1本である。しきい値はこのメモリの未変換 calibration 36 枚から取った。",
        "",
        opening_text(
            n_adaptation=int(design["n_adaptation"]),
            n_success=int(design["n_success"]),
            p90=float(design["p90"]),
            angle=float(design["angle"]),
        ),
        f"余白 m は {int(design['margin_px'])} px である。この余白は、±a、±a の往復、±10° で fill が中央の外に出る最小の整数である。",
        "",
        "## 判定",
        "",
        sentence,
        "",
    ]
    if conflict:
        lines.extend(
            [
                f"タスク14の判定は「{task14['decision_paragraph']}」である。タスク16の判定は「{sentence}」である。二つの判定は食い違う。両方を並べ、どちらかを選ばない。",
                "",
            ]
        )
    else:
        lines.extend([f"タスク14の判定は「{task14['decision_paragraph']}」である。", ""])
    lines.extend(
        [
            "## 枚数",
            "",
            "正常は画像しきい値以上が少ない方が、過反応が小さい。異常は画像しきい値以上が多い方が、見逃しが少ない。正常パッチ誤検出率の中央値も小さい方が、正常パッチの過反応が小さい。",
            "",
            (
                f"SD の未変換は、このメモリが正常 {sd['sd_original']['normal_detected']}/{sd['sd_original']['normal']}、"
                f"異常 {sd['sd_original']['anomaly_detected']}/{sd['sd_original']['anomaly']} である。"
                "0°だけのメモリは正常 12/120、異常 66/75 である。"
            ),
            "",
            "| 集合 | 条件 | 正常 | 異常 |",
            "|---|---|---:|---:|",
        ]
    )
    for name in ("sd_original", "series_m5", "series_p5", "design_m", "design_p"):
        slot = sd[name]
        lines.append(
            f"| SD | {name} | {slot['normal_detected']}/{slot['normal']} | {slot['anomaly_detected']}/{slot['anomaly']} |"
        )
    lines.extend(
        [
            "",
            "実撮影は評価用 70 枚だけである。0°だけと 3向き 176,947 は、タスク13で採点した全140枚から評価用を抜き出した値である。",
            "",
            "| メモリ | 正常 | 異常 | 正常パッチFPR中央値 |",
            "|---|---:|---:|---:|",
        ]
    )
    locus_rows = []
    for title, directory, condition, median in field_rows:
        counts = _counts(directory, eval_ids, condition)
        lines.append(
            f"| {title} | {counts['normal_detected']}/{counts['normal']} | {counts['anomaly_detected']}/{counts['anomaly']} | {median:.3f} |"
        )
        locus = _locus(directory, eval_ids, condition)
        locus_rows.append((title, locus))
    lines.extend(
        [
            "",
            "評価用の異常画像では、欠陥上で合否が多い方が、画像の合否が欠陥上の応答で決まっている。分母は画像しきい値以上の枚である。",
            "",
            "| メモリ | 画像しきい値以上 | 欠陥上で合否 | 欠陥外が合否を押す |",
            "|---|---:|---:|---:|",
        ]
    )
    for title, locus in locus_rows:
        detected = int(locus["anomaly_detected"])
        on_text = "—" if detected == 0 else f"{locus['on_defect']}/{detected}"
        off_text = "—" if detected == 0 else f"{locus['off_defect']}/{detected}"
        lines.append(f"| {title} | {detected}/{locus['anomaly']} | {on_text} | {off_text} |")
    lines.extend(
        [
            "",
            "## 読み方",
            "",
            "判定は、評価用の正常パッチ誤検出率の中央値を、3向き 176,947（±5°のメモリ）の同じ評価用の中央値と比べたものである。半分以下なら、過反応が下がる、と書く。半分を超えるなら、過反応は残る、と書く。0°だけの 12/120 と 66/75 は、SD 未変換の参照として並べた数で、この判定には使っていない。ファイル名の ±5% は角度にしていない。パッチやセルは画像の独立な標本にしていない。",
            "",
        ]
    )
    text = "\n".join(lines)
    found = forbidden_words(text)
    if found:
        raise RuntimeError(f"使わない語が入っています: {found}")
    if "見ていない" in text:
        raise RuntimeError("欠陥を見ていない、という文が入っています。")
    report_dir.mkdir(parents=True, exist_ok=True)
    (report_dir / "REPORT.md").write_text(text, encoding="utf-8")
    summary = {
        "sentence": sentence,
        "conflict": conflict,
        "task14": task14["decision"],
        "design_median": design_median,
        "cap3_median": cap3_median,
        "control_median": control_median,
        "angle": design["angle"],
        "margin_px": design["margin_px"],
        "sd_original": sd["sd_original"],
        "reference_normal": list(REFERENCE_SENTENCE["normal"]),
        "reference_anomaly": list(REFERENCE_SENTENCE["anomaly"]),
    }
    (report_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path(r"K:\RobustAD"))
    parser.add_argument("--estimates", type=Path, default=Path("results_jspe_task11_angle/estimates.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path(OUTPUT_NAME))
    parser.add_argument("--report-dir", type=Path, default=Path("reports/jspe_task16_field_design"))
    parser.add_argument("--manifest", type=Path, default=Path("results_p0/research_split_manifest.json"))
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    assert_fresh_output(args.output_dir)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA がありません。")
    field_items = _rotation_items(args.data_root)
    stems = _stems(field_items)
    if (len(stems[0]), len(stems[1])) != (80, 60):
        raise RuntimeError(f"実撮影 Rotation が 80 と 60 ではありません: {len(stems[0])} / {len(stems[1])}")
    split = split_rotation(stems)
    if (len(split["adaptation"]), len(split["evaluation"])) != (70, 70):
        raise RuntimeError("適応用と評価用が 70 と 70 ではありません。")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "split.json").write_text(json.dumps(split, ensure_ascii=False, indent=2), encoding="utf-8")
    angles = adaptation_angles(read_table(args.estimates), split["adaptation"])
    chosen = design_angle(angles)
    opening = opening_text(
        n_adaptation=len(split["adaptation"]),
        n_success=len(angles),
        p90=float(chosen["p90"]),
        angle=float(chosen["angle"]),
    )
    LOGGER.info(opening)
    if not angle_within_limit(float(chosen["angle"])):
        _stop(args.report_dir, opening, f"角度 a は {float(chosen['angle']):.1f}° で、20° を超える。推定器の想定範囲から外れるため、ここで止まる。")
        raise RuntimeError(f"角度 a が 20° を超えています: {chosen['angle']}")
    margin_px = minimum_margin(float(chosen["angle"]), fill_is_outside)
    checked_angles = (*margin_angles(float(chosen["angle"])), (-5.0,), (5.0,))
    blocked_angles = [angles for angles in checked_angles if not fill_is_outside(angles, margin_px)]
    design = {
        **chosen,
        "n_adaptation": len(split["adaptation"]),
        "n_success": len(angles),
        "margin_px": margin_px,
        "views": [dict(view) for view in design_views(float(chosen["angle"]))],
        "coreset_patches": coreset_count(),
    }
    (args.output_dir / "design.json").write_text(json.dumps(design, ensure_ascii=False, indent=2), encoding="utf-8")
    if blocked_angles:
        _stop(
            args.report_dir,
            opening + f" 余白の候補は {margin_px} px で、採点する角度に fill が入る列がある。余白は結果を見て変えていない。",
            "固定した余白では採点する角度の中央に fill が入る。ここで止まる。",
        )
        raise RuntimeError(f"fill が中央に入ります: {blocked_angles}")
    info = resources(args.output_dir)
    reason = blocked(info)
    design["free_ram_bytes"] = info["free_ram_bytes"]
    design["free_disk_bytes"] = info["free_disk_bytes"]
    (args.output_dir / "design.json").write_text(json.dumps(design, ensure_ascii=False, indent=2), encoding="utf-8")
    if reason:
        _stop(args.report_dir, opening, reason)
        raise RuntimeError(reason)
    fit_paths, calibration_paths = _split_paths(args.data_root, args.manifest, "pcb")
    _fit(
        args.output_dir,
        fit_paths,
        design_views(float(chosen["angle"])),
        0,
        coreset_patches=coreset_count(),
        margin_px=margin_px,
    )
    evaluation = set(split["evaluation"])
    held_out = [item for item in field_items if item[0].stem in evaluation]
    score_saved(args.output_dir, _items(args.data_root, "pcb"), held_out, calibration_paths, float(chosen["angle"]), margin_px)
    summary = write_report(args.report_dir, args.output_dir, design, split["evaluation"])
    print(json.dumps({"sentence": summary["sentence"], "angle": summary["angle"], "margin_px": summary["margin_px"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
