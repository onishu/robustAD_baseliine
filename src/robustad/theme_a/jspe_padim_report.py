"""Read the PaDiM ±5° tables. No fitting."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np


def _read(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _counts(arm: Path) -> dict[str, dict[str, float]]:
    images = _read(arm / "tables" / "images.csv")
    fpr_rows = _read(arm / "tables" / "image_patch_fpr.csv")
    found: dict[str, dict[str, float]] = {}
    for row in images:
        slot = found.setdefault(row["condition"], {"normal_detected": 0, "anomaly_detected": 0})
        detected = row["detected"] == "True"
        if row["label"] == "0":
            slot["normal_detected"] += int(detected)
        else:
            slot["anomaly_detected"] += int(detected)
    grouped: dict[str, list[float]] = {}
    for row in fpr_rows:
        grouped.setdefault(row["condition"], []).append(float(row["fpr_full"]))
    for condition, values in grouped.items():
        found[condition]["patch_fpr_median"] = float(np.median(np.asarray(values)))
    return found


def write_report(output_dir: Path, report_dir: Path) -> None:
    arms = {name: _counts(output_dir / name) for name in ("canonical", "mixed", "aligned")}
    canonical = arms["canonical"]
    mixed = arms["mixed"]
    aligned = arms["aligned"]
    rotation_raises = canonical["series_m5"]["normal_detected"] > canonical["sd_original"]["normal_detected"]
    inverse_lowers = canonical["restore_m5"]["normal_detected"] < canonical["series_m5"]["normal_detected"]
    aligned_still_high = aligned["series_m5"]["normal_detected"] > aligned["restore_m5"]["normal_detected"] + 20
    lines = [
        "# タスク3 PaDiM の位置ごとの分布",
        "",
        "状態: PCB、PaDiM、seed 0、入力 512、layer1–layer3、特徴 100。fit は研究用 144 枚。しきい値は各分布の未変換 calibration 36 枚。テストは SD 195 枚の未変換、±5°、同じキャンバスの往復である。画像スコアは sigma 4 で平滑化したマップの最大、パッチは平滑化前のマハラノビス距離である。",
        "",
        "## 分布",
        "",
        "canonical は未変換 144 枚だけ。mixed は 0°、−5°、+5° を同じセルへ入れる。aligned は 0° と、−5°を戻した往復、+5°を戻した往復を同じセルへ入れる。",
        "",
        "## 枚数",
        "",
        "| 分布 | 条件 | 正常 | 異常 | パッチFPR中央値 |",
        "|---|---|---:|---:|---:|",
    ]
    labels = {
        "canonical": "未変換だけ",
        "mixed": "回転をそのセルへ",
        "aligned": "戻してからそのセルへ",
    }
    for key, title in labels.items():
        for condition in ("sd_original", "series_m5", "series_p5", "restore_m5", "restore_p5"):
            slot = arms[key][condition]
            lines.append(
                f"| {title} | {condition} | {int(slot['normal_detected'])}/120 | {int(slot['anomaly_detected'])}/75 | {slot['patch_fpr_median']:.3f} |"
            )
    canonical_rows = _read(output_dir / "canonical" / "tables" / "images.csv")
    canonical_components = _read(output_dir / "canonical" / "tables" / "components.csv")
    original_detected = [
        row for row in canonical_rows if row["condition"] == "sd_original" and row["label"] == "1" and row["detected"] == "True"
    ]
    on_defect = sum(row["argmax_on_defect"] == "True" for row in original_detected)
    original_components = [row for row in canonical_components if row["condition"] == "sd_original"]
    component_hits = sum(row["detected"] == "True" for row in original_components)
    lines.extend(
        [
            "",
            "## 確認",
            "",
            (
                f"未変換分布の未変換テストでは、画像しきい値以上の異常 {len(original_detected)} 枚のうち、"
                f"平滑化前の最大セルが欠陥に重なるのは {on_defect} 枚である。"
                f"同じ条件の成分しきい値超過は {component_hits}/{len(original_components)} である。"
                "異常画像がすべて画像しきい値以上であることは、欠陥セルが最大であることは意味しない。"
            ),
            "",
            (
                "未変換の分布では、−5°の正常誤検出は "
                f"{int(canonical['series_m5']['normal_detected'])}/120 で、未変換テストの "
                f"{int(canonical['sd_original']['normal_detected'])}/120 より"
                + ("多い。" if rotation_raises else "多くない。位置ずれで過検出が増える、という前提はここでは崩れている。")
            ),
            "",
            (
                "同じ分布で画像を戻すと、−5°の正常誤検出は "
                f"{int(canonical['restore_m5']['normal_detected'])}/120 になる。"
                + ("戻すと減っている。" if inverse_lowers else "戻しても減っていない。")
            ),
            "",
            (
                "戻してからセルへ入れた分布でも、戻さない −5° は "
                f"{int(aligned['series_m5']['normal_detected'])}/120、戻した −5° は "
                f"{int(aligned['restore_m5']['normal_detected'])}/120 である。"
                + (
                    "戻す前の回転は、そのセルの正常にはなっていない。"
                    if aligned_still_high
                    else "戻す前と戻したあとで、正常誤検出の差は 20 枚以下である。"
                )
            ),
            "",
            (
                "回転をそのままセルへ入れた分布の −5° は、正常 "
                f"{int(mixed['series_m5']['normal_detected'])}/120、異常 "
                f"{int(mixed['series_m5']['anomaly_detected'])}/75、パッチFPR中央値 "
                f"{mixed['series_m5']['patch_fpr_median']:.3f} である。"
                "この行は、戻した画像で採点した未変換分布とは別の操作である。"
            ),
            "",
        ]
    )
    report_dir.mkdir(parents=True, exist_ok=True)
    (report_dir / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    (report_dir / "summary.json").write_text(
        json.dumps(
            {
                "rotation_raises_false_positives": rotation_raises,
                "inverse_lowers_false_positives": inverse_lowers,
                "aligned_rotation_stays_high": aligned_still_high,
            },
            indent=2,
        ),
        encoding="utf-8",
    )


def main() -> None:
    write_report(Path("results_jspe_padim"), Path("reports/jspe_task3_padim"))


if __name__ == "__main__":
    main()
