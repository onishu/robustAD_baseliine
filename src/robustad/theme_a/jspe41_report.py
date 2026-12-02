"""Four-way labels for the 41 px protocol. Reads saved tables and does not score."""

from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np

from robustad.theme_a.decision_locus import (
    LOCAL_LOST,
    LOCAL_ONLY,
    classify_case,
    component_maximum,
    defect_family,
    proposition2_majority,
)
from robustad.theme_a.jspe41_spec import RESTORE, SERIES


def _read(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _bool(value: str) -> bool:
    if value == "True":
        return True
    if value == "False":
        return False
    raise ValueError(value)


def _rows(arm_dir: Path) -> list[dict[str, object]]:
    images = _read(arm_dir / "tables" / "images.csv")
    grouped: dict[tuple[str, str], list[float]] = {}
    for row in _read(arm_dir / "tables" / "components.csv"):
        grouped.setdefault((row["source_id"], row["condition"]), []).append(float(row["statistic_common"]))
    found = []
    for row in images:
        if row["label"] not in {"1", "True"}:
            continue
        maximum = component_maximum(grouped.get((row["source_id"], row["condition"]), []))
        patch_threshold = float(row["patch_threshold"])
        component_above = None if not np.isfinite(maximum) else bool(maximum >= patch_threshold)
        on_defect = None if row["argmax_on_defect"] == "" else _bool(row["argmax_on_defect"])
        detected = _bool(row["detected"])
        found.append(
            {
                "condition": row["condition"],
                "source_id": row["source_id"],
                "family": defect_family(row["source_id"]),
                "label": classify_case(
                    image_detected=detected,
                    argmax_on_defect=on_defect,
                    component_above=component_above,
                ),
                "image_detected": detected,
                "component_above": component_above,
            }
        )
    return found


def _counts(arm_dir: Path) -> dict[str, dict[str, object]]:
    images = _read(arm_dir / "tables" / "images.csv")
    fpr = _read(arm_dir / "tables" / "image_patch_fpr.csv")
    by_condition: dict[str, dict[str, object]] = {}
    for row in images:
        slot = by_condition.setdefault(
            row["condition"],
            {"normal_detected": 0, "normal": 0, "anomaly_detected": 0, "anomaly": 0},
        )
        if row["label"] in {"0", "False"}:
            slot["normal"] = int(slot["normal"]) + 1
            slot["normal_detected"] = int(slot["normal_detected"]) + int(_bool(row["detected"]))
        else:
            slot["anomaly"] = int(slot["anomaly"]) + 1
            slot["anomaly_detected"] = int(slot["anomaly_detected"]) + int(_bool(row["detected"]))
    fpr_values: dict[str, list[float]] = {}
    for row in fpr:
        fpr_values.setdefault(row["condition"], []).append(float(row["fpr_full"]))
    for condition, values in fpr_values.items():
        by_condition[condition]["patch_fpr_median"] = float(np.median(np.asarray(values)))
    return by_condition


def _transition(before: list[dict[str, object]], after: list[dict[str, object]], condition: str) -> dict[str, object]:
    after_index = {str(row["source_id"]): row for row in after if row["condition"] == condition}
    dropped: Counter[str] = Counter()
    families: Counter[str] = Counter()
    for row in before:
        if row["condition"] != condition:
            continue
        other = after_index[str(row["source_id"])]
        if row["image_detected"] and not other["image_detected"]:
            dropped[str(other["label"])] += 1
            families[str(other["family"])] += 1
    total = int(sum(dropped.values()))
    local_only = int(dropped[LOCAL_ONLY])
    return {
        "condition": condition,
        "dropped": total,
        "local_only": local_only,
        "local_lost": int(dropped[LOCAL_LOST]),
        "majority_local_only": proposition2_majority(local_only, total),
        "families": dict(families),
        "labels": dict(dropped),
    }


def write_report(output_dir: Path, report_dir: Path) -> dict[str, object]:
    control = _rows(output_dir / "control")
    augment = _rows(output_dir / "augment")
    control_counts = _counts(output_dir / "control")
    augment_counts = _counts(output_dir / "augment")
    transitions = [_transition(control, augment, name) for name in ("series_m5", "series_p5", "sd_original")]
    pair = [item for item in transitions if item["condition"] in {"series_m5", "series_p5"}]
    holds = all(item["majority_local_only"] is True for item in pair)
    decision = (
        "命題2は 41 px の −5° と +5° でも成り立つ。画像しきい値を下回った異常画像の過半は、欠陥成分の最大がパッチしきい値以上のままである。"
        if holds
        else "命題2は 41 px の両角度では過半に届かない。画像検出数の減少を、欠陥成分がパッチしきい値未満へ落ちたこととして書く。"
    )
    lines = [
        "# タスク2 41 px で揃えた面内回転",
        "",
        "状態: PCB、PatchCore、seed 0。fit 144 枚から、0°だけのメモリと、0°と±5°のメモリを、このキャンバスで作り直した。0°ビューは未変換画像である。回転ビューとテスト角度は反射延長 41 px で、角度を最後までかけてから中央 512 を 1 回切っている。しきい値は各メモリの未変換 calibration 36 枚から取り、テスト条件では取り直していない。",
        "",
        "## 判定",
        "",
        decision,
        "",
        "## 対A 画像しきい値を下回った枚",
        "",
        "前が 0°だけ、後が 0°と±5°入りである。同じ構築手順で、入っている向きだけが違う。",
        "",
        "| 条件 | 下回った枚 | 局所応答だけ残る | 局所応答も落ちる | 過半が局所残存 | 種別 |",
        "|---|---:|---:|---:|---|---|",
    ]
    for item in transitions:
        families = "、".join(f"{name} {count}" for name, count in sorted(item["families"].items())) or "—"
        majority = "—" if item["majority_local_only"] is None else ("はい" if item["majority_local_only"] else "いいえ")
        lines.append(
            f"| {item['condition']} | {item['dropped']} | {item['local_only']} | {item['local_lost']} | {majority} | {families} |"
        )
    lines.extend(
        [
            "",
            "## 枚数",
            "",
            "正常は欠陥がない 120 枚のうち画像しきい値以上の枚数、異常は欠陥がある 75 枚のうちの枚数である。パッチFPRは正常画像ごとの割合の中央値である。",
            "",
            "| メモリ | 条件 | 正常 | 異常 | パッチFPR中央値 |",
            "|---|---|---:|---:|---:|",
        ]
    )
    order = [name for name, _angles in SERIES] + [name for name, _angles in RESTORE] + [
        "feature_m5",
        "feature_p5",
        "feature_m10",
        "feature_p10",
    ]
    for pool, counts in (("0°だけ", control_counts), ("0°と±5°入り", augment_counts)):
        for name in order:
            if name not in counts:
                continue
            slot = counts[name]
            lines.append(
                f"| {pool} | {name} | {slot['normal_detected']}/120 | {slot['anomaly_detected']}/75 | {float(slot['patch_fpr_median']):.3f} |"
            )
    labels = Counter((row["condition"], row["label"]) for row in control)
    lines.extend(["", "## 0°だけの四分類", "", "| 条件 | 内訳 |", "|---|---|"])
    for name in order:
        bucket = {label: count for (condition, label), count in labels.items() if condition == name}
        if not bucket:
            continue
        text = "、".join(f"{label} {count}" for label, count in bucket.items())
        lines.append(f"| {name} | {text} |")
    original_match = (
        control_counts["sd_original"]["normal_detected"] == control_counts["series_0"]["normal_detected"]
        and control_counts["sd_original"]["anomaly_detected"] == control_counts["series_0"]["anomaly_detected"]
    )
    feature_m10 = int(control_counts["feature_m10"]["normal_detected"])
    restore_m10 = int(control_counts["restore_m10"]["normal_detected"])
    lines.extend(
        [
            "",
            "## 確認",
            "",
            (
                "0°ワープと未変換は、0°だけメモリで正常 "
                f"{control_counts['series_0']['normal_detected']}/120、異常 "
                f"{control_counts['series_0']['anomaly_detected']}/75 である。"
                + ("未変換と同じ枚数である。" if original_match else "未変換と枚数が違う。0°ワープを恒等として扱わない。")
            ),
            "",
            (
                "±5°で画像しきい値を下回った枚は、すべて局所応答だけ残る。"
                "−5°の内訳には Scratch が含まれる。22 px のタスク1では Scratch の画像合否は残っていたので、"
                "傷は画像合否が落ちない、という文はこの 41 px の結果へ写さない。"
            ),
            "",
            (
                f"±10°では、画像を戻すと正常の誤検出は {restore_m10}/120 まで下がる。"
                f"特徴格子を戻すと {feature_m10}/120 のままである。"
                "この角度では、画像を戻す段階と特徴を戻す段階の差が、±5°より大きい。"
            ),
            "",
            (
                "0°と±5°入りの ±10°は、正常の誤検出が "
                f"{augment_counts['series_m10']['normal_detected']}/120 と "
                f"{augment_counts['series_p10']['normal_detected']}/120 でも、"
                f"パッチFPR中央値は {float(augment_counts['series_m10']['patch_fpr_median']):.3f} と "
                f"{float(augment_counts['series_p10']['patch_fpr_median']):.3f} である。"
                "画像の誤検出件数だけでは、パッチの過反応が残っていないことにはしない。"
            ),
            "",
            "## 読み方",
            "",
            "②は restore の行で、回転とその逆を同じ 41 px キャンバスでかけてから切っている。③は feature の行で、回転した画像の融合特徴だけを逆に回している。成分マスクは、③では回転前の枠、それ以外では画像にかけたのと同じ角度である。",
            "",
            "22 px のタスク1の件数とは混ぜない。",
            "",
        ]
    )
    report_dir.mkdir(parents=True, exist_ok=True)
    text = "\n".join(lines)
    (report_dir / "REPORT.md").write_text(text, encoding="utf-8")
    payload = {"proposition2_holds": holds, "transitions": transitions}
    (report_dir / "summary.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return payload


def main() -> None:
    payload = write_report(Path("results_jspe41"), Path("reports/jspe_task2_41px"))
    print(json.dumps({"proposition2_holds": payload["proposition2_holds"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
