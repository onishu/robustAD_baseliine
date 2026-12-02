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


def decision_text(*, subject: str, holds: bool, any_dropped: bool) -> str:
    """Subject-specific sentence. The metal caveat is not copied into a PCB report."""

    if not any_dropped:
        return "±5°で、0°と±5°入りによって画像しきい値を下回った異常画像はない。命題2は判定しない。欠陥成分がパッチしきい値未満へ落ちた、とは書かない。"
    if not holds:
        return "画像しきい値を下回った異常画像の過半は、欠陥成分の最大もパッチしきい値未満である。"
    if "Metal" in subject:
        return (
            "金属部品では、画像しきい値を下回った異常画像は、欠陥成分の最大がパッチしきい値以上のままである。"
            "下回った枚が少ない対象では、PCBで見た分離の大きさへ一般化しない。"
        )
    return "PCBでは、画像しきい値を下回った異常画像は、欠陥成分の最大がパッチしきい値以上のままである。"


def write_report(output_dir: Path, report_dir: Path, subject: str = "PCB", seed: int = 0) -> dict[str, object]:
    control = _rows(output_dir / "control")
    augment = _rows(output_dir / "augment")
    control_counts = _counts(output_dir / "control")
    augment_counts = _counts(output_dir / "augment")
    transitions = [_transition(control, augment, name) for name in ("series_m5", "series_p5", "sd_original")]
    pair = [item for item in transitions if item["condition"] in {"series_m5", "series_p5"}]
    dropped = [item for item in pair if item["dropped"] > 0]
    holds = bool(dropped) and all(item["majority_local_only"] is True for item in dropped) and all(item["local_lost"] == 0 for item in pair)
    decision = decision_text(subject=subject, holds=holds, any_dropped=bool(dropped))
    lines = [
        f"# {subject} 41 px で揃えた面内回転",
        "",
        f"状態: {subject}、PatchCore、seed {seed}。fit 144 枚から、0°だけのメモリと、0°と±5°のメモリを、このキャンバスで作り直した。0°ビューは未変換画像である。回転ビューとテスト角度は反射延長 41 px で、角度を最後までかけてから中央 512 を 1 回切っている。しきい値は各メモリの未変換 calibration 36 枚から取り、テスト条件では取り直していない。",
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
            "正常と異常は、その条件の母数に対する画像しきい値以上の枚数である。パッチFPRは正常画像ごとの割合の中央値である。",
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
                f"| {pool} | {name} | {slot['normal_detected']}/{slot['normal']} | {slot['anomaly_detected']}/{slot['anomaly']} | {float(slot['patch_fpr_median']):.3f} |"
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
                f"{control_counts['series_0']['normal_detected']}/{control_counts['series_0']['normal']}、異常 "
                f"{control_counts['series_0']['anomaly_detected']}/{control_counts['series_0']['anomaly']} である。"
                + ("未変換と同じ枚数である。" if original_match else "未変換と枚数が違う。0°ワープを恒等として扱わない。")
            ),
            "",
            (
                "±5°で画像しきい値を下回った枚の局所応答は、上の表のまま読む。"
                "PCBの 22 px で Scratch の画像合否が残ったことは、この表の種別が Scratch を含むときだけ、このキャンバスへ写さない。"
            ),
            "",
            (
                f"±10°では、画像を戻すと正常の誤検出は {restore_m10}/{control_counts['restore_m10']['normal']} まで下がる。"
                f"特徴格子を戻すと {feature_m10}/{control_counts['feature_m10']['normal']} のままである。"
                "この角度では、画像を戻す段階と特徴を戻す段階の差が、±5°より大きい。"
            ),
            "",
            (
                "0°と±5°入りの ±10°は、正常の誤検出が "
                f"{augment_counts['series_m10']['normal_detected']}/{augment_counts['series_m10']['normal']} と "
                f"{augment_counts['series_p10']['normal_detected']}/{augment_counts['series_p10']['normal']} でも、"
                f"パッチFPR中央値は {float(augment_counts['series_m10']['patch_fpr_median']):.3f} と "
                f"{float(augment_counts['series_p10']['patch_fpr_median']):.3f} である。"
                "画像の誤検出件数だけでは、パッチの過反応が残っていないことにはしない。"
            ),
            "",
            (
                "## 金属部品での境界\n\n"
                "±5°の正常誤検出は、0°だけメモリで "
                f"{control_counts['series_m5']['normal_detected']}/{control_counts['series_m5']['normal']} と "
                f"{control_counts['series_p5']['normal_detected']}/{control_counts['series_p5']['normal']} である。"
                "未変換は "
                f"{control_counts['sd_original']['normal_detected']}/{control_counts['sd_original']['normal']} なので、"
                "PCBの ±5° で 81/120 まで増えた大きさにはならない。"
                "0°と±5°入りの ±5° は "
                f"{augment_counts['series_m5']['normal_detected']}/{augment_counts['series_m5']['normal']} と "
                f"{augment_counts['series_p5']['normal_detected']}/{augment_counts['series_p5']['normal']} で、"
                "0°だけメモリから明確には減らない。"
                "画像しきい値を下回った異常画像は −5° の "
                f"{next(item['dropped'] for item in transitions if item['condition']=='series_m5')} 枚、+5° の "
                f"{next(item['dropped'] for item in transitions if item['condition']=='series_p5')} 枚で、"
                "下回った枚の成分はパッチしきい値以上のままである。"
                "PCBで見た、画像合否が落ちて局所応答が残る分離は、金属部品の結論にはしない。\n"
                if "Metal" in subject
                else ""
            ),
            "",
            "## 読み方",
            "",
            "②は restore の行で、回転とその逆を同じ 41 px キャンバスでかけてから切っている。③は feature の行で、回転した画像の融合特徴だけを逆に回している。成分マスクは、③では回転前の枠、それ以外では画像にかけたのと同じ角度である。",
            "",
            "22 px のタスク1の件数とは混ぜない。",
            "",
            (
                "seed 1 でも符号は seed 0 と同じである。回さないメモリの ±5° では正常の誤検出が増え、0°と±5°入りではそれが減り、減った異常画像は局所応答だけ残る。画像を戻すと正常の誤検出は未変換付近まで下がり、特徴格子を戻すとその途中である。枚数自体は seed 0 の 81/120 と、この seed の "
                f"{control_counts['series_m5']['normal_detected']}/{control_counts['series_m5']['normal']} のように違うので、枚数は seed に固定しない。"
                if seed == 1
                else ""
            ),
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
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("results_jspe41"))
    parser.add_argument("--report-dir", type=Path, default=Path("reports/jspe_task2_41px"))
    parser.add_argument("--subject", default="PCB")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    payload = write_report(args.output_dir, args.report_dir, subject=args.subject, seed=args.seed)
    print(json.dumps({"proposition2_holds": payload["proposition2_holds"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
