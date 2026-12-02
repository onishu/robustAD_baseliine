"""Anomaly decisions split by whether the argmax cell meets the defect.

Saved tables are read as they are. This module does not fit a memory bank and
does not choose a threshold, an angle, or a coreset size.
"""

from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np

from robustad.prepare.regions import component_patch_maximum
from robustad.theme_a.cell_geometry import cell_meets_mask
from robustad.theme_a.decision_locus import (
    IMAGE_WITHOUT_COMPONENT,
    LABELS,
    LOCAL_LOST,
    LOCAL_ONLY,
    NONFINITE,
    OFF_DEFECT,
    ON_DEFECT,
    classify_case,
    component_maximum,
)
from robustad.theme_a.threshold_split import read_table

SENTENCE_OUTSIDE = "PCB では、画像の検出件数の過半は欠陥外の応答で決まっている"
SENTENCE_SOMETIMES = "条件によっては欠陥上の応答で決まっている"
SENTENCE_STOP = "実撮影の既知値が再現しなかったため、ここで止まる。"
FORBIDDEN = ("改善", "同等", "有意", "優れる")

KNOWN_FIELD = {
    "control": {"normal_detected": 80, "normal": 80, "fpr_text": "0.942"},
    "augment": {"normal_detected": 56, "normal": 80, "fpr_text": "0.925"},
}
KNOWN_PADIM_ORIGINAL = {"hits": 0, "detected": 75}

CONDITION_ORDER = (
    "sd_original",
    "series_0",
    "series_m2_5",
    "series_p2_5",
    "series_m5",
    "series_p5",
    "series_m10",
    "series_p10",
    "restore_m2_5",
    "restore_p2_5",
    "restore_m5",
    "restore_p5",
    "restore_m10",
    "restore_p10",
    "feature_m5",
    "feature_p5",
    "feature_m10",
    "feature_p10",
    "rotation_folder",
)

SD_ARMS = (
    {"group": "pcb", "memory": "PCB seed 0 0°だけ", "directory": Path("results_jspe41/control")},
    {"group": "pcb", "memory": "PCB seed 0 0°と±5°入り", "directory": Path("results_jspe41/augment")},
    {"group": "pcb", "memory": "PCB seed 1 0°だけ", "directory": Path("results_jspe41_seed1/control")},
    {"group": "pcb", "memory": "PCB seed 1 0°と±5°入り", "directory": Path("results_jspe41_seed1/augment")},
    {"group": "pcb", "memory": "PCB seed 0 3向き 176947", "directory": Path("results_jspe41_cap3")},
    {"group": "metal", "memory": "金属部品 seed 0 0°だけ", "directory": Path("results_jspe41_metal/control")},
    {"group": "metal", "memory": "金属部品 seed 0 0°と±5°入り", "directory": Path("results_jspe41_metal/augment")},
    {"group": "padim", "memory": "PaDiM canonical", "directory": Path("results_jspe_padim/canonical")},
    {"group": "padim", "memory": "PaDiM mixed", "directory": Path("results_jspe_padim/mixed")},
    {"group": "padim", "memory": "PaDiM aligned", "directory": Path("results_jspe_padim/aligned")},
)
FIELD_ARMS = (
    {"group": "pcb", "memory": "実撮影 0°だけ", "arm": "control", "directory": Path("results_jspe_task13_field/control")},
    {"group": "pcb", "memory": "実撮影 0°と±5°入り", "arm": "augment", "directory": Path("results_jspe_task13_field/augment")},
    {"group": "pcb", "memory": "実撮影 3向き 176947", "arm": "cap3", "directory": Path("results_jspe_task13_field/cap3")},
)


def at_least_half(on_defect: int, detected: int) -> bool:
    """True when the on-defect count is at least half of the detected images."""

    if on_defect < 0 or detected <= 0 or on_defect > detected:
        raise ValueError(f"半分と比べられない枚数です: {on_defect}/{detected}")
    return on_defect * 2 >= detected


def pcb_decision(rows: list[dict[str, object]]) -> dict[str, object]:
    """Fixed rule for PCB PatchCore. Conditions with no detection are left out."""

    eligible = [row for row in rows if row["group"] == "pcb" and int(row["anomaly_detected"]) > 0]
    if not eligible:
        raise ValueError("PCB PatchCore で画像しきい値以上の異常画像がありません。")
    above = [row for row in eligible if at_least_half(int(row["on_defect"]), int(row["anomaly_detected"]))]
    names = [f"{row['memory']}/{row['condition']}" for row in above]
    sentence = SENTENCE_SOMETIMES if names else SENTENCE_OUTSIDE
    return {"sentence": sentence, "above": names, "n_conditions": len(eligible)}


def decision_paragraph(decision: dict[str, object]) -> str:
    if decision["sentence"] == SENTENCE_OUTSIDE:
        return SENTENCE_OUTSIDE
    names = "、".join(str(name) for name in decision["above"])
    return f"{names}では、欠陥上で合否が画像しきい値以上の異常画像の半分以上である。{SENTENCE_SOMETIMES}"


def subject_paragraph(subject: str, rows: list[dict[str, object]]) -> str:
    """Metal and PaDiM stay in their own sentence. The PCB sentence is not reused."""

    eligible = [row for row in rows if int(row["anomaly_detected"]) > 0]
    if not eligible:
        return f"{subject}では、画像しきい値以上の異常画像がない。"
    above = [row for row in eligible if at_least_half(int(row["on_defect"]), int(row["anomaly_detected"]))]
    if not above:
        return f"{subject}では、画像しきい値以上の異常画像のうち欠陥上で合否は、どの条件でも半分未満である。"
    if len(above) == len(eligible):
        return f"{subject}では、画像しきい値以上がある {len(eligible)} 条件のすべてで、欠陥上で合否が半分以上である。"
    names = "、".join(f"{row['memory']}/{row['condition']}" for row in above)
    return f"{subject}では、{names}で欠陥上で合否が半分以上である。残りの条件は半分未満である。"


def known_field_ok(arm: str, summary: dict[str, object]) -> bool:
    expected = KNOWN_FIELD[arm]
    return (
        int(summary["normal_detected"]) == int(expected["normal_detected"])
        and int(summary["normal"]) == int(expected["normal"])
        and str(summary["fpr_text"]) == str(expected["fpr_text"])
    )


def forbidden_words(text: str) -> list[str]:
    return [word for word in FORBIDDEN if word in text]


def condition_sort_key(name: str) -> tuple[int, int | str]:
    if name in CONDITION_ORDER:
        return (0, CONDITION_ORDER.index(name))
    return (1, name)


def argmax_hit(grid: np.ndarray, mask: np.ndarray | None) -> tuple[int, int, str]:
    """Argmax cell and whether that cell meets the mask. An absent mask stays blank."""

    patch = np.asarray(grid)
    flat = int(np.argmax(patch))
    row, col = divmod(flat, int(patch.shape[1]))
    if mask is None:
        return int(row), int(col), ""
    hit = cell_meets_mask(np.asarray(mask, dtype=bool), int(row), int(col), patch.shape)
    return int(row), int(col), "True" if hit else "False"


def component_values(grid: np.ndarray, components: list[dict[str, object]], alone: dict[int, np.ndarray]) -> list[float]:
    """One ``component_patch_maximum`` per original component. Empty components stay NaN."""

    values = []
    for component in components:
        mask = alone.get(int(component["component_id"]))
        if mask is None or int(np.asarray(mask).sum()) == 0:
            values.append(float("nan"))
            continue
        values.append(component_patch_maximum(grid, mask))
    return values


def _is_anomaly(label: str) -> bool:
    return label in {"1", "True"}


def _is_normal(label: str) -> bool:
    return label in {"0", "False"}


def labeled_anomalies(directory: Path) -> list[dict[str, object]]:
    images = read_table(directory / "tables" / "images.csv")
    components = read_table(directory / "tables" / "components.csv")
    grouped: dict[tuple[str, str], list[float]] = {}
    for row in components:
        grouped.setdefault((row["source_id"], row["condition"]), []).append(float(row["statistic_common"]))
    labeled: list[dict[str, object]] = []
    seen: set[tuple[str, str]] = set()
    for row in images:
        if not _is_anomaly(row["label"]):
            continue
        key = (row["source_id"], row["condition"])
        if key in seen:
            raise ValueError(f"異常画像が重複しています: {key}")
        seen.add(key)
        maximum = component_maximum(grouped.get(key, []))
        patch_threshold = float(row["patch_threshold"])
        component_above = None if not np.isfinite(maximum) else bool(maximum >= patch_threshold)
        on_defect = None if row["argmax_on_defect"] == "" else row["argmax_on_defect"] == "True"
        detected = row["detected"] == "True"
        labeled.append(
            {
                "condition": row["condition"],
                "source_id": row["source_id"],
                "label": classify_case(
                    image_detected=detected,
                    argmax_on_defect=on_defect,
                    component_above=component_above,
                ),
                "image_detected": detected,
                "argmax_on_defect": on_defect,
            }
        )
    if not labeled:
        raise ValueError(f"異常画像がありません: {directory}")
    return labeled


def summarize_labels(labeled: list[dict[str, object]]) -> list[dict[str, object]]:
    grouped: dict[str, list[dict[str, object]]] = {}
    for row in labeled:
        grouped.setdefault(str(row["condition"]), []).append(row)
    found = []
    for condition in sorted(grouped, key=condition_sort_key):
        group = grouped[condition]
        labels = Counter(str(row["label"]) for row in group)
        detected = sum(1 for row in group if row["image_detected"])
        on_defect = int(labels[ON_DEFECT])
        off_defect = int(labels[OFF_DEFECT])
        without = int(labels[IMAGE_WITHOUT_COMPONENT])
        if on_defect + off_defect + without != detected:
            raise RuntimeError(f"{condition} の画像しきい値以上が四分類と一致しません。")
        if sum(labels.values()) != len(group):
            raise RuntimeError(f"{condition} の四分類が異常画像数と一致しません。")
        argmax_hits = sum(1 for row in group if row["image_detected"] and row["argmax_on_defect"] is True)
        found.append(
            {
                "condition": condition,
                "anomaly": len(group),
                "anomaly_detected": detected,
                "on_defect": on_defect,
                "off_defect": off_defect,
                "without_component": without,
                "local_only": int(labels[LOCAL_ONLY]),
                "local_lost": int(labels[LOCAL_LOST]),
                "nonfinite": int(labels[NONFINITE]),
                "argmax_hits": argmax_hits,
            }
        )
    return found


def field_normal_summary(directory: Path) -> dict[str, object]:
    images = read_table(directory / "tables" / "images.csv")
    fpr_rows = read_table(directory / "tables" / "image_patch_fpr.csv")
    normals = [row for row in images if _is_normal(row["label"])]
    if not normals:
        raise ValueError(f"正常画像がありません: {directory}")
    values = np.asarray([float(row["fpr_full"]) for row in fpr_rows], dtype=np.float64)
    if values.size != len(normals):
        raise ValueError(f"パッチFPRの行数が正常画像数と違います: {values.size} / {len(normals)}")
    median = float(np.median(values))
    return {
        "normal_detected": sum(row["detected"] == "True" for row in normals),
        "normal": len(normals),
        "fpr_text": f"{median:.3f}",
        "fpr_median": median,
        "fpr_p10": float(np.quantile(values, 0.1, method="linear")),
        "fpr_p90": float(np.quantile(values, 0.9, method="linear")),
    }


def padim_original_hits(directory: Path) -> dict[str, int]:
    images = read_table(directory / "tables" / "images.csv")
    detected = [
        row
        for row in images
        if row["condition"] == "sd_original" and _is_anomaly(row["label"]) and row["detected"] == "True"
    ]
    hits = sum(row["argmax_on_defect"] == "True" for row in detected)
    return {"hits": hits, "detected": len(detected)}


def _with_identity(spec: dict[str, object], rows: list[dict[str, object]]) -> list[dict[str, object]]:
    found = []
    for row in rows:
        item = dict(row)
        item["group"] = spec["group"]
        item["memory"] = spec["memory"]
        found.append(item)
    return found


def collect(root: Path | None = None) -> dict[str, object]:
    """Read every saved arm. ``root`` prefixes the repository-relative directories."""

    base = Path(".") if root is None else root
    arms = []
    for spec in (*SD_ARMS, *FIELD_ARMS):
        directory = base / spec["directory"]
        counted = _with_identity(spec, summarize_labels(labeled_anomalies(directory)))
        arms.extend(counted)
    field = []
    for spec in FIELD_ARMS:
        summary = field_normal_summary(base / spec["directory"])
        summary["arm"] = spec["arm"]
        summary["memory"] = spec["memory"]
        summary["matches_known"] = known_field_ok(str(spec["arm"]), summary) if spec["arm"] in KNOWN_FIELD else None
        field.append(summary)
    padim = padim_original_hits(base / Path("results_jspe_padim/canonical"))
    return {"arms": arms, "field": field, "padim_original": padim}


def _ratio(numerator: int, denominator: int) -> str:
    return f"{numerator}/{denominator}"


def _table(rows: list[dict[str, object]]) -> list[str]:
    lines = [
        "| メモリ | 条件 | 異常 | 画像しきい値以上 | 欠陥上で合否 | 欠陥外が合否を押す | 欠陥応答なしで合否 | 局所応答だけ残る | 局所応答も落ちる | 成分最大が非有限 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        detected = int(row["anomaly_detected"])
        below = int(row["anomaly"]) - detected
        on_text = "—" if detected == 0 else _ratio(int(row["on_defect"]), detected)
        off_text = "—" if detected == 0 else _ratio(int(row["off_defect"]), detected)
        without_text = "—" if detected == 0 else _ratio(int(row["without_component"]), detected)
        local_only = "—" if below == 0 else _ratio(int(row["local_only"]), below)
        local_lost = "—" if below == 0 else _ratio(int(row["local_lost"]), below)
        nonfinite = "—" if below == 0 else _ratio(int(row["nonfinite"]), below)
        lines.append(
            "| {memory} | {condition} | {anomaly} | {detected} | {on} | {off} | {without} | {local_only} | {local_lost} | {nonfinite} |".format(
                memory=row["memory"],
                condition=row["condition"],
                anomaly=row["anomaly"],
                detected=_ratio(detected, int(row["anomaly"])),
                on=on_text,
                off=off_text,
                without=without_text,
                local_only=local_only,
                local_lost=local_lost,
                nonfinite=nonfinite,
            )
        )
    return lines


def render_report(payload: dict[str, object]) -> str:
    arms = list(payload["arms"])
    field = list(payload["field"])
    failures = [str(item) for item in payload["known_failures"]]
    if failures:
        judgment = SENTENCE_STOP + "".join(failures)
    else:
        judgment = str(payload["decision_paragraph"])
    excluded = [row for row in arms if row["group"] == "pcb" and int(row["anomaly_detected"]) == 0]
    lines = [
        "# タスク13 欠陥上で当たった枚数",
        "",
        "状態: fit はしていない。PCB の seed 0 と seed 1、金属部品、保存パッチ数 176,947、PaDiM の canonical、mixed、aligned は、保存済みの SD 表を読んだ。実撮影 Rotation 140 枚は、0°だけ、0°と±5°入り、3向き 176,947 の保存済みバンクで採点し直した。しきい値は各バンクの thresholds.json のままである。マスクは 512 へ最近傍で縮小し、回転していない。テスト結果から、しきい値、角度、余白、保存パッチ数は選んでいない。",
        "",
        "## 判定",
        "",
        judgment,
        "",
    ]
    if not failures:
        lines.extend([str(payload["metal_paragraph"]), "", str(payload["padim_paragraph"]), ""])
    if excluded:
        names = "、".join(f"{row['memory']}/{row['condition']}" for row in excluded)
        lines.extend([f"画像しきい値以上が 0 枚の条件は、半分との比較から外した。{names}。", ""])
    lines.extend(
        [
            "## 既知値",
            "",
            "正常は画像しきい値以上が少ない方が、過反応が小さい。パッチFPR中央値も小さい方が、正常パッチの過反応が小さい。照合する既知値は、0°だけが正常 80/80 と 0.942、0°と±5°入りが正常 56/80 と 0.925 である。",
            "",
            "| メモリ | 正常 | パッチFPR中央値 | 既知値との一致 |",
            "|---|---:|---:|---|",
        ]
    )
    for row in field:
        if row["matches_known"] is None:
            match = "既知値なし"
        else:
            match = "一致" if row["matches_known"] else "不一致"
        lines.append(
            f"| {row['memory']} | {row['normal_detected']}/{row['normal']} | {row['fpr_text']} | {match} |"
        )
    padim = payload["padim_original"]
    lines.extend(
        [
            "",
            (
                "PaDiM canonical の未変換では、保存済みの表で最大セルが欠陥に重なる枚は"
                f" {padim['hits']}/{padim['detected']} である。"
            ),
            "",
            "## 枚数",
            "",
            "異常画像では、画像しきい値以上が多い方が検出としては望ましい。そのうち欠陥上で合否が多い方が、画像の合否が欠陥上の応答で決まっている。欠陥外が合否を押すが多い方は、画像の合否が欠陥の外の応答で決まっている。",
            "",
            "欠陥上で合否は、画像しきい値以上、欠陥成分の最大がパッチしきい値以上、最大セルが欠陥に重なる、の三つが同時に成り立つ枚である。欠陥外が合否を押すは、画像しきい値以上かつ成分の最大がパッチしきい値以上で、最大セルが欠陥に重ならない枚である。欠陥応答なしで合否は、画像しきい値以上で成分の最大がパッチしきい値未満の枚である。局所応答の2列は、画像しきい値未満の枚を分母にする。",
            "",
        ]
    )
    sections = (
        ("PCB の保存済み SD", [row for row in arms if row["group"] == "pcb" and not str(row["memory"]).startswith("実撮影")]),
        ("実撮影 Rotation", [row for row in arms if str(row["memory"]).startswith("実撮影")]),
        ("金属部品", [row for row in arms if row["group"] == "metal"]),
        ("PaDiM", [row for row in arms if row["group"] == "padim"]),
    )
    for title, rows in sections:
        if not rows:
            continue
        lines.extend([f"### {title}", ""])
        lines.extend(_table(rows))
        lines.append("")
    lines.extend(
        [
            "## 読み方",
            "",
            "四分類は decision_locus.classify_case のままである。枚数は画像単位で、パッチやセルを独立な標本にはしていない。SD の角度は保存済みの表の条件名で、実撮影のファイル名にある ±5% は角度にしていない。22 px の件数はこの表に入れていない。",
            "",
            "0°と±5°入りと 3向き 176,947 の保存済み表は SERIES の8条件である。restore と feature は 0°だけの表にある。PaDiM の表は、未変換、±5°、画像を戻す ±5° の5条件である。",
            "",
        ]
    )
    text = "\n".join(lines)
    found = forbidden_words(text)
    if found:
        raise RuntimeError(f"使わない語が入っています: {found}")
    if "見ていない" in text:
        raise RuntimeError("PaDiM について、欠陥を見ていないという文が入っています。")
    return text


def _counts_csv(path: Path, rows: list[dict[str, object]]) -> None:
    fieldnames = [
        "group",
        "memory",
        "condition",
        "anomaly",
        "anomaly_detected",
        "on_defect",
        "off_defect",
        "without_component",
        "local_only",
        "local_lost",
        "nonfinite",
        "argmax_hits",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def write_report(report_dir: Path, root: Path | None = None) -> dict[str, object]:
    payload = collect(root)
    padim = payload["padim_original"]
    if padim != KNOWN_PADIM_ORIGINAL:
        raise RuntimeError(
            "PaDiM canonical の未変換が 0/75 ではありません: "
            f"{padim['hits']}/{padim['detected']}"
        )
    arms = list(payload["arms"])
    decision = pcb_decision(arms)
    metal = [row for row in arms if row["group"] == "metal"]
    padim_rows = [row for row in arms if row["group"] == "padim"]
    failures = []
    for row in payload["field"]:
        if row["arm"] not in KNOWN_FIELD:
            continue
        if not row["matches_known"]:
            expected = KNOWN_FIELD[str(row["arm"])]
            failures.append(
                f"{row['memory']} は正常 {row['normal_detected']}/{row['normal']}、パッチFPR中央値 {row['fpr_text']} で、"
                f"既知値 {expected['normal_detected']}/{expected['normal']}、{expected['fpr_text']} と違った。"
            )
    rendered = {
        **payload,
        "decision": decision,
        "decision_paragraph": decision_paragraph(decision),
        "metal_paragraph": subject_paragraph("金属部品", metal),
        "padim_paragraph": subject_paragraph("PaDiM", padim_rows),
        "known_failures": failures,
        "known_ok": not failures,
    }
    text = render_report(rendered)
    report_dir.mkdir(parents=True, exist_ok=True)
    (report_dir / "REPORT.md").write_text(text, encoding="utf-8")
    _counts_csv(report_dir / "counts.csv", arms)
    summary = {
        "known_ok": rendered["known_ok"],
        "known_failures": failures,
        "decision": decision,
        "decision_paragraph": rendered["decision_paragraph"],
        "metal_paragraph": rendered["metal_paragraph"],
        "padim_paragraph": rendered["padim_paragraph"],
        "field": payload["field"],
        "padim_original": padim,
        "n_rows": len(arms),
    }
    (report_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    if failures:
        raise RuntimeError(SENTENCE_STOP + "".join(failures))
    return summary


def main() -> None:
    summary = write_report(Path("reports/jspe_task13_locus_all"))
    print(summary["decision_paragraph"])


if __name__ == "__main__":
    main()
