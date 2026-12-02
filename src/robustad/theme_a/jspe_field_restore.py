"""Decide whether undoing the estimated in-plane angle removes the field over-reaction.

The cutoffs 0.5 and 0.2 were fixed before the corrected scores were read.
They describe the sentence. They are not an improvement margin.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from robustad.theme_a.jspe_locus_all import field_normal_summary, forbidden_words
from robustad.theme_a.threshold_split import read_table

SENTENCE_REMAINS = "実撮影 Rotation の過反応は、面内回転を戻しても残り、面内回転だけでは説明できない"
SENTENCE_ANGLE = "実撮影 Rotation の過反応の大部分は、面内回転の角度で説明できる"
ANGLE_LIMIT = 45.0
THEME_B_NOTE = (
    "参考: テーマBでは、推定角の逆向きを SD の未変換 0° に当てると、正常パッチ誤検出率は 0.064 から 0.114 だった"
    "（B_MINIMAL_RESULT.md）。この表の 41 px の数字とは混ぜない。"
)


def plan_correction(failed: str, estimated: str) -> dict[str, object]:
    """Inverse angle for one field row. Failures and angles beyond 45° stay uncorrected."""

    if failed == "True" or estimated == "":
        return {"apply": False, "degrees": None, "status": "failed"}
    angle = float(estimated)
    if abs(angle) > ANGLE_LIMIT:
        return {"apply": False, "degrees": None, "status": "over_limit"}
    return {"apply": True, "degrees": -angle, "status": "corrected"}


def restore_decision(median: float) -> str:
    """Control memory, corrected scores, all 140 images. The median is not rounded first."""

    if median >= 0.5:
        return SENTENCE_REMAINS
    if median <= 0.2:
        return SENTENCE_ANGLE
    return "undecided"


def decision_paragraph(median: float) -> str:
    sentence = restore_decision(median)
    if sentence == "undecided":
        return (
            f"0°だけの補正あり、140枚全体の正常パッチ誤検出率の中央値は {median:.6f} である。"
            "0.2 と 0.5 の間なので、未判定とする。"
        )
    return sentence


def component_counts(directory: Path) -> tuple[int, int]:
    rows = read_table(directory / "tables" / "components.csv")
    above = sum(row["detected"] == "True" for row in rows)
    return above, len(rows)


def _label_counts(directory: Path, status: str | None = None) -> dict[str, int]:
    images = read_table(directory / "tables" / "images.csv")
    if status is not None:
        images = [row for row in images if row["correction_status"] == status]
    normal = [row for row in images if row["label"] in {"0", "False"}]
    anomaly = [row for row in images if row["label"] in {"1", "True"}]
    return {
        "normal_detected": sum(row["detected"] == "True" for row in normal),
        "normal": len(normal),
        "anomaly_detected": sum(row["detected"] == "True" for row in anomaly),
        "anomaly": len(anomaly),
    }


def _fpr_band(directory: Path, status: str | None = None) -> dict[str, float]:
    images = read_table(directory / "tables" / "images.csv")
    allowed = {row["source_id"] for row in images if row["label"] in {"0", "False"}}
    if status is not None:
        allowed = {row["source_id"] for row in images if row["label"] in {"0", "False"} and row["correction_status"] == status}
    values = np.asarray(
        [float(row["fpr_full"]) for row in read_table(directory / "tables" / "image_patch_fpr.csv") if row["source_id"] in allowed],
        dtype=np.float64,
    )
    if values.size == 0:
        return {"n": 0, "median": float("nan"), "p10": float("nan"), "p90": float("nan"), "text": "—"}
    median = float(np.median(values))
    return {
        "n": int(values.size),
        "median": median,
        "p10": float(np.quantile(values, 0.1, method="linear")),
        "p90": float(np.quantile(values, 0.9, method="linear")),
        "text": f"{median:.3f}",
    }


def arm_summary(directory: Path) -> dict[str, object]:
    counts = _label_counts(directory)
    band = _fpr_band(directory)
    above, total = component_counts(directory)
    return {**counts, **band, "components_above": above, "components": total}


def _fmt_band(band: dict[str, float]) -> str:
    if int(band["n"]) == 0:
        return "—"
    return f"{band['text']}（{band['p10']:.3f}–{band['p90']:.3f}）"


def render_report(payload: dict[str, object]) -> str:
    lines = [
        "# タスク14 実撮影 Rotation を推定角で戻す",
        "",
        "状態: fit はしていない。推定角は results_jspe_task11_angle/estimates.csv の field 行をそのまま使った。補正は 512 に縮小した画像へ、推定角の逆向きを、余白 106 px でかけた。推定に失敗した画像と、絶対値が 45° を超える画像は未補正の 512 のまま採点し、失敗として数えた。成功例だけを母数にしていない。しきい値は各バンクの既存値で、取り直していない。",
        "",
        "## 判定",
        "",
        str(payload["decision_paragraph"]),
        "",
        "3向きのメモリは、この判定文には使っていない。",
        "",
        "## 枚数",
        "",
        "正常は画像しきい値以上が少ない方が、過反応が小さい。正常パッチ誤検出率の中央値も小さい方が、正常パッチの過反応が小さい。異常は画像しきい値以上が多い方が、見逃しが少ない。成分の件数は、成分の最大がパッチしきい値以上の数である。成分検出の件数を、欠陥が保たれた証拠にはしない。",
        "",
        "| メモリ | 採点 | 正常 | 異常 | 正常パッチFPR中央値（10–90%） | 成分 |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for row in payload["rows"]:
        lines.append(
            f"| {row['memory']} | {row['scoring']} | {row['normal_detected']}/{row['normal']} | "
            f"{row['anomaly_detected']}/{row['anomaly']} | {_fmt_band(row)} | "
            f"{row['components_above']}/{row['components']} |"
        )
    lines.extend(
        [
            "",
            THEME_B_NOTE,
            "",
            "## 成功と失敗",
            "",
            "成功は補正をかけた画像、失敗は未補正のまま採点した画像である。正常パッチFPRは、その区分の正常画像だけの中央値である。",
            "",
            "| メモリ | 区分 | 正常 | 異常 | 正常パッチFPR中央値 |",
            "|---|---|---:|---:|---:|",
        ]
    )
    for row in payload["splits"]:
        fpr = "—" if int(row["n"]) == 0 else row["text"]
        lines.append(
            f"| {row['memory']} | {row['status']} | {row['normal_detected']}/{row['normal']} | "
            f"{row['anomaly_detected']}/{row['anomaly']} | {fpr} |"
        )
    lines.extend(
        [
            "",
            "## 読み方",
            "",
            "判定に使った中央値は、0°だけのメモリで、補正後の採点を 140 枚全体でまとめた正常パッチ誤検出率である。0.5 以上と 0.2 以下は、結果を見る前に固定した記述上の区切りである。ファイル名の ±5% は角度にしていない。パッチは画像の独立な標本にしていない。",
            "",
        ]
    )
    text = "\n".join(lines)
    found = forbidden_words(text)
    if found:
        raise RuntimeError(f"使わない語が入っています: {found}")
    return text


def _unchanged_row(memory: str, directory: Path) -> dict[str, object]:
    summary = field_normal_summary(directory)
    counts_images = read_table(directory / "tables" / "images.csv")
    anomaly = [row for row in counts_images if row["label"] in {"1", "True"}]
    above, total = component_counts(directory)
    return {
        "memory": memory,
        "scoring": "補正なし",
        "normal_detected": summary["normal_detected"],
        "normal": summary["normal"],
        "anomaly_detected": sum(row["detected"] == "True" for row in anomaly),
        "anomaly": len(anomaly),
        "n": summary["normal"],
        "median": summary["fpr_median"],
        "p10": summary["fpr_p10"],
        "p90": summary["fpr_p90"],
        "text": summary["fpr_text"],
        "components_above": above,
        "components": total,
    }


def _corrected_row(memory: str, directory: Path) -> dict[str, object]:
    summary = arm_summary(directory)
    return {"memory": memory, "scoring": "補正あり", **summary}


def write_report(
    report_dir: Path,
    corrected_root: Path,
    unchanged_root: Path,
) -> dict[str, object]:
    memories = (
        ("0°だけ", "control"),
        ("0°と±5°入り", "augment"),
        ("3向き 176947", "cap3"),
    )
    rows = []
    splits = []
    for memory, arm in memories:
        rows.append(_unchanged_row(memory, unchanged_root / arm))
        rows.append(_corrected_row(memory, corrected_root / arm))
        for status, title in (("corrected", "補正した"), ("failed", "推定失敗"), ("over_limit", "45°超")):
            counts = _label_counts(corrected_root / arm, status)
            if counts["normal"] + counts["anomaly"] == 0:
                continue
            band = _fpr_band(corrected_root / arm, status)
            splits.append({"memory": memory, "status": title, **counts, **band})
    control = next(row for row in rows if row["memory"] == "0°だけ" and row["scoring"] == "補正あり")
    median = float(control["median"])
    paragraph = decision_paragraph(median)
    payload = {
        "rows": rows,
        "splits": splits,
        "decision": restore_decision(median),
        "decision_paragraph": paragraph,
        "control_median": median,
    }
    text = render_report(payload)
    report_dir.mkdir(parents=True, exist_ok=True)
    (report_dir / "REPORT.md").write_text(text, encoding="utf-8")
    (report_dir / "summary.json").write_text(
        json.dumps(
            {
                "decision": payload["decision"],
                "decision_paragraph": paragraph,
                "control_median": median,
                "rows": rows,
                "splits": splits,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    return payload


def main() -> None:
    payload = write_report(
        Path("reports/jspe_task14_field_restore"),
        Path("results_jspe_task14_field_restore"),
        Path("results_jspe_task13_field"),
    )
    print(payload["decision_paragraph"])


if __name__ == "__main__":
    main()
