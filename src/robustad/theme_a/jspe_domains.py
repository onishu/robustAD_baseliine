"""Task 20: every real shooting condition at the fixed calibrated threshold.

RobustAD (Pemula et al., CVPRW 2025) reports image AUROC for these folders.
Operating-point reports under illumination shift already exist (engrXiv 8794,
IEEE Access 2026 on MVTec AD 2), so the counts alone are not the difference.
What this adds is whether each detection was decided on the defect or off it,
per real condition, and what the rotation-augmented memories do there.

The rules below were fixed before the tables were read.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from robustad.catalog import SUBSETS
from robustad.metrics import safe_auroc
from robustad.theme_a.jspe_locus_all import (
    at_least_half,
    field_normal_summary,
    forbidden_words,
    labeled_anomalies,
    summarize_labels,
)
from robustad.theme_a.jspe_ranking import relation
from robustad.theme_a.threshold_split import read_table

OUTPUT = Path("results_jspe_task20_domains")
OVERREACTION_RISE = 0.5
ARMS = {"pcb": ("control", "augment", "cap3"), "metal_parts": ("control", "augment")}
ARM_TITLE = {"control": "0°のみ", "augment": "±5°追加", "cap3": "±5°追加・保存3倍"}
DATASET_TITLE = {"pcb": "PCB", "metal_parts": "Metal Parts"}
REFERENCE = {
    ("pcb", "control"): (Path("results_jspe41/control"), "sd_original"),
    ("pcb", "augment"): (Path("results_jspe41/augment"), "sd_original"),
    ("pcb", "cap3"): (Path("results_jspe41_cap3"), "sd_original"),
    ("metal_parts", "control"): (Path("results_jspe41_metal/control"), "sd_original"),
    ("metal_parts", "augment"): (Path("results_jspe41_metal/augment"), "sd_original"),
}
FIELD_REFERENCE = {
    "control": Path("results_jspe_task13_field/control"),
    "augment": Path("results_jspe_task13_field/augment"),
    "cap3": Path("results_jspe_task13_field/cap3"),
}
SCORE_TOLERANCE = 1e-3


def correction_effect(normal_delta: int, anomaly_delta: int) -> str:
    """How a rotation-augmented memory moves counts against 0°-only on one condition."""

    if normal_delta < 0 and anomaly_delta < 0:
        return "誤報が減り、見逃しが増える"
    if normal_delta < 0:
        return "誤報が減り、検出は減らない"
    if anomaly_delta < 0:
        return "誤報は減らず、見逃しが増える"
    return "誤報は減らず、検出も減らない"


def overreacts(rate: float, source_rate: float) -> bool:
    return rate - source_rate >= OVERREACTION_RISE


def decided_off_defect(on_defect: int, detected: int) -> bool | None:
    if detected == 0:
        return None
    return not at_least_half(on_defect, detected)


def score_gap(directory: Path, reference: Path, ref_condition: str, condition: str) -> tuple[float, int, int]:
    """Largest score difference and detection flips against an earlier run of the same images."""

    mine = {
        (row["source_id"], row["label"]): row
        for row in read_table(directory / "tables" / "images.csv")
        if row["condition"] == condition
    }
    theirs = {
        (row["source_id"], row["label"]): row
        for row in read_table(reference / "tables" / "images.csv")
        if row["condition"] == ref_condition
    }
    keys = sorted(set(mine) & set(theirs))
    if not keys:
        raise RuntimeError(f"照合できる画像がありません: {reference} {ref_condition}")
    gap = max(abs(float(mine[key]["reproduction_score"]) - float(theirs[key]["reproduction_score"])) for key in keys)
    flips = sum(mine[key]["detected"] != theirs[key]["detected"] for key in keys)
    return gap, len(keys), flips


def condition_rows(directory: Path) -> dict[str, dict[str, object]]:
    images = read_table(directory / "tables" / "images.csv")
    fpr = read_table(directory / "tables" / "image_patch_fpr.csv")
    labels = {row["condition"]: row for row in summarize_labels(labeled_anomalies(directory))}
    rows: dict[str, dict[str, object]] = {}
    for condition in dict.fromkeys(row["condition"] for row in images):
        group = [row for row in images if row["condition"] == condition]
        normals = [row for row in group if row["label"] == "0"]
        anomalies = [row for row in group if row["label"] == "1"]
        rates = np.asarray([float(row["fpr_full"]) for row in fpr if row["condition"] == condition])
        if rates.size != len(normals):
            raise RuntimeError(f"{directory} {condition} のパッチ誤検出率の行数が違います。")
        y = np.asarray([0] * len(normals) + [1] * len(anomalies))
        s = np.asarray([float(row["reproduction_score"]) for row in normals + anomalies])
        label = labels[condition]
        rows[condition] = {
            "condition": condition,
            "normal": len(normals),
            "normal_detected": sum(row["detected"] == "True" for row in normals),
            "anomaly": len(anomalies),
            "anomaly_detected": int(label["anomaly_detected"]),
            "on_defect": int(label["on_defect"]),
            "off_defect": int(label["off_defect"]),
            "without_component": int(label["without_component"]),
            "local_only": int(label["local_only"]),
            "local_lost": int(label["local_lost"]),
            "nonfinite": int(label["nonfinite"]),
            "patch_fpr_median": float(np.median(rates)),
            "auroc": safe_auroc(y, s),
        }
    return rows


def collect(output: Path = OUTPUT) -> dict[str, object]:
    payload: dict[str, object] = {"datasets": {}, "checks": []}
    for dataset, arms in ARMS.items():
        conditions = [domain.name for domain in SUBSETS[dataset].domains]
        by_arm = {arm: condition_rows(output / dataset / arm) for arm in arms}
        for arm in arms:
            if list(by_arm[arm]) != conditions:
                raise RuntimeError(f"{dataset} {arm} の条件が catalog と違います: {list(by_arm[arm])}")
            reference, ref_condition = REFERENCE[(dataset, arm)]
            gap, n, flips = score_gap(output / dataset / arm, reference, ref_condition, "SD")
            payload["checks"].append(
                {"dataset": dataset, "arm": arm, "against": str(reference), "condition": "SD", "gap": gap, "n": n, "flips": flips}
            )
            if dataset == "pcb":
                gap, n, flips = score_gap(output / dataset / arm, FIELD_REFERENCE[arm], "rotation_folder", "Rotation")
                payload["checks"].append(
                    {"dataset": dataset, "arm": arm, "against": str(FIELD_REFERENCE[arm]), "condition": "Rotation", "gap": gap, "n": n, "flips": flips}
                )
        table = []
        for arm in arms:
            source = by_arm[arm]["SD"]
            source_rate = source["normal_detected"] / source["normal"]
            for condition in conditions:
                row = dict(by_arm[arm][condition])
                rate = row["normal_detected"] / row["normal"]
                row["arm"] = arm
                row["overreacts"] = condition != "SD" and overreacts(rate, source_rate)
                row["off_defect_majority"] = decided_off_defect(row["on_defect"], row["anomaly_detected"])
                if condition == "SD":
                    row["normal_vs_sd"] = row["anomaly_vs_sd"] = ""
                else:
                    auroc_delta = row["auroc"] - source["auroc"]
                    normal_delta = row["normal_detected"] * source["normal"] - source["normal_detected"] * row["normal"]
                    anomaly_delta = row["anomaly_detected"] * source["anomaly"] - source["anomaly_detected"] * row["anomaly"]
                    row["normal_vs_sd"] = relation(int(np.sign(normal_delta)), auroc_delta, lower_count_is_better=True)
                    row["anomaly_vs_sd"] = relation(int(np.sign(anomaly_delta)), auroc_delta, lower_count_is_better=False)
                if arm != "control":
                    base = by_arm["control"][condition]
                    row["effect"] = correction_effect(
                        row["normal_detected"] - base["normal_detected"],
                        row["anomaly_detected"] - base["anomaly_detected"],
                    )
                    row["auroc_vs_control"] = row["auroc"] - base["auroc"]
                else:
                    row["effect"] = ""
                    row["auroc_vs_control"] = float("nan")
                table.append(row)
        payload["datasets"][dataset] = table
    return payload


RELATION_TEXT = {
    "still": "件数もAUROCも動かない",
    "hides": "件数は動くがAUROCは0.01未満",
    "ranking_only": "AUROCだけ動く",
    "agrees": "同じ向き",
    "opposes": "逆向き",
    "": "",
}


def _frac(a: int, b: int) -> str:
    return f"{a}/{b}"


def _finding(dataset: str, rows: list[dict[str, object]]) -> list[str]:
    lines: list[str] = []
    control = [row for row in rows if row["arm"] == "control"]
    over = [row for row in control if row["overreacts"]]
    if over:
        names = "、".join(str(row["condition"]) for row in over)
        lines.append(f"- 0°のみのメモリで、正常の誤報率が SD より 0.5 以上上がる条件は {len(over)}/{len(control) - 1} 条件({names})。")
    else:
        lines.append(f"- 0°のみのメモリで、正常の誤報率が SD より 0.5 以上上がる条件はない(0/{len(control) - 1})。")
    off = [row for row in over if row["off_defect_majority"]]
    if over:
        if off:
            names = "、".join(str(row["condition"]) for row in off)
            lines.append(f"- そのうち、異常の検出件数の過半が欠陥外の応答で決まる条件は {len(off)}/{len(over)}({names})。")
        else:
            lines.append(f"- そのうち、異常の検出件数の過半が欠陥外の応答で決まる条件はない(0/{len(over)})。")
    hidden = [row for row in control if row["condition"] != "SD" and "hides" in (row["normal_vs_sd"], row["anomaly_vs_sd"])]
    if hidden:
        names = "、".join(str(row["condition"]) for row in hidden)
        lines.append(f"- SD からの件数の変化が AUROC の 0.01 未満に隠れる条件: {names}。")
    else:
        lines.append("- SD からの件数の変化が AUROC の 0.01 未満に隠れる条件はない。")
    for arm in [arm for arm in ARMS[dataset] if arm != "control"]:
        mine = [row for row in rows if row["arm"] == arm and row["condition"] != "SD"]
        trade = [row for row in mine if row["effect"] == "誤報が減り、見逃しが増える"]
        both = [row for row in mine if row["effect"] == "誤報が減り、検出は減らない"]
        lines.append(
            f"- {ARM_TITLE[arm]}のメモリは、SD 以外の {len(mine)} 条件のうち、"
            f"誤報が減って見逃しが増える条件が {len(trade)}、誤報が減って検出が減らない条件が {len(both)}。"
        )
    return lines


def render(payload: dict[str, object]) -> str:
    lines = [
        "# タスク20 実撮影の全条件を校正しきい値で数える",
        "",
        "## 何を確かめたか",
        "",
        "実撮影の各条件(RobustAD の test フォルダ)で、未変換の較正画像 36 枚で決めたしきい値を固定したまま、"
        "正常の誤報と異常の見逃しを数えた。異常の検出は、欠陥上の応答で決まったか、欠陥外の応答で決まったかに分けた。"
        "メモリは既存のものだけを使い、fit もしきい値の選び直しもしていない。",
        "",
        "## 先行研究との関係",
        "",
        "- RobustAD(Pemula ら 2025)は同じフォルダを画像 AUROC と ARD で報告している。",
        "- 照明変化の下で固定しきい値の誤報が増えることは、engrXiv 8794(MVTec AD、模擬照明)や "
        "IEEE Access 2026(MVTec AD 2、判定の反転率)が既に報告している。件数を出すこと自体は差ではない。",
        "- 本表の差は、実撮影の条件ごとに、検出が欠陥上で決まったか欠陥外で決まったかを分けたこと、"
        "そして回転を入れたメモリが各条件で誤報と見逃しをどう入れ替えるかを数えたことに限る。",
        "",
        "## 事前に決めた判定",
        "",
        f"- 正常の誤報率が同じメモリの SD より {OVERREACTION_RISE} 以上上がる条件を「過反応条件」とする。",
        "- 異常の検出件数のうち欠陥上で決まった件数が半分未満なら「欠陥外が過半」とする。",
        "- SD からの件数の変化と AUROC の変化の関係は、課題18と同じ 0.01 の幅で分ける。",
        "",
        "## 既存の結果との照合",
        "",
        "同じ画像を以前の実行と比べたときの、画像スコアの最大差と、しきい値の判定が入れ替わった枚数。"
        "SD の以前の実行は 41 px の反射パディングと中央切り出しを通しているので、縮小だけの今回とは数値が少しずれる。",
        "",
        "| データ | メモリ | 条件 | 照合先 | 枚数 | 最大差 | 判定が入れ替わった枚数 |",
        "|---|---|---|---|---|---|---|",
    ]
    for check in payload["checks"]:
        lines.append(
            f"| {DATASET_TITLE[check['dataset']]} | {ARM_TITLE[check['arm']]} | {check['condition']} | "
            f"{check['against']} | {check['n']} | {check['gap']:.4f} | {check['flips']}/{check['n']} |"
        )
    for dataset, rows in payload["datasets"].items():
        lines += [
            "",
            f"## {DATASET_TITLE[dataset]}",
            "",
            "望ましい向き: 正常の誤報は少ないほど、異常の検出は多いほど、欠陥上は多いほど望ましい。",
            "",
            "| メモリ | 条件 | 正常の誤報 | 異常の検出 | 欠陥上 | 欠陥外 | 欠陥応答なし | 局所だけ残る | 局所も落ちる | 正常パッチ誤検出率(中央値) | AUROC | 過反応 | 欠陥外が過半 | 誤報とAUROC | 検出とAUROC | 0°のみとの比較 |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
        ]
        for row in rows:
            off = {None: "—", True: "はい", False: "いいえ"}[row["off_defect_majority"]]
            lines.append(
                f"| {ARM_TITLE[row['arm']]} | {row['condition']} | {_frac(row['normal_detected'], row['normal'])} | "
                f"{_frac(row['anomaly_detected'], row['anomaly'])} | {row['on_defect']} | {row['off_defect']} | "
                f"{row['without_component']} | {row['local_only']} | {row['local_lost']} | {row['patch_fpr_median']:.3f} | "
                f"{row['auroc']:.3f} | {'はい' if row['overreacts'] else 'いいえ'} | {off} | "
                f"{RELATION_TEXT[row['normal_vs_sd']]} | {RELATION_TEXT[row['anomaly_vs_sd']]} | {row['effect']} |"
            )
        lines += ["", "### 判定", ""] + _finding(dataset, rows)
    lines += [
        "",
        "## 注意",
        "",
        "- 欠陥上・欠陥外は画像スコア最大のセルがマスクに触れるかで分けた。パッチやセルは独立な画像標本ではない。",
        "- 実撮影の条件は回転以外の要因も同時に変わっている。条件名は RobustAD のフォルダ名であり、要因を一つに絞ったものではない。",
        "- ここでの採点は 512 への縮小だけで、41 px の反射パディングは使っていない。22 px の数値とは混ぜない。",
    ]
    text = "\n".join(lines) + "\n"
    bad = forbidden_words(text)
    if bad:
        raise RuntimeError(f"禁止語があります: {bad}")
    return text


def write_report(report_dir: Path, output: Path = OUTPUT) -> dict[str, object]:
    payload = collect(output)
    report_dir.mkdir(parents=True, exist_ok=True)
    (report_dir / "REPORT.md").write_text(render(payload), encoding="utf-8")
    (report_dir / "summary.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=float), encoding="utf-8")
    return payload


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report-dir", type=Path, default=Path("reports/jspe_task20_domains"))
    args = parser.parse_args()
    payload = write_report(args.report_dir)
    for dataset, rows in payload["datasets"].items():
        print(dataset)
        print("\n".join(_finding(dataset, rows)))


if __name__ == "__main__":
    main()
