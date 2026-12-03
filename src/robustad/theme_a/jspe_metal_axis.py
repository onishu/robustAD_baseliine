"""Task 24: does the axis hold on Metal Parts, where every folder has one image size?

Task 23 showed that the PCB SD ranking leans on the scale gap between the
2560 source set and the 2048 images. Metal Parts has no such gap. This reads
saved results only and does not fit or score.

Rules fixed before the tables were read:
- Synthetic ±5°: task 15's rule. (a) both rotated normal counts of the
  augmented memory are below 0°-only; (b) its untransformed anomaly count is
  at least 0°-only. (a) and not (b) is the trade.
- Real conditions: those task 20 marked as over-reacting. Task 21's verdict
  and its on-defect counts are read as they are.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from robustad.theme_a.decision_locus import OFF_DEFECT, ON_DEFECT
from robustad.theme_a.jspe_locus_all import forbidden_words, labeled_anomalies
from robustad.theme_a.jspe_seed1_capacity import rule_parts
from robustad.theme_a.threshold_split import read_table

SYNTHETIC = {
    "metal_parts": {"control": Path("results_jspe41_metal/control"), "augment": Path("results_jspe41_metal/augment")},
    "pcb": {"control": Path("results_jspe41/control"), "augment": Path("results_jspe41/augment")},
}
CONDITIONS = ("sd_original", "series_m5", "series_p5")
TASK20 = Path("reports/jspe_task20_domains/summary.json")
TASK21 = Path("reports/jspe_task21_recalibrate/summary.json")
SENTENCE = {
    "both": "回転を入れると ±5° の誤報は両方減り、未変換の検出も減らない。",
    "trade": "回転を入れると ±5° の誤報は両方減るが、未変換の検出が減る。",
    "not_a": "回転を入れても ±5° の誤報は両方は減らない。",
}


def synthetic_verdict(parts: dict[str, bool]) -> str:
    if not parts["a"]:
        return "not_a"
    return "both" if parts["b"] else "trade"


def _synthetic(directory: Path) -> dict[str, dict[str, int]]:
    rows = read_table(directory / "tables" / "images.csv")
    labels = labeled_anomalies(directory)
    found = {}
    for condition in CONDITIONS:
        normals = [row for row in rows if row["condition"] == condition and row["label"] == "0"]
        anomalies = [row for row in rows if row["condition"] == condition and row["label"] == "1"]
        counts = Counter(str(row["label"]) for row in labels if row["condition"] == condition)
        found[condition] = {
            "normal": len(normals),
            "normal_detected": sum(row["detected"] == "True" for row in normals),
            "anomaly": len(anomalies),
            "anomaly_detected": sum(row["detected"] == "True" for row in anomalies),
            "on_defect": counts[ON_DEFECT],
            "off_defect": counts[OFF_DEFECT],
        }
    return found


def collect() -> dict[str, object]:
    synthetic = {}
    for dataset, arms in SYNTHETIC.items():
        control, augment = _synthetic(arms["control"]), _synthetic(arms["augment"])
        parts = rule_parts(
            augment["series_m5"]["normal_detected"],
            augment["series_p5"]["normal_detected"],
            control["series_m5"]["normal_detected"],
            control["series_p5"]["normal_detected"],
            augment["sd_original"]["anomaly_detected"],
            control["sd_original"]["anomaly_detected"],
        )
        synthetic[dataset] = {"control": control, "augment": augment, "parts": parts, "verdict": synthetic_verdict(parts)}
    task20 = json.loads(TASK20.read_text(encoding="utf-8"))["datasets"]["metal_parts"]
    task21 = json.loads(TASK21.read_text(encoding="utf-8"))["metal_parts"]
    over = [row for row in task20 if row["overreacts"]]
    real = []
    for row in over:
        recal = next(item for item in task21 if item["arm"] == row["arm"] and item["condition"] == row["condition"])
        real.append({"arm": row["arm"], "condition": row["condition"], "task20": row, "task21": recal})
    return {"synthetic": synthetic, "real": real}


ARM = {"control": "0°のみ", "augment": "±5°追加"}
NAME = {"metal_parts": "Metal Parts", "pcb": "PCB"}
COND = {"sd_original": "未変換", "series_m5": "−5°", "series_p5": "+5°"}


def render(payload: dict[str, object]) -> str:
    lines = [
        "# タスク24 Metal Parts で軸が成り立つか",
        "",
        "## 何を確かめたか",
        "",
        "PCB では学習用と SD の正常だけが 2560 の組で、他の画像と作られ方が違う(課題23。縮尺をそろえても SD の順位は残り、何が違うかは未解明)。"
        "Metal Parts は全フォルダが 2681×1500 で、この違いがない。"
        "撮影環境が変わると正常品を異常と間違い、それを補正すると異常を見逃す、という軸が Metal Parts で成り立つかを、保存済みの結果だけで確かめた。",
        "",
        "## 事前に決めた判定",
        "",
        "- 合成 ±5°: 課題15の規則。(a) ±5°追加のメモリで ±5° の正常の誤報が両方とも 0°のみより少ない。(b) 未変換の異常の検出が 0°のみ以上。",
        "- 実撮影: 課題20で過反応とした条件について、課題21の判定と欠陥上の件数をそのまま読む。",
        "",
        "## 合成 ±5°",
        "",
        "望ましい向き: 正常の誤報は少ないほど、異常の検出と欠陥上は多いほど望ましい。PCB は対照として並べる。",
        "",
        "| データ | メモリ | 条件 | 正常の誤報 | 異常の検出 | 欠陥上 | 欠陥外 |",
        "|---|---|---|---|---|---|---|",
    ]
    for dataset, entry in payload["synthetic"].items():
        for arm in ("control", "augment"):
            for condition in CONDITIONS:
                c = entry[arm][condition]
                lines.append(
                    f"| {NAME[dataset]} | {ARM[arm]} | {COND[condition]} | {c['normal_detected']}/{c['normal']} | "
                    f"{c['anomaly_detected']}/{c['anomaly']} | {c['on_defect']} | {c['off_defect']} |"
                )
    lines += ["", "### 判定", ""]
    for dataset, entry in payload["synthetic"].items():
        p = entry["parts"]
        lost_on = entry["control"]["sd_original"]["on_defect"] - entry["augment"]["sd_original"]["on_defect"]
        lost_off = entry["control"]["sd_original"]["off_defect"] - entry["augment"]["sd_original"]["off_defect"]
        lines.append(
            f"- {NAME[dataset]}: (a) −5° {'成り立つ' if p['a_m5'] else '成り立たない'}、+5° {'成り立つ' if p['a_p5'] else '成り立たない'}。"
            f"(b) {'成り立つ' if p['b'] else '成り立たない'}。{SENTENCE[entry['verdict']]}"
        )
        if dataset == "pcb":
            lines.append(
                f"  - PCB の未変換で減った検出の内訳(0°のみ − ±5°追加): 欠陥上 {lost_on}、欠陥外 {lost_off}。"
                "減った検出の大半は欠陥外で決まっていたものである。課題23で縮尺をそろえても SD の順位は残り、欠陥外で決まる理由はまだ分からない。"
            )
    lines += [
        "",
        "## 実撮影の過反応条件",
        "",
        "望ましい向き: 正常の誤報は少ないほど、欠陥上は多いほど望ましい。課題21の件数は評価用の半分の画像。",
        "",
        "| メモリ | 条件 | 課題20 正常の誤報 | 課題20 欠陥上/検出 | 課題21 正常の誤報 元→直し | 課題21 欠陥上 元→直し | 課題21 判定 |",
        "|---|---|---|---|---|---|---|",
    ]
    for row in payload["real"]:
        t20, t21 = row["task20"], row["task21"]
        lines.append(
            f"| {ARM[row['arm']]} | {row['condition']} | {t20['normal_detected']}/{t20['normal']} | {t20['on_defect']}/{t20['anomaly_detected']} | "
            f"{t21['source']['normal_detected']}/{t21['source']['normal']} → {t21['field']['normal_detected']}/{t21['field']['normal']} | "
            f"{t21['source']['on_defect']} → {t21['field']['on_defect']} | {t21['verdict']} |"
        )
    names = sorted({str(row["condition"]) for row in payload["real"]})
    per_arm = []
    for arm in ("control", "augment"):
        mine = [row for row in payload["real"] if row["arm"] == arm]
        before = sum(int(row["task21"]["source"]["on_defect"]) for row in mine)
        after = sum(int(row["task21"]["field"]["on_defect"]) for row in mine)
        per_arm.append(f"{ARM[arm]} {before} → {after}")
    lines += [
        "",
        "### 判定",
        "",
        f"- 過反応は背景が変わる条件({'、'.join(names)})だけで起きた。",
        f"- しきい値を現場の正常品で合わせ直すと誤報は戻り、欠陥上で決まった検出は {'、'.join(per_arm)} に減った(2 条件の合計)。",
        "- 回転を入れたメモリは、この背景の過反応を減らさない(課題20)。",
        "",
        "## 注意",
        "",
        "- 課題21の評価用の異常は各条件 20 枚で、件数は小さい。",
        "- 欠陥上・欠陥外は画像スコア最大のセルがマスクに触れるかで分けた。パッチやセルは独立な画像標本ではない。",
        "- 合成は 41 px の反射パディングの手順、実撮影は 512 への縮小だけで採点しており、数値は混ぜない。",
    ]
    text = "\n".join(lines) + "\n"
    bad = forbidden_words(text)
    if bad:
        raise RuntimeError(f"禁止語があります: {bad}")
    return text


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report-dir", type=Path, default=Path("reports/jspe_task24_metal_axis"))
    args = parser.parse_args()
    payload = collect()
    args.report_dir.mkdir(parents=True, exist_ok=True)
    text = render(payload)
    (args.report_dir / "REPORT.md").write_text(text, encoding="utf-8")
    (args.report_dir / "summary.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=float), encoding="utf-8")
    print(text.split("## 実撮影の過反応条件")[0].split("### 判定")[1])
    print(text.split("## 実撮影の過反応条件")[1])


if __name__ == "__main__":
    main()
