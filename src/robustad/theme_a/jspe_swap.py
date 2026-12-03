"""Task 25: swap task 21's adaptation and evaluation halves.

The Metal Parts BG1 and BG2 rows rest on 20 evaluation anomalies each. This
reruns task 21 with the odd file positions as adaptation and the even ones as
evaluation. Rule fixed before the swapped tables were read: a condition whose
three-way verdict is the same in both directions is "入れ替えても同じ";
otherwise it is "分割に依存する".
"""

from __future__ import annotations

import json
from pathlib import Path

from robustad.catalog import SUBSETS
from robustad.theme_a.jspe_domains import ARM_TITLE, ARMS, DATASET_TITLE, OUTPUT
from robustad.theme_a.jspe_field_recalibrate import recalibrate
from robustad.theme_a.jspe_locus_all import forbidden_words
from robustad.theme_a.threshold_split import read_table

SAME = "入れ替えても同じ"
DEPENDS = "分割に依存する"


def agreement(original: str, swapped: str) -> str:
    return SAME if original == swapped else DEPENDS


def collect(output: Path = OUTPUT) -> dict[str, list[dict[str, object]]]:
    payload: dict[str, list[dict[str, object]]] = {}
    for dataset, arms in ARMS.items():
        conditions = [domain.name for domain in SUBSETS[dataset].domains if domain.name != "SD"]
        rows = []
        for arm in arms:
            directory = output / dataset / arm
            images = read_table(directory / "tables" / "images.csv")
            sd_normals = [row for row in images if row["condition"] == "SD" and row["label"] == "0"]
            source_rate = sum(row["detected"] == "True" for row in sd_normals) / len(sd_normals)
            for condition in conditions:
                original = recalibrate(directory, condition, source_rate)
                swapped = recalibrate(directory, condition, source_rate, swap=True)
                rows.append(
                    {
                        "arm": arm,
                        "condition": condition,
                        "original": original,
                        "swapped": swapped,
                        "agreement": agreement(str(original["verdict"]), str(swapped["verdict"])),
                    }
                )
        payload[dataset] = rows
    return payload


def _pair(part: dict[str, object]) -> str:
    s, f = part["source"], part["field"]
    return (
        f"{s['normal_detected']}/{s['normal']}→{f['normal_detected']}/{f['normal']} | "
        f"{s['on_defect']}→{f['on_defect']} | {part['verdict']}"
    )


def findings(payload: dict[str, list[dict[str, object]]]) -> list[str]:
    lines = []
    for dataset, rows in payload.items():
        same = [row for row in rows if row["agreement"] == SAME]
        depends = [f"{ARM_TITLE[row['arm']]} {row['condition']}" for row in rows if row["agreement"] == DEPENDS]
        tail = f"。分割に依存する: {'、'.join(depends)}" if depends else ""
        lines.append(f"- {DATASET_TITLE[dataset]}: {len(same)}/{len(rows)} の組み合わせで入れ替えても同じ{tail}。")
        for arm in ARMS[dataset]:
            mine = [row for row in rows if row["arm"] == arm]
            before = sum(int(row["original"]["source"]["on_defect"]) + int(row["swapped"]["source"]["on_defect"]) for row in mine)
            after = sum(int(row["original"]["field"]["on_defect"]) + int(row["swapped"]["field"]["on_defect"]) for row in mine)
            lines.append(f"  - {ARM_TITLE[arm]}: 両方向を合わせた欠陥上の検出 {before} → {after}(全画像が一度ずつ評価に入る)。")
    return lines


def render(payload: dict[str, list[dict[str, object]]]) -> str:
    lines = [
        "# タスク25 課題21の適応用と評価用を入れ替える",
        "",
        "## 何を確かめたか",
        "",
        "課題21では、ファイル名順の偶数番目を適応用、奇数番目を評価用にした。ここでは逆にして同じ手順を繰り返し、判定が分割に依存しないかを見た。"
        "両方向を合わせると、各画像はちょうど一度評価に入る。新しい採点や fit はしていない。",
        "",
        "## 事前に決めた判定",
        "",
        f"- 課題21の三分類が両方向で同じなら「{SAME}」、違えば「{DEPENDS}」。",
        "",
        "望ましい向き: 正常の誤報は少ないほど、欠陥上は多いほど望ましい。",
    ]
    for dataset, rows in payload.items():
        lines += [
            "",
            f"## {DATASET_TITLE[dataset]}",
            "",
            "| メモリ | 条件 | 元の向き 誤報 元→直し | 欠陥上 元→直し | 判定 | 入れ替え 誤報 元→直し | 欠陥上 元→直し | 判定 | 一致 |",
            "|---|---|---|---|---|---|---|---|---|",
        ]
        for row in rows:
            lines.append(f"| {ARM_TITLE[row['arm']]} | {row['condition']} | {_pair(row['original'])} | {_pair(row['swapped'])} | {row['agreement']} |")
    lines += ["", "## 判定", ""] + findings(payload)
    lines += [
        "",
        "## 注意",
        "",
        "- 両方向は同じ画像を役割を替えて使うので、独立な二回の実験ではない。",
        "- 欠陥上・欠陥外は画像スコア最大のセルがマスクに触れるかで分けた。パッチやセルは独立な画像標本ではない。",
    ]
    text = "\n".join(lines) + "\n"
    bad = forbidden_words(text)
    if bad:
        raise RuntimeError(f"禁止語があります: {bad}")
    return text


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report-dir", type=Path, default=Path("reports/jspe_task25_swap"))
    args = parser.parse_args()
    payload = collect()
    args.report_dir.mkdir(parents=True, exist_ok=True)
    (args.report_dir / "REPORT.md").write_text(render(payload), encoding="utf-8")
    (args.report_dir / "summary.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=float), encoding="utf-8")
    print("\n".join(findings(payload)))


if __name__ == "__main__":
    main()
