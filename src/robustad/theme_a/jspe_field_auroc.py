"""Image AUROC on the real Rotation folder. Saved scores only.

The 0.01 band is the same one fixed in ``jspe_ranking`` before any AUROC
was read. Field images and the synthetic SD images are different sets, so
their AUROC values are placed side by side and are not a paired difference
of the same photographs.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from robustad.metrics import safe_auroc
from robustad.theme_a.jspe_locus_all import forbidden_words
from robustad.theme_a.jspe_ranking import BAND, relation
from robustad.theme_a.threshold_split import read_table

SENTENCE_HIDES = (
    "実撮影では正常が校正しきい値以上に寄り、画像 AUROC は合成の未変換から 0.01 未満しか動かない。"
    "順位指標は、この環境変化による誤検出を隠す。"
)
SENTENCE_VISIBLE = "実撮影の誤検出は画像 AUROC にも出る。順位指標も、正常が異常側へ寄ったことを示す。"
SENTENCE_CORRECTION_STILL = (
    "推定角で戻しても、評価用に角度を入れても、正常の誤検出件数は減らない。"
    "画像 AUROC も 0.01 未満しか動かない。"
    "補正は、誤検出も順位も動かしていない。"
)


def shift_relation(rate_delta: float, auroc_delta: float) -> str:
    """A higher normal-alarm rate is the environment problem. Higher AUROC is not.

    ``rate_delta`` is the field alarm rate minus the synthetic untransformed
    alarm rate. Populations differ, so this is not a paired image difference.
    """

    if rate_delta < 0.5:
        raise ValueError(f"環境変化として比較する誤検出率の上昇が 0.5 未満です: {rate_delta}")
    if abs(auroc_delta) < BAND:
        return "hides"
    if auroc_delta <= -BAND:
        return "agrees"
    return "opposes"


def _summary(path: Path, condition: str, source_ids: set[str] | None = None) -> dict[str, object]:
    rows = [
        row
        for row in read_table(path / "tables" / "images.csv")
        if row["condition"] == condition and (source_ids is None or row["source_id"] in source_ids)
    ]
    if not rows:
        raise RuntimeError(f"スコアがありません: {path} {condition}")
    normal = sorted((row for row in rows if row["label"] in {"0", "False"}), key=lambda row: row["source_id"])
    anomaly = sorted((row for row in rows if row["label"] in {"1", "True"}), key=lambda row: row["source_id"])
    if len(normal) + len(anomaly) != len(rows):
        raise RuntimeError(f"ラベルが 0/1 以外です: {path}")
    labels = np.asarray([0] * len(normal) + [1] * len(anomaly), dtype=np.int32)
    scores = np.asarray(
        [float(row["reproduction_score"]) for row in normal] + [float(row["reproduction_score"]) for row in anomaly],
        dtype=np.float64,
    )
    return {
        "auroc": safe_auroc(labels, scores),
        "normal_detected": sum(row["detected"] == "True" for row in normal),
        "normal": len(normal),
        "anomaly_detected": sum(row["detected"] == "True" for row in anomaly),
        "anomaly": len(anomaly),
    }


def _require(summary: dict[str, object], normal: tuple[int, int], anomaly: tuple[int, int], name: str) -> None:
    if (summary["normal_detected"], summary["normal"]) != normal or (summary["anomaly_detected"], summary["anomaly"]) != anomaly:
        raise RuntimeError(f"既知件数と違います: {name} {summary}")


def collect() -> dict[str, object]:
    synthetic = {
        "control": _summary(Path("results_jspe41/control"), "sd_original"),
        "augment": _summary(Path("results_jspe41/augment"), "sd_original"),
        "cap3": _summary(Path("results_jspe41_cap3"), "sd_original"),
    }
    _require(synthetic["control"], (12, 120), (66, 75), "合成 0°だけ")
    field = {
        name: _summary(Path("results_jspe_task13_field") / name, "rotation_folder")
        for name in ("control", "augment", "cap3")
    }
    _require(field["control"], (80, 80), (60, 60), "実撮影 0°だけ")
    restored = {
        name: _summary(Path("results_jspe_task14_field_restore") / name, "rotation_restored")
        for name in ("control", "augment", "cap3")
    }
    _require(restored["control"], (80, 80), (60, 60), "実撮影を戻した 0°だけ")
    evaluation = {
        row["source_id"]
        for row in read_table(Path("results_jspe_task16_design/field/tables/images.csv"))
    }
    if len(evaluation) != 70:
        raise RuntimeError(f"評価用が 70 枚ではありません: {len(evaluation)}")
    designed = _summary(Path("results_jspe_task16_design/field"), "rotation_folder")
    _require(designed, (40, 40), (30, 30), "12.3°メモリの評価用")
    cap3_eval = _summary(Path("results_jspe_task13_field/cap3"), "rotation_folder", evaluation)
    return {
        "synthetic": synthetic,
        "field": field,
        "restored": restored,
        "designed": designed,
        "cap3_eval": cap3_eval,
    }


def _rate(summary: dict[str, object]) -> float:
    return int(summary["normal_detected"]) / int(summary["normal"])


def _correction_sentence(
    corrections: list[dict[str, object]],
    design_relation: str,
    design_delta: float,
) -> str:
    control = next(row for row in corrections if row["memory"] == "0°だけ")
    before = control["before"]
    after = control["after"]
    return (
        "0°だけの同じ 140 枚では、推定角で戻したあとも正常 "
        f"{after['normal_detected']}/{after['normal']}、異常 {after['anomaly_detected']}/{after['anomaly']} である。"
        f"AUROC は {float(before['auroc']):.3f} から {float(after['auroc']):.3f} で、差は {float(control['auroc_delta']):+.3f} である。"
        "誤検出の件数は減らない。12.3° のメモリと ±5° の 176,947 を評価用で比べると、"
        f"関係は {design_relation}、AUROC の差は {design_delta:+.3f} である。"
        "補正で順位が合成の 0.96 付近へ戻った、とは書かない。"
    )


def render(payload: dict[str, object]) -> str:
    synthetic = payload["synthetic"]
    field = payload["field"]
    restored = payload["restored"]
    shifts = []
    for name, title in (("control", "0°だけ"), ("augment", "0°と±5°入り"), ("cap3", "3向き 176947")):
        rate_delta = _rate(field[name]) - _rate(synthetic[name])
        auroc_delta = float(field[name]["auroc"]) - float(synthetic[name]["auroc"])
        shifts.append(
            {
                "memory": title,
                "rate_delta": rate_delta,
                "auroc_delta": auroc_delta,
                "relation": shift_relation(rate_delta, auroc_delta),
                "synthetic": synthetic[name],
                "field": field[name],
            }
        )
    corrections = []
    for name, title in (("control", "0°だけ"), ("augment", "0°と±5°入り"), ("cap3", "3向き 176947")):
        normal_delta = int(restored[name]["normal_detected"]) - int(field[name]["normal_detected"])
        anomaly_delta = int(restored[name]["anomaly_detected"]) - int(field[name]["anomaly_detected"])
        auroc_delta = float(restored[name]["auroc"]) - float(field[name]["auroc"])
        corrections.append(
            {
                "memory": title,
                "normal_relation": relation(normal_delta, auroc_delta, lower_count_is_better=True),
                "anomaly_relation": relation(anomaly_delta, auroc_delta, lower_count_is_better=False),
                "normal_delta": normal_delta,
                "anomaly_delta": anomaly_delta,
                "auroc_delta": auroc_delta,
                "before": field[name],
                "after": restored[name],
            }
        )
    design_delta = float(payload["designed"]["auroc"]) - float(payload["cap3_eval"]["auroc"])
    design_normal_delta = int(payload["designed"]["normal_detected"]) - int(payload["cap3_eval"]["normal_detected"])
    design_relation = relation(design_normal_delta, design_delta, lower_count_is_better=True)
    if any(row["relation"] != "hides" for row in shifts):
        shift_sentence = SENTENCE_VISIBLE
    else:
        shift_sentence = SENTENCE_HIDES
    correction_still = all(
        row["normal_relation"] == "still" and row["anomaly_relation"] == "still" for row in corrections
    ) and design_relation == "still"
    lines = [
        "# タスク19 実撮影の順位指標",
        "",
        "状態: fit はしていない。実撮影 Rotation と、同じメモリの合成未変換の保存済み画像スコアを読んだ。二つの集合は別の写真なので、AUROC の差は対の画像の差ではない。0.01 はタスク18で固定した区切りである。誤検出率の上昇が 0.5 以上で、AUROC の絶対差が 0.01 未満なら、順位は環境変化を隠す、とした。この区切りも、この表の数値を見る前に置いた。",
        "",
        "軸は変わらない。撮影条件が変わると正常を異常と誤る。その誤りを推定角で戻す、または推定角をメモリに入れる、という補正をしても、異常の見逃しと正常の誤検出がどう動くかを見る。",
        "",
        "## 判定",
        "",
        shift_sentence,
        "",
        SENTENCE_CORRECTION_STILL if correction_still else _correction_sentence(corrections, design_relation, design_delta),
        "",
        "Xie らと Santos らは画像の順位で、回転をメモリに入れた効果を見ている。村上らは回転した対象物で AUROC が上がる異常度を提案している。合成の −5° で隠れた誤検出を、実撮影の AUROC にも隠れる、とはこの表からは書かない。",
        "",
        "## 合成の未変換と実撮影",
        "",
        "正常は画像しきい値以上が少ない方が、誤検出が少ない。AUROC は高い方が、正常と異常の順位が分かれる。",
        "",
        "| メモリ | 合成 正常 | 合成 異常 | 合成 AUROC | 実撮影 正常 | 実撮影 異常 | 実撮影 AUROC | AUROC差 | 関係 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for row in shifts:
        left = row["synthetic"]
        right = row["field"]
        lines.append(
            f"| {row['memory']} | {left['normal_detected']}/{left['normal']} | {left['anomaly_detected']}/{left['anomaly']} | "
            f"{float(left['auroc']):.3f} | {right['normal_detected']}/{right['normal']} | {right['anomaly_detected']}/{right['anomaly']} | "
            f"{float(right['auroc']):.3f} | {float(row['auroc_delta']):+.3f} | {row['relation']} |"
        )
    lines.extend(
        [
            "",
            "## 補正の前後",
            "",
            "前は補正なしの実撮影、後は推定角で戻した実撮影である。同じ 140 枚である。正常件数の負は誤検出が減る向きである。",
            "",
            "| メモリ | 前 正常 | 後 正常 | 前 異常 | 後 異常 | 前 AUROC | 後 AUROC | AUROC差 | 正常の関係 | 異常の関係 |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---|---|",
        ]
    )
    for row in corrections:
        before = row["before"]
        after = row["after"]
        lines.append(
            f"| {row['memory']} | {before['normal_detected']}/{before['normal']} | {after['normal_detected']}/{after['normal']} | "
            f"{before['anomaly_detected']}/{before['anomaly']} | {after['anomaly_detected']}/{after['anomaly']} | "
            f"{float(before['auroc']):.3f} | {float(after['auroc']):.3f} | {float(row['auroc_delta']):+.3f} | "
            f"{row['normal_relation']} | {row['anomaly_relation']} |"
        )
    designed = payload["designed"]
    cap3_eval = payload["cap3_eval"]
    lines.extend(
        [
            "",
            "12.3° のメモリと、±5° の 176,947 は、評価用 70 枚だけである。",
            "",
            "| メモリ | 正常 | 異常 | AUROC |",
            "|---|---:|---:|---:|",
            f"| 12.3° | {designed['normal_detected']}/{designed['normal']} | {designed['anomaly_detected']}/{designed['anomaly']} | {float(designed['auroc']):.3f} |",
            f"| ±5° の 176947 | {cap3_eval['normal_detected']}/{cap3_eval['normal']} | {cap3_eval['anomaly_detected']}/{cap3_eval['anomaly']} | {float(cap3_eval['auroc']):.3f} |",
            "",
            f"正常件数の差は {design_normal_delta:+d}、AUROC の差は {design_delta:+.3f}、関係は {design_relation} である。",
            "",
            "## 読み方",
            "",
            "実撮影の正常 80 枚と合成の正常 120 枚は別の画像である。AUROC 差を、同じ写真の前後差としては書かない。推定角で戻した表だけが、同じ 140 枚の前後である。パッチ誤検出率はタスク14と16の表にあり、ここには繰り返さない。",
            "",
        ]
    )
    text = "\n".join(lines)
    found = forbidden_words(text)
    if found:
        raise RuntimeError(f"使わない語が入っています: {found}")
    return text


def write_report(report_dir: Path) -> str:
    text = render(collect())
    report_dir.mkdir(parents=True, exist_ok=True)
    (report_dir / "REPORT.md").write_text(text, encoding="utf-8")
    return text


def main() -> None:
    text = write_report(Path("reports/jspe_task19_field_auroc"))
    print("\n".join(text.splitlines()[8:14]))


if __name__ == "__main__":
    main()
