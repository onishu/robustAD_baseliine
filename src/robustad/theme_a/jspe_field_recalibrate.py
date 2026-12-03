"""Task 21: recalibrate the thresholds from field normals and count the misses.

Threshold re-estimation from target-domain normal data is known to bring
false alarms back (Raszka et al., SSRN 7610685, for vibration; arXiv
2608.15090 for the false-alarm guarantee). Those works stop at the false
alarm. This counts what the new threshold costs in detections, and whether
the lost detections had been decided on the defect or off it.

Rules fixed before reading the tables:
- The split is task 16's: per label, sorted file names, even positions adapt.
- The image threshold is the linear 0.95 quantile of the adaptation normals,
  and the patch threshold is 0.95 of their pooled patches, the same alpha as
  the source calibration. Anomaly labels are not used to set either.
- The adaptation side with anomalies mixed in is reported for reference only.
  These folders hold about 40% anomalies, far above a production line.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np

from robustad.catalog import SUBSETS
from robustad.theme_a.decision_locus import (
    IMAGE_WITHOUT_COMPONENT,
    LOCAL_LOST,
    LOCAL_ONLY,
    NONFINITE,
    OFF_DEFECT,
    ON_DEFECT,
    classify_case,
    component_maximum,
)
from robustad.theme_a.jspe_domains import ARM_TITLE, ARMS, DATASET_TITLE, OUTPUT
from robustad.theme_a.jspe_field_design import split_by_filename
from robustad.theme_a.jspe_locus_all import forbidden_words
from robustad.theme_a.threshold_split import read_table

ALPHA = 0.05
FALSE_ALARM_SLACK = 0.05
LOSS_FRACTION = 0.5
VERDICT_TRADE = "しきい値で誤報は戻るが、検出の半分以上を失う"
VERDICT_KEEP = "しきい値で誤報は戻り、検出の半分以上が残る"
VERDICT_NOT_BACK = "しきい値を合わせ直しても誤報は戻らない"


def false_alarm_back(rate: float, source_rate: float) -> bool:
    return rate <= source_rate + FALSE_ALARM_SLACK


def loses_half(field_detected: int, source_detected: int) -> bool:
    return field_detected <= LOSS_FRACTION * source_detected


def verdict(rate: float, source_rate: float, field_detected: int, source_detected: int) -> str:
    if not false_alarm_back(rate, source_rate):
        return VERDICT_NOT_BACK
    if source_detected > 0 and loses_half(field_detected, source_detected):
        return VERDICT_TRADE
    return VERDICT_KEEP


def thresholds(scores: np.ndarray, patches: np.ndarray) -> tuple[float, float]:
    image_cut = float(np.quantile(np.asarray(scores, dtype=np.float64), 1.0 - ALPHA, method="linear"))
    patch_cut = float(np.quantile(np.asarray(patches, dtype=np.float64).ravel(), 1.0 - ALPHA, method="linear"))
    return image_cut, patch_cut


def classify(score: float, maximum: float, on_defect: bool | None, image_cut: float, patch_cut: float) -> str:
    component_above = None if not np.isfinite(maximum) else bool(maximum >= patch_cut)
    return classify_case(image_detected=bool(score >= image_cut), argmax_on_defect=on_defect, component_above=component_above)


def _load(directory: Path) -> tuple[list[dict[str, object]], np.ndarray]:
    grids = np.load(directory / "grids.npy").astype(np.float32)
    components: dict[tuple[str, str], list[float]] = {}
    for row in read_table(directory / "tables" / "components.csv"):
        components.setdefault((row["source_id"], row["condition"]), []).append(float(row["statistic_common"]))
    images = []
    for row in read_table(directory / "tables" / "images.csv"):
        label = int(row["label"])
        images.append(
            {
                "grid_index": int(row["grid_index"]),
                "source_id": row["source_id"],
                "condition": row["condition"],
                "label": label,
                "score": float(row["reproduction_score"]),
                "maximum": component_maximum(components.get((row["source_id"], row["condition"]), [])) if label == 1 else float("nan"),
                "on_defect": None if row["argmax_on_defect"] == "" else row["argmax_on_defect"] == "True",
                "source_image_cut": float(row["image_threshold"]),
                "source_patch_cut": float(row["patch_threshold"]),
            }
        )
    if len(images) != grids.shape[0]:
        raise RuntimeError(f"{directory} の画像数とグリッド数が違います。")
    return images, grids


def _count(rows: list[dict[str, object]], image_cut: float, patch_cut: float) -> dict[str, object]:
    normals = [row for row in rows if row["label"] == 0]
    anomalies = [row for row in rows if row["label"] == 1]
    labels = {
        row["source_id"]: classify(row["score"], row["maximum"], row["on_defect"], image_cut, patch_cut) for row in anomalies
    }
    counts = Counter(labels.values())
    return {
        "normal": len(normals),
        "normal_detected": sum(row["score"] >= image_cut for row in normals),
        "anomaly": len(anomalies),
        "anomaly_detected": sum(row["score"] >= image_cut for row in anomalies),
        "on_defect": counts[ON_DEFECT],
        "off_defect": counts[OFF_DEFECT],
        "without_component": counts[IMAGE_WITHOUT_COMPONENT],
        "local_only": counts[LOCAL_ONLY],
        "local_lost": counts[LOCAL_LOST],
        "nonfinite": counts[NONFINITE],
        "labels": labels,
    }


def lost_by_source_class(source: dict[str, object], field: dict[str, object]) -> dict[str, int]:
    """Images detected at the source threshold and not at the field one, by their source class."""

    detected = {ON_DEFECT, OFF_DEFECT, IMAGE_WITHOUT_COMPONENT}
    lost = Counter(
        source["labels"][key]
        for key in source["labels"]
        if source["labels"][key] in detected and field["labels"][key] not in detected
    )
    return {"on_defect": lost[ON_DEFECT], "off_defect": lost[OFF_DEFECT], "without_component": lost[IMAGE_WITHOUT_COMPONENT]}


def recalibrate(directory: Path, condition: str, source_rate: float, swap: bool = False) -> dict[str, object]:
    images, grids = _load(directory)
    group = [row for row in images if row["condition"] == condition]
    stems = {label: [row["source_id"] for row in group if row["label"] == label] for label in (0, 1)}
    for label, names in stems.items():
        if len(names) != len(set(names)):
            raise RuntimeError(f"{condition} のラベル {label} に同名があります。")
    role = 1 if swap else 0
    adapt_keys = {(label, name) for label in (0, 1) for name in split_by_filename(stems[label])[role]}
    adapt = [row for row in group if (row["label"], row["source_id"]) in adapt_keys]
    evaluate = [row for row in group if (row["label"], row["source_id"]) not in adapt_keys]
    adapt_normal = [row for row in adapt if row["label"] == 0]
    image_cut, patch_cut = thresholds(
        np.asarray([row["score"] for row in adapt_normal]),
        grids[[row["grid_index"] for row in adapt_normal]],
    )
    mixed_cut, mixed_patch = thresholds(
        np.asarray([row["score"] for row in adapt]),
        grids[[row["grid_index"] for row in adapt]],
    )
    source_image_cut = group[0]["source_image_cut"]
    source_patch_cut = group[0]["source_patch_cut"]
    source = _count(evaluate, source_image_cut, source_patch_cut)
    field = _count(evaluate, image_cut, patch_cut)
    mixed = _count(evaluate, mixed_cut, mixed_patch)
    rate = field["normal_detected"] / field["normal"]
    return {
        "condition": condition,
        "n_adapt_normal": len(adapt_normal),
        "n_adapt_anomaly": len(adapt) - len(adapt_normal),
        "source_image_cut": source_image_cut,
        "field_image_cut": image_cut,
        "mixed_image_cut": mixed_cut,
        "source_patch_cut": source_patch_cut,
        "field_patch_cut": patch_cut,
        "source": {key: value for key, value in source.items() if key != "labels"},
        "field": {key: value for key, value in field.items() if key != "labels"},
        "mixed": {key: value for key, value in mixed.items() if key != "labels"},
        "lost": lost_by_source_class(source, field),
        "verdict": verdict(rate, source_rate, field["anomaly_detected"], source["anomaly_detected"]),
    }


def check_task16_split(output: Path, split_path: Path = Path("results_jspe_task16_design/split.json")) -> None:
    """The PCB Rotation adaptation side must be the one task 16 used."""

    expected = set(json.loads(split_path.read_text(encoding="utf-8"))["adaptation"])
    images = [row for row in read_table(output / "pcb" / "control" / "tables" / "images.csv") if row["condition"] == "Rotation"]
    stems = {label: [row["source_id"] for row in images if row["label"] == str(label)] for label in (0, 1)}
    mine = {name for label in (0, 1) for name in split_by_filename(stems[label])[0]}
    if mine != expected:
        raise RuntimeError(f"課題16の分割と違います: {len(mine ^ expected)} 件")


def collect(output: Path = OUTPUT) -> dict[str, object]:
    check_task16_split(output)
    payload: dict[str, object] = {}
    for dataset, arms in ARMS.items():
        conditions = [domain.name for domain in SUBSETS[dataset].domains if domain.name != "SD"]
        rows = []
        for arm in arms:
            directory = output / dataset / arm
            images = read_table(directory / "tables" / "images.csv")
            sd_normals = [row for row in images if row["condition"] == "SD" and row["label"] == "0"]
            source_rate = sum(row["detected"] == "True" for row in sd_normals) / len(sd_normals)
            for condition in conditions:
                row = recalibrate(directory, condition, source_rate)
                row["arm"] = arm
                row["source_rate"] = source_rate
                rows.append(row)
        payload[dataset] = rows
    return payload


def _f(part: dict[str, object], key: str, total: str) -> str:
    return f"{part[key]}/{part[total]}"


def _finding(rows: list[dict[str, object]]) -> list[str]:
    lines = []
    for arm in dict.fromkeys(row["arm"] for row in rows):
        mine = [row for row in rows if row["arm"] == arm]
        counts = Counter(row["verdict"] for row in mine)
        parts = "、".join(f"「{name}」{counts[name]}" for name in (VERDICT_TRADE, VERDICT_KEEP, VERDICT_NOT_BACK))
        lines.append(f"- {ARM_TITLE[arm]}: {len(mine)} 条件のうち {parts}。")
        lost = Counter()
        for row in mine:
            lost.update(row["lost"])
        total = sum(lost.values())
        if total:
            lines.append(
                f"  - 合わせ直しで失った検出 {total} 件の、元のしきい値での内訳は、欠陥上 {lost['on_defect']}、"
                f"欠陥外 {lost['off_defect']}、欠陥応答なし {lost['without_component']}。"
            )
        else:
            lines.append("  - 合わせ直しで失った検出はない。")
        before = sum(int(row["source"]["on_defect"]) for row in mine)
        after = sum(int(row["field"]["on_defect"]) for row in mine)
        lines.append(f"  - 欠陥上で決まった検出の合計は {before} → {after}(事前の判定ではなく記述として載せる)。")
    return lines


def render(payload: dict[str, object]) -> str:
    lines = [
        "# タスク21 現場の正常品でしきい値を合わせ直したときの見逃し",
        "",
        "## 何を確かめたか",
        "",
        "実撮影の各条件で、画像を課題16と同じ規則(ラベルごとにファイル名順、偶数番目が適応用)で二分した。"
        "適応用の正常品だけから、元と同じ α=0.05 で画像しきい値とパッチしきい値を作り直し、"
        "評価用の画像で、元のしきい値と合わせ直したしきい値の件数を比べた。異常のラベルはしきい値に使っていない。",
        "",
        "## 先行研究との関係",
        "",
        "- 現場の正常データでしきい値を推定し直すと誤報が戻ることは、振動データ(Raszka ら、SSRN 7610685)で報告がある。"
        "誤報率の保証は arXiv 2608.15090 が扱っている。どちらも誤報で止まっている。",
        "- 本表の差は、合わせ直しで失った検出が、元のしきい値で欠陥上で決まっていたか、欠陥外で決まっていたかを数えたことに限る。",
        "",
        "## 事前に決めた判定",
        "",
        f"- 評価用の正常の誤報率が、同じメモリの SD の誤報率 + {FALSE_ALARM_SLACK} 以下なら「誤報が戻る」とする。",
        f"- 合わせ直したしきい値での異常の検出件数が、元のしきい値での件数の {LOSS_FRACTION} 倍以下なら「検出の半分以上を失う」とする。",
        f"- 判定は「{VERDICT_TRADE}」「{VERDICT_KEEP}」「{VERDICT_NOT_BACK}」の三つ。",
        "- 適応用に異常も混ぜた場合は参考に載せるだけで、判定には使わない。",
    ]
    for dataset, rows in payload.items():
        lines += [
            "",
            f"## {DATASET_TITLE[dataset]}",
            "",
            "望ましい向き: 正常の誤報は少ないほど、異常の検出は多いほど望ましい。件数はすべて評価用の画像。",
            "",
            "| メモリ | 条件 | 適応用 正常/異常 | 元のしきい値 | 合わせ直し | 正常の誤報 元→直し | 異常の検出 元→直し | 欠陥上 元→直し | 欠陥外 元→直し | 失った検出 欠陥上/欠陥外/応答なし | 参考: 異常混在 誤報/検出 | 判定 |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|",
        ]
        for row in rows:
            s, f, m, lost = row["source"], row["field"], row["mixed"], row["lost"]
            lines.append(
                f"| {ARM_TITLE[row['arm']]} | {row['condition']} | {row['n_adapt_normal']}/{row['n_adapt_anomaly']} | "
                f"{row['source_image_cut']:.3f} | {row['field_image_cut']:.3f} | "
                f"{_f(s, 'normal_detected', 'normal')} → {_f(f, 'normal_detected', 'normal')} | "
                f"{_f(s, 'anomaly_detected', 'anomaly')} → {_f(f, 'anomaly_detected', 'anomaly')} | "
                f"{s['on_defect']} → {f['on_defect']} | {s['off_defect']} → {f['off_defect']} | "
                f"{lost['on_defect']}/{lost['off_defect']}/{lost['without_component']} | "
                f"{_f(m, 'normal_detected', 'normal')} / {_f(m, 'anomaly_detected', 'anomaly')} | {row['verdict']} |"
            )
        lines += ["", "### 判定", ""] + _finding(rows)
    lines += [
        "",
        "## 注意",
        "",
        "- 適応用の正常品は 40 枚または 60 枚しかなく、α=0.05 の分位点は上から 2〜3 枚で決まる。誤報率の保証はしていない。",
        "- 各フォルダは異常を約 40% 含み、生産ラインの不良率とは違う。異常混在の列は参考値である。",
        "- 欠陥上・欠陥外は画像スコア最大のセルがマスクに触れるかで分けた。パッチやセルは独立な画像標本ではない。",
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
    parser.add_argument("--report-dir", type=Path, default=Path("reports/jspe_task21_recalibrate"))
    args = parser.parse_args()
    payload = write_report(args.report_dir)
    for dataset, rows in payload.items():
        print(dataset)
        print("\n".join(_finding(rows)))


if __name__ == "__main__":
    main()
