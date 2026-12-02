"""Compare the fixed 58,982 banks with the 176,947 three-view bank."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from robustad.theme_a.jspe41_report import _counts, _rows
from robustad.theme_a.jspe41_spec import SERIES
from robustad.theme_a.run_jspe_cap3 import BASELINE_CORESET, CORESET_PATCHES
from robustad.theme_a.threshold_split import count_at, read_table, scores_for

SENTENCE_CAPACITY = "未変換での検出低下としきい値上昇は、主に保存パッチ数を固定したことによる"
SENTENCE_ORIENTATION = "向きを加えたこと自体が、未変換の正常スコアを上げる"
CONDITIONS = tuple(name for name, _angles in SERIES)
ARMS = (
    ("control", "0°だけ 58982", Path("results_jspe41/control")),
    ("augment", "3向き 58982", Path("results_jspe41/augment")),
    ("cap3", "3向き 176947", Path("results_jspe41_cap3")),
)


def capacity_sentence(
    threshold_control: float,
    threshold_fixed: float,
    threshold_matched: float,
    anomaly_control: int,
    anomaly_fixed: int,
    anomaly_matched: int,
) -> str:
    """Both comparisons were fixed before the 176,947 scores were read."""

    threshold_closer = abs(threshold_matched - threshold_control) < abs(threshold_fixed - threshold_control)
    detection_closer = abs(anomaly_matched - anomaly_control) < abs(anomaly_fixed - anomaly_control)
    if threshold_closer and detection_closer:
        return SENTENCE_CAPACITY
    return SENTENCE_ORIENTATION


def _threshold(path: Path) -> float:
    payload = json.loads((path / "thresholds.json").read_text(encoding="utf-8"))
    return float(payload["image"]["threshold"])


def _patch_threshold(path: Path) -> float:
    payload = json.loads((path / "thresholds.json").read_text(encoding="utf-8"))
    return float(payload["patch"]["threshold"])


def _official(path: Path) -> dict[str, dict[str, object]]:
    counts = _counts(path)
    labels = Counter((row["condition"], row["label"]) for row in _rows(path))
    found = {}
    for condition in CONDITIONS:
        slot = counts[condition]
        bucket = {label: count for (name, label), count in labels.items() if name == condition}
        found[condition] = {
            "normal": f"{slot['normal_detected']}/{slot['normal']}",
            "anomaly": f"{slot['anomaly_detected']}/{slot['anomaly']}",
            "normal_detected": int(slot["normal_detected"]),
            "normal_n": int(slot["normal"]),
            "anomaly_detected": int(slot["anomaly_detected"]),
            "anomaly_n": int(slot["anomaly"]),
            "patch_fpr_median": float(slot["patch_fpr_median"]),
            "labels": bucket,
        }
    return found


def _diagnostic(path: Path, threshold: float) -> dict[str, dict[str, str]]:
    rows = read_table(path / "tables" / "images.csv")
    found = {}
    for condition in CONDITIONS:
        normal = count_at(scores_for(rows, condition, "0"), threshold)
        anomaly = count_at(scores_for(rows, condition, "1"), threshold)
        found[condition] = {"normal": f"{normal[0]}/{normal[1]}", "anomaly": f"{anomaly[0]}/{anomaly[1]}"}
    return found


def render(estimate: dict[str, object], blocked_reason: str | None) -> str:
    lines = [
        "# タスク9 容量を揃えた対照",
        "",
        "状態: PCB、PatchCore、seed 0。0°と±5°の3向きで、保存パッチ数を候補 1,769,472 の 0.1 倍である 176,947 に固定したメモリを1本作った。採点は SERIES の8条件だけで、restore と feature はしていない。しきい値はこのメモリの未変換 calibration 36 枚から取り、テスト後に変えていない。58,982 の二つのメモリは作り直していない。",
        "",
        "## 実行前の見積り",
        "",
        (
            f"空きメモリは {float(estimate['free_ram_bytes']) / 1024**3:.2f} GB、出力先ディスクの空きは {float(estimate['free_disk_bytes']) / 1024**3:.2f} GB だった。"
            f"候補 1,769,472×1536 float32 は {float(estimate['candidate_bytes']) / 1024**3:.2f} GB である。"
            f"58,982 の3向き fit は {float(estimate['previous_fit_seconds']) / 60:.1f} 分だったので、"
            f"176,947 ではその {CORESET_PATCHES / BASELINE_CORESET:.2f} 倍、約 {float(estimate['estimated_fit_seconds']) / 60:.0f} 分を見込んだ。"
            "最近傍探索は保存パッチ数が約3倍なので遅くなる。"
        ),
        "",
    ]
    if "fit_seconds" in estimate:
        lines.extend(
            [
                f"実行した fit は {float(estimate['fit_seconds']):.0f} 秒（{float(estimate['fit_seconds']) / 60:.1f} 分）だった。",
                "",
            ]
        )
    if blocked_reason:
        lines.extend(["## 判定", "", blocked_reason, "", "fit は開始していない。", ""])
        return "\n".join(lines)
    lines.extend(["## 判定", "", str(estimate["sentence"]) + "。", ""])
    lines.extend(_body(estimate))
    text = "\n".join(lines)
    for word in ("改善", "同等", "有意", "優れる"):
        if word in text:
            raise RuntimeError(f"使わない語が入っています: {word}")
    return text


def _body(estimate: dict[str, object]) -> list[str]:
    arms = estimate["arms"]
    lines = [
        (
            f"画像しきい値は、0°だけ {float(estimate['threshold_control']):.3f}、"
            f"3向き 58,982 が {float(estimate['threshold_fixed']):.3f}、"
            f"3向き 176,947 が {float(estimate['threshold_matched']):.3f} である。"
            f"0°だけとの差は、58,982 が {float(estimate['threshold_fixed']) - float(estimate['threshold_control']):+.3f}、"
            f"176,947 が {float(estimate['threshold_matched']) - float(estimate['threshold_control']):+.3f} である。"
        ),
        "",
        "正常の件数は画像しきい値以上で、分子が小さい方が誤検出が少ない。異常の件数は画像しきい値以上で、分子が大きい方が見逃しが少ない。パッチFPRは正常画像ごとの割合の中央値である。",
        "",
        "| 条件 | 0°だけ 58982 正常 | 異常 | パッチFPR | 3向き 58982 正常 | 異常 | パッチFPR | 3向き 176947 正常 | 異常 | パッチFPR |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for condition in CONDITIONS:
        cells = []
        for key, _title, _path in ARMS:
            slot = arms[key][condition]
            cells.append(f"{slot['normal']} | {slot['anomaly']} | {float(slot['patch_fpr_median']):.3f}")
        lines.append(f"| {condition} | " + " | ".join(cells) + " |")
    lines.extend(
        [
            "",
            "±5°の正常誤検出を、0°だけの同じ条件と並べる。",
            "",
        ]
    )
    for condition in ("series_m5", "series_p5"):
        control = arms["control"][condition]
        matched = arms["cap3"][condition]
        relation = "少ない" if matched["normal_detected"] < control["normal_detected"] else "少なくない"
        lines.append(
            f"{condition} の正常は、0°だけ {control['normal']}、3向き 176,947 は {matched['normal']} で、0°だけより{relation}。"
        )
    lines.extend(
        [
            "",
            "## 診断",
            "",
            "176,947 のスコアを、ほかのメモリのしきい値で数えた欄である。正式な動作点は、上の表の自分のしきい値だけである。",
            "",
            "| 条件 | 176947×0°だけのしきい値 正常 | 異常 | 176947×58982の3向きしきい値 正常 | 異常 |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for condition in CONDITIONS:
        at_control = estimate["at_control"][condition]
        at_fixed = estimate["at_fixed"][condition]
        lines.append(
            f"| {condition} | {at_control['normal']} | {at_control['anomaly']} | {at_fixed['normal']} | {at_fixed['anomaly']} |"
        )
    lines.extend(["", "## 四分類", "", "異常画像の内訳である。", ""])
    for key, title, _path in ARMS:
        lines.extend([f"### {title}", "", "| 条件 | 内訳 |", "|---|---|"])
        for condition in CONDITIONS:
            bucket = arms[key][condition]["labels"]
            text = "、".join(f"{label} {count}" for label, count in bucket.items()) or "—"
            lines.append(f"| {condition} | {text} |")
        lines.append("")
    lines.extend(
        [
            "## 読み方",
            "",
            "176,947 は候補数の 0.1 で、結果を見て選んでいない。58,982 は、1向きの候補数の 0.1 を3向きでもそのまま使った数である。判定の「近づく」は、画像しきい値の差の絶対値が 58,982 の3向きより小さく、かつ未変換の異常件数が 0°だけの件数により近いことの両方である。同差は近づいたことにしない。",
            "",
            "22 px の件数はこの表に入れていない。",
            "",
        ]
    )
    return lines


def build(estimate_path: Path, report_dir: Path) -> dict[str, object]:
    estimate = json.loads(estimate_path.read_text(encoding="utf-8"))
    fit_path = estimate_path.with_name("fit.json")
    if fit_path.is_file():
        estimate["fit_seconds"] = float(json.loads(fit_path.read_text(encoding="utf-8"))["fit_seconds"])
    if estimate.get("blocked"):
        text = render(estimate, str(estimate["blocked"]))
        report_dir.mkdir(parents=True, exist_ok=True)
        (report_dir / "REPORT.md").write_text(text, encoding="utf-8")
        return estimate
    arms = {key: _official(path) for key, _title, path in ARMS}
    threshold_control = _threshold(ARMS[0][2])
    threshold_fixed = _threshold(ARMS[1][2])
    threshold_matched = _threshold(ARMS[2][2])
    if round(threshold_control, 3) != 36.325 or round(threshold_fixed, 3) != 38.289:
        raise RuntimeError("58,982 の画像しきい値が既知の 36.325 と 38.289 ではありません。")
    anomaly_control = arms["control"]["sd_original"]["anomaly_detected"]
    anomaly_fixed = arms["augment"]["sd_original"]["anomaly_detected"]
    anomaly_matched = arms["cap3"]["sd_original"]["anomaly_detected"]
    if (anomaly_control, anomaly_fixed) != (66, 54):
        raise RuntimeError(f"未変換の既知件数ではありません: {anomaly_control}, {anomaly_fixed}")
    sentence = capacity_sentence(
        threshold_control,
        threshold_fixed,
        threshold_matched,
        anomaly_control,
        anomaly_fixed,
        anomaly_matched,
    )
    payload = {
        **estimate,
        "arms": arms,
        "threshold_control": threshold_control,
        "threshold_fixed": threshold_fixed,
        "threshold_matched": threshold_matched,
        "patch_threshold_control": _patch_threshold(ARMS[0][2]),
        "patch_threshold_fixed": _patch_threshold(ARMS[1][2]),
        "patch_threshold_matched": _patch_threshold(ARMS[2][2]),
        "at_control": _diagnostic(ARMS[2][2], threshold_control),
        "at_fixed": _diagnostic(ARMS[2][2], threshold_fixed),
        "sentence": sentence,
    }
    report_dir.mkdir(parents=True, exist_ok=True)
    (report_dir / "REPORT.md").write_text(render(payload, None), encoding="utf-8")
    stored = {key: value for key, value in payload.items() if key != "arms"}
    stored["official"] = {
        key: {condition: {field: slot[field] for field in ("normal", "anomaly", "patch_fpr_median")} for condition, slot in arm.items()}
        for key, arm in arms.items()
    }
    (report_dir / "summary.json").write_text(json.dumps(stored, ensure_ascii=False, indent=2), encoding="utf-8")
    return payload


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--estimate", type=Path, default=Path("results_jspe41_cap3/estimate.json"))
    parser.add_argument("--report-dir", type=Path, default=Path("reports/jspe_task9_capacity"))
    args = parser.parse_args()
    payload = build(args.estimate, args.report_dir)
    print(json.dumps({"sentence": payload.get("sentence"), "blocked": payload.get("blocked")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
