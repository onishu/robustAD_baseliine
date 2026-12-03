"""Compare image AUROC with the fixed false-alarm operating point.

Xie et al. (ICLR 2023) and Santos et al. (arXiv:2307.10792) report ranking
metrics after putting augmented views in a PatchCore memory. This module
reads saved scores and does not fit, and does not choose a threshold.
The 0.01 band was fixed before these AUROC values were computed.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from robustad.metrics import safe_auroc
from robustad.theme_a.jspe_locus_all import forbidden_words
from robustad.theme_a.threshold_split import count_at, read_table, scores_for

BAND = 0.01
CONDITIONS = ("sd_original", "series_m5", "series_p5")
SENTENCE_HIDES = (
    "画像 AUROC は 0.01 未満しか動かないが、校正しきい値での件数は動く。"
    "Xie らと Santos らの順位指標には、この動作点の変化が出ない。"
)
SENTENCE_AGREES = (
    "画像 AUROC も件数と同じ向きに動く。"
    "順位そのものは先行研究が既に見ている。"
    "先行研究との差は、その変化を正常の誤検出と異常の見逃しに分けたことに限る。"
)
SENTENCE_OPPOSES = (
    "画像 AUROC と校正しきい値の件数は逆向きに動く。"
    "順位指標は、正常の誤検出と異常の見逃しの入れ替わりを隠す。"
)

# Official counts already checked in tasks 9 and 15. A mismatch means the
# reader, not a new result.
KNOWN = {
    ("seed0", "control", "sd_original", "anomaly"): (66, 75),
    ("seed0", "augment", "sd_original", "anomaly"): (54, 75),
    ("seed0", "control", "series_m5", "normal"): (81, 120),
    ("seed0", "cap3", "series_m5", "normal"): (9, 120),
    ("seed0", "cap3", "series_p5", "normal"): (12, 120),
    ("seed0", "cap3", "sd_original", "anomaly"): (69, 75),
    ("seed1", "control", "sd_original", "anomaly"): (62, 75),
    ("seed1", "augment", "sd_original", "anomaly"): (66, 75),
    ("seed1", "cap3", "series_m5", "normal"): (9, 120),
    ("seed1", "cap3", "series_p5", "normal"): (11, 120),
    ("seed1", "cap3", "sd_original", "anomaly"): (68, 75),
}


def relation(count_delta: int, auroc_delta: float, *, lower_count_is_better: bool) -> str:
    """Relate one operating-point change to the image-AUROC change.

    ``lower_count_is_better`` is true for normal false alarms. Anomaly
    detections are better when the count rises. Image AUROC is better when
    it rises. A move inside ±0.01 is treated as the ranking metric staying put.
    """

    if not np.isfinite(auroc_delta):
        raise ValueError("AUROC の差が有限ではありません。")
    ranking_still = abs(auroc_delta) < BAND
    if count_delta == 0 and ranking_still:
        return "still"
    if count_delta != 0 and ranking_still:
        return "hides"
    if count_delta == 0:
        return "ranking_only"
    count_better = count_delta < 0 if lower_count_is_better else count_delta > 0
    ranking_better = auroc_delta >= BAND
    if count_better == ranking_better:
        return "agrees"
    return "opposes"


def axis_paragraph(correction: list[dict[str, object]], environment: list[dict[str, object]]) -> str | None:
    """Prose for the observed pattern. Returns None when the pattern is different."""

    misses = [row for row in correction if row["measure"] == "未変換の異常件数"]
    alarms = [row for row in correction if "正常件数" in str(row["measure"])]
    if not misses or not alarms:
        return None
    if any(row["relation"] != "hides" for row in misses):
        return None
    if any(row["relation"] != "agrees" for row in alarms):
        return None
    minus = [row for row in environment if row["angle"] == "−5°"]
    plus = [row for row in environment if row["angle"] == "+5°"]
    if any(row["relation"] != "hides" for row in minus) or any(row["relation"] != "agrees" for row in plus):
        return None
    fixed = next((row for row in misses if row["seed"] == "seed0" and "58982" in str(row["contrast"])), None)
    shifted = next((row for row in minus if row["seed"] == "seed0"), None)
    if fixed is None or shifted is None:
        return None
    miss_deltas = [float(row["auroc_delta"]) for row in misses]
    return (
        f"未変換の異常件数は、向きを入れた {len(misses)} 対のすべてで動くが、画像 AUROC の差は "
        f"{min(miss_deltas):+.3f} から {max(miss_deltas):+.3f} で、固定した 0.01 未満である。"
        "seed 0 で保存パッチを 58,982 のままにすると、異常は "
        f"{fixed['count_left']}/{fixed['count_n']} から {fixed['count_right']}/{fixed['count_n']} へ動き、AUROC は "
        f"{float(fixed['auroc_left']):.3f} から {float(fixed['auroc_right']):.3f} である。"
        "±5° の正常件数は減り、その AUROC は上がる。こちらの順位は同じ向きであり、Xie らと Santos らが報告している種類の変化である。"
        "補正する前の −5° では、正常が "
        f"{shifted['normal_left']}/{shifted['normal_n']} から {shifted['normal_right']}/{shifted['normal_n']} へ増えても、"
        f"seed 0 の AUROC は {float(shifted['auroc_left']):.3f} から {float(shifted['auroc_right']):.3f} で 0.01 未満である。"
        "+5° の AUROC は下がり、順位にも出る。"
    )


def summary_sentence(labels: list[str]) -> str:
    """One sentence for the correction contrasts. Unchanged cells are ignored."""

    changed = [label for label in labels if label != "still"]
    if not changed:
        raise ValueError("比較する変化がありません。")
    if all(label == "hides" for label in changed):
        return SENTENCE_HIDES
    if all(label == "agrees" for label in changed):
        return SENTENCE_AGREES
    if all(label == "opposes" for label in changed):
        return SENTENCE_OPPOSES
    return "mixed"


def _paired_scores(path: Path, condition: str) -> tuple[np.ndarray, np.ndarray, float]:
    rows = read_table(path / "tables" / "images.csv")
    normal = scores_for(rows, condition, "0")
    anomaly = scores_for(rows, condition, "1")
    threshold = float(rows[0]["image_threshold"])
    for row in rows:
        if row["condition"] != condition:
            continue
        if abs(float(row["image_threshold"]) - threshold) > 1e-6:
            raise RuntimeError(f"しきい値が行ごとに違います: {path} {condition}")
        detected = row["detected"] == "True"
        recomputed = float(row["reproduction_score"]) >= threshold
        if detected != recomputed:
            raise RuntimeError(f"保存された合否とスコアが違います: {row['source_id']} {condition}")
    labels = np.asarray([0] * len(normal) + [1] * len(anomaly), dtype=np.int32)
    scores = np.asarray(
        [normal[key] for key in sorted(normal)] + [anomaly[key] for key in sorted(anomaly)],
        dtype=np.float64,
    )
    return labels, scores, threshold


def _cell(path: Path, condition: str) -> dict[str, object]:
    labels, scores, threshold = _paired_scores(path, condition)
    normal_scores = {str(index): float(score) for index, score in enumerate(scores[labels == 0])}
    anomaly_scores = {str(index): float(score) for index, score in enumerate(scores[labels == 1])}
    normal_hits, normal_n = count_at(normal_scores, threshold)
    anomaly_hits, anomaly_n = count_at(anomaly_scores, threshold)
    return {
        "auroc": safe_auroc(labels, scores),
        "normal_detected": normal_hits,
        "normal": normal_n,
        "anomaly_detected": anomaly_hits,
        "anomaly": anomaly_n,
        "threshold": threshold,
    }


def _check_known(seed: str, arm: str, condition: str, kind: str, hits: int, total: int) -> None:
    expected = KNOWN.get((seed, arm, condition, kind))
    if expected is None:
        return
    if (hits, total) != expected:
        raise RuntimeError(f"既知件数と違います: {seed} {arm} {condition} {kind} {hits}/{total}")


def load_seed(seed: str, root: Path, cap3: Path) -> dict[str, dict[str, dict[str, object]]]:
    arms = {
        "control": root / "control",
        "augment": root / "augment",
        "cap3": cap3,
    }
    found: dict[str, dict[str, dict[str, object]]] = {}
    for arm, path in arms.items():
        found[arm] = {}
        for condition in CONDITIONS:
            cell = _cell(path, condition)
            _check_known(seed, arm, condition, "normal", int(cell["normal_detected"]), int(cell["normal"]))
            _check_known(seed, arm, condition, "anomaly", int(cell["anomaly_detected"]), int(cell["anomaly"]))
            found[arm][condition] = cell
    return found


def correction_rows(seed: str, arms: dict[str, dict[str, dict[str, object]]]) -> list[dict[str, object]]:
    """Contrasts that add views. The left side is the 0°-only memory."""

    specs = (
        ("3向き 58982 − 0°だけ", "augment"),
        ("3向き 176947 − 0°だけ", "cap3"),
    )
    questions = (
        ("sd_original", "anomaly_detected", False, "未変換の異常件数"),
        ("series_m5", "normal_detected", True, "−5°の正常件数"),
        ("series_p5", "normal_detected", True, "+5°の正常件数"),
    )
    rows = []
    for contrast, arm in specs:
        for condition, field, lower_is_better, title in questions:
            left = arms["control"][condition]
            right = arms[arm][condition]
            count_delta = int(right[field]) - int(left[field])
            auroc_delta = float(right["auroc"]) - float(left["auroc"])
            rows.append(
                {
                    "seed": seed,
                    "contrast": contrast,
                    "measure": title,
                    "condition": condition,
                    "count_left": int(left[field]),
                    "count_right": int(right[field]),
                    "count_n": int(left["normal"] if "正常" in title else left["anomaly"]),
                    "count_delta": count_delta,
                    "auroc_left": float(left["auroc"]),
                    "auroc_right": float(right["auroc"]),
                    "auroc_delta": auroc_delta,
                    "relation": relation(count_delta, auroc_delta, lower_count_is_better=lower_is_better),
                }
            )
    return rows


def environment_rows(seed: str, arms: dict[str, dict[str, dict[str, object]]]) -> list[dict[str, object]]:
    """0°-only memory. ±5° against the untransformed images of the same memory."""

    base = arms["control"]["sd_original"]
    rows = []
    for condition, title in (("series_m5", "−5°"), ("series_p5", "+5°")):
        other = arms["control"][condition]
        count_delta = int(other["normal_detected"]) - int(base["normal_detected"])
        auroc_delta = float(other["auroc"]) - float(base["auroc"])
        rows.append(
            {
                "seed": seed,
                "angle": title,
                "normal_left": int(base["normal_detected"]),
                "normal_right": int(other["normal_detected"]),
                "normal_n": int(base["normal"]),
                "count_delta": count_delta,
                "auroc_left": float(base["auroc"]),
                "auroc_right": float(other["auroc"]),
                "auroc_delta": auroc_delta,
                "relation": relation(count_delta, auroc_delta, lower_count_is_better=True),
            }
        )
    return rows


def _fmt_auroc(value: float) -> str:
    return f"{value:.3f}"


def _fmt_delta(value: float) -> str:
    return f"{value:+.3f}"


def render(
    correction: list[dict[str, object]],
    environment: list[dict[str, object]],
    sentence: str,
    axis: str | None = None,
) -> str:
    lines = [
        "# タスク18 順位指標と校正しきい値",
        "",
        "状態: fit はしていない。PCB、PatchCore、41 px の保存済み画像スコアを読んだ。対象は未変換と ±5° だけである。画像 AUROC は、その条件の正常 120 枚と異常 75 枚のスコアから計算した。しきい値は各メモリの未変換 calibration 36 枚のままである。0.01 は、この AUROC を計算する前に固定した記述上の区切りである。",
        "",
        "軸は二つである。撮影条件が面内で ±5° 変わると、0°だけのメモリは正常を異常と誤りやすい。その誤りを減らすために 0°と±5°をメモリへ入れると、未変換の異常を見逃しうる。先行研究の Xie ら（ICLR 2023）と Santos ら（arXiv:2307.10792）は、拡張をメモリに入れた効果を画像の順位指標で見ている。ここでは、同じ保存スコアについて、順位と校正しきい値の件数が同じ向きかを見る。",
        "",
        "## 判定",
        "",
        sentence,
        "",
    ]
    if axis is not None:
        lines.extend([axis, ""])
    lines.extend(
        [
            "この表は新しい検出器を作らない。回転をメモリに入れること自体は Xie らの Aug.(R) が、拡張とコアセット量を同時に変えることは Santos らが、既に画像の順位指標で報告している。村上ら（精密工学会誌 91 巻 5 号、2025）は、回転で PaDiM と PatchCore の異常度が上がることを示し、別の異常度で AUROC を上げている。今回の差は、その順位が、正常の誤検出と異常の見逃しのどちらとして動いたかである。",
        "",
        "## 補正の前後",
        "",
        "件数の差は、右のメモリから 0°だけを引いた値である。正常件数の負は誤検出が減る向き、異常件数の負は見逃しが増える向きである。AUROC の正は、正常と異常の順位が分かれる向きである。関係は、件数が動いて AUROC の絶対差が 0.01 未満なら「順位は隠す」、その望ましい向きが一致すれば「同じ向き」、逆なら「逆向き」である。",
        "",
        "| seed | 対 | 量 | 0°だけ | 右 | 件数差 | AUROC 0°だけ | AUROC 右 | AUROC差 | 関係 |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---|",
        ]
    )
    for row in correction:
        lines.append(
            f"| {row['seed']} | {row['contrast']} | {row['measure']} | {row['count_left']}/{row['count_n']} | "
            f"{row['count_right']}/{row['count_n']} | {row['count_delta']:+d} | {_fmt_auroc(float(row['auroc_left']))} | "
            f"{_fmt_auroc(float(row['auroc_right']))} | {_fmt_delta(float(row['auroc_delta']))} | {row['relation']} |"
        )
    lines.extend(
        [
            "",
            "## 補正する前の環境変化",
            "",
            "0°だけのメモリで、未変換から ±5° へ移った正常件数である。正の件数差は、正常を異常と誤る枚が増える向きである。",
            "",
            "| seed | 角度 | 未変換の正常 | ±5°の正常 | 件数差 | 未変換 AUROC | ±5° AUROC | AUROC差 | 関係 |",
            "|---|---|---:|---:|---:|---:|---:|---:|---|",
        ]
    )
    for row in environment:
        lines.append(
            f"| {row['seed']} | {row['angle']} | {row['normal_left']}/{row['normal_n']} | {row['normal_right']}/{row['normal_n']} | "
            f"{row['count_delta']:+d} | {_fmt_auroc(float(row['auroc_left']))} | {_fmt_auroc(float(row['auroc_right']))} | "
            f"{_fmt_delta(float(row['auroc_delta']))} | {row['relation']} |"
        )
    lines.extend(
        [
            "",
            "## 読み方",
            "",
            "画像 AUROC はしきい値を動かした順位である。校正しきい値の件数は、未変換の calibration 36 枚で一度決めた点である。順位が動いても、その点が正常の誤検出と異常の見逃しのどちらへ動いたかは順位だけでは決まらない。パッチやセルは画像の独立な標本にしていない。22 px の件数はこの表に入れていない。金属部品と実撮影はこの表に入れていない。",
            "",
        ]
    )
    text = "\n".join(lines)
    found = forbidden_words(text)
    if found:
        raise RuntimeError(f"使わない語が入っています: {found}")
    return text


def write_report(report_dir: Path) -> dict[str, object]:
    seeds = (
        ("seed0", Path("results_jspe41"), Path("results_jspe41_cap3")),
        ("seed1", Path("results_jspe41_seed1"), Path("results_jspe41_seed1_cap3")),
    )
    correction: list[dict[str, object]] = []
    environment: list[dict[str, object]] = []
    for seed, root, cap3 in seeds:
        arms = load_seed(seed, root, cap3)
        correction.extend(correction_rows(seed, arms))
        environment.extend(environment_rows(seed, arms))
    sentence = summary_sentence([str(row["relation"]) for row in correction])
    if sentence == "mixed":
        hidden = [f"{row['seed']} {row['contrast']} {row['measure']}" for row in correction if row["relation"] == "hides"]
        opposed = [f"{row['seed']} {row['contrast']} {row['measure']}" for row in correction if row["relation"] == "opposes"]
        agreed = [f"{row['seed']} {row['contrast']} {row['measure']}" for row in correction if row["relation"] == "agrees"]
        parts = []
        if hidden:
            parts.append("順位が隠すのは、" + "、".join(hidden) + "である。")
        if opposed:
            parts.append("逆向きなのは、" + "、".join(opposed) + "である。")
        if agreed:
            parts.append("同じ向きなのは、" + "、".join(agreed) + "である。")
        parts.append("件数だけが動く箇所では、Xie らと Santos らの順位指標にこの動作点の変化が出ない。同じ向きの箇所では、順位そのものは先行研究が既に見ている。")
        sentence = "".join(parts)
    text = render(correction, environment, sentence, axis_paragraph(correction, environment))
    report_dir.mkdir(parents=True, exist_ok=True)
    (report_dir / "REPORT.md").write_text(text, encoding="utf-8")
    payload = {"sentence": sentence, "correction": correction, "environment": environment}
    (report_dir / "summary.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return payload


def main() -> None:
    payload = write_report(Path("reports/jspe_task18_ranking"))
    print(payload["sentence"])


if __name__ == "__main__":
    main()
