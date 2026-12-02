"""Split an official detection change into a threshold move and a score change.

The functions read saved scores. They do not fit a memory bank and they do not
choose a threshold from test counts.
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

SERIES_CONDITIONS = (
    "sd_original",
    "series_m2_5",
    "series_p2_5",
    "series_m5",
    "series_p5",
    "series_m10",
    "series_p10",
)

SENTENCE_THRESHOLD = "正式な動作点での異常検出の低下は、主に校正しきい値の上昇による"
SENTENCE_SCORE = "正式な動作点での異常検出の低下は、スコア自体の低下による"
SENTENCE_SEED = "0°での異常検出の増減は seed に依存する"

# PCB seed 0, checked before this decomposition. Rounded image thresholds and
# the augment scores counted at the control threshold.
KNOWN_PCB0_IMAGE_CONTROL = 36.325
KNOWN_PCB0_IMAGE_AUGMENT = 38.289
KNOWN_PCB0_AUGMENT_AT_CONTROL = {
    ("sd_original", "normal"): (15, 120),
    ("sd_original", "anomaly"): (73, 75),
    ("series_m5", "normal"): (9, 120),
    ("series_m5", "anomaly"): (72, 75),
    ("series_p5", "normal"): (12, 120),
    ("series_p5", "anomaly"): (75, 75),
}


def read_table(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def scores_for(rows: list[dict[str, str]], condition: str, label: str) -> dict[str, float]:
    found: dict[str, float] = {}
    for row in rows:
        if row["condition"] != condition or row["label"] != label:
            continue
        source_id = row["source_id"]
        if source_id in found:
            raise ValueError(f"重複しています: {condition} {label} {source_id}")
        found[source_id] = float(row["reproduction_score"])
    if not found:
        raise ValueError(f"スコアが空です: {condition} label={label}")
    return found


def count_at(scores: dict[str, float], threshold: float) -> tuple[int, int]:
    hits = sum(score >= threshold for score in scores.values())
    return hits, len(scores)


def majority_threshold_shift(threshold_shift: int, dropped: int) -> bool | None:
    """Strict majority. No dropped image has no sentence."""

    if dropped < 0 or threshold_shift < 0 or threshold_shift > dropped:
        raise ValueError(f"不正な内訳です: {threshold_shift}/{dropped}")
    if dropped == 0:
        return None
    return threshold_shift * 2 > dropped


def drop_split(
    control_scores: dict[str, float],
    augment_scores: dict[str, float],
    control_threshold: float,
    augment_threshold: float,
) -> dict[str, object]:
    """Images that leave the official detection, split by the control threshold.

    ``threshold_shift`` is still at or above the control threshold.
    ``score_drop`` is below the control threshold as well.
    """

    if set(control_scores) != set(augment_scores):
        raise ValueError("画像IDがメモリ間で一致しません。")
    shift: list[str] = []
    score: list[str] = []
    gained: list[str] = []
    for source_id in sorted(control_scores):
        control_detected = control_scores[source_id] >= control_threshold
        augment_detected = augment_scores[source_id] >= augment_threshold
        if control_detected and not augment_detected:
            if augment_scores[source_id] >= control_threshold:
                shift.append(source_id)
            else:
                score.append(source_id)
        elif augment_detected and not control_detected:
            gained.append(source_id)
    dropped = len(shift) + len(score)
    return {
        "dropped": dropped,
        "threshold_shift": len(shift),
        "score_drop": len(score),
        "gained": len(gained),
        "majority_threshold_shift": majority_threshold_shift(len(shift), dropped),
        "threshold_shift_ids": shift,
        "score_drop_ids": score,
    }


def sentence_for(majority: bool | None) -> str | None:
    if majority is None:
        return None
    return SENTENCE_THRESHOLD if majority else SENTENCE_SCORE


def opposite_anomaly_signs(delta_seed0: int, delta_seed1: int) -> bool:
    """True when the official anomaly-count changes point in opposite directions."""

    return delta_seed0 * delta_seed1 < 0


def paired_delta(control_scores: dict[str, float], augment_scores: dict[str, float]) -> dict[str, float | int]:
    if set(control_scores) != set(augment_scores):
        raise ValueError("画像IDがメモリ間で一致しません。")
    delta = np.asarray(
        [augment_scores[source_id] - control_scores[source_id] for source_id in sorted(control_scores)],
        dtype=np.float64,
    )
    return {
        "n": int(delta.size),
        "median": float(np.median(delta)),
        "p10": float(np.quantile(delta, 0.10, method="linear")),
        "p90": float(np.quantile(delta, 0.90, method="linear")),
    }


def distribution(values: np.ndarray) -> dict[str, float | int]:
    array = np.asarray(values, dtype=np.float64).reshape(-1)
    if array.size == 0 or not np.isfinite(array).all():
        raise ValueError("分布にするスコアが空か、非有限です。")
    quantiles = np.quantile(array, [0.10, 0.50, 0.90, 0.95], method="linear")
    return {
        "n": int(array.size),
        "median": float(np.median(array)),
        "p10": float(quantiles[0]),
        "p50": float(quantiles[1]),
        "p90": float(quantiles[2]),
        "p95": float(quantiles[3]),
    }


def _anomaly_delta(subject: dict[str, object], condition: str) -> tuple[int, int, int, int, int]:
    row = next(item for item in subject["conditions"] if item["condition"] == condition)
    control_hit, control_n = row["control_anomaly"]
    augment_hit, augment_n = row["augment_anomaly"]
    return augment_hit - control_hit, control_hit, control_n, augment_hit, augment_n


def judgment_paragraphs(subjects: list[dict[str, object]]) -> list[str]:
    """Apply the sentences that were fixed before looking at these tables."""

    by_key = {str(item["key"]): item for item in subjects}
    lines: list[str] = []
    if "pcb_seed0" in by_key and "pcb_seed1" in by_key:
        delta0, c0, n0, a0, m0 = _anomaly_delta(by_key["pcb_seed0"], "sd_original")
        delta1, c1, n1, a1, m1 = _anomaly_delta(by_key["pcb_seed1"], "sd_original")
        counts = (
            f"PCB の未変換（sd_original）の正式な異常検出は、seed 0 が {c0}/{n0} から {a0}/{m0}、"
            f"seed 1 が {c1}/{n1} から {a1}/{m1} である。"
        )
        if opposite_anomaly_signs(delta0, delta1):
            lines.append(f"{counts}増減の向きが逆なので、{SENTENCE_SEED}。片方の seed の向きを結論にしない。")
        else:
            lines.append(f"{counts}増減の向きは逆ではない。{SENTENCE_SEED}、とは書かない。")
    for subject in subjects:
        lines.extend(_subject_paragraphs(subject))
    return lines


def _subject_paragraphs(subject: dict[str, object]) -> list[str]:
    title = str(subject["title"])
    quiet: list[str] = []
    threshold_bits: list[str] = []
    score_bits: list[str] = []
    for row in subject["conditions"]:
        condition = str(row["condition"])
        dropped = int(row["dropped"])
        if dropped == 0:
            quiet.append(condition)
            continue
        bit = f"{condition} {int(row['threshold_shift'])}/{dropped}"
        if row["majority_threshold_shift"] is True:
            threshold_bits.append(bit)
        elif row["majority_threshold_shift"] is False:
            score_bits.append(bit)
        else:
            raise ValueError(f"落ちた枚があるのに過半が未判定です: {title} {condition}")
    lines = []
    if quiet:
        lines.append(
            f"{title} で、正式判定の検出から未検出が 0 枚だった条件は {'、'.join(quiet)} である。"
            "これらの条件に、低下についての二つの文は当てはめない。"
        )
    if threshold_bits:
        lines.append(
            f"{title} では、{SENTENCE_THRESHOLD}。"
            f"しきい値移動が落ちた枚の過半だった条件（しきい値移動/落ちた枚）は、{'、'.join(threshold_bits)} である。"
        )
    if score_bits:
        lines.append(
            f"{title} では、{SENTENCE_SCORE}。"
            f"しきい値移動が過半ではなかった条件（しきい値移動/落ちた枚）は、{'、'.join(score_bits)} である。"
        )
    return lines


def known_pcb0_problems(image_control: float, image_augment: float, cross: dict[tuple[str, str], tuple[int, int]]) -> list[str]:
    problems = []
    if round(image_control, 3) != KNOWN_PCB0_IMAGE_CONTROL:
        problems.append(f"0°だけの画像しきい値 {image_control} は 36.325 になりません。")
    if round(image_augment, 3) != KNOWN_PCB0_IMAGE_AUGMENT:
        problems.append(f"0°と±5°入りの画像しきい値 {image_augment} は 38.289 になりません。")
    for key, expected in KNOWN_PCB0_AUGMENT_AT_CONTROL.items():
        actual = cross.get(key)
        if actual != expected:
            condition, label = key
            problems.append(f"{condition} {label} の交差しきい値は {actual} で、既知の {expected[0]}/{expected[1]} ではありません。")
    return problems
