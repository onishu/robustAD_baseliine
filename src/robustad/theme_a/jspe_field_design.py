"""Choose a memory angle from field estimates without labels or detection scores.

The 90% point is rounded to one decimal before any memory is fit. The margin is
the smallest integer that keeps fill outside the listed angle sequences.
"""

from __future__ import annotations

import math
from decimal import Decimal, ROUND_HALF_UP

import numpy as np

from robustad.theme_a.jspe_field_restore import SENTENCE_ANGLE, SENTENCE_REMAINS
from robustad.theme_b.geometry import geometric_margin

SENTENCE_DROPS = "現場画像から推定した角度範囲でメモリの向きを決めると、実撮影 Rotation の正常パッチの過反応が下がる"
SENTENCE_STAYS = "推定した角度範囲を入れても、実撮影 Rotation の正常パッチの過反応は残る"
ANGLE_LIMIT = 20.0
CORESET_PATCHES = 176947


def split_by_filename(ids: list[str]) -> tuple[list[str], list[str]]:
    """Even positions, starting at 0, are adaptation. Odd positions are evaluation."""

    ordered = sorted(ids)
    adaptation = [name for index, name in enumerate(ordered) if index % 2 == 0]
    evaluation = [name for index, name in enumerate(ordered) if index % 2 == 1]
    return adaptation, evaluation


def split_rotation(stems_by_label: dict[int, list[str]]) -> dict[str, list[str]]:
    """Split normals and anomalies separately, then keep the two roles apart."""

    found = {"adaptation": [], "evaluation": []}
    for label in (0, 1):
        adaptation, evaluation = split_by_filename(stems_by_label[label])
        found["adaptation"].extend(adaptation)
        found["evaluation"].extend(evaluation)
    if set(found["adaptation"]) & set(found["evaluation"]):
        raise ValueError("適応用と評価用が重なっています。")
    return found


def adaptation_angles(rows: list[dict[str, str]], adaptation_ids: list[str]) -> list[float]:
    """Successful estimates of the adaptation images. Evaluation rows are ignored."""

    wanted = set(adaptation_ids)
    seen: set[str] = set()
    angles = []
    for row in rows:
        if row["condition"] != "field" or row["source_id"] not in wanted:
            continue
        if row["source_id"] in seen:
            raise ValueError(f"適応用の推定が重複しています: {row['source_id']}")
        seen.add(row["source_id"])
        if row["failed"] == "False" and row["estimated_degrees"] != "":
            angles.append(float(row["estimated_degrees"]))
    if seen != wanted:
        missing = sorted(wanted - seen)
        raise ValueError(f"適応用の推定がありません: {missing[:5]}")
    return angles


def round_half_up_tenth(value: float) -> float:
    """One decimal place, half away from zero for a positive quantile."""

    if value < 0:
        raise ValueError(f"角度の分位点が負です: {value}")
    quantized = Decimal(str(value)).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP)
    return float(quantized)


def design_angle(degrees: list[float]) -> dict[str, float]:
    if not degrees:
        raise ValueError("適応用の成功した推定角がありません。")
    p90 = float(np.quantile(np.abs(np.asarray(degrees, dtype=np.float64)), 0.9, method="linear"))
    return {"p90": p90, "angle": round_half_up_tenth(p90)}


def angle_within_limit(angle: float) -> bool:
    return float(angle) <= ANGLE_LIMIT


def margin_angles(angle: float) -> tuple[tuple[float, ...], ...]:
    value = float(angle)
    return ((-value,), (value,), (-value, value), (value, -value), (-10.0,), (10.0,))


def score_angles(angle: float) -> tuple[tuple[float, ...], ...]:
    value = float(angle)
    return ((), (-5.0,), (5.0,), (-value,), (value,))


def minimum_margin(angle: float, probe) -> int:
    """Smallest margin whose probe is true for every required angle list."""

    lists = margin_angles(angle)
    margin = geometric_margin(max(abs(float(angle)), 10.0))
    if all(probe(angles, margin) for angles in lists):
        while margin > 0 and all(probe(angles, margin - 1) for angles in lists):
            margin -= 1
        return margin
    limit = max(margin + 80, 160)
    while margin < limit:
        margin += 1
        if all(probe(angles, margin) for angles in lists):
            return margin
    raise RuntimeError(f"余白が {limit} px 以内にありません。")


def design_views(angle: float) -> tuple[dict[str, object], ...]:
    value = float(angle)
    return (
        {"view_id": 0, "angle_degrees": 0.0, "reflect_pad": False},
        {"view_id": 1, "angle_degrees": -value, "reflect_pad": True},
        {"view_id": 2, "angle_degrees": value, "reflect_pad": True},
    )


def design_decision(design_median: float, reference_median: float) -> str:
    """The design median has to be at most half the ±5° memory on the same images."""

    if design_median < 0 or reference_median < 0:
        raise ValueError(f"パッチ誤検出率が負です: {design_median}, {reference_median}")
    if design_median <= 0.5 * reference_median:
        return SENTENCE_DROPS
    return SENTENCE_STAYS


def decisions_conflict(restore_sentence: str, design_sentence: str) -> bool:
    """Opposite claims about whether angle accounts for the field over-reaction."""

    if restore_sentence == SENTENCE_ANGLE and design_sentence == SENTENCE_STAYS:
        return True
    if restore_sentence == SENTENCE_REMAINS and design_sentence == SENTENCE_DROPS:
        return True
    return False


def coreset_count() -> int:
    count = int(144 * 3 * 64 * 64 * 0.1)
    if count != CORESET_PATCHES:
        raise RuntimeError(f"保存パッチ数が 176,947 ではありません: {count}")
    return count


def opening_text(*, n_adaptation: int, n_success: int, p90: float, angle: float) -> str:
    return (
        f"適応用は {n_adaptation} 枚、そのうち推定に成功したのは {n_success} 枚である。"
        f"成功例の絶対角の 90% 分位点は {p90:.6f}° で、小数1桁に四捨五入した角度 a は {angle:.1f}° である。"
    )
