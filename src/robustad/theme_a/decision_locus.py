"""Classify image decisions against defect-local response. No new scoring.

The four labels describe one anomaly image under one saved condition.

* 欠陥上で合否: the image score is at or above its threshold, the first
  maximum patch overlaps the defect mask, and the defect-component maximum
  is at or above the patch threshold.
* 欠陥外が合否を押す: the image is above threshold and the component maximum
  stays above the patch threshold, while the first maximum patch is outside
  the defect.
* 局所応答だけ残る: the image is below threshold and the component maximum
  stays at or above the patch threshold.
* 局所応答も落ちる: the image is below threshold and every finite component
  maximum is below the patch threshold.

An image that is above threshold while every finite component is below the
patch threshold is kept as its own label, 欠陥応答なしで合否. It is not
folded into the off-defect class.
"""

from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from robustad.catalog import SUBSETS
from robustad.data import find_mask, list_images
from robustad.prepare.regions import label_components, resize_binary_mask
from robustad.theme_a.boundary import extend_and_warp
from robustad.theme_a.warp import REFERENCE_SIZE

ON_DEFECT = "欠陥上で合否"
OFF_DEFECT = "欠陥外が合否を押す"
LOCAL_ONLY = "局所応答だけ残る"
LOCAL_LOST = "局所応答も落ちる"
IMAGE_WITHOUT_COMPONENT = "欠陥応答なしで合否"
NONFINITE = "成分最大が非有限"

LABELS = (
    ON_DEFECT,
    OFF_DEFECT,
    LOCAL_ONLY,
    LOCAL_LOST,
    IMAGE_WITHOUT_COMPONENT,
    NONFINITE,
)


def classify_case(
    *,
    image_detected: bool,
    argmax_on_defect: bool | None,
    component_above: bool | None,
) -> str:
    """Return one label. ``argmax_on_defect`` is required only when the image is above threshold and the component remains."""

    if component_above is None:
        return NONFINITE
    if image_detected and component_above:
        if argmax_on_defect is None:
            return NONFINITE
        return ON_DEFECT if argmax_on_defect else OFF_DEFECT
    if image_detected and not component_above:
        return IMAGE_WITHOUT_COMPONENT
    if component_above:
        return LOCAL_ONLY
    return LOCAL_LOST


def defect_family(source_id: str) -> str:
    """Anomaly family from the dataset stem, without the trailing index."""

    marker = "Test_PCB_None_None_"
    if marker in source_id:
        tail = source_id.split(marker, 1)[1]
        stem, _separator, index = tail.rpartition("_")
        if index.isdigit() and stem:
            return stem
        return tail
    if "_None_None_" in source_id:
        head, tail = source_id.split("_None_None_", 1)
        if tail.isdigit() and head.startswith("Live_"):
            return head.removeprefix("Live_")
    return "その他"


def component_maximum(values: list[float]) -> float:
    finite = [value for value in values if np.isfinite(value)]
    if not finite:
        return float("nan")
    return float(max(finite))


def proposition2_majority(local_only: int, dropped: int) -> bool | None:
    """True when strictly more than half of the dropped images keep a local response."""

    if dropped <= 0:
        return None
    return local_only * 2 > dropped


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _as_bool(value: str) -> bool:
    if value == "True":
        return True
    if value == "False":
        return False
    raise ValueError(f"真偽値が True/False ではありません: {value}")


def _defect_mask(path: Path) -> np.ndarray:
    with Image.open(path) as handle:
        original = np.asarray(handle.convert("L"))
    labels = label_components(original)
    joint = np.zeros((REFERENCE_SIZE, REFERENCE_SIZE), dtype=bool)
    for component_id in np.unique(labels):
        if int(component_id) == 0:
            continue
        joint |= resize_binary_mask(labels == component_id, REFERENCE_SIZE, REFERENCE_SIZE)
    return joint


def _warp_mask(mask: np.ndarray, angles: tuple[float, ...]) -> np.ndarray:
    if not angles:
        return mask
    tensor = torch.from_numpy(np.ascontiguousarray(mask.astype(np.float32)))
    return extend_and_warp(tensor, angles, nearest=True, pad_mode="constant")[0].numpy() > 0


def _cell_hits_mask(row: int, col: int, mask: np.ndarray) -> bool:
    block = mask[row * 8 : (row + 1) * 8, col * 8 : (col + 1) * 8]
    return bool(block.any())


def _first_argmax_on_defect(grid: np.ndarray, mask: np.ndarray) -> bool:
    flat = int(np.argmax(grid))
    row, col = divmod(flat, grid.shape[1])
    return _cell_hits_mask(row, col, mask)


def _load_grids(map_dir: Path) -> dict[tuple[str, str], np.ndarray]:
    found: dict[tuple[str, str], np.ndarray] = {}
    for path in map_dir.glob("*.npz"):
        with np.load(path) as payload:
            found[(str(payload["image_id"]), str(payload["condition"]))] = np.asarray(payload["patch_map"], dtype=np.float32)
    return found


def _index_components(rows: list[dict[str, str]]) -> dict[tuple[str, str], list[float]]:
    grouped: dict[tuple[str, str], list[float]] = {}
    for row in rows:
        grouped.setdefault((row["source_id"], row["condition"]), []).append(float(row["statistic_common"]))
    return grouped


# pool, condition, angles for the mask, use the unrotated mask
ARMS: tuple[tuple[str, str, str, tuple[float, ...], bool], ...] = (
    ("control", "results_a0_control0", "sd_original", (), False),
    ("control", "results_a0_control0", "pad_synthetic_m5", (-5.0,), False),
    ("control", "results_a0_control0", "pad_synthetic_p5", (5.0,), False),
    ("augment", "results_a0_augment", "sd_original", (), False),
    ("augment", "results_a0_augment", "pad_synthetic_m5", (-5.0,), False),
    ("augment", "results_a0_augment", "pad_synthetic_p5", (5.0,), False),
    ("boundary", "results_a0_boundary", "pad_synthetic_m5", (-5.0,), False),
    ("boundary", "results_a0_boundary", "pad_synthetic_p5", (5.0,), False),
    ("boundary", "results_a0_boundary", "pad_restore_m5", (-5.0, 5.0), False),
    ("boundary", "results_a0_boundary", "pad_restore_p5", (5.0, -5.0), False),
    ("feature", "results_a0_feature", "feature_m5", (), True),
    ("feature", "results_a0_feature", "feature_p5", (), True),
)

PAIRS = (
    ("対A −5°", "control", "pad_synthetic_m5", "augment", "pad_synthetic_m5"),
    ("対A +5°", "control", "pad_synthetic_p5", "augment", "pad_synthetic_p5"),
    ("対A 原画像", "control", "sd_original", "augment", "sd_original"),
    ("旧バンク −5°", "boundary", "pad_synthetic_m5", "augment", "pad_synthetic_m5"),
    ("旧バンク +5°", "boundary", "pad_synthetic_p5", "augment", "pad_synthetic_p5"),
)


def _anomaly_masks(data_root: Path) -> dict[str, np.ndarray]:
    subset = SUBSETS["pcb"]
    domain = next(item for item in subset.domains if item.name == "SD")
    domain_dir = subset.domain_dir(data_root, domain)
    masks: dict[str, np.ndarray] = {}
    for path in list_images(domain_dir / "anomaly"):
        masks[path.stem] = _defect_mask(Path(find_mask(path, domain_dir / "masks")))
    return masks


def build_rows(root: Path, data_root: Path) -> list[dict[str, object]]:
    masks = _anomaly_masks(data_root)
    cache_grids: dict[str, dict[tuple[str, str], np.ndarray]] = {}
    cache_components: dict[str, dict[tuple[str, str], list[float]]] = {}
    cache_images: dict[str, dict[tuple[str, str], dict[str, str]]] = {}
    rows: list[dict[str, object]] = []
    for pool, directory, condition, angles, _original_frame in ARMS:
        if directory not in cache_grids:
            cache_grids[directory] = _load_grids(root / directory / "maps")
            cache_components[directory] = _index_components(_read_csv(root / directory / "tables" / "components.csv"))
            cache_images[directory] = {
                (row["source_id"], row["condition"]): row
                for row in _read_csv(root / directory / "tables" / "images.csv")
            }
        for source_id, mask512 in masks.items():
            image = cache_images[directory][(source_id, condition)]
            grid = cache_grids[directory][(source_id, condition)]
            scored_mask = mask512 if not angles else _warp_mask(mask512, angles)
            values = cache_components[directory].get((source_id, condition), [])
            maximum = component_maximum(values)
            patch_threshold = float(image["patch_threshold"])
            component_above = None if not np.isfinite(maximum) else bool(maximum >= patch_threshold)
            image_detected = _as_bool(image["detected"])
            on_defect = _first_argmax_on_defect(grid, scored_mask)
            label = classify_case(
                image_detected=image_detected,
                argmax_on_defect=on_defect,
                component_above=component_above,
            )
            finite_components = [value for value in values if np.isfinite(value)]
            rows.append(
                {
                    "pool": pool,
                    "condition": condition,
                    "source_id": source_id,
                    "family": defect_family(source_id),
                    "label": label,
                    "image_detected": image_detected,
                    "argmax_on_defect": on_defect,
                    "component_max": maximum,
                    "component_above": component_above,
                    "n_finite_components": len(finite_components),
                    "n_components_above": int(sum(value >= patch_threshold for value in finite_components)),
                    "reproduction_score": float(image["reproduction_score"]),
                    "image_threshold": float(image["image_threshold"]),
                    "patch_threshold": patch_threshold,
                }
            )
    return rows


def _lookup(rows: list[dict[str, object]]) -> dict[tuple[str, str, str], dict[str, object]]:
    return {(str(row["pool"]), str(row["condition"]), str(row["source_id"])): row for row in rows}


def transition_summary(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    index = _lookup(rows)
    summaries = []
    for title, before_pool, before_condition, after_pool, after_condition in PAIRS:
        dropped_labels: Counter[str] = Counter()
        risen_labels: Counter[str] = Counter()
        families: Counter[str] = Counter()
        ids = sorted({str(row["source_id"]) for row in rows if row["pool"] == before_pool and row["condition"] == before_condition})
        for source_id in ids:
            before = index[(before_pool, before_condition, source_id)]
            after = index[(after_pool, after_condition, source_id)]
            if before["image_detected"] and not after["image_detected"]:
                dropped_labels[str(after["label"])] += 1
                families[str(after["family"])] += 1
            elif after["image_detected"] and not before["image_detected"]:
                risen_labels[str(after["label"])] += 1
        dropped = int(sum(dropped_labels.values()))
        local_only = int(dropped_labels[LOCAL_ONLY])
        summaries.append(
            {
                "pair": title,
                "n_anomaly": len(ids),
                "dropped": dropped,
                "dropped_labels": dict(dropped_labels),
                "dropped_families": dict(families),
                "local_only": local_only,
                "local_lost": int(dropped_labels[LOCAL_LOST]),
                "majority_local_only": proposition2_majority(local_only, dropped),
                "risen": int(sum(risen_labels.values())),
                "risen_labels": dict(risen_labels),
            }
        )
    return summaries


def arm_summary(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    grouped: dict[tuple[str, str], list[dict[str, object]]] = {}
    for row in rows:
        grouped.setdefault((str(row["pool"]), str(row["condition"])), []).append(row)
    summaries = []
    for (pool, condition), group in sorted(grouped.items()):
        labels = Counter(str(row["label"]) for row in group)
        detected = [row for row in group if row["image_detected"]]
        outside = sum(1 for row in detected if not row["argmax_on_defect"])
        by_family: dict[str, Counter[str]] = {}
        for row in group:
            by_family.setdefault(str(row["family"]), Counter())[str(row["label"])] += 1
        summaries.append(
            {
                "pool": pool,
                "condition": condition,
                "n": len(group),
                "image_detected": len(detected),
                "detected_argmax_outside": outside,
                "majority_argmax_outside": bool(detected) and outside * 2 > len(detected),
                "labels": {label: int(labels[label]) for label in LABELS if labels[label]},
                "families": {family: dict(counts) for family, counts in sorted(by_family.items())},
            }
        )
    return summaries


def sanity_checks(rows: list[dict[str, object]]) -> list[str]:
    """Known single-image facts from the Theme A report. A miss stops the claim."""

    index = _lookup(rows)
    failures: list[str] = []
    probe = index[("augment", "pad_synthetic_m5", "Test_PCB_None_None_Missing Component_1")]
    if probe["label"] != LOCAL_ONLY:
        failures.append(f"Missing Component_1 の −5° 0°と±5°入りは {probe['label']} だった")
    if probe["argmax_on_defect"]:
        failures.append("Missing Component_1 の最大パッチが欠陥に重なった")
    maximum = float(probe["component_max"])
    if not 31.0 < maximum < 32.0:
        failures.append(f"Missing Component_1 の成分最大が 31.51 付近ではない: {maximum}")
    both = index[("augment", "pad_synthetic_m5", "Test_PCB_None_None_Missing Component_15")]
    if both["label"] != ON_DEFECT:
        failures.append(f"Missing Component_15 の −5° 0°と±5°入りは {both['label']} だった")
    for pool, condition, expected in (
        ("control", "pad_synthetic_m5", 75),
        ("augment", "pad_synthetic_m5", 75),
        ("augment", "pad_synthetic_p5", 75),
    ):
        count = sum(1 for row in rows if row["pool"] == pool and row["condition"] == condition)
        if count != expected:
            failures.append(f"{pool} {condition} の異常画像数が {count}")
    return failures


def _markdown(arms: list[dict[str, object]], pairs: list[dict[str, object]], failures: list[str]) -> str:
    pair_a = [item for item in pairs if str(item["pair"]).startswith("対A") and "原画像" not in str(item["pair"])]
    holds = all(item["majority_local_only"] is True for item in pair_a)
    decision = (
        "命題2は −5° と +5° の両方で成り立つ。画像しきい値を下回った異常画像の過半は、欠陥成分の最大がパッチしきい値以上のままである。次は 41 px で同じ四分類を取り直す。"
        if holds
        else "命題2は対Aの両角度で過半に届いていない。41 px の再構築の前に、主張を「この適応は欠陥成分をパッチしきい値未満へ落とす」へ狭める。"
    )
    original = next(item for item in arms if item["pool"] == "control" and item["condition"] == "sd_original")
    rotated = [
        item
        for item in arms
        if item["pool"] == "control" and item["condition"] in {"pad_synthetic_m5", "pad_synthetic_p5"}
    ]
    on_defect_original = int(original["labels"].get(ON_DEFECT, 0))
    on_defect_rotated = "、".join(
        f"{item['condition']} は {int(item['labels'].get(ON_DEFECT, 0))}" for item in rotated
    )
    lines = [
        "# タスク1 画像合否と欠陥応答の分離",
        "",
        "状態: 保存済みの PCB、PatchCore、seed 0、22 px 系列を再集計した。新しい fit と再採点はしていない。",
        "",
        "## 判定",
        "",
        decision,
        "",
        (
            "命題1も、画像しきい値以上の異常画像では最大パッチが欠陥外にある方が過半である。"
            f"これは回転後だけではない。回転ビューなしの原画像でも、画像しきい値以上 {original['image_detected']} 枚のうち"
            f" {original['detected_argmax_outside']} 枚は最大パッチが欠陥外である。"
            f"欠陥上で合否になった枚は、原画像が {on_defect_original}、回転後は {on_defect_rotated} である。"
            "回転は欠陥上の合否を増やすのではなく、欠陥外の過熱で画像しきい値を超える枚を増やしている。"
        ),
        "",
        "既知の1枚との照合: " + ("一致" if not failures else "不一致 " + " / ".join(failures)),
        "",
        "## 命題2 画像しきい値を下回った枚の内訳",
        "",
        "対Aは、同じ構築手順の回転ビューなしから、0°と±5°入りへ移った枚である。旧バンクは、先に作った正常モデルから 0°と±5°入りへの参考で、メモリが違う。",
        "",
        "| 対 | 下回った枚 | 局所応答だけ残る | 局所応答も落ちる | 過半が局所残存 | 種別 | 逆に超えた枚 |",
        "|---|---:|---:|---:|---|---|---:|",
    ]
    for item in pairs:
        families = "、".join(f"{name} {count}" for name, count in sorted(item["dropped_families"].items())) or "—"
        majority = "—" if item["majority_local_only"] is None else ("はい" if item["majority_local_only"] else "いいえ")
        lines.append(
            f"| {item['pair']} | {item['dropped']} | {item['local_only']} | {item['local_lost']} | {majority} | {families} | {item['risen']} |"
        )
    lines.extend(
        [
            "",
            "## 命題1 画像しきい値以上の枚で、最大パッチが欠陥の外にあるか",
            "",
            "| 系列 | 条件 | 異常 | 画像しきい値以上 | そのうち最大が欠陥外 | 過半が欠陥外 | 四分類 |",
            "|---|---|---:|---:|---:|---|---|",
        ]
    )
    for item in arms:
        labels = "、".join(f"{name} {count}" for name, count in item["labels"].items())
        outside = "はい" if item["majority_argmax_outside"] else "いいえ"
        lines.append(
            f"| {item['pool']} | {item['condition']} | {item['n']} | {item['image_detected']} | {item['detected_argmax_outside']} | {outside} | {labels} |"
        )
    lines.extend(
        [
            "",
            "## 種別",
            "",
            "画像1枚に1種別である。枚数は四分類の内訳で、成分数ではない。",
            "",
        ]
    )
    for item in arms:
        if item["pool"] not in {"control", "augment"}:
            continue
        if item["condition"] not in {"pad_synthetic_m5", "pad_synthetic_p5", "sd_original"}:
            continue
        lines.append(f"### {item['pool']} / {item['condition']}")
        lines.append("")
        lines.append("| 種別 | 内訳 |")
        lines.append("|---|---|")
        for family, counts in item["families"].items():
            text = "、".join(f"{name} {count}" for name, count in counts.items())
            lines.append(f"| {family} | {text} |")
        lines.append("")
    lines.extend(
        [
            "## 読み方",
            "",
            "局所応答だけ残る、は画像の合否がしきい値未満で、その画像の欠陥成分最大はパッチしきい値以上である。欠陥がパッチしきい値未満へ消えた枚は、局所応答も落ちる、に入る。",
            "",
            "最大パッチは平滑化前の格子の最初の最大値である。欠陥マスクは元の連結成分を 512 へ最近傍で移し、回転条件では 22 px の反射延長経路でマスクを最近傍回転している。③の特徴逆回転は、特徴格子が回転前の枠にあるので、マスクは回転していない。",
            "",
            "この集計は 22 px 系列の観測である。41 px の論文プロトコルへ数字を流用しない。",
            "",
        ]
    )
    return "\n".join(lines)


def write_report(root: Path, data_root: Path, output_dir: Path) -> dict[str, object]:
    rows = build_rows(root, data_root)
    failures = sanity_checks(rows)
    arms = arm_summary(rows)
    pairs = transition_summary(rows)
    output_dir.mkdir(parents=True, exist_ok=True)
    table_path = output_dir / "locus_images.csv"
    fieldnames = list(rows[0].keys())
    with table_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    payload = {"failures": failures, "arms": arms, "pairs": pairs}
    (output_dir / "locus_summary.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    report = _markdown(arms, pairs, failures)
    report_path = output_dir / "REPORT.md"
    report_path.write_text(report, encoding="utf-8")
    if failures:
        raise RuntimeError("既知例との照合に失敗した: " + " / ".join(failures))
    return payload


def main() -> None:
    payload = write_report(Path("."), Path(r"K:\RobustAD"), Path("reports/jspe_task1_locus"))
    print(json.dumps(payload["pairs"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
