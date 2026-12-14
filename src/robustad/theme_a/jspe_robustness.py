"""Task 27: intervals, alpha sensitivity and the on-defect definition.

Reads saved scores only. Nothing is fit and no threshold is chosen from test
results. Rules fixed before the tables were read:

- Interval: both directions of tasks 21 and 25 together put every image in the
  evaluation side once. The change in on-defect detections (after minus
  before recalibration) gets a 2,000-replicate image bootstrap stratified by
  condition, seed 0. An upper bound below 0 is "欠陥上の検出は減る".
- Alpha: the source thresholds (calibration 36) and the field thresholds
  (adaptation normals) are rebuilt at alpha 0.01, 0.05 and 0.10. If the pooled
  on-defect count falls at every alpha, "向きは α によらない". On synthetic
  ±5°, task 15's (a) and (b) are read at every alpha.
- Definition: the cells meeting the defect mask are dilated by 0, 1 and 2
  cells. If the pooled on-defect count falls for every width, "定義によらない".

The over-reacting conditions are the ones task 20 marked, under 0°-only.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.ndimage import binary_dilation

from robustad.theme_a.cell_geometry import cells_meeting_mask
from robustad.theme_a.decision_locus import ON_DEFECT
from robustad.theme_a.jspe_domains import ARM_TITLE, ARMS, DATASET_TITLE, OUTPUT
from robustad.theme_a.jspe_field_design import split_by_filename
from robustad.theme_a.jspe_field_recalibrate import _count, _load, verdict
from robustad.theme_a.jspe_locus_all import forbidden_words
from robustad.theme_a.jspe_seed1_capacity import rule_parts
from robustad.theme_a.run_jspe_task13_field import joint_mask
from robustad.theme_a.run_jspe_task20_domains import domain_items
from robustad.theme_a.run_synthetic import _components
from robustad.theme_a.threshold_split import read_table

ALPHAS = (0.01, 0.05, 0.10)
WIDTHS = (0, 1, 2)
REPLICATES = 2000
CALIBRATION = Path("results_jspe_task22_selfnorm")
SYNTHETIC = {
    "pcb": {
        "control": Path("results_jspe41/control"),
        "augment": Path("results_jspe41/augment"),
        "cap3": Path("results_jspe41_cap3"),
    },
    "metal_parts": {
        "control": Path("results_jspe41_metal/control"),
        "augment": Path("results_jspe41_metal/augment"),
        "cap3": Path("results_jspe41_metal_cap3"),
    },
}


def cuts(scores: np.ndarray, grids: np.ndarray, alpha: float) -> tuple[float, float]:
    image_cut = float(np.quantile(np.asarray(scores, dtype=np.float64), 1.0 - alpha, method="linear"))
    patch_cut = float(np.quantile(np.asarray(grids, dtype=np.float64).ravel(), 1.0 - alpha, method="linear"))
    return image_cut, patch_cut


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return float(centre - half), float(centre + half)


def stratified_interval(groups: list[np.ndarray], seed: int = 0, replicates: int = REPLICATES) -> tuple[float, float, float]:
    """Sum of per-image differences, resampling images within each group."""

    rng = np.random.default_rng(seed)
    total = float(sum(group.sum() for group in groups))
    draws = np.zeros(replicates)
    for group in groups:
        if group.size == 0:
            continue
        picks = rng.integers(0, group.size, size=(replicates, group.size))
        draws += group[picks].sum(axis=1)
    low, high = np.quantile(draws, [0.025, 0.975])
    return total, float(low), float(high)


def dilated_hits(dataset: str, data_root: Path, output: Path = OUTPUT) -> dict[str, dict[int, dict[tuple[str, str], bool]]]:
    """On-defect flag per arm, width and (condition, source_id), from the saved argmax cells."""

    argmax = {}
    for arm in ARMS[dataset]:
        rows = read_table(output / dataset / arm / "tables" / "images.csv")
        argmax[arm] = {
            (row["condition"], row["source_id"]): (int(row["argmax_row"]), int(row["argmax_col"]), row["argmax_on_defect"])
            for row in rows
            if row["label"] == "1"
        }
    found = {arm: {width: {} for width in WIDTHS} for arm in ARMS[dataset]}
    for condition, path, label, mask_path in domain_items(data_root, dataset):
        if label != 1:
            continue
        _rows, alone = _components(mask_path)
        mask = joint_mask(alone)
        base = cells_meeting_mask(mask, (64, 64)) if mask is not None else np.zeros((64, 64), dtype=bool)
        for width in WIDTHS:
            cells = binary_dilation(base, iterations=width) if width else base
            for arm in ARMS[dataset]:
                row, col, stored = argmax[arm][(condition, path.stem)]
                hit = bool(cells[row, col])
                if width == 0 and stored != "" and hit != (stored == "True"):
                    raise RuntimeError(f"幅0の判定が保存値と違います: {dataset} {arm} {condition} {path.stem}")
                found[arm][width][(condition, path.stem)] = hit
    return found


def pooled(
    images: list[dict[str, object]],
    grids: np.ndarray,
    condition: str,
    source_cuts: tuple[float, float],
    source_rate: float,
    alpha: float,
) -> dict[str, object]:
    """Both directions of task 21 and 25 for one condition."""

    group = [row for row in images if row["condition"] == condition]
    stems = {label: [str(row["source_id"]) for row in group if row["label"] == label] for label in (0, 1)}
    found = {"normal": 0, "normal_detected_source": 0, "normal_detected_field": 0, "delta": [], "verdicts": []}
    before = after = 0
    for role in (0, 1):
        adapt_keys = {(label, name) for label in (0, 1) for name in split_by_filename(stems[label])[role]}
        adapt_normal = [row for row in group if row["label"] == 0 and (0, row["source_id"]) in adapt_keys]
        evaluate = [row for row in group if (row["label"], row["source_id"]) not in adapt_keys]
        field_cuts = cuts(np.asarray([row["score"] for row in adapt_normal]), grids[[row["grid_index"] for row in adapt_normal]], alpha)
        source = _count(evaluate, *source_cuts)
        field = _count(evaluate, *field_cuts)
        found["normal"] += source["normal"]
        found["normal_detected_source"] += source["normal_detected"]
        found["normal_detected_field"] += field["normal_detected"]
        for key in source["labels"]:
            found["delta"].append(int(field["labels"][key] == ON_DEFECT) - int(source["labels"][key] == ON_DEFECT))
        before += source["on_defect"]
        after += field["on_defect"]
        rate = field["normal_detected"] / field["normal"]
        found["verdicts"].append(verdict(rate, source_rate, field["anomaly_detected"], source["anomaly_detected"]))
    found["on_before"] = before
    found["on_after"] = after
    found["delta"] = np.asarray(found["delta"], dtype=np.float64)
    return found


def _overreacting(dataset: str) -> list[str]:
    summary = json.loads(Path("reports/jspe_task20_domains/summary.json").read_text(encoding="utf-8"))
    return [row["condition"] for row in summary["datasets"][dataset] if row["arm"] == "control" and row["overreacts"]]


def field_tables(data_root: Path, output: Path = OUTPUT) -> dict[str, object]:
    payload: dict[str, object] = {}
    for dataset, arms in ARMS.items():
        conditions = _overreacting(dataset)
        hits = dilated_hits(dataset, data_root, output)
        rows = []
        for arm in arms:
            images, grids = _load(output / dataset / arm)
            cal_scores = np.load(CALIBRATION / dataset / arm / "calibration_scores.npy")
            cal_grids = np.load(CALIBRATION / dataset / arm / "calibration_grids.npy")
            sd_normals = [row for row in images if row["condition"] == "SD" and row["label"] == 0]
            for alpha in ALPHAS:
                source_cuts = cuts(cal_scores, cal_grids, alpha)
                if alpha == 0.05 and abs(source_cuts[0] - images[0]["source_image_cut"]) > 1e-3:
                    raise RuntimeError(f"α=0.05 の画像しきい値が保存値と違います: {dataset} {arm}")
                source_rate = sum(row["score"] >= source_cuts[0] for row in sd_normals) / len(sd_normals)
                for width in WIDTHS if alpha == 0.05 else (0,):
                    for row in images:
                        if row["label"] == 1:
                            row["on_defect"] = hits[arm][width][(row["condition"], row["source_id"])]
                    parts = [pooled(images, grids, condition, source_cuts, source_rate, alpha) for condition in conditions]
                    total, low, high = stratified_interval([part["delta"] for part in parts])
                    normal = sum(part["normal"] for part in parts)
                    fp_source = sum(part["normal_detected_source"] for part in parts)
                    fp_field = sum(part["normal_detected_field"] for part in parts)
                    rows.append(
                        {
                            "arm": arm,
                            "alpha": alpha,
                            "width": width,
                            "conditions": conditions,
                            "on_before": sum(part["on_before"] for part in parts),
                            "on_after": sum(part["on_after"] for part in parts),
                            "delta": total,
                            "delta_low": low,
                            "delta_high": high,
                            "normal": normal,
                            "fp_source": fp_source,
                            "fp_field": fp_field,
                            "fp_source_ci": wilson(fp_source, normal),
                            "fp_field_ci": wilson(fp_field, normal),
                            "verdicts": [v for part in parts for v in part["verdicts"]],
                            "falls": high < 0,
                        }
                    )
        payload[dataset] = rows
    return payload


def _synthetic_counts(directory: Path, cut: float) -> dict[str, tuple[int, int]]:
    rows = read_table(directory / "tables" / "images.csv")
    found = {}
    for condition, label in (("series_m5", "0"), ("series_p5", "0"), ("sd_original", "1"), ("sd_original", "0")):
        group = [row for row in rows if row["condition"] == condition and row["label"] == label]
        found[f"{condition}_{label}"] = (sum(float(row["reproduction_score"]) >= cut for row in group), len(group))
    return found


def synthetic_tables(calibration: Path = CALIBRATION) -> dict[str, object]:
    payload = {}
    for dataset, arms in SYNTHETIC.items():
        if not (arms["cap3"] / "tables" / "images.csv").is_file():
            arms = {name: path for name, path in arms.items() if name != "cap3"}
        rows = []
        for alpha in ALPHAS:
            counts = {}
            for arm, directory in arms.items():
                cal_scores = np.load(calibration / dataset / arm / "calibration_scores.npy")
                image_cut = float(np.quantile(cal_scores.astype(np.float64), 1.0 - alpha, method="linear"))
                counts[arm] = _synthetic_counts(directory, image_cut)
            entry = {"alpha": alpha, "counts": counts, "rules": {}}
            for arm in [name for name in arms if name != "control"]:
                entry["rules"][arm] = rule_parts(
                    counts[arm]["series_m5_0"][0],
                    counts[arm]["series_p5_0"][0],
                    counts["control"]["series_m5_0"][0],
                    counts["control"]["series_p5_0"][0],
                    counts[arm]["sd_original_1"][0],
                    counts["control"]["sd_original_1"][0],
                )
            rows.append(entry)
        payload[dataset] = rows
    return payload


def jpeg_check(data_root: Path) -> list[dict[str, object]]:
    """Stored file format of every set. No label decision and no score is used."""

    from PIL import Image

    from robustad.catalog import SUBSETS

    sets = {}
    for dataset in ("pcb", "metal_parts"):
        subset = SUBSETS[dataset]
        sets[(dataset, "train normal")] = subset.train_dir(data_root) / "normal"
        for domain in subset.domains:
            for kind in ("normal", "anomaly"):
                sets[(dataset, f"{domain.name} {kind}")] = subset.domain_dir(data_root, domain) / kind
    found = []
    for (dataset, name), folder in sets.items():
        if not folder.is_dir():
            continue
        luma, chroma, sizes, formats = [], [], [], {}
        for path in sorted(p for p in folder.glob("*") if p.is_file()):
            with Image.open(path) as image:
                key = f"{image.format} {image.size[0]}×{image.size[1]}"
                formats[key] = formats.get(key, 0) + 1
                tables = getattr(image, "quantization", None) or {}
                if 0 in tables:
                    luma.append(float(np.mean(tables[0])))
                if 1 in tables:
                    chroma.append(float(np.mean(tables[1])))
            sizes.append(path.stat().st_size)
        found.append(
            {
                "dataset": dataset,
                "set": name,
                "n": len(sizes),
                "formats": dict(sorted(formats.items())),
                "luma_mean": float(np.mean(luma)) if luma else float("nan"),
                "chroma_mean": float(np.mean(chroma)) if chroma else float("nan"),
                "kb_median": float(np.median(sizes) / 1024),
            }
        )
    return found


RULE_TEXT = {True: "成り立つ", False: "成り立たない"}


def render(payload: dict[str, object]) -> str:
    lines = [
        "# タスク27 区間、α の感度、欠陥上の定義",
        "",
        "## 何を確かめたか",
        "",
        "保存済みのスコアだけを読み、fit もしきい値の選び直しもしていない。課題21と課題25の両方向を合わせ、"
        "全画像が一度ずつ評価に入る形で、閾値を現場の正常品で合わせ直したときの欠陥上の検出の変化を数えた。"
        "対象は課題20で 0°のみのメモリが過反応とした条件(PCB は 5 条件、Metal Parts は BG1 と BG2)である。",
        "",
        "## 事前に決めた判定",
        "",
        "- 区間: 欠陥上の検出の変化(直し後 − 前)を、条件で層別した画像のブートストラップ 2,000 回(seed 0)で求め、上限が 0 未満なら「欠陥上の検出は減る」。",
        "- α: 0.01、0.05、0.10 のすべてで減るなら「向きは α によらない」。元のしきい値(未変換の較正画像 36 枚)と合わせ直したしきい値(現場の適応用正常品)は同じ α の分位点にそろえた。このため「前」の数も α で変わる。合成 ±5° では各 α で課題15の (a) と (b) を読む。",
        "- 定義: 欠陥に触れるセルを 0、1、2 セル広げても減るなら「定義によらない」。",
        "- α=0.05、幅 0 は課題21・25と同じ条件で、画像しきい値が保存値と一致することを確かめた。",
        "",
        "望ましい向き: 正常の誤報は少ないほど、欠陥上の検出は多いほど望ましい。",
    ]
    verdict_lines = []
    for dataset, rows in payload["field"].items():
        lines += [
            "",
            f"## 実撮影 {DATASET_TITLE[dataset]}({'、'.join(rows[0]['conditions'])})",
            "",
            "| メモリ | α | 広げる幅 | 正常の誤報 前→後(95%区間) | 欠陥上 前→後 | 変化(95%区間) | 判定 |",
            "|---|---|---|---|---|---|---|",
        ]
        for row in rows:
            fs, ff = row["fp_source_ci"], row["fp_field_ci"]
            lines.append(
                f"| {ARM_TITLE[row['arm']]} | {row['alpha']:.2f} | {row['width']} | "
                f"{row['fp_source']}/{row['normal']}({fs[0]:.2f}–{fs[1]:.2f}) → {row['fp_field']}/{row['normal']}({ff[0]:.2f}–{ff[1]:.2f}) | "
                f"{row['on_before']} → {row['on_after']} | {row['delta']:+.0f}({row['delta_low']:+.0f} から {row['delta_high']:+.0f}) | "
                f"{'欠陥上の検出は減る' if row['falls'] else '区間が 0 を含む'} |"
            )
        for arm in ARMS[dataset]:
            mine = [row for row in rows if row["arm"] == arm]
            by_alpha = [row for row in mine if row["width"] == 0]
            by_width = [row for row in mine if row["alpha"] == 0.05]
            alpha_ok = all(row["on_after"] < row["on_before"] for row in by_alpha)
            width_ok = all(row["on_after"] < row["on_before"] for row in by_width)
            base = next(row for row in mine if row["alpha"] == 0.05 and row["width"] == 0)
            verdict_lines.append(
                f"- {DATASET_TITLE[dataset]} {ARM_TITLE[arm]}: α=0.05・幅0 で "
                f"{'欠陥上の検出は減る' if base['falls'] else '区間が 0 を含む'}"
                f"({base['delta']:+.0f}、{base['delta_low']:+.0f} から {base['delta_high']:+.0f})。"
                f"α について{'向きは α によらない' if alpha_ok else '向きが α で変わる'}。"
                f"定義について{'定義によらない' if width_ok else '定義で変わる'}。"
            )
    lines += ["", "## 合成 ±5° の α 感度", "", "望ましい向き: ±5° の正常の誤報は少ないほど、未変換の異常の検出は多いほど望ましい。", ""]
    for dataset, rows in payload["synthetic"].items():
        arms = list(rows[0]["counts"])
        lines += [
            f"### {DATASET_TITLE[dataset]}",
            "",
            "| α | " + " | ".join(f"{ARM_TITLE[a]} −5° 正常 / +5° 正常 / 未変換 異常 / 未変換 正常" for a in arms) + " | "
            + " | ".join(f"{ARM_TITLE[a]} (a)(b)" for a in arms if a != "control") + " |",
            "|---|" + "---|" * (len(arms) + len(arms) - 1),
        ]
        for entry in rows:
            cells = []
            for a in arms:
                c = entry["counts"][a]
                cells.append(
                    f"{c['series_m5_0'][0]}/{c['series_m5_0'][1]} / {c['series_p5_0'][0]}/{c['series_p5_0'][1]} / "
                    f"{c['sd_original_1'][0]}/{c['sd_original_1'][1]} / {c['sd_original_0'][0]}/{c['sd_original_0'][1]}"
                )
            rules = [f"{RULE_TEXT[entry['rules'][a]['a']]}・{RULE_TEXT[entry['rules'][a]['b']]}" for a in arms if a != "control"]
            lines.append(f"| {entry['alpha']:.2f} | " + " | ".join(cells) + " | " + " | ".join(rules) + " |")
        for a in [name for name in arms if name != "control"]:
            holds = [entry["rules"][a]["a"] and entry["rules"][a]["b"] for entry in rows]
            trade = [entry["rules"][a]["a"] and not entry["rules"][a]["b"] for entry in rows]
            verdict_lines.append(
                f"- 合成 {DATASET_TITLE[dataset]} {ARM_TITLE[a]}: (a) と (b) が両方成り立つ α は {sum(holds)}/{len(rows)}、"
                f"(a) だけ成り立つ(交換)α は {sum(trade)}/{len(rows)}。"
            )
        lines.append("")
    lines += [
        "## 保存形式",
        "",
        "スコアは使っていない。全ファイルの中身の形式と画素数を PIL で読んだ(拡張子ではない)。量子化表の平均は JPEG の画像だけで、値が大きいほど圧縮が強い。",
        "",
        "| データ | 組 | 枚数 | 中身の形式と画素数 | 輝度の量子化表の平均 | 色差の量子化表の平均 | ファイルサイズ中央値 (KB) |",
        "|---|---|---|---|---|---|---|",
    ]
    for row in payload["jpeg"]:
        formats = "、".join(f"{k}: {v}" for k, v in row["formats"].items())
        luma = "—" if np.isnan(row["luma_mean"]) else f"{row['luma_mean']:.2f}"
        chroma = "—" if np.isnan(row["chroma_mean"]) else f"{row['chroma_mean']:.2f}"
        lines.append(
            f"| {DATASET_TITLE[row['dataset']]} | {row['set']} | {row['n']} | {formats} | {luma} | {chroma} | {row['kb_median']:.0f} |"
        )
    lines += ["", "## 判定", ""] + verdict_lines
    lines += [
        "",
        "## 注意",
        "",
        "- 両方向は同じ画像の役割を替えたもので、独立な二回の実験ではない。区間は画像を単位にした。",
        "- 適応用の正常品は条件あたり 30〜60 枚で、α=0.01 の分位点は上位の 2 枚で決まる。",
        "- 欠陥上・欠陥外は画像スコア最大のセルが欠陥に触れるかで分けた。パッチやセルは独立な画像標本ではない。",
        "- 合成と実撮影は手順が違い(41 px と縮小だけ)、数値は混ぜない。",
        "- 保存形式の表は、PCB の train と SD 正常品が他の組と別の保存経路を通ったかを見るためのもので、スコアの差の原因を示すものではない。",
    ]
    text = "\n".join(lines) + "\n"
    bad = forbidden_words(text)
    if bad:
        raise RuntimeError(f"禁止語があります: {bad}")
    return text


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path(r"K:\RobustAD"))
    parser.add_argument("--report-dir", type=Path, default=Path("reports/jspe_task27_robustness"))
    args = parser.parse_args()
    payload = {"field": field_tables(args.data_root), "synthetic": synthetic_tables(), "jpeg": jpeg_check(args.data_root)}
    args.report_dir.mkdir(parents=True, exist_ok=True)
    text = render(payload)
    (args.report_dir / "REPORT.md").write_text(text, encoding="utf-8")
    serial = json.loads(json.dumps(payload, default=lambda value: value.tolist() if hasattr(value, "tolist") else str(value)))
    (args.report_dir / "summary.json").write_text(json.dumps(serial, ensure_ascii=False, indent=2), encoding="utf-8")
    print(text.split("## 判定")[1])


if __name__ == "__main__":
    main()
