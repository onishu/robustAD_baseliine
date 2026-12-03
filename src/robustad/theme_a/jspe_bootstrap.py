"""Image-level paired bootstrap intervals. Patches are not resampled as images."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from robustad.theme_a.threshold_split import read_table

N_BOOT = 2000
SEED = 0
LEVELS = (0.025, 0.975)


def bootstrap_difference(left: np.ndarray, right: np.ndarray, kind: str) -> dict[str, object]:
    """Difference ``right - left`` on paired rows. Each call starts at seed 0."""

    if kind not in {"sum", "median"}:
        raise ValueError(kind)
    if left.shape != right.shape or left.ndim != 1 or left.size == 0:
        raise ValueError(f"対の長さが違います: {left.shape} {right.shape}")
    reduce = np.sum if kind == "sum" else np.median
    point = float(reduce(right) - reduce(left))
    generator = np.random.default_rng(SEED)
    draw = generator.integers(0, left.size, size=(N_BOOT, left.size))
    replicates = reduce(right[draw], axis=1) - reduce(left[draw], axis=1)
    low, high = (float(value) for value in np.quantile(replicates, LEVELS, method="linear"))
    return {
        "n": int(left.size),
        "point": point,
        "low": low,
        "high": high,
        "includes_zero": bool(low <= 0.0 <= high),
    }


def _decisions(path: Path) -> dict[tuple[str, str, str], bool]:
    found = {}
    for row in read_table(path / "tables" / "images.csv"):
        key = (row["source_id"], row["condition"], row["label"])
        if key in found:
            raise ValueError(f"重複しています: {key}")
        found[key] = row["detected"] == "True"
    return found


def _fprs(path: Path) -> dict[tuple[str, str], float]:
    return {
        (row["source_id"], row["condition"]): float(row["fpr_full"])
        for row in read_table(path / "tables" / "image_patch_fpr.csv")
    }


def _ids(decisions: dict[tuple[str, str, str], bool], condition: str, label: str) -> list[str]:
    return sorted(source for source, name, row_label in decisions if name == condition and row_label == label)


def _pair(
    left_decisions: dict[tuple[str, str, str], bool],
    right_decisions: dict[tuple[str, str, str], bool],
    left_fprs: dict[tuple[str, str], float],
    right_fprs: dict[tuple[str, str], float],
    left_condition: str,
    right_condition: str,
    label: str,
    kind: str,
) -> dict[str, object]:
    ids = _ids(left_decisions, left_condition, label)
    if ids != _ids(right_decisions, right_condition, label):
        raise ValueError(f"画像IDが一致しません: {left_condition} {right_condition} {label}")
    if kind == "sum":
        left = np.asarray([left_decisions[(source, left_condition, label)] for source in ids], dtype=np.float64)
        right = np.asarray([right_decisions[(source, right_condition, label)] for source in ids], dtype=np.float64)
    else:
        left = np.asarray([left_fprs[(source, left_condition)] for source in ids], dtype=np.float64)
        right = np.asarray([right_fprs[(source, right_condition)] for source in ids], dtype=np.float64)
    return bootstrap_difference(left, right, "sum" if kind == "sum" else "median")


def contrasts_for(root: Path) -> list[dict[str, str]]:
    rows = []
    for condition in ("sd_original", "series_m5", "series_p5", "series_m10", "series_p10"):
        rows.append({"family": "0°と±5°入り − 0°だけ", "left": "control", "right": "augment", "left_condition": condition, "right_condition": condition, "name": condition})
    for condition in ("series_m5", "series_p5", "series_m10", "series_p10"):
        rows.append({"family": "restore − 戻さない", "left": "control", "right": "control", "left_condition": condition, "right_condition": condition.replace("series", "restore"), "name": condition})
    for condition in ("series_m5", "series_p5", "series_m10", "series_p10"):
        rows.append({"family": "feature − restore", "left": "control", "right": "control", "left_condition": condition.replace("series", "restore"), "right_condition": condition.replace("series", "feature"), "name": condition})
    if (root / "control").is_dir():
        return rows
    raise RuntimeError(f"control がありません: {root}")


def evaluate(root: Path) -> list[dict[str, object]]:
    cache = {}
    for arm in ("control", "augment"):
        arm_dir = root / arm
        if arm_dir.is_dir():
            cache[arm] = (_decisions(arm_dir), _fprs(arm_dir))
    found = []
    for spec in contrasts_for(root):
        left_decisions, left_fprs = cache[spec["left"]]
        right_decisions, right_fprs = cache[spec["right"]]
        metrics = {}
        for metric, label, kind in (
            ("normal_count", "0", "sum"),
            ("anomaly_count", "1", "sum"),
            ("normal_fpr_median", "0", "median"),
        ):
            metrics[metric] = _pair(
                left_decisions,
                right_decisions,
                left_fprs,
                right_fprs,
                spec["left_condition"],
                spec["right_condition"],
                label,
                kind,
            )
        found.append({**spec, "metrics": metrics})
    return found


def evaluate_capacity(
    fixed: Path,
    matched: Path,
    family: str = "176947 − 58982の3向き",
) -> list[dict[str, object]]:
    left_decisions, left_fprs = _decisions(fixed), _fprs(fixed)
    right_decisions, right_fprs = _decisions(matched), _fprs(matched)
    found = []
    for condition in ("sd_original", "series_m5", "series_p5", "series_m10", "series_p10"):
        metrics = {}
        for metric, label, kind in (
            ("normal_count", "0", "sum"),
            ("anomaly_count", "1", "sum"),
            ("normal_fpr_median", "0", "median"),
        ):
            metrics[metric] = _pair(left_decisions, right_decisions, left_fprs, right_fprs, condition, condition, label, kind)
        found.append({"family": family, "name": condition, "metrics": metrics})
    return found


def _fmt(metric: str, value: float) -> str:
    if metric == "normal_fpr_median":
        return f"{value:+.3f}"
    return f"{value:+.1f}"


def _seed_sign_sentence(subjects: list[tuple[str, list[dict[str, object]]]]) -> str:
    points = []
    for title, rows in subjects:
        if title not in {"PCB seed 0", "PCB seed 1"}:
            continue
        for row in rows:
            if row["family"] == "0°と±5°入り − 0°だけ" and row["name"] == "sd_original":
                points.append((title, float(row["metrics"]["anomaly_count"]["point"])))
    if len(points) == 2 and points[0][1] * points[1][1] < 0:
        return (
            f"未変換の異常件数の差は、{points[0][0]} が {points[0][1]:+.1f}、{points[1][0]} が {points[1][1]:+.1f} である。"
            "一つの seed の区間が 0 を含まないことは、seed をまたいだ符号を一つにしない。"
        )
    return "未変換の異常件数の差は、この表の seed 0 と seed 1 の行で読む。"


def render(subjects: list[tuple[str, list[dict[str, object]]]]) -> str:
    lines = [
        "# タスク10 画像単位の区間",
        "",
        "状態: 新しい fit はしていない。画像IDを単位に、正常と異常を別々に復元抽出する層別ブートストラップを 2,000 回した。各差の乱数は seed 0 から始める。パッチやセルは画像として抽出していない。",
        "",
        "## 判定",
        "",
        "点推定は観測された対の差、区間はブートストラップ差の 2.5% と 97.5% 分位点である。区間が 0 を含むかは表に書いた。0 を含むことを、差が無いことにはしない。実用上の幅は置いていない。",
        "",
        "差は、表の族の名前の順で、後から前を引いた値である。正常件数の正は後の誤検出が多い。異常件数の正は後の検出が多い。パッチFPR中央値の正は後のパッチ誤検出が高い。",
        "",
        "| 対象 | 差 | 条件 | 指標 | 枚数 | 点推定 | 下限 | 上限 | 0を含む |",
        "|---|---|---|---|---:|---:|---:|---:|---|",
    ]
    metric_names = (
        ("normal_count", "正常件数"),
        ("anomaly_count", "異常件数"),
        ("normal_fpr_median", "正常パッチFPR中央値"),
    )
    for title, rows in subjects:
        for row in rows:
            for key, label in metric_names:
                item = row["metrics"][key]
                zero = "はい" if item["includes_zero"] else "いいえ"
                lines.append(
                    f"| {title} | {row['family']} | {row['name']} | {label} | {item['n']} | {_fmt(key, float(item['point']))} | {_fmt(key, float(item['low']))} | {_fmt(key, float(item['high']))} | {zero} |"
                )
    lines.extend(
        [
            "",
            "## 読み方",
            "",
            _seed_sign_sentence(subjects),
            "",
            "件数の区間が整数でないのは、linear の分位点が標本の間を補間するためである。点推定は補間していない観測差である。0°と±5°入りは augment、0°だけと restore と feature は control である。176,947 は results_jspe41_cap3、引かれる 58,982 は同じ3向きの augment である。",
            "",
            "22 px の件数はこの表に入れていない。",
            "",
        ]
    )
    text = "\n".join(lines)
    for word in ("改善", "同等", "有意", "優れる"):
        if word in text:
            raise RuntimeError(f"使わない語が入っています: {word}")
    return text


def write_report(report_dir: Path) -> None:
    subjects = [
        ("PCB seed 0", evaluate(Path("results_jspe41"))),
        ("PCB seed 1", evaluate(Path("results_jspe41_seed1"))),
        ("PCB seed 0 容量", evaluate_capacity(Path("results_jspe41/augment"), Path("results_jspe41_cap3"))),
    ]
    report_dir.mkdir(parents=True, exist_ok=True)
    (report_dir / "REPORT.md").write_text(render(subjects), encoding="utf-8")
    (report_dir / "summary.json").write_text(json.dumps({"subjects": subjects}, ensure_ascii=False, indent=2), encoding="utf-8")


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report-dir", type=Path, default=Path("reports/jspe_task10_interval"))
    args = parser.parse_args()
    write_report(args.report_dir)
    print(json.dumps({"report": str(args.report_dir)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
