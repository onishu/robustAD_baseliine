"""Separate in-plane angle from color on the real PCB Rotation folder.

Estimates are not used to correct or to score. The 90% rule is fixed here,
before the angles are read.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
from torchvision.transforms.v2 import Resize

from robustad.catalog import SUBSETS
from robustad.data import list_images
from robustad.theme_a.run_jspe41 import _warp_image
from robustad.theme_a.run_synthetic import _load_rgb
from robustad.theme_a.warp import REFERENCE_SIZE
from robustad.theme_b.estimate import ReferenceFeatures, diagnostic_added_angle
from robustad.theme_b.reference import reference_stem, resolve_reference_path

REFERENCE_STEM = "Train_PCB_resized_None_None_Normal_Set1_1"
ANGLE_LIMIT = 10.0
LUMINANCE_GAP = 8.0
SENTENCE_CAPTURE = "実撮影 Rotation の過反応は、合成した面内回転の範囲では説明しきれず、撮影条件の差が混ざっている"
SYNTHETIC = (
    ("sd_original", ()),
    ("series_m5", (-5.0,)),
    ("series_p5", (5.0,)),
    ("series_m10", (-10.0,)),
    ("series_p10", (10.0,)),
)


def color_is_clear(rotation: np.ndarray, source: np.ndarray) -> bool:
    """Fixed before looking at the images. Levels are 0–255 luminance means."""

    if rotation.size == 0 or source.size == 0:
        return False
    gap = abs(float(np.median(rotation)) - float(np.median(source)))
    rotation_low, rotation_high = np.quantile(rotation, [0.10, 0.90], method="linear")
    source_low, source_high = np.quantile(source, [0.10, 0.90], method="linear")
    ranges_overlap = not (rotation_high < source_low or source_high < rotation_low)
    return gap >= LUMINANCE_GAP and not ranges_overlap


def judgment(*, p90_success: float, p90_finite: float | None, n_success: int, n_all: int, color_clear: bool) -> str:
    """Success-only quantiles do not hide finite angles that failed the estimator."""

    if n_success == 0 or n_all == 0:
        return "undecided"
    if p90_success > ANGLE_LIMIT:
        return "propose"
    finite_within = p90_finite is not None and p90_finite <= ANGLE_LIMIT
    if color_clear and finite_within and n_success == n_all:
        return "capture"
    return "undecided"


def _domain(data_root: Path, name: str) -> Path:
    subset = SUBSETS["pcb"]
    domain = next(item for item in subset.domains if item.name == name)
    return subset.domain_dir(data_root, domain)


def _uint8(tensor) -> np.ndarray:
    array = tensor.detach().clamp(0, 1).permute(1, 2, 0).numpy()
    return np.clip(np.rint(array * 255.0), 0, 255).astype(np.uint8)


def _luminance(image: np.ndarray) -> np.ndarray:
    red, green, blue = image[..., 0], image[..., 1], image[..., 2]
    return 0.299 * red + 0.587 * green + 0.114 * blue


def color_record(path: Path, resize: Resize, group: str) -> dict[str, float | str]:
    image = _uint8(_load_rgb(path, resize))
    record: dict[str, float | str] = {"source_id": path.stem, "group": group}
    for index, channel in enumerate(("r", "g", "b")):
        values = image[..., index].astype(np.float64)
        record[f"{channel}_mean"] = float(values.mean())
        record[f"{channel}_std"] = float(values.std())
    record["luminance_mean"] = float(_luminance(image.astype(np.float64)).mean())
    return record


def _estimate_row(features: ReferenceFeatures, image, *, source_id: str, group: str, condition: str, added: float | None) -> dict[str, object]:
    estimate = features.estimate(image)
    return {
        "source_id": source_id,
        "group": group,
        "condition": condition,
        "added_degrees": "" if added is None else added,
        "estimated_degrees": "" if estimate.angle_degrees is None else estimate.angle_degrees,
        "failed": "True" if estimate.failed else "False",
        "reason": estimate.reason,
        "n_inliers": estimate.n_inliers,
        "n_candidates": estimate.n_candidates,
    }


def _write_rows(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def estimate_all(data_root: Path, output_csv: Path) -> list[dict[str, object]]:
    if output_csv.is_file():
        with output_csv.open(encoding="utf-8", newline="") as handle:
            return list(csv.DictReader(handle))
    stem = reference_stem()
    if stem != REFERENCE_STEM:
        raise RuntimeError(f"参照が固定ファイルではありません: {stem}")
    resize = Resize((REFERENCE_SIZE, REFERENCE_SIZE), antialias=True)
    features = ReferenceFeatures(_load_rgb(resolve_reference_path(data_root), resize), stem)
    rows: list[dict[str, object]] = []
    rotation_dir = _domain(data_root, "Rotation")
    for label, folder in (("normal", "rotation_normal"), ("anomaly", "rotation_anomaly")):
        for path in list_images(rotation_dir / label):
            rows.append(_estimate_row(features, _load_rgb(path, resize), source_id=path.stem, group=folder, condition="field", added=None))
    sd_dir = _domain(data_root, "SD")
    sd_paths = list_images(sd_dir / "normal") + list_images(sd_dir / "anomaly")
    for path in sd_paths:
        rgb = _load_rgb(path, resize)
        for condition, angles in SYNTHETIC:
            added = 0.0 if not angles else angles[0]
            rows.append(
                _estimate_row(
                    features,
                    _warp_image(rgb, angles),
                    source_id=path.stem,
                    group="sd",
                    condition=condition,
                    added=added,
                )
            )
    _write_rows(output_csv, rows)
    return rows


def _angles(rows: list[dict[str, str]], group: str) -> tuple[np.ndarray, np.ndarray, int]:
    selected = [row for row in rows if row["group"] == group]
    finite = []
    success = []
    for row in selected:
        if row["estimated_degrees"] == "":
            continue
        value = abs(float(row["estimated_degrees"]))
        finite.append(value)
        if row["failed"] == "False":
            success.append(value)
    return np.asarray(success, dtype=np.float64), np.asarray(finite, dtype=np.float64), len(selected)


def _quantile90(values: np.ndarray) -> float | None:
    if values.size == 0:
        return None
    return float(np.quantile(values, 0.90, method="linear"))


def _recovery(rows: list[dict[str, str]]) -> list[dict[str, object]]:
    by_id = {}
    for row in rows:
        if row["group"] != "sd":
            continue
        by_id.setdefault(row["source_id"], {})[row["condition"]] = row
    found = []
    for condition, angles in SYNTHETIC:
        added = 0.0 if not angles else angles[0]
        changes = []
        failed = 0
        absolute = []
        for conditions in by_id.values():
            current = conditions[condition]
            baseline = conditions["sd_original"]
            if current["failed"] != "False" or (condition != "sd_original" and baseline["failed"] != "False"):
                failed += 1
                continue
            estimated = float(current["estimated_degrees"])
            absolute.append(abs(estimated))
            if condition == "sd_original":
                changes.append(0.0)
            else:
                changes.append(diagnostic_added_angle(estimated, float(baseline["estimated_degrees"])))
        array = np.asarray(changes, dtype=np.float64)
        found.append(
            {
                "condition": condition,
                "added": added,
                "n": len(by_id),
                "n_failed_pair": failed,
                "n_used": int(array.size),
                "change_median": None if array.size == 0 else float(np.median(array)),
                "absolute_median": None if not absolute else float(np.median(absolute)),
            }
        )
    return found


def summarize_color(records: list[dict[str, float | str]]) -> dict[str, dict[str, float]]:
    found = {}
    for group in sorted({str(row["group"]) for row in records}):
        subset = [row for row in records if row["group"] == group]
        summary = {"n": len(subset)}
        for key in ("r_mean", "g_mean", "b_mean", "r_std", "g_std", "b_std", "luminance_mean"):
            values = np.asarray([float(row[key]) for row in subset], dtype=np.float64)
            summary[f"{key}_median"] = float(np.median(values))
            summary[f"{key}_p10"] = float(np.quantile(values, 0.10, method="linear"))
            summary[f"{key}_p90"] = float(np.quantile(values, 0.90, method="linear"))
        found[group] = summary
    return found


def collect_color(data_root: Path) -> list[dict[str, float | str]]:
    resize = Resize((REFERENCE_SIZE, REFERENCE_SIZE), antialias=True)
    records = []
    rotation_dir = _domain(data_root, "Rotation")
    sd_dir = _domain(data_root, "SD")
    fit_dir = SUBSETS["pcb"].train_dir(data_root) / "normal"
    manifest = json.loads(Path("results_p0/research_split_manifest.json").read_text(encoding="utf-8"))
    fit_stems = set()
    for key in manifest["datasets"]["pcb"]["fit"]:
        body, index = str(key).rsplit("#", 1)
        fit_stems.add(f"{body}_{index}")
    for path in list_images(rotation_dir / "normal"):
        records.append(color_record(path, resize, "rotation_normal"))
    for path in list_images(rotation_dir / "anomaly"):
        records.append(color_record(path, resize, "rotation_anomaly"))
    for path in list_images(sd_dir / "normal"):
        records.append(color_record(path, resize, "sd_normal"))
    for path in list_images(fit_dir):
        if path.stem in fit_stems:
            records.append(color_record(path, resize, "fit"))
    return records


def render(payload: dict[str, object]) -> str:
    decision = str(payload["decision"])
    if decision == "capture":
        judgment_text = SENTENCE_CAPTURE + "。"
    elif decision == "propose":
        judgment_text = (
            f"推定に成功した実撮影 Rotation の絶対推定角の 90% 分位点は {float(payload['p90_success']):.3f}° で、10° を超える。"
            "この値を、次の実験の角度候補として記録する。この指示の範囲では、その角度の採点はしない。"
        )
    else:
        judgment_text = "事前に固定した二つの文のどちらにも当たらない。観測を並べて未判定とする。"
    lines = [
        "# タスク11 実撮影 Rotation の切り分け",
        "",
        "状態: 固定参照 Train_PCB_resized_None_None_Normal_Set1_1 への SIFT 推定を、実撮影 Rotation 140 枚、SD 195 枚の未変換、および 41 px の合成 ±5° と ±10° に対して行った。推定角は補正にも採点にも使っていない。色は 512 に縮小した RGB で、学習 144 枚も並べた。",
        "",
        "## 判定",
        "",
        judgment_text,
        "",
        (
            f"実撮影 Rotation は {payload['n_rotation']} 枚で、推定の失敗は {payload['n_failed']}/{payload['n_rotation']} である。"
            f"成功 {payload['n_success']}/{payload['n_rotation']} の絶対角の 90% 分位点は {payload['p90_success_text']} である。"
            f"失敗を落とさず、角度が有限な推定の 90% 分位点は {payload['p90_finite_text']} である。"
        ),
        "",
        f"失敗の内訳は {payload['failure_reasons']} である。",
        "",
        (
            f"正常画像の輝度平均の中央値は、実撮影 Rotation が {float(payload['rotation_luminance_median']):.2f}、"
            f"SD が {float(payload['sd_luminance_median']):.2f}、差は {float(payload['luminance_gap']):+.2f} である。"
            f"10–90% 範囲は{payload['luminance_overlap']}。"
            "明確に離れる、は、この差の絶対値が 8 以上で、かつ二つの 10–90% 範囲が重ならないことである。この規則は色を見る前に固定した。"
        ),
        "",
        "## 合成角度の回収",
        "",
        "変化は、同じ画像の（その条件の絶対推定 − 未変換の絶対推定）である。失敗した対は中央値に入れず、失敗件数は別に数える。テーマBの既存結果では、診断用の角変化の中央値は −10° で −10.007°、+10° で +10.024° だった。",
        "",
        "| 条件 | 加えた角度 | 使った対 | 失敗した対 | 変化の中央値 | 絶対推定の中央値 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in payload["recovery"]:
        change = "—" if row["change_median"] is None else f"{float(row['change_median']):+.3f}"
        absolute = "—" if row["absolute_median"] is None else f"{float(row['absolute_median']):.3f}"
        lines.append(
            f"| {row['condition']} | {float(row['added']):+.1f} | {row['n_used']}/{row['n']} | {row['n_failed_pair']}/{row['n']} | {change} | {absolute} |"
        )
    lines.extend(
        [
            "",
            "## 色",
            "",
            "値は 0–255 である。平均の中央値は画像ごとの平均を画像間でまとめたもので、標準偏差の中央値は画像の中の標準偏差である。輝度は 0.299 R + 0.587 G + 0.114 B である。",
            "",
            "| 集合 | 枚数 | R平均 | G平均 | B平均 | R標準偏差 | G標準偏差 | B標準偏差 | 輝度平均 | 輝度10% | 輝度90% |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for group, summary in payload["color"].items():
        lines.append(
            "| {group} | {n} | {r:.2f} | {g:.2f} | {b:.2f} | {rs:.2f} | {gs:.2f} | {bs:.2f} | {y:.2f} | {y10:.2f} | {y90:.2f} |".format(
                group=group,
                n=summary["n"],
                r=summary["r_mean_median"],
                g=summary["g_mean_median"],
                b=summary["b_mean_median"],
                rs=summary["r_std_median"],
                gs=summary["g_std_median"],
                bs=summary["b_std_median"],
                y=summary["luminance_mean_median"],
                y10=summary["luminance_mean_p10"],
                y90=summary["luminance_mean_p90"],
            )
        )
    lines.extend(
        [
            "",
            "## 読み方",
            "",
            "実撮影のファイル名にある ±5% は角度にしていない。合成の ±5° と ±10° は、反射延長 41 px で作った別の入力である。10° を超えるかどうかは、成功例の絶対角の 90% 分位点で見た。失敗で角度が有限なものも別の 90% 分位点に残し、成功例だけをこの報告の母数にはしていない。撮影条件の差が混ざっている、という文は、成功が全数で、有限な推定の 90% 分位点も 10° 以下で、色の規則にも当たるときだけ書く。",
            "",
        ]
    )
    text = "\n".join(lines)
    for word in ("改善", "同等", "有意", "優れる"):
        if word in text:
            raise RuntimeError(f"使わない語が入っています: {word}")
    return text


def build(data_root: Path, output_dir: Path, report_dir: Path) -> dict[str, object]:
    rows = estimate_all(data_root, output_dir / "estimates.csv")
    rotation = [row for row in rows if str(row["group"]).startswith("rotation")]
    if len(rotation) != 140:
        raise RuntimeError(f"実撮影 Rotation は 140 枚です: {len(rotation)}")
    success, finite, n_all = _angles(rows, "rotation_normal")
    success_a, finite_a, n_anom = _angles(rows, "rotation_anomaly")
    success_all = np.concatenate([success, success_a]) if success.size or success_a.size else np.asarray([])
    finite_all = np.concatenate([finite, finite_a]) if finite.size or finite_a.size else np.asarray([])
    if success.size + success_a.size + (n_all - success.size) + (n_anom - success_a.size) != 140:
        raise RuntimeError("実撮影の枚数が合いません。")
    reasons: dict[str, int] = {}
    for row in rotation:
        if row["failed"] == "True":
            reasons[row["reason"] or "failed"] = reasons.get(row["reason"] or "failed", 0) + 1
    color_rows = collect_color(data_root)
    color = summarize_color(color_rows)
    rotation_y = np.asarray(
        [float(row["luminance_mean"]) for row in color_rows if row["group"] == "rotation_normal"],
        dtype=np.float64,
    )
    sd_y = np.asarray([float(row["luminance_mean"]) for row in color_rows if row["group"] == "sd_normal"], dtype=np.float64)
    clear = color_is_clear(rotation_y, sd_y)
    p90_success = _quantile90(success_all)
    p90_finite = _quantile90(finite_all)
    decision = judgment(
        p90_success=float(p90_success) if p90_success is not None else float("nan"),
        p90_finite=p90_finite,
        n_success=int(success_all.size),
        n_all=140,
        color_clear=clear,
    )
    payload = {
        "decision": decision,
        "n_rotation": 140,
        "n_success": int(success_all.size),
        "n_failed": 140 - int(success_all.size),
        "p90_success": p90_success,
        "p90_finite": p90_finite,
        "p90_success_text": "—" if p90_success is None else f"{p90_success:.3f}°",
        "p90_finite_text": "—" if p90_finite is None else f"{p90_finite:.3f}°",
        "failure_reasons": reasons or "なし",
        "rotation_luminance_median": float(np.median(rotation_y)),
        "sd_luminance_median": float(np.median(sd_y)),
        "luminance_gap": float(np.median(rotation_y) - np.median(sd_y)),
        "luminance_overlap": "あり" if not clear or abs(float(np.median(rotation_y) - np.median(sd_y))) < LUMINANCE_GAP else "なし",
        "color_clear": clear,
        "recovery": _recovery(rows),
        "color": color,
    }
    # Overlap flag should follow the ranges, not the combined clear rule.
    rotation_low, rotation_high = np.quantile(rotation_y, [0.10, 0.90], method="linear")
    source_low, source_high = np.quantile(sd_y, [0.10, 0.90], method="linear")
    payload["luminance_overlap"] = "重なる" if not (rotation_high < source_low or source_high < rotation_low) else "重ならない"
    report_dir.mkdir(parents=True, exist_ok=True)
    (report_dir / "REPORT.md").write_text(render(payload), encoding="utf-8")
    stored = {key: value for key, value in payload.items() if key != "color"}
    stored["color"] = color
    (report_dir / "summary.json").write_text(json.dumps(stored, ensure_ascii=False, indent=2), encoding="utf-8")
    return payload


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path(r"K:\RobustAD"))
    parser.add_argument("--output-dir", type=Path, default=Path("results_jspe_task11_angle"))
    parser.add_argument("--report-dir", type=Path, default=Path("reports/jspe_task11_field"))
    args = parser.parse_args()
    payload = build(args.data_root, args.output_dir, args.report_dir)
    print(json.dumps({"decision": payload["decision"], "p90_success": payload["p90_success"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
