"""Task 22: subtract each image's median patch score and keep the source threshold.

Tasks 20 and 21 showed that in every real PCB condition most detections were
decided off the defect, and that field recalibration buys the false alarms
back with detections. This tries one training-free aggregation, fixed before
any result was read:

- image score = PatchCore image score - median of that image's patch grid
- patch score = patch score - median of that image's patch grid
- both thresholds are the linear 0.95 quantile on the untransformed
  calibration 36 images, with no field image used.

Related work: NFAD (arXiv 2608.29112) removes a nuisance subspace in feature
space; Robust Distribution Alignment (arXiv 2503.14910) aligns target patches
by gradient updates and notes that anomalous patches lose discriminability.
Both report image AUROC. Median subtraction itself appears only for display
in PatchCore code. The difference here is the fixed-threshold verdict on
false alarms and on-defect detections together.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np

from robustad.catalog import SUBSETS
from robustad.metrics import safe_auroc
from robustad.prepare.calibration import image_threshold, patch_threshold
from robustad.prepare.spec import TARGET_IMAGE_FPR, TARGET_PATCH_FPR
from robustad.theme_a.decision_locus import IMAGE_WITHOUT_COMPONENT, LOCAL_LOST, LOCAL_ONLY, NONFINITE, OFF_DEFECT, ON_DEFECT
from robustad.theme_a.jspe_domains import ARM_TITLE, ARMS, DATASET_TITLE, OUTPUT
from robustad.theme_a.jspe_field_recalibrate import _load, classify, false_alarm_back
from robustad.theme_a.jspe_locus_all import forbidden_words

SELFNORM = Path("results_jspe_task22_selfnorm")
VERDICT_BOTH = "両立"
VERDICT_TRADE = "交換"
VERDICT_NOT_BACK = "誤報が戻らない"


def selfnorm_verdict(rate: float, source_rate: float, on_defect: int, raw_on_defect: int) -> str:
    if not false_alarm_back(rate, source_rate):
        return VERDICT_NOT_BACK
    if on_defect >= raw_on_defect:
        return VERDICT_BOTH
    return VERDICT_TRADE


def medians(grids: np.ndarray) -> np.ndarray:
    return np.median(np.asarray(grids, dtype=np.float32).reshape(grids.shape[0], -1), axis=1).astype(np.float64)


def selfnorm_thresholds(scores: np.ndarray, grids: np.ndarray) -> tuple[float, float]:
    centre = medians(grids)
    image_cut = float(image_threshold(np.asarray(scores, dtype=np.float64) - centre, TARGET_IMAGE_FPR))
    shifted = np.asarray(grids, dtype=np.float64).reshape(grids.shape[0], -1) - centre[:, None]
    patch_cut = float(patch_threshold(shifted.ravel(), TARGET_PATCH_FPR))
    return image_cut, patch_cut


def _counts(rows: list[dict[str, object]], score_key: str, max_key: str, image_cut: float, patch_cut: float) -> dict[str, object]:
    normals = [row for row in rows if row["label"] == 0]
    anomalies = [row for row in rows if row["label"] == 1]
    labels = Counter(classify(row[score_key], row[max_key], row["on_defect"], image_cut, patch_cut) for row in anomalies)
    y = np.asarray([0] * len(normals) + [1] * len(anomalies))
    s = np.asarray([row[score_key] for row in normals + anomalies], dtype=np.float64)
    return {
        "normal": len(normals),
        "normal_detected": sum(row[score_key] >= image_cut for row in normals),
        "anomaly": len(anomalies),
        "anomaly_detected": sum(row[score_key] >= image_cut for row in anomalies),
        "on_defect": labels[ON_DEFECT],
        "off_defect": labels[OFF_DEFECT],
        "without_component": labels[IMAGE_WITHOUT_COMPONENT],
        "local_only": labels[LOCAL_ONLY],
        "local_lost": labels[LOCAL_LOST],
        "nonfinite": labels[NONFINITE],
        "auroc": safe_auroc(y, s),
    }


def collect(output: Path = OUTPUT, selfnorm: Path = SELFNORM) -> dict[str, object]:
    payload: dict[str, object] = {}
    for dataset, arms in ARMS.items():
        conditions = [domain.name for domain in SUBSETS[dataset].domains]
        rows = []
        for arm in arms:
            images, grids = _load(output / dataset / arm)
            centre = medians(grids)
            for row in images:
                shift = float(centre[row["grid_index"]])
                row["median"] = shift
                row["norm_score"] = row["score"] - shift
                row["norm_maximum"] = row["maximum"] - shift
            cal_scores = np.load(selfnorm / dataset / arm / "calibration_scores.npy")
            cal_grids = np.load(selfnorm / dataset / arm / "calibration_grids.npy")
            image_cut, patch_cut = selfnorm_thresholds(cal_scores, cal_grids)
            raw_image_cut = images[0]["source_image_cut"]
            raw_patch_cut = images[0]["source_patch_cut"]
            by_condition = {}
            for condition in conditions:
                group = [row for row in images if row["condition"] == condition]
                by_condition[condition] = {
                    "raw": _counts(group, "score", "maximum", raw_image_cut, raw_patch_cut),
                    "norm": _counts(group, "norm_score", "norm_maximum", image_cut, patch_cut),
                    "median_normal": float(np.median([row["median"] for row in group if row["label"] == 0])),
                }
            source = by_condition["SD"]
            for condition in conditions:
                entry = by_condition[condition]
                raw, norm = entry["raw"], entry["norm"]
                raw_rate = source["raw"]["normal_detected"] / source["raw"]["normal"]
                norm_rate = norm["normal_detected"] / norm["normal"]
                rows.append(
                    {
                        "arm": arm,
                        "condition": condition,
                        "image_cut": image_cut,
                        "patch_cut": patch_cut,
                        "raw": raw,
                        "norm": norm,
                        "median_normal": entry["median_normal"],
                        "verdict": selfnorm_verdict(norm_rate, raw_rate, norm["on_defect"], raw["on_defect"]),
                    }
                )
        payload[dataset] = rows
    return payload


def _f(part: dict[str, object], key: str, total: str) -> str:
    return f"{part[key]}/{part[total]}"


def _finding(rows: list[dict[str, object]]) -> list[str]:
    lines = []
    for arm in dict.fromkeys(row["arm"] for row in rows):
        mine = [row for row in rows if row["arm"] == arm]
        sd = next(row for row in mine if row["condition"] == "SD")
        shifted = [row for row in mine if row["condition"] != "SD"]
        counts = Counter(row["verdict"] for row in shifted)
        both = [str(row["condition"]) for row in shifted if row["verdict"] == VERDICT_BOTH]
        named = {VERDICT_BOTH: f"({'、'.join(both)})" if both else ""}
        parts = "、".join(
            f"「{name}」{counts[name]}{named.get(name, '')}" for name in (VERDICT_BOTH, VERDICT_TRADE, VERDICT_NOT_BACK)
        )
        lines.append(f"- {ARM_TITLE[arm]}: SD 以外の {len(shifted)} 条件のうち {parts}。")
        lines.append(
            f"  - SD では、正常の誤報 {_f(sd['raw'], 'normal_detected', 'normal')} → {_f(sd['norm'], 'normal_detected', 'normal')}、"
            f"異常の検出 {_f(sd['raw'], 'anomaly_detected', 'anomaly')} → {_f(sd['norm'], 'anomaly_detected', 'anomaly')}、"
            f"欠陥上 {sd['raw']['on_defect']} → {sd['norm']['on_defect']}。"
        )
        low = min(float(row["median_normal"]) for row in shifted)
        high = max(float(row["median_normal"]) for row in shifted)
        lines.append(
            f"  - 正常画像のパッチ中央値(条件内の中央値)は SD で {float(sd['median_normal']):.2f}、"
            f"SD 以外で {low:.2f}〜{high:.2f}(記述として載せる)。"
        )
    return lines


def render(payload: dict[str, object]) -> str:
    lines = [
        "# タスク22 画像ごとのパッチ中央値を引き、元のしきい値のまま数える",
        "",
        "## 何を確かめたか",
        "",
        "画像スコアとパッチスコアから、その画像のパッチスコアの中央値を引いた。"
        "しきい値は未変換の較正画像 36 枚に同じ処理をした 95% 点で、現場の画像は使っていない。"
        "集計はこの一つだけを、結果を見る前に決めた。fit はしていない。",
        "",
        "## 先行研究との関係",
        "",
        "- NFAD(arXiv 2608.29112)は特徴空間で撮影条件の成分を除く。Robust Distribution Alignment(arXiv 2503.14910)は"
        "勾配で現場パッチに合わせ、異常パッチの判別力が落ちると述べている。どちらも画像 AUROC で報告している。",
        "- 中央値を引く処理自体は PatchCore の実装で表示にだけ使われており、集計の方法としての新しさはない。",
        "- 本表の差は、固定しきい値の上で、正常の誤報と欠陥上で決まった検出を同時に判定したことに限る。",
        "",
        "## 事前に決めた判定",
        "",
        "- 条件ごとに、中央値を引いたスコアの正常の誤報率が、同じメモリの元のスコアでの SD の誤報率 + 0.05 以下なら「誤報が戻る」。",
        f"- 誤報が戻り、欠陥上で決まった検出が元のスコア以上なら「{VERDICT_BOTH}」、減るなら「{VERDICT_TRADE}」。",
        f"- 誤報が戻らなければ「{VERDICT_NOT_BACK}」。",
    ]
    for dataset, rows in payload.items():
        lines += [
            "",
            f"## {DATASET_TITLE[dataset]}",
            "",
            "望ましい向き: 正常の誤報は少ないほど、異常の検出と欠陥上は多いほど望ましい。",
            "",
            "| メモリ | 条件 | 正常の誤報 元→引く | 異常の検出 元→引く | 欠陥上 元→引く | 欠陥外 元→引く | AUROC 元→引く | 正常の中央値 | 判定 |",
            "|---|---|---|---|---|---|---|---|---|",
        ]
        for row in rows:
            r, n = row["raw"], row["norm"]
            lines.append(
                f"| {ARM_TITLE[row['arm']]} | {row['condition']} | "
                f"{_f(r, 'normal_detected', 'normal')} → {_f(n, 'normal_detected', 'normal')} | "
                f"{_f(r, 'anomaly_detected', 'anomaly')} → {_f(n, 'anomaly_detected', 'anomaly')} | "
                f"{r['on_defect']} → {n['on_defect']} | {r['off_defect']} → {n['off_defect']} | "
                f"{r['auroc']:.3f} → {n['auroc']:.3f} | {row['median_normal']:.2f} | "
                f"{'' if row['condition'] == 'SD' else row['verdict']} |"
            )
        lines += ["", "### 判定", ""] + _finding(rows)
    lines += [
        "",
        "## 注意",
        "",
        "- 中央値は課題20で float16 で保存した格子から計算した。較正画像で確かめた丸めの差は 0.007 以下。",
        "- 欠陥上・欠陥外は画像スコア最大のセルがマスクに触れるかで分けた。中央値を引いても最大のセルの位置は変わらない。",
        "- パッチやセルは独立な画像標本ではない。",
    ]
    text = "\n".join(lines) + "\n"
    bad = forbidden_words(text)
    if bad:
        raise RuntimeError(f"禁止語があります: {bad}")
    return text


def write_report(report_dir: Path) -> dict[str, object]:
    payload = collect()
    report_dir.mkdir(parents=True, exist_ok=True)
    (report_dir / "REPORT.md").write_text(render(payload), encoding="utf-8")
    (report_dir / "summary.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=float), encoding="utf-8")
    return payload


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report-dir", type=Path, default=Path("reports/jspe_task22_selfnorm"))
    args = parser.parse_args()
    payload = write_report(args.report_dir)
    for dataset, rows in payload.items():
        print(dataset)
        print("\n".join(_finding(rows)))


if __name__ == "__main__":
    main()
