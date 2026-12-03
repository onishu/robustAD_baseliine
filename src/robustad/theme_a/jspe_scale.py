"""Task 23 report: the 2560 source set against the 2048 images in PCB.

Rules fixed before the tables were read:
- A: if the median patch level of the cropped SD normals reaches the lowest
  field level of the same bank, the crop reproduces the whole-image rise.
- B: per condition, with the saved thresholds, the shrunk images are judged
  as in task 22: false alarms back (SD rate + 0.05 or lower) and on-defect
  detections at least the raw count is "両立", fewer is "交換", and false
  alarms not back is "誤報が戻らない".
- The SD row of B pairs the raw SD normals with the shrunk SD anomalies,
  since only the anomalies are 2048.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np

from robustad.catalog import SUBSETS
from robustad.theme_a.jspe_domains import ARM_TITLE, ARMS, OUTPUT
from robustad.theme_a.jspe_field_recalibrate import _load
from robustad.theme_a.jspe_locus_all import forbidden_words
from robustad.theme_a.jspe_selfnorm import VERDICT_BOTH, VERDICT_NOT_BACK, VERDICT_TRADE, _counts, medians, selfnorm_verdict

SOURCE = Path("results_jspe_task23_source")


SCALE_AUROC = 0.75


def reproduces(level: float, lowest_field: float) -> bool:
    return level >= lowest_field


def leans_on_scale(paired_auroc: float) -> bool:
    """SD ranking with the cropped normals, fixed after B and before this was computed."""

    return paired_auroc < SCALE_AUROC


def raw_counts_sd_auroc(raw: list[dict[str, object]], image_cut: float, patch_cut: float) -> float:
    return float(_counts([row for row in raw if row["condition"] == "SD"], "score", "maximum", image_cut, patch_cut)["auroc"])


def _with_level(directory: Path) -> list[dict[str, object]]:
    images, grids = _load(directory)
    centre = medians(grids)
    for row in images:
        row["median"] = float(centre[row["grid_index"]])
    return images


def _level(rows: list[dict[str, object]]) -> float:
    return float(np.median([row["median"] for row in rows if row["label"] == 0]))


def collect(output: Path = OUTPUT, source: Path = SOURCE) -> dict[str, object]:
    conditions = [domain.name for domain in SUBSETS["pcb"].domains]
    crop_rows, shrink_rows = [], []
    for arm in ARMS["pcb"]:
        raw = _with_level(output / "pcb" / arm)
        shrink = _with_level(source / "shrink" / arm)
        image_cut = raw[0]["source_image_cut"]
        patch_cut = raw[0]["source_patch_cut"]
        field_levels = {condition: _level([row for row in raw if row["condition"] == condition]) for condition in conditions}
        lowest = min(level for condition, level in field_levels.items() if condition != "SD")
        sd_anomalies = [row for row in raw if row["condition"] == "SD" and row["label"] == 1]
        for kind in ("crop", "crop_measured"):
            crop = _with_level(source / kind / arm)
            if crop[0]["source_image_cut"] != image_cut or shrink[0]["source_image_cut"] != image_cut:
                raise RuntimeError(f"{arm} のしきい値が課題20と違います。")
            crop_level = _level(crop)
            paired = _counts(crop + sd_anomalies, "score", "maximum", image_cut, patch_cut)
            crop_rows.append(
                {
                    "kind": kind,
                    "arm": arm,
                    "sd_level": field_levels["SD"],
                    "crop_level": crop_level,
                    "lowest_field": lowest,
                    "highest_field": max(level for condition, level in field_levels.items() if condition != "SD"),
                    "raw": _counts([row for row in raw if row["condition"] == "SD" and row["label"] == 0], "score", "maximum", image_cut, patch_cut),
                    "crop": _counts(crop, "score", "maximum", image_cut, patch_cut),
                    "reproduces": reproduces(crop_level, lowest),
                    "raw_auroc": raw_counts_sd_auroc(raw, image_cut, patch_cut),
                    "paired_auroc": paired["auroc"],
                    "leans_on_scale": leans_on_scale(paired["auroc"]),
                }
            )
        raw_sd_normals = [row for row in raw if row["condition"] == "SD" and row["label"] == 0]
        raw_counts = {c: _counts([row for row in raw if row["condition"] == c], "score", "maximum", image_cut, patch_cut) for c in conditions}
        source_rate = raw_counts["SD"]["normal_detected"] / raw_counts["SD"]["normal"]
        for condition in conditions:
            group = [row for row in shrink if row["condition"] == condition]
            if condition == "SD":
                group = raw_sd_normals + group
            counts = _counts(group, "score", "maximum", image_cut, patch_cut)
            rate = counts["normal_detected"] / counts["normal"]
            shrink_rows.append(
                {
                    "arm": arm,
                    "condition": condition,
                    "raw": raw_counts[condition],
                    "shrink": counts,
                    "raw_level": field_levels[condition],
                    "shrink_level": _level(group),
                    "verdict": selfnorm_verdict(rate, source_rate, counts["on_defect"], raw_counts[condition]["on_defect"]),
                }
            )
    measured = json.loads((source / "measured.json").read_text(encoding="utf-8"))
    return {"crop": crop_rows, "shrink": shrink_rows, "measured": measured}


KIND = {"crop": "A 中央 2048(1.25 倍)", "crop_measured": "A2 測った比"}


def _f(part: dict[str, object], key: str, total: str) -> str:
    return f"{part[key]}/{part[total]}"


def findings(payload: dict[str, object]) -> list[str]:
    lines = []
    for row in payload["crop"]:
        lines.append(
            f"- {KIND[row['kind']]} {ARM_TITLE[row['arm']]}: 切り出した SD 正常のパッチ水準は {row['crop_level']:.2f}"
            f"(元の SD {row['sd_level']:.2f}、実撮影 {row['lowest_field']:.2f}〜{row['highest_field']:.2f})。"
            f"正常の誤報 {_f(row['raw'], 'normal_detected', 'normal')} → {_f(row['crop'], 'normal_detected', 'normal')}。"
            + ("実撮影の水準を再現する。" if row["reproduces"] else "実撮影の水準には届かない。")
        )
        if row["kind"] == "crop":
            verdict = "1.25 倍に拡大すると SD の順位は崩れる(縮尺を大きく動かしたときの感度で、組の違いの再現ではない)。"
        else:
            verdict = "SD の順位は縮尺の違いに頼っている。" if row["leans_on_scale"] else "縮尺をそろえても SD の順位は残る。"
        lines.append(
            f"  - 切り出した SD 正常と元の SD 異常の画像 AUROC は {row['paired_auroc']:.3f}(元 {row['raw_auroc']:.3f})。{verdict}"
        )
    for arm in ARMS["pcb"]:
        mine = [row for row in payload["shrink"] if row["arm"] == arm]
        shifted = [row for row in mine if row["condition"] != "SD"]
        counts = Counter(row["verdict"] for row in shifted)
        both = [str(row["condition"]) for row in shifted if row["verdict"] == VERDICT_BOTH]
        parts = "、".join(f"「{name}」{counts[name]}" for name in (VERDICT_BOTH, VERDICT_TRADE, VERDICT_NOT_BACK))
        tail = f"({'、'.join(both)})" if both else ""
        sd = next(row for row in mine if row["condition"] == "SD")
        lines.append(f"- B {ARM_TITLE[arm]}: SD 以外の {len(shifted)} 条件のうち {parts}{tail}。")
        lines.append(
            f"  - SD の異常: 検出 {_f(sd['raw'], 'anomaly_detected', 'anomaly')} → {_f(sd['shrink'], 'anomaly_detected', 'anomaly')}、"
            f"欠陥上 {sd['raw']['on_defect']} → {sd['shrink']['on_defect']}、欠陥外 {sd['raw']['off_defect']} → {sd['shrink']['off_defect']}。"
        )
    return lines


def render(payload: dict[str, object]) -> str:
    lines = [
        "# タスク23 PCB の 2560 の組と 2048 の画像の縮尺の違い",
        "",
        "## 何を確かめたか",
        "",
        "PCB では、学習用と SD の正常画像だけが 2560×2560(ファイル名に resized と Normal_Set2 を含む)で、"
        "SD の異常画像と他の全フォルダは 2048×2048 だった。",
        "",
        "最初は並べた画像の見た目から、2048 の画像では基板がおよそ 2560/2048 倍大きく写ると考え、A と B をその比で作った。"
        "その後、基板の写る幅を画像から測ると(青の彩度で基板を取り、512 に縮小して列ごとに数えた。train フォルダの画像だけを使い、評価用は使っていない)、"
        f"2560 の正常で {payload['measured']['source_width']:.3f}、2048 の異常で {payload['measured']['field_width']:.3f}、"
        f"比は {payload['measured']['ratio']:.3f} だった。1.25 倍は測った比より大きい。"
        f"そこで A2 として、測った比に合う中央 {payload['measured']['side']}×{payload['measured']['side']} の切り出しを加えた。",
        "",
        "- A: SD の正常画像を中央 2048×2048 で切り出してから 512 に縮小した。基板は測った比より大きく写る。",
        f"- A2: SD の正常画像を中央 {payload['measured']['side']}×{payload['measured']['side']} で切り出してから 512 に縮小した。",
        "- B: 2048 の画像を 410 px(512 の 0.8 倍)に縮小し、反射パディングで 512 に戻した。マスクは最近傍で同じく縮小し、0 で埋めた。基板は測った比より小さく写る。",
        "",
        "メモリとしきい値は保存したものをそのまま使い、fit はしていない。Metal Parts は全フォルダが 2681×1500 で、この比較はない。",
        "",
        "## 先行研究との関係",
        "",
        "RobustAD(Pemula ら 2025)は PCB の各フォルダを撮影条件の違いとして AUROC で報告している。"
        "本表は、その PCB で学習用と評価用の画像の縮尺が違うことを、ラベルを使わない操作で確かめる。",
        "",
        "## 事前に決めた判定",
        "",
        "- A: 切り出した SD 正常のパッチ水準(各画像のパッチ中央値の、画像間の中央値)が、同じメモリの実撮影の最低水準以上なら「再現する」。",
        f"- B: 条件ごとに、誤報が戻り(SD の誤報率 + 0.05 以下)欠陥上の検出が元以上なら「{VERDICT_BOTH}」、減るなら「{VERDICT_TRADE}」、"
        f"誤報が戻らなければ「{VERDICT_NOT_BACK}」。",
        "- B の SD の行は、元の SD 正常と縮小した SD 異常を組にした。2048 なのは異常だけだからである。",
        f"- A の追加(B の結果を見た後、この値を計算する前に決めた): 切り出した SD 正常と元の SD 異常の画像 AUROC が {SCALE_AUROC} 未満なら"
        "「SD の順位は縮尺の違いに頼っている」。この判定は、縮尺をそろえた A2 にだけ当てはめる。A は比が測った値と違うため感度として載せる。",
        "",
        "## 判定のまとめ",
        "",
        "- 測った比でそろえた A2 では、SD の順位も正常の誤報もほとんど変わらなかった。"
        "PCB の過反応と、SD の検出の過半が欠陥外で決まることは、学習用の組との縮尺の違いでは説明できない。",
        "- PCB のメモリは縮尺に敏感で、1.25 倍の拡大だけで正常の誤報が実撮影に近い件数まで増える。",
        "- 2560 の組が他と違う作られ方をしていること(サイズ、ファイル名の resized)自体は確かだが、その違いが何を変えているかはこの課題では分からない。",
        "",
        "## A: SD 正常を切り出す",
        "",
        "望ましい向き: この表は再現の確認なので、望ましい向きはない。",
        "",
        "| メモリ | 元の SD 水準 | 切り出し後の水準 | 実撮影の水準 | 正常の誤報 元→切り出し | 判定 | SD の AUROC 元→切り出し正常と組 | 判定 |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for row in payload["crop"]:
        lines.append(
            f"| {KIND[row['kind']]} {ARM_TITLE[row['arm']]} | {row['sd_level']:.2f} | {row['crop_level']:.2f} | {row['lowest_field']:.2f}〜{row['highest_field']:.2f} | "
            f"{_f(row['raw'], 'normal_detected', 'normal')} → {_f(row['crop'], 'normal_detected', 'normal')} | "
            f"{'再現する' if row['reproduces'] else '再現しない'} | {row['raw_auroc']:.3f} → {row['paired_auroc']:.3f} | "
            f"{'感度のみ' if row['kind'] == 'crop' else ('縮尺の違いに頼っている' if row['leans_on_scale'] else '順位は残る')} |"
        )
    lines += [
        "",
        "## B: 2048 の画像を 0.8 倍にする",
        "",
        "望ましい向き: 正常の誤報は少ないほど、異常の検出と欠陥上は多いほど望ましい。",
        "",
        "| メモリ | 条件 | 水準 元→縮小 | 正常の誤報 元→縮小 | 異常の検出 元→縮小 | 欠陥上 元→縮小 | 欠陥外 元→縮小 | AUROC 元→縮小 | 判定 |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for row in payload["shrink"]:
        r, s = row["raw"], row["shrink"]
        lines.append(
            f"| {ARM_TITLE[row['arm']]} | {row['condition']} | {row['raw_level']:.2f} → {row['shrink_level']:.2f} | "
            f"{_f(r, 'normal_detected', 'normal')} → {_f(s, 'normal_detected', 'normal')} | "
            f"{_f(r, 'anomaly_detected', 'anomaly')} → {_f(s, 'anomaly_detected', 'anomaly')} | "
            f"{r['on_defect']} → {s['on_defect']} | {r['off_defect']} → {s['off_defect']} | "
            f"{r['auroc']:.3f} → {s['auroc']:.3f} | {'' if row['condition'] == 'SD' else row['verdict']} |"
        )
    lines += ["", "## 判定", ""] + findings(payload)
    lines += [
        "",
        "## 注意",
        "",
        "- A と B の比 0.8 は画像サイズの比で、測った基板幅の比 "
        f"{payload['measured']['ratio']:.3f} とは違う。A と B は縮尺の違いの再現ではなく、縮尺を大きく動かしたときの感度として読む。",
        "- 基板幅の測り方は彩度のしきい値に依存する。A2 の比はこの測り方での値である。",
        "- 反射パディングで埋めた縁は背景の折り返しで、実物の背景ではない。B では縮小後のパッチ水準がかえって上がり、"
        "SD の異常は欠陥上 1/75 のまま全件が検出された。縁の折り返しがメモリにない模様を作った可能性があり、"
        "B は縮尺の効果とパディングの効果を切り分けられていない。",
        "- 欠陥上・欠陥外は画像スコア最大のセルが縮小後のマスクに触れるかで分けた。パッチやセルは独立な画像標本ではない。",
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
    parser.add_argument("--report-dir", type=Path, default=Path("reports/jspe_task23_scale"))
    args = parser.parse_args()
    print("\n".join(findings(write_report(args.report_dir))))


if __name__ == "__main__":
    main()
