"""Seed 1 check of the fixed 0.1 coreset rule. The rule is not refit from the outcome."""

from __future__ import annotations

import json
from pathlib import Path

from robustad.theme_a.jspe41_spec import SERIES
from robustad.theme_a.jspe_bootstrap import _fmt, evaluate_capacity
from robustad.theme_a.jspe_locus_all import forbidden_words
from robustad.theme_a.threshold_split import count_at, drop_split, read_table, scores_for

SENTENCE_HOLDS = "保存パッチ数を向きの数に比例させた3向きのメモリは、±5° の正常誤検出を 0°だけより少なくし、未変換の異常検出を 0°だけ以上に保つ"
SENTENCE_DEPENDS = "規則は seed に依存する"
CONDITIONS = tuple(name for name, _angles in SERIES)
KNOWN_SEED0_CAP3_FIT_SECONDS = 4147.147181599998
SEED0_KNOWN = {
    "control_m5": 81,
    "control_p5": 81,
    "control_anomaly": 66,
    "cap3_m5": 9,
    "cap3_p5": 12,
    "cap3_anomaly": 69,
}


def rule_parts(
    normal_m5: int,
    normal_p5: int,
    base_m5: int,
    base_p5: int,
    anomaly: int,
    base_anomaly: int,
) -> dict[str, bool]:
    """(a) both rotated normal counts are smaller. (b) untransformed anomalies do not fall."""

    if min(normal_m5, normal_p5, base_m5, base_p5, anomaly, base_anomaly) < 0:
        raise ValueError("件数が負です。")
    a_m5 = normal_m5 < base_m5
    a_p5 = normal_p5 < base_p5
    return {"a": a_m5 and a_p5, "a_m5": a_m5, "a_p5": a_p5, "b": anomaly >= base_anomaly}


def judgment_paragraph(seed0: dict[str, bool], seed1: dict[str, bool]) -> str:
    """The fixed sentence applies only when both seeds satisfy (a) and (b)."""

    holds0 = seed0["a"] and seed0["b"]
    holds1 = seed1["a"] and seed1["b"]
    if holds0 and holds1:
        return SENTENCE_HOLDS
    broken = [name for name in ("a", "b") if not seed1[name]]
    if holds0 and broken:
        which = " と ".join(f"({name})" for name in broken)
        return f"seed 1 では {which} が崩れた。{SENTENCE_DEPENDS}"
    if holds1 and not holds0:
        return f"seed 0 では (a) と (b) の両方が揃っていない。{SENTENCE_DEPENDS}"
    return f"seed 0 と seed 1 の両方で (a) と (b) の両方が揃っていない。{SENTENCE_DEPENDS}"


def _threshold(path: Path) -> tuple[float, float]:
    payload = json.loads((path / "thresholds.json").read_text(encoding="utf-8"))
    return float(payload["image"]["threshold"]), float(payload["patch"]["threshold"])


def _official(path: Path) -> dict[str, dict[str, int]]:
    rows = read_table(path / "tables" / "images.csv")
    image_cut, _patch_cut = _threshold(path)
    found = {}
    for condition in CONDITIONS:
        normal_hits, normal_n = count_at(scores_for(rows, condition, "0"), image_cut)
        anomaly_hits, anomaly_n = count_at(scores_for(rows, condition, "1"), image_cut)
        found[condition] = {
            "normal_detected": normal_hits,
            "normal": normal_n,
            "anomaly_detected": anomaly_hits,
            "anomaly": anomaly_n,
        }
    return found


def _crossed(path: Path, threshold: float) -> dict[str, dict[str, tuple[int, int]]]:
    rows = read_table(path / "tables" / "images.csv")
    found = {}
    for condition in CONDITIONS:
        found[condition] = {
            "normal": count_at(scores_for(rows, condition, "0"), threshold),
            "anomaly": count_at(scores_for(rows, condition, "1"), threshold),
        }
    return found


def _drops(left: Path, right: Path) -> dict[str, dict[str, object]]:
    left_rows = read_table(left / "tables" / "images.csv")
    right_rows = read_table(right / "tables" / "images.csv")
    left_cut, _left_patch = _threshold(left)
    right_cut, _right_patch = _threshold(right)
    found = {}
    for condition in CONDITIONS:
        anomaly = scores_for(left_rows, condition, "1")
        found[condition] = drop_split(anomaly, scores_for(right_rows, condition, "1"), left_cut, right_cut)
        found[condition]["anomaly"] = len(anomaly)
    return found


def _parts_from(control: dict[str, dict[str, int]], matched: dict[str, dict[str, int]]) -> dict[str, bool]:
    return rule_parts(
        matched["series_m5"]["normal_detected"],
        matched["series_p5"]["normal_detected"],
        control["series_m5"]["normal_detected"],
        control["series_p5"]["normal_detected"],
        matched["sd_original"]["anomaly_detected"],
        control["sd_original"]["anomaly_detected"],
    )


def _pair_text(hits: int, total: int) -> str:
    return f"{hits}/{total}"


def _count_line(condition: str, arms: list[dict[str, dict[str, int]]]) -> str:
    cells = []
    for arm in arms:
        slot = arm[condition]
        cells.append(_pair_text(slot["normal_detected"], slot["normal"]))
        cells.append(_pair_text(slot["anomaly_detected"], slot["anomaly"]))
    return f"| {condition} | " + " | ".join(cells) + " |"


def _seed_lines(title: str, control: dict, augment: dict, matched: dict, parts: dict[str, bool]) -> list[str]:
    a_text = "成り立つ" if parts["a"] else "崩れている"
    b_text = "成り立つ" if parts["b"] else "崩れている"
    return [
        f"### {title}",
        "",
        (
            f"series_m5 の正常は 0°だけ {_pair_text(control['series_m5']['normal_detected'], control['series_m5']['normal'])}、"
            f"176,947 は {_pair_text(matched['series_m5']['normal_detected'], matched['series_m5']['normal'])} である。"
            f"series_p5 の正常は 0°だけ {_pair_text(control['series_p5']['normal_detected'], control['series_p5']['normal'])}、"
            f"176,947 は {_pair_text(matched['series_p5']['normal_detected'], matched['series_p5']['normal'])} である。"
            f"(a) は{a_text}。"
        ),
        (
            f"sd_original の異常は 0°だけ {_pair_text(control['sd_original']['anomaly_detected'], control['sd_original']['anomaly'])}、"
            f"176,947 は {_pair_text(matched['sd_original']['anomaly_detected'], matched['sd_original']['anomaly'])} である。"
            f"(b) は{b_text}。"
        ),
        "",
        "正常の件数は画像しきい値以上で、分子が小さい方が誤検出が少ない。異常の件数は画像しきい値以上で、分子が大きい方が見逃しが少ない。",
        "",
        "| 条件 | 0°だけ 正常 | 異常 | 3向き 58982 正常 | 異常 | 3向き 176947 正常 | 異常 |",
        "|---|---:|---:|---:|---:|---:|---:|",
        *[_count_line(condition, [control, augment, matched]) for condition in CONDITIONS],
        "",
    ]


def _drop_lines(title: str, splits: dict[str, dict[str, object]]) -> list[str]:
    lines = [
        f"### {title} 検出から未検出",
        "",
        "異常画像だけを見ている。落ちた枚は、左のメモリで画像しきい値以上、かつ右のメモリで画像しきい値未満の枚である。しきい値移動は、そのうち右のスコアが左のしきい値以上の枚である。スコア低下は、左のしきい値未満の枚である。",
        "",
        "| 条件 | 落ちた枚 | しきい値移動 | スコア低下 | 過半がしきい値移動 | 逆に超えた枚 |",
        "|---|---:|---:|---:|---|---:|",
    ]
    for condition in CONDITIONS:
        item = splits[condition]
        majority = "—" if item["majority_threshold_shift"] is None else ("はい" if item["majority_threshold_shift"] else "いいえ")
        dropped = int(item["dropped"])
        shift = "—" if dropped == 0 else f"{item['threshold_shift']}/{dropped}"
        score = "—" if dropped == 0 else f"{item['score_drop']}/{dropped}"
        lines.append(
            f"| {condition} | {dropped}/{item['anomaly']} | {shift} | {score} | {majority} | {item['gained']} |"
        )
    lines.append("")
    return lines


def _cross_lines(title: str, left_name: str, right_name: str, left_at_right: dict, right_at_left: dict) -> list[str]:
    lines = [
        f"### {title}",
        "",
        "診断は、スコアとしきい値の出どころが違う。診断の件数でメモリを選んでいない。",
        "",
        f"| 条件 | {left_name}×{right_name}のしきい値 正常 | 異常 | {right_name}×{left_name}のしきい値 正常 | 異常 |",
        "|---|---:|---:|---:|---:|",
    ]
    for condition in CONDITIONS:
        left = left_at_right[condition]
        right = right_at_left[condition]
        lines.append(
            f"| {condition} | {left['normal'][0]}/{left['normal'][1]} | {left['anomaly'][0]}/{left['anomaly'][1]} | "
            f"{right['normal'][0]}/{right['normal'][1]} | {right['anomaly'][0]}/{right['anomaly'][1]} |"
        )
    lines.append("")
    return lines


def _interval_lines(subjects: list[tuple[str, list[dict[str, object]]]]) -> list[str]:
    lines = [
        "## 区間",
        "",
        "画像IDを単位に、正常と異常を別々に復元抽出する層別ブートストラップを 2,000 回した。各差の乱数は seed 0 から始める。差は 176,947 から比べるメモリを引いた値である。0 を含むことを、差が無いことにはしない。",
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
    lines.append("")
    return lines


def _preflight_lines(estimate: dict[str, object], fit_seconds: float | None) -> list[str]:
    gpu = estimate.get("gpu") or {}
    if gpu.get("available"):
        gpu_text = (
            f"GPU は {gpu.get('name')} で、空き {float(gpu['free_bytes']) / 1024**3:.2f} GB、"
            f"総量 {float(gpu['total_bytes']) / 1024**3:.2f} GB だった。"
        )
    else:
        gpu_text = "GPU は見当たらなかった。"
    lines = [
        "## 実行前",
        "",
        (
            f"空きメモリは {float(estimate['free_ram_bytes']) / 1024**3:.2f} GB、"
            f"総量は {float(estimate['total_ram_bytes']) / 1024**3:.2f} GB、"
            f"ディスクの空きは {float(estimate['free_disk_bytes']) / 1024**3:.2f} GB だった。"
            + gpu_text
            + f"seed 0 の 176,947 fit は {KNOWN_SEED0_CAP3_FIT_SECONDS / 60:.1f} 分だった。"
            "seed 1 も保存パッチ数は同じ 176,947 なので、同程度を見込んだ。"
        ),
        "",
    ]
    if fit_seconds is not None:
        lines.extend([f"実行した seed 1 の fit は {fit_seconds / 60:.1f} 分だった。", ""])
    return lines


def render(payload: dict[str, object]) -> str:
    lines = [
        "# タスク15 保存パッチ数の規則を seed 1 で確かめる",
        "",
        "状態: PCB、PatchCore、seed 1。0°と±5°の3向きで、保存パッチ数を候補 1,769,472 の 0.1 倍である 176,947 に固定して fit した。採点は SERIES の8条件だけで、しきい値はこのメモリの未変換 calibration 36 枚から取った。seed 0 の 176,947 と、両 seed の 58,982 は作り直していない。テスト結果から、しきい値、角度、余白、保存パッチ数は選んでいない。",
        "",
        *_preflight_lines(payload["estimate"], payload.get("fit_seconds")),
        "## 判定",
        "",
        str(payload["paragraph"]),
        "",
        "規則は二つである。(a) series_m5 と series_p5 の正常件数が、どちらも 0°だけより少ない。(b) sd_original の異常件数が、0°だけの件数以上である。seed 0 にも同じ規則を当てている。",
        "",
    ]
    lines.extend(_seed_lines("seed 0", payload["seed0"]["control"], payload["seed0"]["augment"], payload["seed0"]["cap3"], payload["seed0"]["parts"]))
    lines.extend(_seed_lines("seed 1", payload["seed1"]["control"], payload["seed1"]["augment"], payload["seed1"]["cap3"], payload["seed1"]["parts"]))
    lines.extend(
        [
            "## しきい値",
            "",
            "差は、そのメモリの画像しきい値から 0°だけの画像しきい値を引いた値である。正は、そのメモリのしきい値が高い。",
            "",
            "| seed | メモリ | 画像しきい値 | 0°だけとの差 | パッチしきい値 | 0°だけとの差 |",
            "|---|---|---:|---:|---:|---:|",
        ]
    )
    for seed_name, block in (("seed 0", payload["seed0"]), ("seed 1", payload["seed1"])):
        base = float(block["thresholds"]["control"][0])
        base_patch = float(block["thresholds"]["control"][1])
        for key, title in (("control", "0°だけ"), ("augment", "3向き 58982"), ("cap3", "3向き 176947")):
            image, patch = block["thresholds"][key]
            lines.append(
                f"| {seed_name} | {title} | {image:.3f} | {image - base:+.3f} | {patch:.3f} | {patch - base_patch:+.3f} |"
            )
    lines.extend(["", "## 診断", ""])
    for seed_name, block in (("seed 0", payload["seed0"]), ("seed 1", payload["seed1"])):
        lines.extend(
            _cross_lines(
                f"{seed_name} 0°だけと 176947",
                "0°だけ",
                "176947",
                block["control_at_cap3"],
                block["cap3_at_control"],
            )
        )
        lines.extend(
            _cross_lines(
                f"{seed_name} 58982の3向きと 176947",
                "58982",
                "176947",
                block["augment_at_cap3"],
                block["cap3_at_augment"],
            )
        )
        lines.extend(_drop_lines(f"{seed_name} 0°だけから 176947", block["drop_control"]))
        lines.extend(_drop_lines(f"{seed_name} 58982の3向きから 176947", block["drop_augment"]))
    lines.extend(_interval_lines(payload["intervals"]))
    lines.extend(
        [
            "## 読み方",
            "",
            "176,947 は候補数の 0.1 で、結果を見て選んでいない。(a) と (b) は、この数を seed 1 に移したときに向きが同じかを見る規則である。区間が 0 を含むことは、差が無いことにはしない。パッチやセルは画像の独立な標本にしていない。22 px の件数はこの表に入れていない。",
            "",
        ]
    )
    text = "\n".join(lines)
    found = forbidden_words(text)
    if found:
        raise RuntimeError(f"使わない語が入っています: {found}")
    return text


def _assert_seed0(control: dict[str, dict[str, int]], cap3: dict[str, dict[str, int]]) -> None:
    observed = {
        "control_m5": control["series_m5"]["normal_detected"],
        "control_p5": control["series_p5"]["normal_detected"],
        "control_anomaly": control["sd_original"]["anomaly_detected"],
        "cap3_m5": cap3["series_m5"]["normal_detected"],
        "cap3_p5": cap3["series_p5"]["normal_detected"],
        "cap3_anomaly": cap3["sd_original"]["anomaly_detected"],
    }
    if observed != SEED0_KNOWN:
        raise RuntimeError(f"seed 0 の既知件数と違います: {observed}")


def _block(control: Path, augment: Path, cap3: Path) -> dict[str, object]:
    control_counts = _official(control)
    augment_counts = _official(augment)
    cap3_counts = _official(cap3)
    return {
        "control": control_counts,
        "augment": augment_counts,
        "cap3": cap3_counts,
        "parts": _parts_from(control_counts, cap3_counts),
        "thresholds": {
            "control": _threshold(control),
            "augment": _threshold(augment),
            "cap3": _threshold(cap3),
        },
        "control_at_cap3": _crossed(control, _threshold(cap3)[0]),
        "cap3_at_control": _crossed(cap3, _threshold(control)[0]),
        "augment_at_cap3": _crossed(augment, _threshold(cap3)[0]),
        "cap3_at_augment": _crossed(cap3, _threshold(augment)[0]),
        "drop_control": _drops(control, cap3),
        "drop_augment": _drops(augment, cap3),
    }


def write_report(report_dir: Path, seed1_root: Path) -> dict[str, object]:
    estimate_path = seed1_root / "estimate.json"
    if not estimate_path.is_file():
        raise RuntimeError(f"実行前の見積りがありません: {estimate_path}")
    estimate = json.loads(estimate_path.read_text(encoding="utf-8"))
    if estimate.get("blocked"):
        raise RuntimeError(str(estimate["blocked"]))
    fit_path = seed1_root / "fit.json"
    fit_seconds = None
    if fit_path.is_file():
        fit_seconds = float(json.loads(fit_path.read_text(encoding="utf-8"))["fit_seconds"])
    seed0 = _block(Path("results_jspe41/control"), Path("results_jspe41/augment"), Path("results_jspe41_cap3"))
    _assert_seed0(seed0["control"], seed0["cap3"])
    seed1 = _block(Path("results_jspe41_seed1/control"), Path("results_jspe41_seed1/augment"), seed1_root)
    paragraph = judgment_paragraph(seed0["parts"], seed1["parts"])
    intervals = [
        ("PCB seed 0", evaluate_capacity(Path("results_jspe41/augment"), Path("results_jspe41_cap3"))),
        (
            "PCB seed 0",
            evaluate_capacity(Path("results_jspe41/control"), Path("results_jspe41_cap3"), family="176947 − 0°だけ"),
        ),
        ("PCB seed 1", evaluate_capacity(Path("results_jspe41_seed1/augment"), seed1_root)),
        (
            "PCB seed 1",
            evaluate_capacity(Path("results_jspe41_seed1/control"), seed1_root, family="176947 − 0°だけ"),
        ),
    ]
    payload = {
        "estimate": estimate,
        "fit_seconds": fit_seconds,
        "seed0": seed0,
        "seed1": seed1,
        "paragraph": paragraph,
        "intervals": intervals,
    }
    text = render(payload)
    report_dir.mkdir(parents=True, exist_ok=True)
    (report_dir / "REPORT.md").write_text(text, encoding="utf-8")
    summary = {
        "paragraph": paragraph,
        "seed0_parts": seed0["parts"],
        "seed1_parts": seed1["parts"],
        "fit_seconds": fit_seconds,
        "seed1_counts": {
            condition: seed1["cap3"][condition] for condition in ("sd_original", "series_m5", "series_p5")
        },
        "seed1_thresholds": {
            key: {"image": values[0], "patch": values[1]} for key, values in seed1["thresholds"].items()
        },
    }
    (report_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    summary = write_report(Path("reports/jspe_task15_seed1_capacity"), Path("results_jspe41_seed1_cap3"))
    print(summary["paragraph"])


if __name__ == "__main__":
    main()
