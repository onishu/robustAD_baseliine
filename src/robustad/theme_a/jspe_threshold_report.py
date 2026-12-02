"""Report the 41 px threshold decomposition. Reads saved scores and does not fit."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from robustad.prepare.calibration import image_threshold, patch_threshold, pool_patch_scores
from robustad.theme_a.threshold_split import (
    SERIES_CONDITIONS,
    distribution,
    drop_split,
    judgment_paragraphs,
    known_pcb0_problems,
    paired_delta,
    read_table,
    scores_for,
    count_at,
)

FORBIDDEN = ("改善", "同等", "有意", "優れる")
IMAGE_GAP_LIMIT = 1e-3
PATCH_GAP_LIMIT = 1e-2
SUBJECTS = (
    {
        "key": "pcb_seed0",
        "title": "PCB seed 0",
        "root": Path("results_jspe41"),
        "check_known": True,
    },
    {
        "key": "pcb_seed1",
        "title": "PCB seed 1",
        "root": Path("results_jspe41_seed1"),
        "check_known": False,
    },
    {
        "key": "metal_seed0",
        "title": "金属部品 seed 0",
        "root": Path("results_jspe41_metal"),
        "check_known": False,
    },
)


def _threshold(path: Path) -> tuple[float, float]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    return float(payload["image"]["threshold"]), float(payload["patch"]["threshold"])


def _assert_saved_decisions(rows: list[dict[str, str]], image_threshold_value: float) -> None:
    for row in rows:
        if row["condition"] not in SERIES_CONDITIONS:
            continue
        stored = float(row["image_threshold"])
        if abs(stored - image_threshold_value) > 1e-6:
            raise RuntimeError(f"行の画像しきい値が thresholds.json と違います: {row['source_id']} {stored}")
        detected = row["detected"] == "True"
        recomputed = float(row["reproduction_score"]) >= image_threshold_value
        if detected != recomputed:
            raise RuntimeError(f"保存された合否とスコアの比較が違います: {row['source_id']} {row['condition']}")


def _count_pair(scores: dict[str, float], threshold: float) -> tuple[int, int]:
    return count_at(scores, threshold)


def load_subject(spec: dict[str, object]) -> dict[str, object]:
    root = Path(spec["root"])
    control_image, control_patch = _threshold(root / "control" / "thresholds.json")
    augment_image, augment_patch = _threshold(root / "augment" / "thresholds.json")
    control_rows = read_table(root / "control" / "tables" / "images.csv")
    augment_rows = read_table(root / "augment" / "tables" / "images.csv")
    _assert_saved_decisions(control_rows, control_image)
    _assert_saved_decisions(augment_rows, augment_image)
    conditions = []
    cross: dict[tuple[str, str], tuple[int, int]] = {}
    for condition in SERIES_CONDITIONS:
        control_normal = scores_for(control_rows, condition, "0")
        control_anomaly = scores_for(control_rows, condition, "1")
        augment_normal = scores_for(augment_rows, condition, "0")
        augment_anomaly = scores_for(augment_rows, condition, "1")
        official_control_normal = _count_pair(control_normal, control_image)
        official_control_anomaly = _count_pair(control_anomaly, control_image)
        official_augment_normal = _count_pair(augment_normal, augment_image)
        official_augment_anomaly = _count_pair(augment_anomaly, augment_image)
        diagnostic_control_normal = _count_pair(control_normal, augment_image)
        diagnostic_control_anomaly = _count_pair(control_anomaly, augment_image)
        diagnostic_augment_normal = _count_pair(augment_normal, control_image)
        diagnostic_augment_anomaly = _count_pair(augment_anomaly, control_image)
        split = drop_split(control_anomaly, augment_anomaly, control_image, augment_image)
        if split["majority_threshold_shift"] is True and augment_image <= control_image:
            raise RuntimeError(f"しきい値が上がっていない条件で上昇の文になります: {spec['key']} {condition}")
        cross[(condition, "normal")] = diagnostic_augment_normal
        cross[(condition, "anomaly")] = diagnostic_augment_anomaly
        conditions.append(
            {
                "condition": condition,
                "official_control_normal": official_control_normal,
                "official_control_anomaly": official_control_anomaly,
                "official_augment_normal": official_augment_normal,
                "official_augment_anomaly": official_augment_anomaly,
                "diagnostic_control_normal": diagnostic_control_normal,
                "diagnostic_control_anomaly": diagnostic_control_anomaly,
                "diagnostic_augment_normal": diagnostic_augment_normal,
                "diagnostic_augment_anomaly": diagnostic_augment_anomaly,
                "control_anomaly": official_control_anomaly,
                "augment_anomaly": official_augment_anomaly,
                "dropped": split["dropped"],
                "threshold_shift": split["threshold_shift"],
                "score_drop": split["score_drop"],
                "gained": split["gained"],
                "majority_threshold_shift": split["majority_threshold_shift"],
                "threshold_shift_ids": split["threshold_shift_ids"],
                "score_drop_ids": split["score_drop_ids"],
                "delta_normal": paired_delta(control_normal, augment_normal),
                "delta_anomaly": paired_delta(control_anomaly, augment_anomaly),
            }
        )
    subject = {
        "key": spec["key"],
        "title": spec["title"],
        "image_threshold_control": control_image,
        "image_threshold_augment": augment_image,
        "image_threshold_difference": augment_image - control_image,
        "patch_threshold_control": control_patch,
        "patch_threshold_augment": augment_patch,
        "patch_threshold_difference": augment_patch - control_patch,
        "conditions": conditions,
    }
    if spec["check_known"]:
        problems = known_pcb0_problems(control_image, augment_image, cross)
        subject["known_problems"] = problems
    return subject


def load_calibration(directory: Path, saved_image: float, saved_patch: float) -> dict[str, object]:
    payload = json.loads((directory / "calibration_scores.json").read_text(encoding="utf-8"))
    images = np.asarray(payload["image_scores"], dtype=np.float32)
    maps = np.load(directory / "patch_maps.npy")
    if images.shape != (36,) or maps.shape != (36, 64, 64):
        raise RuntimeError(f"校正スコアの形状が違います: {images.shape} {maps.shape}")
    if len(set(payload["source_ids"])) != 36:
        raise RuntimeError("校正IDが36件ではありません。")
    recomputed_image = image_threshold(images)
    recomputed_patch = patch_threshold(pool_patch_scores([maps[index] for index in range(maps.shape[0])]))
    return {
        "n_images": 36,
        "seed": payload["seed"],
        "n_views": payload["n_views"],
        "n_memory": payload["n_memory"],
        "seconds": payload["seconds"],
        "image": distribution(images),
        "patch": distribution(maps),
        "recomputed_image_threshold": recomputed_image,
        "recomputed_patch_threshold": recomputed_patch,
        "image_gap": recomputed_image - saved_image,
        "patch_gap": recomputed_patch - saved_patch,
    }


def _calibration_gap_sentence(subjects: list[dict[str, object]]) -> str:
    gaps = [subject["calibration"][arm] for subject in subjects for arm in ("control", "augment")]
    max_image = max(abs(float(item["image_gap"])) for item in gaps)
    max_patch = max(abs(float(item["patch_gap"])) for item in gaps)
    if max_image == 0.0 and max_patch == 0.0:
        return "再採点の95%分位点と保存しきい値の差は、6本のメモリの画像とパッチのすべてで 0 だった。"
    return (
        f"再採点と保存しきい値の差の絶対値は、画像で最大 {max_image:.6g}、パッチで最大 {max_patch:.6g} である。"
        "画像で 0.001、パッチで 0.01 を超えたメモリは、判定に書いた。"
    )


def _nonrising_sentence(subjects: list[dict[str, object]]) -> str:
    names = [str(subject["title"]) for subject in subjects if float(subject["image_threshold_difference"]) <= 0.0]
    if not names:
        return "この表の対象で、画像しきい値の差が 0 以下のものは無い。"
    return f"これに当たるのは {'、'.join(names)} である。"


def _pair(counts: tuple[int, int]) -> str:
    return f"{counts[0]}/{counts[1]}"


def _num(value: float) -> str:
    return f"{value:.3f}"


def _signed(value: float) -> str:
    return f"{value:+.3f}"


def _majority(value: bool | None) -> str:
    if value is None:
        return "—"
    return "はい" if value else "いいえ"


def _calibration_problem(subjects: list[dict[str, object]]) -> str | None:
    for subject in subjects:
        for arm in ("control", "augment"):
            calibration = subject["calibration"][arm]
            if abs(float(calibration["image_gap"])) > IMAGE_GAP_LIMIT or abs(float(calibration["patch_gap"])) > PATCH_GAP_LIMIT:
                return (
                    f"{subject['title']} の {arm} で、再採点した95%分位点が保存しきい値から離れています。"
                    f"画像の差は {calibration['image_gap']:+.6g}、パッチの差は {calibration['patch_gap']:+.6g} です。"
                )
    return None


def render(subjects: list[dict[str, object]], calibration_problem: str | None) -> str:
    lines = [
        "# タスク7 しきい値の分解",
        "",
        "状態: 41 px の保存済み採点（PCB seed 0、PCB seed 1、金属部品 seed 0）を読み、0°だけのメモリと 0°と±5°入りのメモリの画像スコアを、二つの画像しきい値で数え直した。新しい fit と、テスト画像の再採点はしていない。calibration 36 枚のスコアは保存されていなかったので、保存済みのバンクで未変換の 36 枚だけを採点し、`results_jspe_task7_calibration` に保存した。しきい値、角度、余白、保存パッチ数はテスト結果から選んでいない。22 px 系列は読んでいない。",
        "",
        "## 判定",
        "",
    ]
    for paragraph in judgment_paragraphs(subjects):
        lines.extend([paragraph, ""])
    if calibration_problem:
        lines.extend(
            [
                f"校正36枚の再採点は、保存してあるしきい値を再現しなかった。{calibration_problem}交差件数の判定は保存済みスコアから作ってある。原因を分けるまで、この再採点の分布はしきい値の根拠にしない。",
                "",
            ]
        )
    lines.extend(
        [
            "## 既知値",
            "",
            "PCB seed 0 の画像しきい値は 0°だけが 36.325、0°と±5°入りが 38.289 である。0°と±5°入りのスコアを 36.325 で数えると、未変換は異常 73/75・正常 15/120、−5° は異常 72/75・正常 9/120、+5° は異常 75/75・正常 12/120 である。保存済みの表から、この件数を再現した。",
            "",
            "## しきい値",
            "",
            "差は 0°と±5°入りから 0°だけを引いた値である。正は、0°と±5°入りのしきい値が高い。",
            "",
            "| 対象 | 画像 0°だけ | 画像 入り | 画像の差 | パッチ 0°だけ | パッチ 入り | パッチの差 |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for subject in subjects:
        lines.append(
            f"| {subject['title']} | {_num(float(subject['image_threshold_control']))} | {_num(float(subject['image_threshold_augment']))} | {_signed(float(subject['image_threshold_difference']))} | {_num(float(subject['patch_threshold_control']))} | {_num(float(subject['patch_threshold_augment']))} | {_signed(float(subject['patch_threshold_difference']))} |"
        )
    lines.extend(
        [
            "",
            "## 校正36枚の分布",
            "",
            "未変換の calibration 36 枚を、保存済みバンクで採点し直した値である。95%分位点は、しきい値に使っている `np.quantile(..., 0.95, method=\"linear\")` と同じ分位点である。"
            + _calibration_gap_sentence(subjects),
            "",
            "| 対象 | メモリ | 画像中央値 | 画像10% | 画像90% | 画像95% | 保存画像しきい値 | 画像の差 | パッチ中央値 | パッチ95% | 保存パッチしきい値 | パッチの差 |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for subject in subjects:
        for arm, label, saved_image_key, saved_patch_key in (
            ("control", "0°だけ", "image_threshold_control", "patch_threshold_control"),
            ("augment", "0°と±5°入り", "image_threshold_augment", "patch_threshold_augment"),
        ):
            calibration = subject["calibration"][arm]
            image = calibration["image"]
            patch = calibration["patch"]
            lines.append(
                f"| {subject['title']} | {label} | {_num(float(image['median']))} | {_num(float(image['p10']))} | {_num(float(image['p90']))} | {_num(float(image['p95']))} | {_num(float(subject[saved_image_key]))} | {float(calibration['image_gap']):+.6f} | {_num(float(patch['median']))} | {_num(float(patch['p95']))} | {_num(float(subject[saved_patch_key]))} | {float(calibration['patch_gap']):+.6f} |"
            )
    lines.extend(
        [
            "",
            "## 件数",
            "",
            "正常の件数は画像しきい値以上の枚数で、分子が小さい方が誤検出が少ない。異常の件数は画像しきい値以上の枚数で、分子が大きい方が見逃しが少ない。正式は、そのメモリのスコアとそのメモリのしきい値である。診断は、スコアとしきい値の出どころが違う。診断の件数でメモリを選んでいない。",
            "",
            "条件は、sd_original が未変換、series_m2_5 が −2.5°、series_p2_5 が +2.5°、series_m5 が −5°、series_p5 が +5°、series_m10 が −10°、series_p10 が +10° である。",
            "",
        ]
    )
    for subject in subjects:
        lines.extend(_count_lines(subject))
        lines.extend(_drop_lines(subject))
        lines.extend(_delta_lines(subject))
    lines.extend(
        [
            "## 読み方",
            "",
            "落ちた枚は、0°だけで画像しきい値以上、かつ 0°と±5°入りで画像しきい値未満の異常画像である。しきい値移動は、そのうち 0°と±5°入りのスコアが 0°だけのしきい値以上の枚である。スコア低下は、0°だけのしきい値未満の枚である。過半は、しきい値移動が落ちた枚の半分を超えることである。同数は過半にしない。",
            "",
            "画像スコア差は、同じ画像IDの（0°と±5°入り − 0°だけ）である。分位点は linear である。正の差は、0°と±5°入りのスコアが高い。正常で正の差は誤検出側、異常で正の差は見逃しが減る側である。",
            "",
            "画像しきい値の差が 0 以下の対象では、正式に落ちた画像は 0°だけのしきい値未満でもある。この定義では、しきい値移動の枚は 0 になる。"
            + _nonrising_sentence(subjects),
            "",
            "しきい値が動いた理由は、このタスクでは切り分けていない。パッチとセルは画像の独立な標本にしていない。22 px の件数はこの表に入れていない。",
            "",
        ]
    )
    text = "\n".join(lines)
    found = [word for word in FORBIDDEN if word in text]
    if found:
        raise RuntimeError(f"使わない語が入っています: {found}")
    return text


def _count_lines(subject: dict[str, object]) -> list[str]:
    lines = [
        f"### {subject['title']} 正式",
        "",
        "| 条件 | 0°だけ 正常 | 0°だけ 異常 | 0°と±5°入り 正常 | 0°と±5°入り 異常 |",
        "|---|---:|---:|---:|---:|",
    ]
    for row in subject["conditions"]:
        lines.append(
            f"| {row['condition']} | {_pair(row['official_control_normal'])} | {_pair(row['official_control_anomaly'])} | {_pair(row['official_augment_normal'])} | {_pair(row['official_augment_anomaly'])} |"
        )
    lines.extend(
        [
            "",
            f"### {subject['title']} 診断",
            "",
            "| 条件 | 0°だけ×入りのしきい値 正常 | 異常 | 入り×0°だけのしきい値 正常 | 異常 |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for row in subject["conditions"]:
        lines.append(
            f"| {row['condition']} | {_pair(row['diagnostic_control_normal'])} | {_pair(row['diagnostic_control_anomaly'])} | {_pair(row['diagnostic_augment_normal'])} | {_pair(row['diagnostic_augment_anomaly'])} |"
        )
    lines.append("")
    return lines


def _drop_lines(subject: dict[str, object]) -> list[str]:
    lines = [
        f"### {subject['title']} 検出から未検出",
        "",
        "異常画像だけを見ている。落ちた枚の分母は、その条件の異常画像数である。しきい値移動とスコア低下の分母は、落ちた枚である。0/0 は、落ちた枚が無く、内訳の母数が空であることである。",
        "",
        "| 条件 | 落ちた枚 | しきい値移動 | スコア低下 | 過半がしきい値移動 | 逆に超えた枚 |",
        "|---|---:|---:|---:|---|---:|",
    ]
    for row in subject["conditions"]:
        anomaly_n = row["control_anomaly"][1]
        if row["dropped"] == 0:
            shift = "0/0"
            score = "0/0"
        else:
            shift = f"{row['threshold_shift']}/{row['dropped']}"
            score = f"{row['score_drop']}/{row['dropped']}"
        lines.append(
            f"| {row['condition']} | {row['dropped']}/{anomaly_n} | {shift} | {score} | {_majority(row['majority_threshold_shift'])} | {row['gained']}/{anomaly_n} |"
        )
    lines.append("")
    return lines


def _delta_lines(subject: dict[str, object]) -> list[str]:
    lines = [
        f"### {subject['title']} 画像スコア差",
        "",
        "差は 0°と±5°入り − 0°だけである。正常で正の差は誤検出側、異常で正の差は見逃しが減る側である。",
        "",
        "| 条件 | 集合 | 枚数 | 中央値 | 10% | 90% |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for row in subject["conditions"]:
        for label, key in (("正常", "delta_normal"), ("異常", "delta_anomaly")):
            delta = row[key]
            lines.append(
                f"| {row['condition']} | {label} | {delta['n']} | {_signed(float(delta['median']))} | {_signed(float(delta['p10']))} | {_signed(float(delta['p90']))} |"
            )
    lines.append("")
    return lines


def _jsonable(value: object) -> object:
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, (np.floating, float)):
        return float(value)
    if isinstance(value, (np.integer, int)):
        return int(value)
    if isinstance(value, (np.bool_, bool)) or value is None:
        return bool(value) if value is not None else None
    return value


def write_report(report_dir: Path, calibration_root: Path, subjects: list[dict[str, object]] | None = None) -> dict[str, object]:
    built = list(subjects) if subjects is not None else [load_subject(dict(spec)) for spec in SUBJECTS]
    problems = [problem for subject in built for problem in subject.get("known_problems", [])]
    if problems:
        raise RuntimeError("既知の値が再現しません。\n" + "\n".join(problems))
    for subject in built:
        subject["calibration"] = {
            "control": load_calibration(
                calibration_root / str(subject["key"]) / "control",
                float(subject["image_threshold_control"]),
                float(subject["patch_threshold_control"]),
            ),
            "augment": load_calibration(
                calibration_root / str(subject["key"]) / "augment",
                float(subject["image_threshold_augment"]),
                float(subject["patch_threshold_augment"]),
            ),
        }
    calibration_problem = _calibration_problem(built)
    text = render(built, calibration_problem)
    report_dir.mkdir(parents=True, exist_ok=True)
    (report_dir / "REPORT.md").write_text(text, encoding="utf-8")
    payload = {
        "known_pcb0_reproduced": True,
        "calibration_reproduced": calibration_problem is None,
        "calibration_problem": calibration_problem,
        "subjects": _jsonable(built),
    }
    (report_dir / "summary.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return payload


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report-dir", type=Path, default=Path("reports/jspe_task7_threshold"))
    parser.add_argument("--calibration-dir", type=Path, default=Path("results_jspe_task7_calibration"))
    args = parser.parse_args()
    payload = write_report(args.report_dir, args.calibration_dir)
    print(json.dumps({"calibration_reproduced": payload["calibration_reproduced"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
