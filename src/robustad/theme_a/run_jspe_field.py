"""Score the real PCB Rotation folder with the 41 px banks. No new fit and no synthetic angle.

Filenames that contain ±5% are not read as degrees. The folder is an unknown
pose shift. Thresholds stay the ones stored for each bank.
"""

from __future__ import annotations

import csv
import logging
from pathlib import Path

import numpy as np
import torch
from torchvision.transforms.v2 import Normalize, Resize

from robustad.benchmark import IMAGE_NET_MEAN, IMAGE_NET_STD
from robustad.catalog import SUBSETS
from robustad.data import find_mask, list_images
from robustad.theme_a.boundary import _write_csv
from robustad.theme_a.run_jspe41 import BANK_NAME, _load_model
from robustad.theme_a.run_synthetic import _load_rgb, _score_batch
from robustad.theme_a.warp import REFERENCE_SIZE

LOGGER = logging.getLogger("robustad.theme_a.jspe_field")


def _rotation_items(data_root: Path) -> list[tuple[Path, int, str]]:
    subset = SUBSETS["pcb"]
    domain = next(item for item in subset.domains if item.name == "Rotation")
    domain_dir = subset.domain_dir(data_root, domain)
    items = [(path, 0, "") for path in list_images(domain_dir / "normal")]
    items += [(path, 1, find_mask(path, domain_dir / "masks")) for path in list_images(domain_dir / "anomaly")]
    return items


def _threshold(bank_dir: Path) -> tuple[float, float]:
    with (bank_dir / "tables" / "images.csv").open(encoding="utf-8", newline="") as handle:
        row = next(csv.DictReader(handle))
    return float(row["image_threshold"]), float(row["patch_threshold"])


def _score_folder(bank_dir: Path, items: list[tuple[Path, int, str]], output_dir: Path) -> None:
    if (output_dir / "tables" / "images.csv").is_file():
        LOGGER.info("already scored %s", output_dir)
        return
    image_cut, patch_cut = _threshold(bank_dir)
    lightning, capture = _load_model(bank_dir / "bank" / BANK_NAME)
    model = lightning.model
    normalize = Normalize(mean=IMAGE_NET_MEAN, std=IMAGE_NET_STD)
    resize = Resize((REFERENCE_SIZE, REFERENCE_SIZE), antialias=True)
    rows = []
    fpr_rows = []
    for index, (path, label, _mask) in enumerate(items):
        capture.clear()
        predicted, patch = _score_batch(model, [_load_rgb(path, resize)], capture, normalize)
        score = float(predicted[0])
        grid = patch[0]
        rows.append(
            {
                "source_id": path.stem,
                "condition": "rotation_folder",
                "label": label,
                "reproduction_score": score,
                "detected": bool(score >= image_cut),
                "image_threshold": image_cut,
                "patch_threshold": patch_cut,
            }
        )
        if label == 0:
            hits = int((grid >= patch_cut).sum())
            fpr_rows.append({"source_id": path.stem, "fpr_full": hits / int(grid.size)})
        if index % 25 == 0:
            LOGGER.info("%s %d / %d", output_dir.name, index + 1, len(items))
    _write_csv(output_dir / "tables" / "images.csv", rows)
    _write_csv(output_dir / "tables" / "image_patch_fpr.csv", fpr_rows)
    del lightning
    torch.cuda.empty_cache()


def _sd_counts(bank_dir: Path) -> dict[str, int]:
    with (bank_dir / "tables" / "images.csv").open(encoding="utf-8", newline="") as handle:
        rows = [row for row in csv.DictReader(handle) if row["condition"] == "sd_original"]
    return {
        "normal_detected": sum(row["label"] == "0" and row["detected"] == "True" for row in rows),
        "normal": sum(row["label"] == "0" for row in rows),
        "anomaly_detected": sum(row["label"] == "1" and row["detected"] == "True" for row in rows),
        "anomaly": sum(row["label"] == "1" for row in rows),
    }


def write_report(root: Path, report_dir: Path) -> None:
    lines = [
        "# タスク6 実撮影 Rotation フォルダ",
        "",
        "状態: PCB の実撮影 Rotation を、41 px プロトコルで作った二つの PatchCore メモリで採点した。合成角度は足していない。ファイル名の ±5% は ±5° にしていない。しきい値は各メモリの未変換 calibration のままである。",
        "",
        "| メモリ | 集合 | 正常 | 異常 | パッチFPR中央値 |",
        "|---|---|---:|---:|---:|",
    ]
    for name, title in (("control", "0°だけ"), ("augment", "0°と±5°入り")):
        sd = _sd_counts(root / name)
        with (root / "field" / name / "tables" / "images.csv").open(encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
        with (root / "field" / name / "tables" / "image_patch_fpr.csv").open(encoding="utf-8", newline="") as handle:
            fpr = [float(row["fpr_full"]) for row in csv.DictReader(handle)]
        normal = sum(row["label"] == "0" for row in rows)
        anomaly = sum(row["label"] == "1" for row in rows)
        normal_detected = sum(row["label"] == "0" and row["detected"] == "True" for row in rows)
        anomaly_detected = sum(row["label"] == "1" and row["detected"] == "True" for row in rows)
        lines.append(
            f"| {title} | SD未変換 | {sd['normal_detected']}/{sd['normal']} | {sd['anomaly_detected']}/{sd['anomaly']} | — |"
        )
        lines.append(
            f"| {title} | 実撮影Rotation | {normal_detected}/{normal} | {anomaly_detected}/{anomaly} | {float(np.median(fpr)):.3f} |"
        )
    lines.extend(
        [
            "",
            "この表は未知の現場シフトである。合成した ±5° の曲線とは混ぜない。",
            "",
            "0°だけメモリでは正常画像がすべて画像しきい値以上で、パッチFPR中央値も 0.9 を超える。0°と±5°入りでも正常の過半が画像しきい値以上で、パッチFPR中央値は 0.9 台のままである。合成 ±5° で正常誤検出が数枚まで下がった結果を、この実撮影フォルダへは写さない。",
            "",
        ]
    )
    report_dir.mkdir(parents=True, exist_ok=True)
    (report_dir / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path(r"K:\RobustAD"))
    parser.add_argument("--bank-root", type=Path, default=Path("results_jspe41"))
    parser.add_argument("--report-dir", type=Path, default=Path("reports/jspe_task6_field"))
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA がありません。")
    items = _rotation_items(args.data_root)
    for name in ("control", "augment"):
        _score_folder(args.bank_root / name, items, args.bank_root / "field" / name)
    write_report(args.bank_root, args.report_dir)


if __name__ == "__main__":
    main()
