"""Score the untransformed calibration 36 images again and keep their patch grids.

Task 22 needs calibration grids to set thresholds for the self-normalized
score. The raw image threshold recomputed here must match thresholds.json,
which ties these grids to the saved banks.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import torch
from torchvision.transforms.v2 import Normalize, Resize

from robustad.benchmark import IMAGE_NET_MEAN, IMAGE_NET_STD
from robustad.prepare.calibration import image_threshold, patch_threshold, pool_patch_scores
from robustad.theme_a.jspe_domains import ARMS
from robustad.theme_a.run_jspe41 import BANK_NAME, TARGET_IMAGE_FPR, TARGET_PATCH_FPR, _load_model, _split_paths
from robustad.theme_a.run_jspe_task13_field import PROTECTED, bank_thresholds
from robustad.theme_a.run_jspe_task20_domains import ARMS as BANKS
from robustad.theme_a.run_synthetic import _load_rgb, _score_batch
from robustad.theme_a.warp import REFERENCE_SIZE

LOGGER = logging.getLogger("robustad.theme_a.task22_calibration")
OUTPUT_NAME = "results_jspe_task22_selfnorm"
TOLERANCE = 1e-3


def assert_fresh_output(path: Path) -> None:
    resolved = path.resolve()
    if OUTPUT_NAME not in resolved.parts:
        raise RuntimeError(f"出力先が {OUTPUT_NAME} ではありません: {resolved}")
    if any(part in PROTECTED or part.startswith("results_jspe_task1") or part == "results_jspe_task20_domains" for part in resolved.parts):
        raise RuntimeError(f"既存の結果を上書きしそうな出力先です: {resolved}")


def score_calibration(bank_dir: Path, paths: list[Path], output_dir: Path) -> dict[str, object]:
    assert_fresh_output(output_dir)
    target = output_dir / "calibration_grids.npy"
    image_cut, patch_cut = bank_thresholds(bank_dir)
    if target.is_file():
        scores = np.load(output_dir / "calibration_scores.npy")
        grids = np.load(target)
    else:
        lightning, capture = _load_model(bank_dir / "bank" / BANK_NAME)
        normalize = Normalize(mean=IMAGE_NET_MEAN, std=IMAGE_NET_STD)
        resize = Resize((REFERENCE_SIZE, REFERENCE_SIZE), antialias=True)
        found_scores, found_grids = [], []
        for path in paths:
            score, patch = _score_batch(lightning.model, [_load_rgb(path, resize)], capture, normalize)
            found_scores.append(float(score[0]))
            found_grids.append(np.asarray(patch[0], dtype=np.float32))
        scores = np.asarray(found_scores, dtype=np.float32)
        grids = np.stack(found_grids)
        output_dir.mkdir(parents=True, exist_ok=True)
        np.save(output_dir / "calibration_scores.npy", scores)
        np.save(target, grids)
        del lightning
        torch.cuda.empty_cache()
    raw_image = float(image_threshold(scores, TARGET_IMAGE_FPR))
    raw_patch = float(patch_threshold(pool_patch_scores(list(grids)), TARGET_PATCH_FPR))
    check = {
        "bank": str(bank_dir),
        "n": int(scores.size),
        "image_threshold_saved": image_cut,
        "image_threshold_recomputed": raw_image,
        "patch_threshold_saved": patch_cut,
        "patch_threshold_recomputed": raw_patch,
    }
    if abs(raw_image - image_cut) > TOLERANCE or abs(raw_patch - patch_cut) > TOLERANCE:
        raise RuntimeError(f"保存したしきい値と一致しません: {check}")
    return check


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path(r"K:\RobustAD"))
    parser.add_argument("--manifest", type=Path, default=Path("results_p0/research_split_manifest.json"))
    parser.add_argument("--output-dir", type=Path, default=Path(OUTPUT_NAME))
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    assert_fresh_output(args.output_dir)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA がありません。")
    checks = []
    for dataset, arms in BANKS.items():
        _fit, calibration = _split_paths(args.data_root, args.manifest, dataset)
        for name, bank in arms:
            if name not in ARMS[dataset]:
                raise RuntimeError(f"課題20と腕が違います: {dataset} {name}")
            check = score_calibration(bank, calibration, args.output_dir / dataset / name)
            check.update({"dataset": dataset, "arm": name})
            checks.append(check)
            LOGGER.info("%s", check)
    (args.output_dir / "calibration_check.json").write_text(json.dumps(checks, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(checks, ensure_ascii=False))


if __name__ == "__main__":
    main()
