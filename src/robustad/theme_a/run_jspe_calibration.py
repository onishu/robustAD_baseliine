"""Score the 36 untransformed calibration images on saved 41 px banks.

This does not fit a memory bank and does not write into an existing results directory.
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path

import numpy as np
import torch
from torchvision.transforms.v2 import Normalize, Resize

from robustad.benchmark import IMAGE_NET_MEAN, IMAGE_NET_STD
from robustad.theme_a.run_jspe41 import BANK_NAME, _load_model, _split_paths
from robustad.theme_a.run_synthetic import _load_rgb, _score_batch
from robustad.theme_a.warp import REFERENCE_SIZE

LOGGER = logging.getLogger("robustad.theme_a.calibration")
OUTPUT_NAME = "results_jspe_task7_calibration"
JOBS = (
    ("pcb_seed0", "pcb", Path("results_jspe41")),
    ("pcb_seed1", "pcb", Path("results_jspe41_seed1")),
    ("metal_seed0", "metal_parts", Path("results_jspe41_metal")),
)
ARMS = ("control", "augment")


def _guard(output_dir: Path) -> Path:
    resolved = output_dir.resolve()
    if resolved.name != OUTPUT_NAME:
        raise RuntimeError(f"校正スコアの出力先は {OUTPUT_NAME} だけです: {resolved}")
    return resolved


def score_arm(bank_dir: Path, calibration_paths: list[Path], output_dir: Path) -> None:
    scores_path = output_dir / "calibration_scores.json"
    maps_path = output_dir / "patch_maps.npy"
    if scores_path.is_file() and maps_path.is_file():
        LOGGER.info("calibration scores exist, skipped: %s", output_dir)
        return
    if len(calibration_paths) != 36:
        raise RuntimeError(f"calibration は 36 枚です: {len(calibration_paths)}")
    bank_path = bank_dir / "bank" / BANK_NAME
    if not bank_path.is_file():
        raise RuntimeError(f"バンクがありません: {bank_path}")
    saved = torch.load(bank_path, map_location="cpu", weights_only=False)
    lightning_model, capture = _load_model(bank_path)
    torch_model = lightning_model.model
    normalize = Normalize(mean=IMAGE_NET_MEAN, std=IMAGE_NET_STD)
    resize = Resize((REFERENCE_SIZE, REFERENCE_SIZE), antialias=True)
    source_ids: list[str] = []
    image_scores: list[float] = []
    maps: list[np.ndarray] = []
    started = time.perf_counter()
    try:
        for path in calibration_paths:
            score, patch = _score_batch(torch_model, [_load_rgb(path, resize)], capture, normalize)
            grid = np.asarray(patch[0], dtype=np.float32)
            if grid.shape != (64, 64):
                raise RuntimeError(f"パッチ格子が 64×64 ではありません: {grid.shape}")
            source_ids.append(path.stem)
            image_scores.append(float(score[0]))
            maps.append(grid)
    finally:
        del lightning_model, torch_model
        torch.cuda.empty_cache()
    if len(source_ids) != 36 or len(set(source_ids)) != 36:
        raise RuntimeError("校正36枚のIDが揃っていません。")
    output_dir.mkdir(parents=True, exist_ok=True)
    np.save(maps_path, np.stack(maps).astype(np.float32, copy=False))
    payload = {
        "source_ids": source_ids,
        "image_scores": image_scores,
        "seconds": time.perf_counter() - started,
        "bank": str(bank_path),
        "seed": int(saved["seed"]),
        "n_views": int(saved["n_views"]),
        "n_memory": int(saved["memory_bank"].shape[0]),
        "views": saved["views"],
    }
    scores_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    LOGGER.info("scored %s in %.1f s", output_dir, payload["seconds"])


def run(data_root: Path, manifest_path: Path, output_dir: Path) -> None:
    output_dir = _guard(output_dir)
    if not torch.cuda.is_available():
        raise RuntimeError("校正の再採点には CUDA が必要です。")
    output_dir.mkdir(parents=True, exist_ok=True)
    for key, dataset, root in JOBS:
        _fit_paths, calibration_paths = _split_paths(data_root, manifest_path, dataset)
        for arm in ARMS:
            score_arm(root / arm, calibration_paths, output_dir / key / arm)


def main() -> None:
    import argparse

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path(r"K:\RobustAD"))
    parser.add_argument("--manifest", type=Path, default=Path("results_p0/research_split_manifest.json"))
    parser.add_argument("--output-dir", type=Path, default=Path(OUTPUT_NAME))
    args = parser.parse_args()
    run(args.data_root, args.manifest, args.output_dir)


if __name__ == "__main__":
    main()
