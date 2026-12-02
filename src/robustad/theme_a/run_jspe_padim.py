"""PaDiM at ±5° on the same 41 px canvas. Three position-wise Gaussians.

canonical fits the untransformed 144 images.
mixed writes 0°, −5°, and +5° into the same cell.
aligned writes 0° and the two round trips, so a rotated view is returned
before it updates that cell.
Thresholds come from the untransformed calibration images of each Gaussian.
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path

import numpy as np
import torch
from torchvision.transforms.v2 import Normalize, Resize

from robustad.benchmark import IMAGE_NET_MEAN, IMAGE_NET_STD, build_model
from robustad.prepare.calibration import fpr_report, image_threshold, patch_threshold, pool_patch_scores
from robustad.prepare.capture import MapCapture, attach_padim_capture
from robustad.prepare.spec import TARGET_IMAGE_FPR, TARGET_PATCH_FPR
from robustad.theme_a.boundary import _test_items, _write_csv
from robustad.theme_a.components import component_record
from robustad.theme_a.run_augment import _fit_paths
from robustad.theme_a.run_jspe41 import _warp_image, _warp_mask
from robustad.theme_a.run_synthetic import _components, _load_rgb
from robustad.theme_a.warp import REFERENCE_SIZE

LOGGER = logging.getLogger("robustad.theme_a.jspe_padim")

BANKS = {
    "canonical": ((),),
    "mixed": ((), (-5.0,), (5.0,)),
    "aligned": ((), (-5.0, 5.0), (5.0, -5.0)),
}
CONDITIONS = (
    ("sd_original", ()),
    ("series_m5", (-5.0,)),
    ("series_p5", (5.0,)),
    ("restore_m5", (-5.0, 5.0)),
    ("restore_p5", (5.0, -5.0)),
)
BATCH = 4


def _native_map(record: dict) -> np.ndarray:
    patch = record["patch_map"]
    if isinstance(patch, torch.Tensor):
        patch = patch.detach().cpu().float().numpy()
    array = np.asarray(patch, dtype=np.float32)
    if array.ndim == 4:
        array = array[:, 0]
    if array.ndim == 2:
        array = array[None]
    return array


def _build(output_dir: Path, fit_paths: list[Path], angles_list: tuple[tuple[float, ...], ...], idx: torch.Tensor | None) -> torch.Tensor:
    stats_path = output_dir / "gaussian.pt"
    if stats_path.is_file():
        saved = torch.load(stats_path, map_location="cpu", weights_only=False)
        LOGGER.info("gaussian exists: %s", stats_path)
        return saved["idx"]
    from lightning.pytorch import seed_everything

    seed_everything(0, workers=True)
    lightning = build_model("padim", REFERENCE_SIZE, "timm")
    model = lightning.model
    if idx is not None:
        model.idx.copy_(idx.to(model.idx.device))
    else:
        idx = model.idx.detach().cpu().clone()
    if torch.cuda.is_available():
        lightning.cuda()
    model.feature_extractor.eval()
    model.eval()
    normalize = Normalize(mean=IMAGE_NET_MEAN, std=IMAGE_NET_STD)
    resize = Resize((REFERENCE_SIZE, REFERENCE_SIZE), antialias=True)
    device = next(model.feature_extractor.parameters()).device
    loaded = [_load_rgb(path, resize) for path in fit_paths]
    started = time.perf_counter()
    bank: list[torch.Tensor] = []
    for angles in angles_list:
        for batch_start in range(0, len(loaded), BATCH):
            chunk = loaded[batch_start : batch_start + BATCH]
            images = torch.stack([normalize(_warp_image(image, angles)) for image in chunk]).to(device)
            with torch.no_grad():
                embedding = model.generate_embedding(model.feature_extractor(images))
            bank.append(embedding)
            del images
        LOGGER.info("collected %s embeddings for %s", angles, output_dir.name)
    model.memory_bank = bank
    model.fit()
    output_dir.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "mean": model.gaussian.mean.detach().cpu(),
            "inv_covariance": model.gaussian.inv_covariance.detach().cpu(),
            "idx": model.idx.detach().cpu(),
            "angles": [list(angles) for angles in angles_list],
            "seconds": time.perf_counter() - started,
        },
        stats_path,
    )
    del lightning, model, bank
    torch.cuda.empty_cache()
    return idx.detach().cpu()


def _load(stats_path: Path):
    saved = torch.load(stats_path, map_location="cpu", weights_only=False)
    from lightning.pytorch import seed_everything

    seed_everything(0, workers=True)
    lightning = build_model("padim", REFERENCE_SIZE, "timm")
    model = lightning.model
    model.idx.copy_(saved["idx"].to(model.idx.device))
    if torch.cuda.is_available():
        lightning.cuda()
    device = next(model.feature_extractor.parameters()).device
    model.gaussian.mean = saved["mean"].to(device)
    model.gaussian.inv_covariance = saved["inv_covariance"].to(device)
    model.eval()
    capture = MapCapture()
    attach_padim_capture(model, capture)
    return lightning, capture


def _cell_on_defect(grid: np.ndarray, mask: np.ndarray | None) -> tuple[int, int, str]:
    flat = int(np.argmax(grid))
    row, col = divmod(flat, grid.shape[1])
    if mask is None:
        return row, col, ""
    stride = REFERENCE_SIZE // grid.shape[0]
    block = mask[row * stride : (row + 1) * stride, col * stride : (col + 1) * stride]
    return row, col, "True" if bool(block.any()) else "False"


def _score(output_dir: Path, data_root: Path, calibration_paths: list[Path]) -> None:
    table = output_dir / "tables" / "images.csv"
    if table.is_file():
        LOGGER.info("scores exist: %s", table)
        return
    lightning, capture = _load(output_dir / "gaussian.pt")
    model = lightning.model
    normalize = Normalize(mean=IMAGE_NET_MEAN, std=IMAGE_NET_STD)
    resize = Resize((REFERENCE_SIZE, REFERENCE_SIZE), antialias=True)
    device = next(model.feature_extractor.parameters()).device
    image_scores = []
    patch_maps = []
    for path in calibration_paths:
        capture.clear()
        image = normalize(_load_rgb(path, resize))[None].to(device)
        with torch.no_grad():
            prediction = model(image)
        image_scores.append(float(prediction.pred_score.detach().cpu().view(-1)[0]))
        patch_maps.append(_native_map(capture.records[-1])[0])
    image_cut = image_threshold(np.asarray(image_scores, dtype=np.float32), TARGET_IMAGE_FPR)
    patch_cut = patch_threshold(pool_patch_scores(patch_maps), TARGET_PATCH_FPR)
    (output_dir / "thresholds.json").write_text(
        json.dumps(
            {
                "image": fpr_report(np.asarray(image_scores, dtype=np.float64), image_cut, TARGET_IMAGE_FPR),
                "patch": fpr_report(pool_patch_scores(patch_maps), patch_cut, TARGET_PATCH_FPR),
                "image_score": "sigma 4 smoothed map maximum",
                "patch_score": "unsmoothed Mahalanobis distance on the native grid",
                "recalibrated_per_condition": False,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    image_rows: list[dict[str, object]] = []
    component_rows: list[dict[str, object]] = []
    fpr_rows: list[dict[str, object]] = []
    for index, (path, label, mask_path) in enumerate(_test_items(data_root)):
        rgb = _load_rgb(path, resize)
        components, alone = _components(mask_path) if label == 1 else ([], {})
        joint = None
        if alone:
            joint = np.zeros((REFERENCE_SIZE, REFERENCE_SIZE), dtype=bool)
            for piece in alone.values():
                joint |= piece
        for name, angles in CONDITIONS:
            capture.clear()
            image = normalize(_warp_image(rgb, angles))[None].to(device)
            with torch.no_grad():
                prediction = model(image)
            score = float(prediction.pred_score.detach().cpu().view(-1)[0])
            grid = _native_map(capture.records[-1])[0]
            locus = _warp_mask(joint, angles)
            row, col, on_defect = _cell_on_defect(grid, locus)
            image_rows.append(
                {
                    "source_id": path.stem,
                    "condition": name,
                    "label": label,
                    "reproduction_score": score,
                    "detected": bool(score >= image_cut),
                    "image_threshold": image_cut,
                    "patch_threshold": patch_cut,
                    "argmax_row": row,
                    "argmax_col": col,
                    "argmax_on_defect": on_defect,
                }
            )
            if label == 0:
                hits = int((grid >= patch_cut).sum())
                fpr_rows.append(
                    {
                        "source_id": path.stem,
                        "condition": name,
                        "n_full": int(grid.size),
                        "n_false_full": hits,
                        "fpr_full": hits / int(grid.size),
                    }
                )
                continue
            ones = np.ones((REFERENCE_SIZE, REFERENCE_SIZE), dtype=bool)
            for component in components:
                component_id = int(component["component_id"])
                record = component_record(
                    component_id=component_id,
                    status_input=str(component["status"]),
                    area_original=int(component["area_original"]),
                    area_512=int(component["area_resized_alone"]),
                    warped=_warp_mask(alone.get(component_id), angles),
                    condition_valid=ones,
                    common_valid=ones,
                    patch_map=grid,
                    threshold=patch_cut,
                )
                record.update({"source_id": path.stem, "condition": name})
                component_rows.append(record)
        if index % 25 == 0:
            LOGGER.info("scored %d / 195", index + 1)
    table_dir = output_dir / "tables"
    _write_csv(table_dir / "images.csv", image_rows)
    _write_csv(table_dir / "components.csv", component_rows)
    _write_csv(table_dir / "image_patch_fpr.csv", fpr_rows)
    del lightning
    torch.cuda.empty_cache()


def run(data_root: Path, output_dir: Path, manifest_path: Path) -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA がありません。")
    fit_paths, calibration_paths = _fit_paths(data_root, manifest_path)
    output_dir.mkdir(parents=True, exist_ok=True)
    idx = None
    for name, angles_list in BANKS.items():
        arm = output_dir / name
        arm.mkdir(parents=True, exist_ok=True)
        idx = _build(arm, fit_paths, angles_list, idx)
        _score(arm, data_root, calibration_paths)


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path(r"K:\RobustAD"))
    parser.add_argument("--output-dir", type=Path, default=Path("results_jspe_padim"))
    parser.add_argument("--manifest", type=Path, default=Path("results_p0/research_split_manifest.json"))
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    run(args.data_root, args.output_dir, args.manifest)


if __name__ == "__main__":
    main()
