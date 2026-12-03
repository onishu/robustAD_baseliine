"""Fit and score the 41 px PCB protocol. Existing theme A directories are not written.

Two banks share the fit procedure and differ by the views stored in the memory.
The 0° view is the untransformed fit image. Rotated views and every test angle
use one 41 px reflect pad, then a single center crop. Image inversion is the
forward angle and its opposite on that same canvas.
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path

import numpy as np
import torch
from torchvision.transforms.v2 import Normalize, Resize

from robustad.benchmark import IMAGE_NET_MEAN, IMAGE_NET_STD, accelerate_patchcore_coreset, build_model
from robustad.catalog import SUBSETS
from robustad.data import find_mask, list_images
from robustad.prepare.calibration import fpr_report, image_threshold, patch_threshold, pool_patch_scores
from robustad.prepare.capture import MapCapture, attach_patchcore_capture
from robustad.prepare.spec import TARGET_IMAGE_FPR, TARGET_PATCH_FPR
from robustad.theme_a.action import (
    BASELINE_CORESET,
    FUSED_CHANNELS,
    FUSED_GRID,
    assert_integer_coreset,
    projection_components,
    ratio_matching_coreset,
)
from robustad.theme_a.boundary import _write_csv, extend_and_warp, fill_is_outside
from robustad.theme_a.components import component_record
from robustad.theme_a.feature_warp import score_fused_feature_inverse
from robustad.theme_a.jspe41_spec import (
    FEATURE,
    FIT_VIEWS_AUGMENT,
    FIT_VIEWS_CONTROL,
    MARGIN_PX,
    RESTORE,
    SERIES,
    paper_angle_lists,
)
from robustad.theme_a.run_augment import physical_memory, write_view_features
from robustad.theme_a.run_synthetic import _components, _load_rgb, _score_batch, _stem_from_key
from robustad.theme_a.warp import REFERENCE_SIZE

LOGGER = logging.getLogger("robustad.theme_a.jspe41")
BANK_NAME = "pcb__patchcore__seed0.pt"
BATCH_SIZE = 2


def _items(data_root: Path, dataset: str) -> list[tuple[Path, int, str]]:
    subset = SUBSETS[dataset]
    domain = next(item for item in subset.domains if item.name == "SD")
    domain_dir = subset.domain_dir(data_root, domain)
    items = [(path, 0, "") for path in list_images(domain_dir / "normal")]
    items += [(path, 1, find_mask(path, domain_dir / "masks")) for path in list_images(domain_dir / "anomaly")]
    if not items:
        raise RuntimeError(f"{dataset} の SD に画像がありません。")
    return items


def _split_paths(data_root: Path, manifest_path: Path, dataset: str) -> tuple[list[Path], list[Path]]:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    fit_stems = {_stem_from_key(key) for key in manifest["datasets"][dataset]["fit"]}
    calibration_stems = {_stem_from_key(key) for key in manifest["datasets"][dataset]["calibration"]}
    subset = SUBSETS[dataset]
    by_stem = {path.stem: path for path in list_images(subset.train_dir(data_root) / "normal")}
    if set(by_stem) != fit_stems | calibration_stems:
        raise RuntimeError(f"{dataset} の manifest と train 正常画像が一致しません。")
    if fit_stems & calibration_stems:
        raise RuntimeError(f"{dataset} の fit と calibration が重なっています。")
    # Metal Parts repeats filenames such as Live_Normal_None_None_1 in train and test.
    # Those are different files. Fit paths are taken only from the train folder.
    if len(fit_stems) != 144 or len(calibration_stems) != 36:
        raise RuntimeError(f"fit 144 / calibration 36 ではありません: {len(fit_stems)} / {len(calibration_stems)}")
    return [by_stem[stem] for stem in sorted(fit_stems)], [by_stem[stem] for stem in sorted(calibration_stems)]


def _angles_ok() -> None:
    failed = [angles for angles in paper_angle_lists() if not fill_is_outside(angles, MARGIN_PX)]
    if failed:
        raise RuntimeError(f"41 px の中央512に fill が入ります: {failed}")


def _warp_image(rgb: torch.Tensor, angles: tuple[float, ...], margin_px: int = MARGIN_PX) -> torch.Tensor:
    if not angles:
        return rgb
    return extend_and_warp(rgb, angles, nearest=False, margin=margin_px)[0]


def _warp_mask(mask: np.ndarray | None, angles: tuple[float, ...], margin_px: int = MARGIN_PX) -> np.ndarray | None:
    if mask is None:
        return None
    tensor = torch.from_numpy(np.ascontiguousarray(mask.astype(np.float32)))
    if not angles:
        return tensor.numpy() > 0
    return extend_and_warp(tensor, angles, nearest=True, margin=margin_px, pad_mode="constant")[0].numpy() > 0


def _fit(
    output_dir: Path,
    fit_paths: list[Path],
    views: tuple[dict[str, object], ...],
    seed: int,
    coreset_patches: int = BASELINE_CORESET,
    margin_px: int = MARGIN_PX,
) -> dict[str, object]:
    bank_path = output_dir / "bank" / BANK_NAME
    if bank_path.is_file():
        LOGGER.info("bank exists, fit skipped: %s", bank_path)
        return {"fit_repeated": False, "fit_seconds": 0.0, "bank_path": str(bank_path)}
    n_views = len(views)
    n_candidates = len(fit_paths) * n_views * FUSED_GRID * FUSED_GRID
    ratio = ratio_matching_coreset(n_candidates, coreset_patches)
    assert_integer_coreset(n_candidates, ratio, coreset_patches)
    components = projection_components(n_candidates)
    need = n_candidates * FUSED_CHANNELS * 4 + 4 * 1024**3
    free = physical_memory()["free_bytes"]
    if free < need:
        raise MemoryError(f"候補特徴に必要な空きメモリが足りません: free={free} need={need}")
    output_dir.mkdir(parents=True, exist_ok=True)
    candidates = torch.full((n_candidates, FUSED_CHANNELS), float("nan"), dtype=torch.float32)
    LOGGER.info("candidates %s free_ram %s", tuple(candidates.shape), free)
    lightning_model = build_model("patchcore", REFERENCE_SIZE, "timm")
    torch_model = lightning_model.model
    torch_model.eval()
    if torch.cuda.is_available():
        lightning_model.cuda()
    normalize = Normalize(mean=IMAGE_NET_MEAN, std=IMAGE_NET_STD)
    resize = Resize((REFERENCE_SIZE, REFERENCE_SIZE), antialias=True)
    device = next(torch_model.parameters()).device
    started = time.perf_counter()
    loaded = [_load_rgb(path, resize) for path in fit_paths]
    for view in views:
        angles = () if not view["reflect_pad"] else (float(view["angle_degrees"]),)
        for batch_start in range(0, len(loaded), BATCH_SIZE):
            chunk = loaded[batch_start : batch_start + BATCH_SIZE]
            images = torch.stack([normalize(_warp_image(image, angles, margin_px)) for image in chunk]).to(device)
            with torch.no_grad():
                from robustad.theme_a.feature_warp import fused_embedding

                embedding = fused_embedding(torch_model, images)
            write_view_features(
                candidates,
                list(range(batch_start, batch_start + len(chunk))),
                int(view["view_id"]),
                embedding,
                n_views=n_views,
            )
            del embedding, images
        LOGGER.info("extracted view %s", view["angle_degrees"])
    del loaded
    if not torch.isfinite(candidates).all():
        raise RuntimeError("候補特徴に非有限値があります。")
    del lightning_model, torch_model
    torch.cuda.empty_cache()
    from lightning.pytorch import seed_everything

    seed_everything(seed, workers=True)
    accelerate_patchcore_coreset()
    from anomalib.models.components.sampling.k_center_greedy import KCenterGreedy

    sampler = KCenterGreedy(embedding=candidates, sampling_ratio=ratio)
    selected = [int(index) for index in sampler.select_coreset_idxs()]
    if len(selected) != coreset_patches or len(set(selected)) != coreset_patches:
        raise RuntimeError(f"保存パッチ数が {coreset_patches} ではありません: {len(selected)}")
    bank = candidates.index_select(0, torch.tensor(selected, dtype=torch.long)).contiguous()
    del candidates, sampler
    torch.cuda.empty_cache()
    bank_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "memory_bank": bank,
            "num_neighbors": 9,
            "n_fit": len(fit_paths),
            "n_views": n_views,
            "seed": seed,
            "margin_px": margin_px,
            "views": [dict(view) for view in views],
            "coreset_ratio": ratio,
            "projection_components": components,
            "spatial_constraint": False,
            **({} if coreset_patches == BASELINE_CORESET else {"coreset_patches": coreset_patches}),
        },
        bank_path,
    )
    seconds = time.perf_counter() - started
    meta = {
        "fit_seconds": seconds,
        "n_candidates": n_candidates,
        "projection_components": components,
        "initial_index": selected[0],
        "margin_px": margin_px,
    }
    if coreset_patches != BASELINE_CORESET:
        meta["coreset_patches"] = coreset_patches
    (output_dir / "fit.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    LOGGER.info("fit finished in %.1f s", seconds)
    return meta


def _load_model(bank_path: Path):
    lightning_model = build_model("patchcore", REFERENCE_SIZE, "timm")
    saved = torch.load(bank_path, map_location="cpu", weights_only=False)
    bank = saved["memory_bank"]
    expected = int(saved["coreset_patches"]) if "coreset_patches" in saved else BASELINE_CORESET
    if tuple(bank.shape) != (expected, FUSED_CHANNELS):
        raise RuntimeError(f"バンク形状が違います: {tuple(bank.shape)} expected {(expected, FUSED_CHANNELS)}")
    lightning_model.model.memory_bank = saved["memory_bank"]
    lightning_model.model.num_neighbors = 9
    lightning_model.model.eval()
    if not torch.cuda.is_available():
        raise RuntimeError("採点には CUDA が必要です。")
    lightning_model.cuda()
    if lightning_model.model.memory_bank.device.type != "cuda":
        raise RuntimeError("メモリバンクが CUDA にありません。")
    capture = MapCapture()
    attach_patchcore_capture(lightning_model.model, capture)
    return lightning_model, capture


def _cell_hits(row: int, col: int, mask: np.ndarray | None) -> str:
    if mask is None:
        return ""
    block = mask[row * 8 : (row + 1) * 8, col * 8 : (col + 1) * 8]
    return "True" if bool(block.any()) else "False"


def _record_image(
    *,
    path: Path,
    label: int,
    name: str,
    score: float,
    grid: np.ndarray,
    image_cut: float,
    patch_cut: float,
    locus: np.ndarray | None,
    image_rows: list[dict[str, object]],
    fpr_rows: list[dict[str, object]],
    component_rows: list[dict[str, object]],
    components: list[dict[str, object]],
    alone: dict[int, np.ndarray],
    locus_angles: tuple[float, ...],
    valid: np.ndarray,
) -> None:
    flat = int(np.argmax(grid))
    row, col = divmod(flat, grid.shape[1])
    image_rows.append(
        {
            "source_id": path.stem,
            "condition": name,
            "label": label,
            "reproduction_score": float(score),
            "detected": bool(score >= image_cut),
            "image_threshold": image_cut,
            "patch_threshold": patch_cut,
            "argmax_row": row,
            "argmax_col": col,
            "argmax_on_defect": _cell_hits(row, col, locus),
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
        return
    for component in components:
        component_id = int(component["component_id"])
        record = component_record(
            component_id=component_id,
            status_input=str(component["status"]),
            area_original=int(component["area_original"]),
            area_512=int(component["area_resized_alone"]),
            warped=_warp_mask(alone.get(component_id), locus_angles),
            condition_valid=valid,
            common_valid=valid,
            patch_map=grid,
            threshold=patch_cut,
        )
        record.update({"source_id": path.stem, "condition": name})
        component_rows.append(record)


def _score(
    output_dir: Path,
    items: list[tuple[Path, int, str]],
    calibration_paths: list[Path],
    include_corrections: bool,
) -> None:
    table = output_dir / "tables" / "images.csv"
    if table.is_file():
        LOGGER.info("scores exist, scoring skipped: %s", table)
        return
    _angles_ok()
    lightning_model, capture = _load_model(output_dir / "bank" / BANK_NAME)
    torch_model = lightning_model.model
    normalize = Normalize(mean=IMAGE_NET_MEAN, std=IMAGE_NET_STD)
    resize = Resize((REFERENCE_SIZE, REFERENCE_SIZE), antialias=True)
    image_scores = []
    patch_maps = []
    for path in calibration_paths:
        score, patch = _score_batch(torch_model, [_load_rgb(path, resize)], capture, normalize)
        image_scores.append(float(score[0]))
        patch_maps.append(patch[0])
    image_cut = image_threshold(np.asarray(image_scores, dtype=np.float32), TARGET_IMAGE_FPR)
    patch_cut = patch_threshold(pool_patch_scores(patch_maps), TARGET_PATCH_FPR)
    thresholds = {
        "recomputed": True,
        "recalibrated_per_condition": False,
        "calibration": "untransformed_36",
        "alpha": 0.05,
        "margin_px": MARGIN_PX,
        "image": fpr_report(np.asarray(image_scores, dtype=np.float64), image_cut, TARGET_IMAGE_FPR),
        "patch": fpr_report(pool_patch_scores(patch_maps), patch_cut, TARGET_PATCH_FPR),
    }
    (output_dir / "thresholds.json").write_text(json.dumps(thresholds, indent=2, ensure_ascii=False), encoding="utf-8")
    ones = np.ones((REFERENCE_SIZE, REFERENCE_SIZE), dtype=bool)
    conditions: list[tuple[str, tuple[float, ...], tuple[float, ...], float | None]] = [
        (name, angles, angles, None) for name, angles in SERIES
    ]
    if include_corrections:
        conditions.extend((name, angles, angles, None) for name, angles in RESTORE)
        conditions.extend((name, image, (), feature[0]) for name, image, feature in FEATURE)
    map_dir = output_dir / "maps"
    map_dir.mkdir(parents=True, exist_ok=True)
    image_rows: list[dict[str, object]] = []
    component_rows: list[dict[str, object]] = []
    fpr_rows: list[dict[str, object]] = []
    started = time.perf_counter()
    for index, (path, label, mask_path) in enumerate(items):
        rgb = _load_rgb(path, resize)
        components, alone = _components(mask_path) if label == 1 else ([], {})
        joint = None
        if alone:
            joint = np.zeros((REFERENCE_SIZE, REFERENCE_SIZE), dtype=bool)
            for piece in alone.values():
                joint |= piece
        standard = [(name, angles, locus) for name, angles, locus, feature in conditions if feature is None]
        for batch_start in range(0, len(standard), BATCH_SIZE):
            chunk = standard[batch_start : batch_start + BATCH_SIZE]
            prepared = [_warp_image(rgb, angles) for _name, angles, _locus in chunk]
            predicted, patch = _score_batch(torch_model, prepared, capture, normalize)
            for offset, (name, _angles, locus_angles) in enumerate(chunk):
                grid = patch[offset].astype(np.float32, copy=False)
                np.savez(
                    map_dir / f"{index:05d}__{name}.npz",
                    image_id=np.array(path.stem),
                    condition=np.array(name),
                    label=np.int32(label),
                    reproduction_score=np.float32(predicted[offset]),
                    patch_map=grid,
                )
                _record_image(
                    path=path,
                    label=label,
                    name=name,
                    score=float(predicted[offset]),
                    grid=grid,
                    image_cut=image_cut,
                    patch_cut=patch_cut,
                    locus=_warp_mask(joint, locus_angles),
                    image_rows=image_rows,
                    fpr_rows=fpr_rows,
                    component_rows=component_rows,
                    components=components,
                    alone=alone,
                    locus_angles=locus_angles,
                    valid=ones,
                )
        for name, image_angles, _locus, feature_degrees in conditions:
            if feature_degrees is None:
                continue
            prepared = normalize(_warp_image(rgb, image_angles))[None].to(next(torch_model.parameters()).device)
            with torch.no_grad():
                scored = score_fused_feature_inverse(torch_model, prepared, float(feature_degrees))
            score = float(scored["pred_score"].detach().cpu().view(-1)[0])
            grid = scored["patch_map"].detach().cpu().float().numpy()[0]
            del scored, prepared
            np.savez(
                map_dir / f"{index:05d}__{name}.npz",
                image_id=np.array(path.stem),
                condition=np.array(name),
                label=np.int32(label),
                reproduction_score=np.float32(score),
                patch_map=grid,
            )
            _record_image(
                path=path,
                label=label,
                name=name,
                score=score,
                grid=grid,
                image_cut=image_cut,
                patch_cut=patch_cut,
                locus=joint,
                image_rows=image_rows,
                fpr_rows=fpr_rows,
                component_rows=component_rows,
                components=components,
                alone=alone,
                locus_angles=(),
                valid=ones,
            )
        if index % 25 == 0:
            LOGGER.info("scored %d / %d", index + 1, len(items))
    table_dir = output_dir / "tables"
    _write_csv(table_dir / "images.csv", image_rows)
    _write_csv(table_dir / "components.csv", component_rows)
    _write_csv(table_dir / "image_patch_fpr.csv", fpr_rows)
    (output_dir / "score.json").write_text(
        json.dumps({"seconds": time.perf_counter() - started, "n_images": 195, "n_conditions": len(conditions)}, indent=2),
        encoding="utf-8",
    )
    del lightning_model
    torch.cuda.empty_cache()


def run(data_root: Path, output_dir: Path, manifest_path: Path, seed: int = 0, dataset: str = "pcb") -> None:
    _angles_ok()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA がありません。")
    fit_paths, calibration_paths = _split_paths(data_root, manifest_path, dataset)
    items = _items(data_root, dataset)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "protocol.json").write_text(
        json.dumps(
            {
                "margin_px": MARGIN_PX,
                "seed": seed,
                "fit_views_control": [dict(view) for view in FIT_VIEWS_CONTROL],
                "fit_views_augment": [dict(view) for view in FIT_VIEWS_AUGMENT],
                "series": [{"name": name, "angles": list(angles)} for name, angles in SERIES],
                "restore": [{"name": name, "angles": list(angles)} for name, angles in RESTORE],
                "feature": [
                    {"name": name, "image_angles": list(image), "feature_angles": list(feature)}
                    for name, image, feature in FEATURE
                ],
                "dataset": dataset,
                "n_fit": len(fit_paths),
                "n_calibration": len(calibration_paths),
                "n_test": len(items),
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    control = output_dir / "control"
    augment = output_dir / "augment"
    _fit(control, fit_paths, FIT_VIEWS_CONTROL, seed)
    _score(control, items, calibration_paths, include_corrections=True)
    _fit(augment, fit_paths, FIT_VIEWS_AUGMENT, seed)
    _score(augment, items, calibration_paths, include_corrections=False)


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path(r"K:\RobustAD"))
    parser.add_argument("--output-dir", type=Path, default=Path("results_jspe41"))
    parser.add_argument("--manifest", type=Path, default=Path("results_p0/research_split_manifest.json"))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--dataset", choices=("pcb", "metal_parts"), default="pcb")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    run(args.data_root, args.output_dir, args.manifest, seed=args.seed, dataset=args.dataset)


if __name__ == "__main__":
    main()
