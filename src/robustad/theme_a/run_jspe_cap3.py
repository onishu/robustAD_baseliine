"""One 3-view PatchCore bank with the coreset scaled to 0.1 of the candidates.

The saved patch count is fixed at 176,947 before any test score is read.
This does not refit the 58,982 banks and does not write into their directories.
"""

from __future__ import annotations

import json
import logging
import shutil
from pathlib import Path

from robustad.theme_a.action import BASELINE_CORESET
from robustad.theme_a.jspe41_spec import FIT_VIEWS_AUGMENT
from robustad.theme_a.run_augment import physical_memory
from robustad.theme_a.run_jspe41 import _fit, _items, _score, _split_paths

LOGGER = logging.getLogger("robustad.theme_a.cap3")
OUTPUT_NAME = "results_jspe41_cap3"
OUTPUT_BY_SEED = {
    0: OUTPUT_NAME,
    1: "results_jspe41_seed1_cap3",
}
OUTPUT_BY_DATASET = {"metal_parts": {0: "results_jspe41_metal_cap3"}}
CANDIDATES = 144 * 3 * 64 * 64
CORESET_PATCHES = int(CANDIDATES * 0.1)
RAM_LIMIT_BYTES = 16 * 1024**3
DISK_LIMIT_BYTES = 20 * 1024**3
KNOWN_PREVIOUS_FIT_SECONDS = 1462.8836265000027


def resources(output_dir: Path) -> dict[str, float]:
    output_dir.mkdir(parents=True, exist_ok=True)
    memory = physical_memory()
    disk = shutil.disk_usage(output_dir)
    return {
        "free_ram_bytes": memory["free_bytes"],
        "total_ram_bytes": memory["total_bytes"],
        "free_disk_bytes": disk.free,
        "candidate_bytes": CANDIDATES * 1536 * 4,
        "previous_fit_seconds": KNOWN_PREVIOUS_FIT_SECONDS,
        "estimated_fit_seconds": KNOWN_PREVIOUS_FIT_SECONDS * (CORESET_PATCHES / BASELINE_CORESET),
    }


def gpu_info() -> dict[str, object]:
    import torch

    if not torch.cuda.is_available():
        return {"available": False}
    free_bytes, total_bytes = torch.cuda.mem_get_info()
    props = torch.cuda.get_device_properties(0)
    return {
        "available": True,
        "name": props.name,
        "free_bytes": int(free_bytes),
        "total_bytes": int(total_bytes),
    }


def blocked(info: dict[str, float]) -> str | None:
    if info["free_ram_bytes"] < RAM_LIMIT_BYTES:
        return f"空きメモリが 16 GB 未満です: {info['free_ram_bytes'] / 1024**3:.2f} GB"
    if info["free_disk_bytes"] < DISK_LIMIT_BYTES:
        return f"ディスクの空きが 20 GB 未満です: {info['free_disk_bytes'] / 1024**3:.2f} GB"
    return None


def run(data_root: Path, output_dir: Path, manifest_path: Path, seed: int = 0, dataset: str = "pcb") -> dict[str, object]:
    outputs = OUTPUT_BY_SEED if dataset == "pcb" else OUTPUT_BY_DATASET[dataset]
    if seed not in outputs:
        raise RuntimeError(f"{dataset} で使える seed ではありません: {seed}")
    expected = outputs[seed]
    if output_dir.resolve().name != expected:
        if seed == 0:
            raise RuntimeError(f"容量対照の出力先は {OUTPUT_NAME} だけです: {output_dir}")
        raise RuntimeError(f"seed {seed} の出力先は {expected} だけです: {output_dir}")
    if CORESET_PATCHES != 176947 or CANDIDATES != 1769472:
        raise RuntimeError(f"固定した保存パッチ数ではありません: {CORESET_PATCHES} / {CANDIDATES}")
    info = resources(output_dir)
    info["gpu"] = gpu_info()
    reason = blocked(info)
    (output_dir / "estimate.json").write_text(
        json.dumps({**info, "coreset_patches": CORESET_PATCHES, "seed": seed, "blocked": reason}, indent=2),
        encoding="utf-8",
    )
    if reason:
        raise RuntimeError(reason)
    fit_paths, calibration_paths = _split_paths(data_root, manifest_path, dataset)
    items = _items(data_root, dataset)
    _fit(output_dir, fit_paths, FIT_VIEWS_AUGMENT, seed, coreset_patches=CORESET_PATCHES)
    _score(output_dir, items, calibration_paths, include_corrections=False)
    return info


def main() -> None:
    import argparse

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path(r"K:\RobustAD"))
    parser.add_argument("--output-dir", type=Path, default=Path(OUTPUT_NAME))
    parser.add_argument("--manifest", type=Path, default=Path("results_p0/research_split_manifest.json"))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--dataset", choices=("pcb", "metal_parts"), default="pcb")
    args = parser.parse_args()
    info = run(args.data_root, args.output_dir, args.manifest, seed=args.seed, dataset=args.dataset)
    print(json.dumps({"free_ram_gb": info["free_ram_bytes"] / 1024**3}, ensure_ascii=False))


if __name__ == "__main__":
    main()
