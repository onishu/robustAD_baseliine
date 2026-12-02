"""Fixed-rule figures for the 41 px PCB comparison. Images are not chosen by score."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torchvision.transforms.v2 import Resize

from robustad.catalog import SUBSETS
from robustad.data import find_mask, list_images
from robustad.theme_a.boundary import _test_items
from robustad.theme_a.decision_locus import defect_family
from robustad.theme_a.run_jspe41 import _warp_image, _warp_mask
from robustad.theme_a.run_synthetic import _components, _load_rgb
from robustad.theme_a.warp import REFERENCE_SIZE

DATA_ROOT = Path(r"K:\RobustAD")
ROOT = Path("results_jspe41")
PANELS = (
    ("control", "sd_original", (), "0°だけ 未変換"),
    ("control", "series_m5", (-5.0,), "0°だけ −5°"),
    ("augment", "series_m5", (-5.0,), "入り −5°"),
    ("control", "restore_m5", (-5.0, 5.0), "画像を戻す −5°"),
    ("control", "feature_m5", (), "特徴を戻す −5°"),
)


def _joint(mask_path: str) -> np.ndarray:
    _found, alone = _components(mask_path)
    joint = np.zeros((REFERENCE_SIZE, REFERENCE_SIZE), dtype=bool)
    for piece in alone.values():
        joint |= piece
    return joint


def select_paths(data_root: Path) -> list[tuple[str, Path, np.ndarray | None]]:
    subset = SUBSETS["pcb"]
    domain = next(item for item in subset.domains if item.name == "SD")
    domain_dir = subset.domain_dir(data_root, domain)
    normal = list_images(domain_dir / "normal")[0]
    anomalies = list_images(domain_dir / "anomaly")
    missing = next(path for path in anomalies if defect_family(path.stem) == "Missing Component")
    scratch = next(path for path in anomalies if defect_family(path.stem) == "Scratch")
    chosen = [("正常", normal, None)]
    for label, path in (("Missing Component", missing), ("Scratch", scratch)):
        chosen.append((label, path, _joint(find_mask(path, domain_dir / "masks"))))
    return chosen


def _map(stem: str, arm: str, condition: str) -> np.ndarray:
    items = _test_items(DATA_ROOT)
    index = next(number for number, (path, _label, _mask) in enumerate(items) if path.stem == stem)
    path = ROOT / arm / "maps" / f"{index:05d}__{condition}.npz"
    with np.load(path) as payload:
        if str(payload["image_id"]) != stem or str(payload["condition"]) != condition:
            raise RuntimeError(f"保存マップのIDが違います: {path}")
        grid = np.asarray(payload["patch_map"], dtype=np.float32)
    if grid.shape != (64, 64):
        raise RuntimeError(f"格子が 64×64 ではありません: {grid.shape}")
    return grid


def _font() -> None:
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import font_manager, rcParams

    for font in (Path(r"C:\Windows\Fonts\YuGothM.ttc"), Path(r"C:\Windows\Fonts\meiryo.ttc")):
        if font.is_file():
            font_manager.fontManager.addfont(str(font))
            rcParams["font.family"] = font_manager.FontProperties(fname=str(font)).get_name()
            break
    rcParams["axes.unicode_minus"] = False


def draw(destination: Path, title: str, rgb: torch.Tensor, mask: np.ndarray | None, grids: list[np.ndarray], low: float, high: float) -> None:
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    _font()
    figure, axes = plt.subplots(2, len(PANELS), figsize=(3.1 * len(PANELS), 6.8), layout="constrained")
    for column, ((arm, condition, angles, label), grid) in enumerate(zip(PANELS, grids)):
        shown = _warp_image(rgb, angles).detach().clamp(0, 1).permute(1, 2, 0).numpy()
        heat = np.repeat(np.repeat(grid, 8, axis=0), 8, axis=1)
        row, col = np.unravel_index(int(np.argmax(grid)), grid.shape)
        axes[0, column].imshow(shown)
        axes[0, column].set_title(label, fontsize=9)
        axes[1, column].imshow(heat, cmap="turbo", vmin=low, vmax=high)
        if mask is not None:
            warped = _warp_mask(mask, angles).astype(float)
            axes[0, column].contour(warped, levels=[0.5], colors="magenta", linewidths=1.4)
            axes[1, column].contour(warped, levels=[0.5], colors="magenta", linewidths=1.6)
        axes[1, column].add_patch(Rectangle((col * 8 - 0.5, row * 8 - 0.5), 8, 8, fill=False, edgecolor="black", linewidth=1.2))
        axes[1, column].set_title(f"({int(row)}, {int(col)})", fontsize=8)
        for axis in (axes[0, column], axes[1, column]):
            axis.set_xticks([])
            axis.set_yticks([])
        del arm, condition
    figure.colorbar(axes[1, -1].images[0], ax=axes[1, :].tolist(), fraction=0.02, pad=0.01)
    figure.suptitle(title + f"\n色範囲は選んだ図の全体で {low:.1f}–{high:.1f}。黒枠は画像の最大セル。マゼンタは欠陥。特徴を戻す列の上段は、特徴格子と同じ回転前の枠。", fontsize=10)
    destination.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(destination, dpi=130)
    plt.close(figure)


def main() -> None:
    resize = Resize((REFERENCE_SIZE, REFERENCE_SIZE), antialias=True)
    chosen = select_paths(DATA_ROOT)
    cache = {}
    for _label, path, _mask in chosen:
        cache[path.stem] = [_map(path.stem, arm, condition) for arm, condition, _angles, _title in PANELS]
    values = np.concatenate([grid.reshape(-1) for grids in cache.values() for grid in grids])
    low = float(values.min())
    high = float(values.max())
    out = Path("reports/jspe_task12_manuscript")
    names = []
    for label, path, mask in chosen:
        rgb = _load_rgb(path, resize)
        filename = f"{label.replace(' ', '_')}.png"
        draw(out / filename, f"{label}  {path.stem}", rgb, mask, cache[path.stem], low, high)
        names.append({"label": label, "source_id": path.stem, "file": filename})
    print(names)


if __name__ == "__main__":
    main()
