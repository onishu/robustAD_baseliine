"""Figures for the methods section of the manuscript.

Only saved scores and grids are read; nothing is fitted or rescored. Example
images are picked by filename order inside a class, never by score.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from scipy.ndimage import binary_dilation
from torchvision.transforms.v2 import Resize
from torchvision.transforms.v2.functional import rotate

from robustad.theme_a.cell_geometry import cells_meeting_mask
from robustad.theme_a.jspe_field_design import split_by_filename
from robustad.theme_a.jspe_field_recalibrate import _load
from robustad.theme_a.jspe_robustness import cuts
from robustad.theme_a.jspe_selfnorm import medians, selfnorm_thresholds
from robustad.theme_a.run_jspe41 import MARGIN_PX, _warp_image
from robustad.theme_a.run_jspe_task13_field import joint_mask
from robustad.theme_a.run_jspe_task20_domains import domain_items
from robustad.theme_a.run_synthetic import _components, _load_rgb
from robustad.theme_a.warp import REFERENCE_SIZE

DATA_ROOT = Path(r"K:\RobustAD")
DOMAINS = Path("results_jspe_task20_domains")
CALIBRATION = Path("results_jspe_task22_selfnorm")
OUTPUT = Path("reports/jspe_paper")
CELL = REFERENCE_SIZE // 64


def _font() -> None:
    plt.rcParams["font.family"] = ["Yu Gothic", "MS Gothic", "sans-serif"]


def _rgb(path: Path) -> np.ndarray:
    tensor = _load_rgb(path, Resize((REFERENCE_SIZE, REFERENCE_SIZE), antialias=True))
    return tensor.permute(1, 2, 0).clamp(0, 1).numpy()


def _upsample(grid: np.ndarray) -> np.ndarray:
    return np.kron(np.asarray(grid, dtype=np.float32), np.ones((CELL, CELL), dtype=np.float32))


def _cell_box(axis, row: int, col: int, color: str = "red") -> None:
    axis.add_patch(patches.Rectangle((col * CELL - 0.5, row * CELL - 0.5), CELL, CELL, fill=False, ec=color, lw=1.5))
    axis.add_patch(patches.Circle((col * CELL + CELL / 2, row * CELL + CELL / 2), 22, fill=False, ec=color, lw=1.2, ls="--"))


def _bare(axis) -> None:
    axis.set_xticks([])
    axis.set_yticks([])


def _box(axis, xy, text, color="#dce6f2", width=0.2, height=0.12, size=8) -> None:
    x, y = xy
    axis.add_patch(patches.FancyBboxPatch((x - width / 2, y - height / 2), width, height,
                                          boxstyle="round,pad=0.01", fc=color, ec="#404040", lw=0.8))
    axis.text(x, y, text, ha="center", va="center", fontsize=size)


def _arrow(axis, start, end) -> None:
    axis.annotate("", xy=end, xytext=start, arrowprops={"arrowstyle": "->", "lw": 1.0, "color": "#404040"})


def figure_flow(path: Path) -> None:
    """Fig. M1: what is fixed, what is changed, and where each count comes from."""

    _font()
    figure, axis = plt.subplots(figsize=(10, 4.2))
    axis.set_xlim(0, 1)
    axis.set_ylim(0, 1)
    axis.axis("off")
    _box(axis, (0.10, 0.82), "学習用正常品 180 枚\n(撮影条件の変化なし)", "#eeeeee", 0.17)
    _box(axis, (0.07, 0.55), "fit 144 枚", "#eeeeee", 0.10, 0.08)
    _box(axis, (0.12, 0.28), "較正 36 枚(未変換)", "#eeeeee", 0.15, 0.08)
    _arrow(axis, (0.06, 0.75), (0.06, 0.60))
    _arrow(axis, (0.16, 0.75), (0.16, 0.33))
    _box(axis, (0.36, 0.55), "メモリ(PatchCore)\n・0°のみ 58,982\n・±5°追加 58,982\n・保存3倍 176,947",
         "#dce6f2", 0.22, 0.22)
    _arrow(axis, (0.12, 0.55), (0.25, 0.55))
    _box(axis, (0.36, 0.20), "しきい値(α=0.05)\n画像: 較正36枚の画像異常度の95%点\nパッチ: 全セルの95%点",
         "#fde9d9", 0.26, 0.17)
    _arrow(axis, (0.18, 0.28), (0.23, 0.22))
    _arrow(axis, (0.36, 0.44), (0.36, 0.29))
    _box(axis, (0.64, 0.82), "評価画像\n合成: SD を ±5° 回転(41 px 反射)\n実撮影: 各フォルダを 512 に縮小",
         "#eeeeee", 0.27, 0.17)
    _box(axis, (0.64, 0.50), "異常度マップ 64×64\n画像異常度は最大セルから算出", "#dce6f2", 0.22, 0.12)
    _arrow(axis, (0.64, 0.73), (0.64, 0.56))
    _arrow(axis, (0.47, 0.55), (0.53, 0.52))
    _box(axis, (0.64, 0.20), "補正(重みは更新しない)\n・しきい値を現場の正常品で合わせ直す\n・画像ごとのパッチ中央値を引く",
         "#e2efda", 0.27, 0.17)
    _arrow(axis, (0.49, 0.20), (0.50, 0.20))
    _box(axis, (0.90, 0.62), "正常品\nFP(異常と判定)\nTN(正常と判定)", "#fff2cc", 0.17, 0.14)
    _box(axis, (0.90, 0.36), "異常品\nTP(欠陥上 / 欠陥外)\nFN(正常と判定)", "#fff2cc", 0.17, 0.16)
    _arrow(axis, (0.75, 0.52), (0.81, 0.60))
    _arrow(axis, (0.75, 0.48), (0.81, 0.40))
    _arrow(axis, (0.78, 0.22), (0.83, 0.28))
    axis.text(0.5, 0.97, "固定するもの: 検出器の重み、評価画像を見ないしきい値の決め方 / 変えるもの: メモリ、しきい値、正規化",
              ha="center", fontsize=8.5)
    figure.tight_layout()
    figure.savefig(path, dpi=200)
    plt.close(figure)


def figure_synthetic(path: Path) -> dict[str, object]:
    """Fig. M2: the 41 px reflect protocol on the first PCB SD normal image."""

    _font()
    item = next(entry for entry in domain_items(DATA_ROOT, "pcb") if entry[0] == "SD" and entry[2] == 0)
    source = _load_rgb(item[1], Resize((REFERENCE_SIZE, REFERENCE_SIZE), antialias=True))
    padded = F.pad(source.unsqueeze(0), (MARGIN_PX,) * 4, mode="reflect")[0]
    turned = rotate(padded, -5.0)
    final = _warp_image(source, (-5.0,))
    side = REFERENCE_SIZE + 2 * MARGIN_PX
    panels = [
        (source, f"(a) 512×512 に縮小した入力\n{item[1].name}"),
        (padded, f"(b) 周囲 {MARGIN_PX} 画素を反射で延長({side}×{side})"),
        (turned, "(c) 延長した画像を −5° 回転"),
        (final, "(d) 中央 512×512 を切り出し(検出器への入力)"),
    ]
    figure, axes = plt.subplots(1, 4, figsize=(12, 3.4))
    for axis, (tensor, title) in zip(axes, panels):
        axis.imshow(tensor.permute(1, 2, 0).clamp(0, 1).numpy())
        axis.set_title(title, fontsize=8)
        _bare(axis)
    for axis in axes[1:3]:
        axis.add_patch(patches.Rectangle((MARGIN_PX, MARGIN_PX), REFERENCE_SIZE, REFERENCE_SIZE,
                                         fill=False, ec="yellow", lw=1.2, ls="--"))
    figure.tight_layout()
    figure.savefig(path, dpi=200)
    plt.close(figure)
    return {"image": item[1].name}


def _field(dataset: str, arm: str = "control"):
    rows, grids = _load(DOMAINS / dataset / arm)
    paths = {(condition, image.stem): (image, mask) for condition, image, _label, mask in domain_items(DATA_ROOT, dataset)}
    return rows, grids, paths


def _mask(mask_path: str) -> np.ndarray:
    _rows, alone = _components(mask_path)
    joint = joint_mask(alone)
    return joint if joint is not None else np.zeros((REFERENCE_SIZE, REFERENCE_SIZE), dtype=bool)


def figure_locus(path: Path) -> dict[str, object]:
    """Fig. M3: one on-defect and one off-defect detection from Metal Parts BG1, and the dilated cells."""

    _font()
    rows, grids, paths = _field("metal_parts")
    detected = sorted(
        (row for row in rows if row["condition"] == "BG1" and row["label"] == 1 and row["score"] >= row["source_image_cut"]),
        key=lambda row: row["source_id"],
    )
    on = next(row for row in detected if row["on_defect"])
    off = next(row for row in detected if not row["on_defect"])
    picked = [(on, "欠陥上の TP"), (off, "欠陥外の TP")]
    low = float(min(grids[row["grid_index"]].min() for row, _ in picked))
    high = float(max(grids[row["grid_index"]].max() for row, _ in picked))
    figure, axes = plt.subplots(2, 3, figsize=(11, 7.4))
    shown = None
    for line, (row, name) in zip(axes, picked):
        image_path, mask_path = paths[(row["condition"], row["source_id"])]
        rgb = _rgb(image_path)
        mask = _mask(mask_path)
        grid = grids[row["grid_index"]]
        peak = np.unravel_index(int(np.argmax(grid)), grid.shape)
        line[0].imshow(rgb)
        line[0].contour(mask, levels=[0.5], colors="cyan", linewidths=1.0)
        line[0].set_title(f"{name}: 入力と欠陥マスク(水色)\n{image_path.name}", fontsize=8)
        line[1].imshow(rgb)
        shown = line[1].imshow(_upsample(grid), cmap="jet", alpha=0.5, vmin=low, vmax=high)
        line[1].contour(mask, levels=[0.5], colors="white", linewidths=1.0)
        _cell_box(line[1], *peak)
        line[1].set_title(
            f"異常度マップと最大セル(赤)\n画像異常度 {row['score']:.1f} ≥ しきい値 {row['source_image_cut']:.1f}", fontsize=8
        )
        base = cells_meeting_mask(mask, grid.shape)
        layers = np.zeros(grid.shape, dtype=np.int8)
        for width in (2, 1, 0):
            cells = binary_dilation(base, iterations=width) if width else base
            layers[cells] = 3 - width
        line[2].imshow(layers, cmap=matplotlib.colors.ListedColormap(["#ffffff", "#c6dbef", "#6baed6", "#08519c"]),
                       vmin=-0.5, vmax=3.5, interpolation="nearest")
        line[2].add_patch(patches.Rectangle((peak[1] - 0.5, peak[0] - 0.5), 1, 1, fill=False, ec="red", lw=1.5))
        line[2].add_patch(patches.Circle((peak[1], peak[0]), 2.8, fill=False, ec="red", lw=1.2, ls="--"))
        line[2].set_title("64×64 セル: 濃青=マスクに触れるセル、\n中=1セル膨張、淡=2セル膨張、赤=最大セル", fontsize=8)
        for axis in line[:2]:
            axis.set_xlim(-0.5, REFERENCE_SIZE - 0.5)
            axis.set_ylim(REFERENCE_SIZE - 0.5, -0.5)
        line[2].set_xlim(-0.5, 63.5)
        line[2].set_ylim(63.5, -0.5)
        for axis in line:
            _bare(axis)
    figure.colorbar(shown, ax=axes[:, 1], shrink=0.6, label="パッチ異常度")
    figure.text(0.5, 0.01, "例は BG1 で TP となった異常品を、ファイル名順に並べて各分類の最初の1枚とした(スコアで選んでいない)。0°のみのメモリ。",
                ha="center", fontsize=8)
    figure.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(figure)
    return {"on": on["source_id"], "off": off["source_id"]}


def figure_recalibration(path: Path) -> dict[str, object]:
    """Fig. M4: where the two thresholds sit on Metal Parts BG1 and BG2 image scores (one direction)."""

    _font()
    rows, grids, _paths = _field("metal_parts")
    calibration = np.load(CALIBRATION / "metal_parts" / "control" / "calibration_scores.npy")
    calibration_grids = np.load(CALIBRATION / "metal_parts" / "control" / "calibration_grids.npy")
    source_cut = cuts(calibration, calibration_grids, 0.05)[0]
    figure, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
    found = {}
    bins = np.linspace(38, 80, 43)
    for axis, condition in zip(axes, ("BG1", "BG2")):
        group = [row for row in rows if row["condition"] == condition]
        roles = {label: split_by_filename([row["source_id"] for row in group if row["label"] == label]) for label in (0, 1)}
        adapt = [row for row in group if row["label"] == 0 and row["source_id"] in set(roles[0][0])]
        evaluate_normal = [row["score"] for row in group if row["label"] == 0 and row["source_id"] in set(roles[0][1])]
        evaluate_anomaly = [row for row in group if row["label"] == 1 and row["source_id"] in set(roles[1][1])]
        field_cut = cuts(np.asarray([row["score"] for row in adapt]), grids[[row["grid_index"] for row in adapt]], 0.05)[0]
        axis.hist(calibration, bins=bins, color="#7f7f7f", alpha=0.6, label=f"較正の正常品(学習側、{len(calibration)} 枚)")
        axis.hist([row["score"] for row in adapt], bins=bins, color="#2e75b6", alpha=0.6, label=f"現場の適応用正常品({len(adapt)} 枚)")
        axis.hist(evaluate_normal, bins=bins, histtype="step", color="#2e75b6", lw=1.5, label=f"現場の評価用正常品({len(evaluate_normal)} 枚)")
        on = [row["score"] for row in evaluate_anomaly if row["on_defect"]]
        off = [row["score"] for row in evaluate_anomaly if not row["on_defect"]]
        axis.hist([on, off], bins=bins, stacked=True, color=["#c00000", "#f4b183"],
                  label=[f"評価用異常品: 元のしきい値で欠陥上の TP({len(on)} 枚)",
                         f"評価用異常品: 元のしきい値で欠陥外の TP({len(off)} 枚)"])
        axis.axvline(source_cut, color="black", lw=1.2, ls="--")
        axis.axvline(field_cut, color="#2e75b6", lw=1.5)
        axis.text(source_cut, axis.get_ylim()[1] * 0.95, f" 元のしきい値 {source_cut:.1f}", fontsize=7.5, va="top")
        axis.text(field_cut, axis.get_ylim()[1] * 0.80, f" 合わせ直し {field_cut:.1f}", fontsize=7.5, va="top", color="#2e75b6")
        axis.set_title(f"Metal Parts {condition}(0°のみ、評価用は奇数番目)", fontsize=9)
        axis.set_xlabel("画像異常度")
        found[condition] = {"source": source_cut, "field": field_cut, "on_above": int(sum(s >= field_cut for s in on)),
                            "on": len(on), "off_above": int(sum(s >= field_cut for s in off)), "off": len(off)}
    axes[0].set_ylabel("枚数")
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="lower center", ncol=3, fontsize=7.5, frameon=False)
    figure.tight_layout(rect=(0, 0.13, 1, 1))
    figure.savefig(path, dpi=200)
    plt.close(figure)
    return found


def figure_selfnorm(path: Path) -> dict[str, object]:
    """Fig. M5: median subtraction on the first BG1 normal and the first SD normal of Metal Parts."""

    _font()
    rows, grids, paths = _field("metal_parts")
    calibration = np.load(CALIBRATION / "metal_parts" / "control" / "calibration_scores.npy")
    calibration_grids = np.load(CALIBRATION / "metal_parts" / "control" / "calibration_grids.npy")
    raw_cut, raw_patch = cuts(calibration, calibration_grids, 0.05)
    norm_cut, norm_patch = selfnorm_thresholds(calibration, calibration_grids)
    picked = [
        min((row for row in rows if row["condition"] == condition and row["label"] == 0), key=lambda row: row["source_id"])
        for condition in ("SD", "BG1")
    ]
    figure, axes = plt.subplots(2, 4, figsize=(13, 6.6))
    found = {}
    for line, row in zip(axes, picked):
        image_path, _mask_path = paths[(row["condition"], row["source_id"])]
        grid = grids[row["grid_index"]]
        centre = float(medians(grid[None])[0])
        line[0].imshow(_rgb(image_path))
        line[0].set_title(f"{row['condition']} の正常品\n{image_path.name}", fontsize=8)
        raw = line[1].imshow(_upsample(grid), cmap="jet", vmin=15, vmax=60)
        line[1].contour(_upsample(grid >= raw_patch), levels=[0.5], colors="white", linewidths=0.8)
        verdict = "FP" if row["score"] >= raw_cut else "TN"
        line[1].set_title(f"元の異常度(白線=パッチしきい値 {raw_patch:.1f} 以上)\n画像 {row['score']:.1f} / しきい値 {raw_cut:.1f} → {verdict}",
                          fontsize=8)
        figure.colorbar(raw, ax=line[1], shrink=0.7)
        shifted = grid - centre
        norm = line[2].imshow(_upsample(shifted), cmap="jet", vmin=-10, vmax=25)
        line[2].contour(_upsample(shifted >= norm_patch), levels=[0.5], colors="white", linewidths=0.8)
        verdict = "FP" if row["score"] - centre >= norm_cut else "TN"
        line[2].set_title(f"中央値 {centre:.1f} を引いた異常度(白線={norm_patch:.1f} 以上)\n画像 {row['score'] - centre:.1f} / しきい値 {norm_cut:.1f} → {verdict}",
                          fontsize=8)
        figure.colorbar(norm, ax=line[2], shrink=0.7)
        line[3].hist(grid.ravel(), bins=60, color="#7f7f7f")
        line[3].axvline(centre, color="black", ls="--", lw=1)
        line[3].axvline(row["score"], color="red", lw=1)
        line[3].set_title("この画像の 4,096 セルの異常度\n破線=中央値、赤=画像異常度", fontsize=8)
        line[3].set_xlim(10, 70)
        for axis in line[:3]:
            _bare(axis)
        found[row["condition"]] = {"image": image_path.name, "median": centre, "score": row["score"]}
    figure.text(0.5, 0.01, "各条件の正常品をファイル名順に並べた最初の1枚。0°のみのメモリ、512 への縮小だけの採点。しきい値は較正 36 枚から。",
                ha="center", fontsize=8)
    figure.tight_layout(rect=(0, 0.03, 1, 1))
    figure.savefig(path, dpi=200)
    plt.close(figure)
    found["thresholds"] = {"raw": [raw_cut, raw_patch], "selfnorm": [norm_cut, norm_patch]}
    return found


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with torch.no_grad():
        found = {
            "flow": figure_flow(OUTPUT / "fig_method_flow.png"),
            "synthetic": figure_synthetic(OUTPUT / "fig_method_synthetic.png"),
            "locus": figure_locus(OUTPUT / "fig_method_locus.png"),
            "recalibration": figure_recalibration(OUTPUT / "fig_method_recalibration.png"),
            "selfnorm": figure_selfnorm(OUTPUT / "fig_method_selfnorm.png"),
        }
    (OUTPUT / "fig_method.json").write_text(json.dumps(found, ensure_ascii=False, indent=2, default=float), encoding="utf-8")
    print(json.dumps(found, ensure_ascii=False, indent=2, default=float))


if __name__ == "__main__":
    main()
