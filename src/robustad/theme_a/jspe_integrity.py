"""Check the PaDiM cell correspondence and the 41 px restore mask. No new fit."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torchvision.transforms.v2 import Normalize, Resize

from robustad.benchmark import IMAGE_NET_MEAN, IMAGE_NET_STD
from robustad.catalog import SUBSETS
from robustad.data import find_mask, list_images
from robustad.prepare.regions import resize_binary_mask
from robustad.theme_a.boundary import _test_items
from robustad.theme_a.cell_geometry import cell_meets_mask, component_argmax, nearest_defect_px
from robustad.theme_a.run_jspe41 import _warp_image, _warp_mask
from robustad.theme_a.run_jspe_padim import _load, _native_map
from robustad.theme_a.run_synthetic import _components, _load_rgb
from robustad.theme_a.warp import REFERENCE_SIZE

GRID_128 = (128, 128)
REPORT_DIR = Path("reports/jspe_task8_integrity")
RESTORE_ANGLES = (-5.0, 5.0)
FORWARD_ANGLES = (-5.0,)


def _read(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _joint_mask(mask_path: str) -> np.ndarray:
    _components_found, alone = _components(mask_path)
    joint = np.zeros((REFERENCE_SIZE, REFERENCE_SIZE), dtype=bool)
    for piece in alone.values():
        joint |= piece
    return joint


def _domain_dir(data_root: Path) -> Path:
    subset = SUBSETS["pcb"]
    domain = next(item for item in subset.domains if item.name == "SD")
    return subset.domain_dir(data_root, domain)


def first_anomaly(data_root: Path) -> Path:
    return list_images(_domain_dir(data_root) / "anomaly")[0]


def audit_saved_argmax(data_root: Path, images_csv: Path) -> dict[str, object]:
    rows = [row for row in _read(images_csv) if row["condition"] == "sd_original"]
    anomaly = [row for row in rows if row["label"] == "1"]
    normal = [row for row in rows if row["label"] == "0"]
    if len(anomaly) != 75 or len(normal) != 120:
        raise RuntimeError(f"枚数が 120/75 ではありません: {len(normal)}/{len(anomaly)}")
    domain_dir = _domain_dir(data_root)
    masks = {path.stem: _joint_mask(find_mask(path, domain_dir / "masks")) for path in list_images(domain_dir / "anomaly")}
    mismatch = 0
    hits = 0
    swap_hits = 0
    shift_hits = {shift: 0 for shift in (-2, -1, 1, 2)}
    distances: list[float] = []
    positions: list[tuple[int, int]] = []
    for row in anomaly:
        mask = masks[row["source_id"]]
        argmax_row = int(row["argmax_row"])
        argmax_col = int(row["argmax_col"])
        if not (0 <= argmax_row < GRID_128[0] and 0 <= argmax_col < GRID_128[1]):
            raise RuntimeError(f"最大セルが 128 格子の外です: {row['source_id']} {(argmax_row, argmax_col)}")
        hit = cell_meets_mask(mask, argmax_row, argmax_col, GRID_128)
        if hit != (row["argmax_on_defect"] == "True"):
            mismatch += 1
        hits += int(hit)
        if argmax_col < GRID_128[0] and argmax_row < GRID_128[1]:
            swap_hits += int(cell_meets_mask(mask, argmax_col, argmax_row, GRID_128))
        for shift in shift_hits:
            moved = argmax_row + shift
            if 0 <= moved < GRID_128[0]:
                shift_hits[shift] += int(cell_meets_mask(mask, moved, argmax_col, GRID_128))
        distances.append(nearest_defect_px(mask, argmax_row, argmax_col, GRID_128))
        positions.append((argmax_row, argmax_col))
    normal_positions = [(int(row["argmax_row"]), int(row["argmax_col"])) for row in normal]
    anomaly_set = set(positions)
    shared = sum(position in anomaly_set for position in normal_positions)
    top = max(set(positions), key=positions.count)
    distance = np.asarray(distances, dtype=np.float64)
    return {
        "n_anomaly": 75,
        "n_normal": 120,
        "on_defect": hits,
        "stored_mismatch": mismatch,
        "swap_on_defect": swap_hits,
        "shift_on_defect": shift_hits,
        "distance_median": float(np.median(distance)),
        "distance_p10": float(np.quantile(distance, 0.10, method="linear")),
        "distance_p90": float(np.quantile(distance, 0.90, method="linear")),
        "distance_min": float(distance.min()),
        "within_32px": int((distance < 32).sum()),
        "anomaly_unique": len(set(positions)),
        "normal_unique": len(set(normal_positions)),
        "normal_on_anomaly_cell": shared,
        "top_anomaly_cell": {"row": top[0], "col": top[1], "n": positions.count(top)},
        "normal_on_top_cell": sum(position == top for position in normal_positions),
        "anomaly_positions": positions,
        "normal_positions": normal_positions,
    }


def score_canonical(image_path: Path, stats_path: Path) -> tuple[float, np.ndarray]:
    lightning, capture = _load(stats_path)
    model = lightning.model
    normalize = Normalize(mean=IMAGE_NET_MEAN, std=IMAGE_NET_STD)
    resize = Resize((REFERENCE_SIZE, REFERENCE_SIZE), antialias=True)
    device = next(model.feature_extractor.parameters()).device
    capture.clear()
    prepared = normalize(_load_rgb(image_path, resize))[None].to(device)
    with torch.no_grad():
        prediction = model(prepared)
    score = float(prediction.pred_score.detach().cpu().view(-1)[0])
    grid = _native_map(capture.records[-1])[0]
    del lightning, model, prepared
    torch.cuda.empty_cache()
    return score, grid


def _saved_map(data_root: Path, map_dir: Path, stem: str, condition: str) -> np.ndarray:
    items = _test_items(data_root)
    index = next(number for number, (path, _label, _mask) in enumerate(items) if path.stem == stem)
    path = map_dir / f"{index:05d}__{condition}.npz"
    with np.load(path) as payload:
        if str(payload["image_id"]) != stem or str(payload["condition"]) != condition:
            raise RuntimeError(f"保存マップのIDが違います: {path}")
        return np.asarray(payload["patch_map"], dtype=np.float32)


def _configure_font() -> None:
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import font_manager, rcParams

    for font in (Path(r"C:\Windows\Fonts\YuGothM.ttc"), Path(r"C:\Windows\Fonts\meiryo.ttc")):
        if font.is_file():
            font_manager.fontManager.addfont(str(font))
            rcParams["font.family"] = font_manager.FontProperties(fname=str(font)).get_name()
            break
    rcParams["axes.unicode_minus"] = False


def _rectangle(row: int, col: int, stride: int, color: str):
    from matplotlib.patches import Rectangle

    return Rectangle((col * stride - 0.5, row * stride - 0.5), stride, stride, fill=False, edgecolor=color, linewidth=2.0)


def _mark(axis, row: int, col: int, stride: int, color: str) -> None:
    axis.add_patch(_rectangle(row, col, stride, color))
    axis.scatter(
        [col * stride + stride / 2.0 - 0.5],
        [row * stride + stride / 2.0 - 0.5],
        s=80,
        facecolors="none",
        edgecolors=color,
        linewidths=1.6,
    )


def _crop(image: np.ndarray, row: int, col: int, stride: int, radius: int = 48) -> tuple[np.ndarray, int, int]:
    center_y = int((row + 0.5) * stride)
    center_x = int((col + 0.5) * stride)
    y0 = max(0, center_y - radius)
    x0 = max(0, center_x - radius)
    y1 = min(image.shape[0], center_y + radius)
    x1 = min(image.shape[1], center_x + radius)
    return image[y0:y1, x0:x1], y0, x0


def _show_crop(axis, image: np.ndarray, row: int, col: int, stride: int, origin_y: int, origin_x: int, color: str) -> None:
    axis.imshow(image)
    axis.add_patch(
        _rectangle_at(col * stride - 0.5 - origin_x, row * stride - 0.5 - origin_y, stride, color)
    )
    axis.set_xlim(-0.5, image.shape[1] - 0.5)
    axis.set_ylim(image.shape[0] - 0.5, -0.5)


def _rectangle_at(x: float, y: float, stride: int, color: str):
    from matplotlib.patches import Rectangle

    return Rectangle((x, y), stride, stride, fill=False, edgecolor=color, linewidth=2.0)


def draw_alignment(
    destination: Path,
    rgb: np.ndarray,
    mask: np.ndarray,
    grid: np.ndarray,
    image_row: int,
    image_col: int,
    component_row: int,
    component_col: int,
) -> None:
    import matplotlib.pyplot as plt

    _configure_font()
    stride = REFERENCE_SIZE // grid.shape[0]
    heat = np.repeat(np.repeat(grid, stride, axis=0), stride, axis=1)
    figure, axes = plt.subplots(2, 3, figsize=(11.4, 7.6), layout="constrained")
    axes[0, 0].imshow(rgb)
    axes[0, 0].set_title("未変換 RGB")
    overlay = rgb.copy()
    overlay[mask] = overlay[mask] * 0.35 + np.array([1.0, 0.0, 1.0]) * 0.65
    axes[0, 1].imshow(overlay)
    _mark(axes[0, 1], image_row, image_col, stride, "black")
    _mark(axes[0, 1], component_row, component_col, stride, "cyan")
    axes[0, 1].set_title("全景。円はセル中心")
    low = float(grid.min())
    high = float(grid.max())
    axes[0, 2].imshow(grid, cmap="turbo", vmin=low, vmax=high)
    _mark(axes[0, 2], image_row, image_col, 1, "black")
    _mark(axes[0, 2], component_row, component_col, 1, "cyan")
    axes[0, 2].set_title(f"128 格子 ({image_row}, {image_col})")
    for column, (title, cell_row, cell_col) in enumerate(
        (
            (f"画像最大 ({image_row}, {image_col}) の近傍", image_row, image_col),
            (f"成分最大 ({component_row}, {component_col}) の近傍", component_row, component_col),
        )
    ):
        crop, y0, x0 = _crop(overlay, cell_row, cell_col, stride)
        _show_crop(axes[1, column], crop, cell_row, cell_col, stride, y0, x0, "black" if column == 0 else "cyan")
        axes[1, column].set_title(title)
    heat_crop, y0, x0 = _crop(heat, component_row, component_col, stride)
    mask_crop, mask_y, mask_x = _crop(mask.astype(float), component_row, component_col, stride)
    if (mask_y, mask_x) != (y0, x0):
        raise RuntimeError("ヒートマップとマスクの切り出し原点が違います。")
    _show_crop(axes[1, 2], heat_crop, component_row, component_col, stride, y0, x0, "cyan")
    axes[1, 2].images[0].set_cmap("turbo")
    axes[1, 2].images[0].set_clim(low, high)
    axes[1, 2].contour(mask_crop, levels=[0.5], colors="magenta", linewidths=0.8)
    axes[1, 2].set_xlim(-0.5, heat_crop.shape[1] - 0.5)
    axes[1, 2].set_ylim(heat_crop.shape[0] - 0.5, -0.5)
    axes[1, 2].set_title("成分最大の近傍。マゼンタは欠陥")
    for axis in axes.ravel():
        axis.set_xticks([])
        axis.set_yticks([])
    figure.colorbar(axes[0, 2].images[0], ax=axes[:, 2].tolist(), fraction=0.046, pad=0.04)
    figure.suptitle("ファイル名順の最初の異常画像。スコアでは選んでいない。黒は画像最大、水色は成分最大。", fontsize=11)
    destination.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(destination, dpi=140)
    plt.close(figure)


def draw_positions(destination: Path, audit: dict[str, object]) -> None:
    import matplotlib.pyplot as plt

    _configure_font()
    normal = np.asarray(audit["normal_positions"], dtype=np.int32)
    anomaly = np.asarray(audit["anomaly_positions"], dtype=np.int32)
    figure, axis = plt.subplots(figsize=(6.2, 6.2))
    axis.scatter(normal[:, 1], normal[:, 0], s=12, c="0.55", label=f"正常 {len(normal)}", alpha=0.8)
    axis.scatter(anomaly[:, 1], anomaly[:, 0], s=18, c="tab:orange", label=f"異常 {len(anomaly)}", alpha=0.85)
    axis.set_xlim(-1, 128)
    axis.set_ylim(128, -1)
    axis.set_xlabel("列")
    axis.set_ylabel("行")
    axis.set_title("未変換分布・未変換テストの最大セル")
    axis.legend(loc="upper right", fontsize=8)
    axis.set_aspect("equal")
    destination.parent.mkdir(parents=True, exist_ok=True)
    figure.tight_layout()
    figure.savefig(destination, dpi=130)
    plt.close(figure)


def draw_restore(destination: Path, rgb: torch.Tensor, mask: np.ndarray) -> None:
    import matplotlib.pyplot as plt

    _configure_font()
    panels = (
        ("未変換", ()),
        ("−5°", FORWARD_ANGLES),
        ("−5°のあと +5°", RESTORE_ANGLES),
    )
    figure, axes = plt.subplots(2, 3, figsize=(9.6, 6.4))
    for column, (title, angles) in enumerate(panels):
        image = _warp_image(rgb, angles).detach().clamp(0, 1).permute(1, 2, 0).numpy()
        warped = _warp_mask(mask, angles)
        axes[0, column].imshow(image)
        axes[0, column].set_title(title)
        overlay = image.copy()
        overlay[warped] = overlay[warped] * 0.45 + np.array([1.0, 0.0, 1.0]) * 0.55
        axes[1, column].imshow(overlay)
        axes[1, column].set_title("同じ角度列をマスクへ")
        for axis in (axes[0, column], axes[1, column]):
            axis.set_xticks([])
            axis.set_yticks([])
    figure.suptitle("往復は反射延長 41 px。マゼンタは、画像と同じ角度列をかけた欠陥マスク。", fontsize=11)
    figure.tight_layout()
    destination.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(destination, dpi=130)
    plt.close(figure)


def _verify_restore_map(data_root: Path, stem: str, mask: np.ndarray, csv_path: Path, map_dir: Path) -> dict[str, object]:
    grid = _saved_map(data_root, map_dir, stem, "restore_m5")
    row, col = np.unravel_index(int(np.argmax(grid)), grid.shape)
    warped = _warp_mask(mask, RESTORE_ANGLES)
    hit = cell_meets_mask(warped, int(row), int(col), grid.shape)
    saved = next(
        row_csv
        for row_csv in _read(csv_path)
        if row_csv["source_id"] == stem and row_csv["condition"] == "restore_m5"
    )
    matches = (int(saved["argmax_row"]), int(saved["argmax_col"])) == (int(row), int(col))
    flag_matches = (saved["argmax_on_defect"] == "True") == hit
    if not matches or not flag_matches:
        raise RuntimeError(
            f"保存マップと表の最大セルが一致しません: map {(int(row), int(col))} table "
            f"{(saved['argmax_row'], saved['argmax_col'])} hit {hit} flag {saved['argmax_on_defect']}"
        )
    return {"row": int(row), "col": int(col), "on_defect": hit, "grid_shape": list(grid.shape)}


def _count(value: int, total: int) -> str:
    return f"{value}/{total}"


def render(audit: dict[str, object], checked: dict[str, object], restore: dict[str, object]) -> str:
    top = audit["top_anomaly_cell"]
    shifts = audit["shift_on_defect"]
    lines = [
        "# タスク8 整合性の確認",
        "",
        "状態: PaDiM の未変換分布について、保存済みの最大セルと 512 の欠陥マスクの対応を確認した。ファイル名順で最初の異常画像を1枚だけ、保存済みの gaussian で採点し直して図にした。新しい fit はしていない。格子の対応は修正していない。PCB の task2 と task5、金属部品の task4 は、判定文だけを対象別にし直して再生成した。往復のマスク図は、採点と同じ角度列で1枚描いた。",
        "",
        "## 判定",
        "",
        (
            "PaDiM の格子とマスクの対応のずれは見つからなかった。"
            f"刻み 4 px の非重複ブロックで欠陥に重なる異常画像は {_count(int(audit['on_defect']), 75)} である。"
            f"表の argmax_on_defect との不一致は {_count(int(audit['stored_mismatch']), 75)} である。"
            f"行と列を入れ替えると {_count(int(audit['swap_on_defect']), 75)}、"
            f"行を −2、−1、+1、+2 セル動かすと {_count(int(shifts[-2]), 75)}、{_count(int(shifts[-1]), 75)}、{_count(int(shifts[1]), 75)}、{_count(int(shifts[2]), 75)} である。"
            "対応は修正していない。PaDiM の件数と、PCB PatchCore の四分類の数字は変えていない。"
        ),
        "",
        (
            f"正常 120 枚の最大セルは {audit['normal_unique']} 種類である。"
            f"異常が最も多いセル ({top['row']}, {top['col']}) は異常 {top['n']}/75、正常 {_count(int(audit['normal_on_top_cell']), 120)} である。"
            f"異常の最大セルと同じセルにある正常は {_count(int(audit['normal_on_anomaly_cell']), 120)} である。"
            "正常も同じ位置に集中している、とは書かない。"
        ),
        "",
        (
            f"ファイル名順の最初の異常画像は {checked['source_id']} である。"
            f"再採点の画像最大セルは ({checked['image_row']}, {checked['image_col']}) で、保存済みの表と一致した。"
            f"成分最大のセルは ({checked['component_row']}, {checked['component_col']}) で、欠陥に重なる。"
            f"画像最大セルの中心から最近傍の欠陥画素までは {checked['distance_px']:.1f} px である。"
        ),
        "",
        "## 距離",
        "",
        "距離は、異常画像の最大セルの中心から、512 の欠陥マスクの最近傍画素までのピクセル距離である。分子が小さい方が、最大セルが欠陥に近い。",
        "",
        f"中央値は {audit['distance_median']:.1f} px、10% は {audit['distance_p10']:.1f} px、90% は {audit['distance_p90']:.1f} px、最小は {audit['distance_min']:.1f} px である。32 px 未満は {_count(int(audit['within_32px']), 75)} である。",
        "",
        "## 図",
        "",
        "- `padim_alignment.png`: 上段は全景と 128 格子。下段は画像最大と成分最大の近傍。黒は画像最大、水色は成分最大、マゼンタは欠陥。近傍の枠は 4×4 px である。",
        "- `argmax_positions.png`: 正常 120 枚と異常 75 枚の最大セル。",
        "- `restore_mask.png`: 未変換、−5°、−5°のあと +5°。下段のマゼンタは、上段の画像と同じ角度列をかけた欠陥マスク。",
        "",
        (
            f"往復の保存マップは 0°だけメモリの restore_m5 で、格子は {restore['grid_shape'][0]}×{restore['grid_shape'][1]}、"
            f"最大セルは ({restore['row']}, {restore['col']})、欠陥への重なりは {restore['on_defect']} である。"
            "表の最大セルおよび重なりのフラグと一致した。"
        ),
        "",
        "## 判定文",
        "",
        "task2 と task5 の判定は「PCBでは、画像しきい値を下回った異常画像は、欠陥成分の最大がパッチしきい値以上のままである。」である。金属部品向けの「下回った枚が少ない対象では…」は入れていない。",
        "",
        "task4 の判定は「金属部品では、画像しきい値を下回った異常画像は、欠陥成分の最大がパッチしきい値以上のままである。下回った枚が少ない対象では、PCBで見た分離の大きさへ一般化しない。」である。",
        "",
        "枚数の表は再生成の前後で変えていない。",
        "",
        "## 読み方",
        "",
        "セルは、成分最大と同じ非重複ブロックである。128 格子なら 4×4 px、64 格子なら 8×8 px である。行と列の入れ替えと、行方向の平行移動は、ずれの有無を見るための診断で、採点には使っていない。正常が同じセルに集中していないことは、異常側の集まりの原因を基板上の固定位置だと決める材料にはしない。",
        "",
    ]
    text = "\n".join(lines)
    for word in ("改善", "同等", "有意", "優れる"):
        if word in text:
            raise RuntimeError(f"使わない語が入っています: {word}")
    return text


def write_report(payload: dict[str, object], report_dir: Path = REPORT_DIR) -> None:
    report_dir.mkdir(parents=True, exist_ok=True)
    (report_dir / "REPORT.md").write_text(render(payload["audit"], payload["checked"], payload["restore"]), encoding="utf-8")
    stored = {
        "audit": {
            key: ({str(item): count for item, count in value.items()} if key == "shift_on_defect" else value)
            for key, value in payload["audit"].items()
            if key not in {"anomaly_positions", "normal_positions"}
        },
        "checked": payload["checked"],
        "restore": payload["restore"],
    }
    (report_dir / "summary.json").write_text(json.dumps(stored, ensure_ascii=False, indent=2), encoding="utf-8")


def run(data_root: Path) -> dict[str, object]:
    image_path = first_anomaly(data_root)
    stem = image_path.stem
    mask = _joint_mask(find_mask(image_path, _domain_dir(data_root) / "masks"))
    saved_rows = _read(Path("results_jspe_padim/canonical/tables/images.csv"))
    saved = next(row for row in saved_rows if row["source_id"] == stem and row["condition"] == "sd_original")
    score, grid = score_canonical(image_path, Path("results_jspe_padim/canonical/gaussian.pt"))
    if grid.shape != GRID_128:
        raise RuntimeError(f"PaDiM の格子が 128×128 ではありません: {grid.shape}")
    image_row, image_col = np.unravel_index(int(np.argmax(grid)), grid.shape)
    if (int(image_row), int(image_col)) != (int(saved["argmax_row"]), int(saved["argmax_col"])):
        raise RuntimeError(
            f"再採点の最大セルが表と違います: {(int(image_row), int(image_col))} vs {(saved['argmax_row'], saved['argmax_col'])}"
        )
    if abs(score - float(saved["reproduction_score"])) > 1e-3:
        raise RuntimeError(f"再採点の画像スコアが表と違います: {score} vs {saved['reproduction_score']}")
    component_row, component_col, component_value = component_argmax(grid, mask)
    if not cell_meets_mask(mask, component_row, component_col, grid.shape):
        raise RuntimeError("成分最大のセルが欠陥に重なりません。")
    audit = audit_saved_argmax(data_root, Path("results_jspe_padim/canonical/tables/images.csv"))
    resize = Resize((REFERENCE_SIZE, REFERENCE_SIZE), antialias=True)
    rgb = _load_rgb(image_path, resize)
    report_dir = REPORT_DIR
    draw_alignment(
        report_dir / "padim_alignment.png",
        rgb.detach().clamp(0, 1).permute(1, 2, 0).numpy(),
        mask,
        grid,
        int(image_row),
        int(image_col),
        component_row,
        component_col,
    )
    draw_positions(report_dir / "argmax_positions.png", audit)
    draw_restore(report_dir / "restore_mask.png", rgb, mask)
    restore = _verify_restore_map(
        data_root,
        stem,
        mask,
        Path("results_jspe41/control/tables/images.csv"),
        Path("results_jspe41/control/maps"),
    )
    checked = {
        "source_id": stem,
        "image_row": int(image_row),
        "image_col": int(image_col),
        "component_row": component_row,
        "component_col": component_col,
        "component_value": component_value,
        "image_score": score,
        "distance_px": nearest_defect_px(mask, int(image_row), int(image_col), grid.shape),
        "image_on_defect": cell_meets_mask(mask, int(image_row), int(image_col), grid.shape),
    }
    payload = {"audit": audit, "checked": checked, "restore": restore}
    write_report(payload, report_dir)
    return payload


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path(r"K:\RobustAD"))
    args = parser.parse_args()
    payload = run(args.data_root)
    print(
        json.dumps(
            {
                "on_defect": payload["audit"]["on_defect"],
                "source_id": payload["checked"]["source_id"],
                "image_cell": [payload["checked"]["image_row"], payload["checked"]["image_col"]],
                "component_cell": [payload["checked"]["component_row"], payload["checked"]["component_col"]],
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
