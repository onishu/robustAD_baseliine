"""Trade-off figure for the manuscript: normal false alarms against on-defect detections.

Reads only the saved summaries of tasks 22 and 27. Field images, resize-only protocol.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from robustad.theme_a.jspe_domains import ARM_TITLE, DATASET_TITLE

ROBUSTNESS = Path("reports/jspe_task27_robustness/summary.json")
SELFNORM = Path("reports/jspe_task22_selfnorm/summary.json")
OUTPUT = Path("reports/jspe_paper")
ARMS = ("control", "augment")
MARKER = {"control": "o", "augment": "s"}
COLOR = {"control": "#1f4e79", "augment": "#c55a11"}


def _read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def points(dataset: str, robustness: dict, selfnorm: dict) -> dict[str, dict[str, object]]:
    """Operating points per arm on the conditions where the 0° memory overreacts."""

    found = {}
    for arm in ARMS:
        field = [row for row in robustness["field"][dataset] if row["arm"] == arm and row["width"] == 0]
        base = next(row for row in field if row["alpha"] == 0.05)
        conditions = base["conditions"]
        rows = {row["condition"]: row for row in selfnorm[dataset] if row["arm"] == arm}
        anomaly = sum(rows[name]["raw"]["anomaly"] for name in conditions)
        normal = sum(rows[name]["raw"]["normal"] for name in conditions)
        assert normal == base["normal"], (dataset, arm, normal, base["normal"])
        raw_on = sum(rows[name]["raw"]["on_defect"] for name in conditions)
        assert raw_on == base["on_before"], (dataset, arm, raw_on, base["on_before"])
        raw_fp = sum(rows[name]["raw"]["normal_detected"] for name in conditions)
        assert raw_fp == base["fp_source"], (dataset, arm, raw_fp, base["fp_source"])
        sd = rows["SD"]["raw"]
        found[arm] = {
            "conditions": conditions,
            "normal": normal,
            "anomaly": anomaly,
            "source": (raw_fp / normal, raw_on / anomaly),
            "recalibrated": [
                (row["alpha"], row["fp_field"] / normal, row["on_after"] / anomaly)
                for row in sorted(field, key=lambda row: row["alpha"])
            ],
            "selfnorm": (
                sum(rows[name]["norm"]["normal_detected"] for name in conditions) / normal,
                sum(rows[name]["norm"]["on_defect"] for name in conditions) / anomaly,
            ),
            "sd": (sd["normal_detected"] / sd["normal"], sd["on_defect"] / sd["anomaly"]),
        }
    return found


def draw(found: dict[str, dict[str, dict[str, object]]], path: Path) -> None:
    plt.rcParams["font.family"] = ["Yu Gothic", "MS Gothic", "sans-serif"]
    figure, axes = plt.subplots(1, 2, figsize=(10, 4.4), sharey=True)
    for axis, (dataset, arms) in zip(axes, found.items()):
        for arm, point in arms.items():
            color, marker = COLOR[arm], MARKER[arm]
            label = ARM_TITLE[arm]
            sx, sy = point["source"]
            axis.scatter(sx, sy, color=color, marker=marker, s=60, label=f"{label}: 元のしきい値(α=0.05)")
            curve = [(x, y) for _a, x, y in point["recalibrated"]]
            axis.plot([sx] + [x for x, _ in curve], [sy] + [y for _, y in curve], color=color, lw=0.8, ls=":")
            axis.plot([x for x, _ in curve], [y for _, y in curve], color=color, marker=marker, mfc="white", lw=1.2,
                      label=f"{label}: 現場の正常品で合わせ直し")
            offset = (-42, 2) if arm == "control" else (6, -8)
            for alpha, x, y in point["recalibrated"]:
                axis.annotate(f"α={alpha:.2f}", (x, y), textcoords="offset points", xytext=offset, fontsize=6.5, color=color)
            nx, ny = point["selfnorm"]
            axis.scatter(nx, ny, color=color, marker="x", s=60, label=f"{label}: パッチ中央値を引く")
            dx, dy = point["sd"]
            axis.scatter(dx, dy, color=color, marker="*", s=90, alpha=0.5, label=f"{label}: SD(参考)")
        first = next(iter(arms.values()))
        names = "、".join(first["conditions"])
        axis.set_title(f"{DATASET_TITLE[dataset]}({names})\n正常 {first['normal']} 枚、異常 {first['anomaly']} 枚", fontsize=9)
        axis.set_xlim(-0.12, 1.03)
        axis.set_ylim(0, 0.7)
        axis.set_xlabel("FPR = FP/正常品(左ほど望ましい)")
        axis.grid(alpha=0.3)
    axes[0].set_ylabel("欠陥上の TP/異常品(上ほど望ましい)")
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="lower center", ncol=4, fontsize=7, frameon=False)
    figure.tight_layout(rect=(0, 0.12, 1, 1))
    figure.savefig(path, dpi=200)
    plt.close(figure)


def main() -> None:
    robustness, selfnorm = _read(ROBUSTNESS), _read(SELFNORM)
    found = {dataset: points(dataset, robustness, selfnorm) for dataset in ("pcb", "metal_parts")}
    OUTPUT.mkdir(parents=True, exist_ok=True)
    draw(found, OUTPUT / "fig_tradeoff.png")
    (OUTPUT / "fig_tradeoff.json").write_text(json.dumps(found, ensure_ascii=False, indent=2), encoding="utf-8")
    for dataset, arms in found.items():
        for arm, point in arms.items():
            print(dataset, arm, point["source"], point["recalibrated"], point["selfnorm"], point["sd"])


if __name__ == "__main__":
    main()
