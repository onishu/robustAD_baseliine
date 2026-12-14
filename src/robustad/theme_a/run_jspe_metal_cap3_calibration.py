"""Calibration scores of the Metal Parts cap3 bank, for the alpha check of task 27."""

from __future__ import annotations

from pathlib import Path

from robustad.theme_a.run_jspe41 import _split_paths
from robustad.theme_a.run_jspe_task22_calibration import score_calibration


def main() -> None:
    _fit, calibration = _split_paths(Path(r"K:\RobustAD"), Path("results_p0/research_split_manifest.json"), "metal_parts")
    found = score_calibration(
        Path("results_jspe41_metal_cap3"), calibration, Path("results_jspe_task22_selfnorm/metal_parts/cap3")
    )
    print(found)


if __name__ == "__main__":
    main()
