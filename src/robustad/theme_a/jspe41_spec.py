"""Angle lists for the 41 px paper protocol. No model and no dataset."""

from __future__ import annotations

MARGIN_PX = 41
CORESET_PATCHES = 58982
GRID = 64

# 0° is the untransformed fit image. Rotated fit views use the 41 px canvas.
FIT_VIEWS_CONTROL = (
    {"view_id": 0, "angle_degrees": 0.0, "reflect_pad": False},
)
FIT_VIEWS_AUGMENT = (
    {"view_id": 0, "angle_degrees": 0.0, "reflect_pad": False},
    {"view_id": 1, "angle_degrees": -5.0, "reflect_pad": True},
    {"view_id": 2, "angle_degrees": 5.0, "reflect_pad": True},
)

# name, angles applied on one 41 px canvas, locus mask uses the same angles
# except feature rows, whose grid is returned to the unrotated frame.
SERIES = (
    ("sd_original", ()),
    ("series_0", (0.0,)),
    ("series_m2_5", (-2.5,)),
    ("series_p2_5", (2.5,)),
    ("series_m5", (-5.0,)),
    ("series_p5", (5.0,)),
    ("series_m10", (-10.0,)),
    ("series_p10", (10.0,)),
)
RESTORE = (
    ("restore_m2_5", (-2.5, 2.5)),
    ("restore_p2_5", (2.5, -2.5)),
    ("restore_m5", (-5.0, 5.0)),
    ("restore_p5", (5.0, -5.0)),
    ("restore_m10", (-10.0, 10.0)),
    ("restore_p10", (10.0, -10.0)),
)
# image angles, then the feature-grid inverse.
FEATURE = (
    ("feature_m5", (-5.0,), (5.0,)),
    ("feature_p5", (5.0,), (-5.0,)),
    ("feature_m10", (-10.0,), (10.0,)),
    ("feature_p10", (10.0,), (-10.0,)),
)


def restore_is_inverse(angles: tuple[float, ...]) -> bool:
    return len(angles) == 2 and abs(angles[0] + angles[1]) < 1e-9


def paper_angle_lists() -> tuple[tuple[float, ...], ...]:
    lists = [angles for _name, angles in SERIES if angles]
    lists.extend(angles for _name, angles in RESTORE)
    lists.extend(image for _name, image, _feature in FEATURE)
    return tuple(lists)
