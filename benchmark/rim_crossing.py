"""Test a scoring hypothesis against timed ball detections and rim geometry."""

from dataclasses import dataclass
from math import hypot


@dataclass(frozen=True)
class BallObservation:
    time_ms: int
    ball_x: float
    ball_y: float
    ball_diameter: float
    rim_x: float
    rim_y: float
    rim_width: float
    track_id: int


def crossing_time(before: BallObservation, after: BallObservation) -> int | None:
    """Require downward motion through the projected aperture within one tracked shot."""
    dt = after.time_ms - before.time_ms
    if before.track_id != after.track_id or not 50 <= dt <= 550:
        return None
    if min(before.rim_width, after.rim_width, before.ball_diameter, after.ball_diameter) <= 0:
        return None

    rim_scale = after.rim_width / before.rim_width
    ball_scale = after.ball_diameter / before.ball_diameter
    if not 0.65 <= rim_scale <= 1.55 or not 0.58 <= ball_scale <= 1.72:
        return None
    if hypot(after.rim_x - before.rim_x, after.rim_y - before.rim_y) > 1.5 * before.rim_width:
        return None
    before_x = (before.ball_x - before.rim_x) / before.rim_width
    after_x = (after.ball_x - after.rim_x) / after.rim_width
    before_y = (before.ball_y - before.rim_y) / before.rim_width
    after_y = (after.ball_y - after.rim_y) / after.rim_width
    if not -2.2 <= before_y <= -0.15 or not 0.2 <= after_y <= 2.0:
        return None
    if abs(before_x) > 1.1 or abs(after_x) > 0.9:
        return None
    fraction = -before_y / (after_y - before_y)
    center_at_crossing = before_x + fraction * (after_x - before_x)
    if abs(center_at_crossing) > 0.48:
        return None
    return before.time_ms + round(dt * fraction)
