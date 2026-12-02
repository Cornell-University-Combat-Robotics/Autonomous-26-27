"""Scratch work for tuning the hit-prediction loss. Unfinished."""


def hit_loss(huey_rad: float, huey_head: float, y: tuple[float, float]) -> None:
    """Unfinished hit-prediction loss. Computes two expressions but stores and returns nothing.

    Args:
        huey_rad: Predicted distance term (see Ram.huey_enemy_radius()).
        huey_head: Predicted heading term (see Ram.huey_enemy_heading()).
        y: True ``(radius, heading)`` to compare against.
    """
    huey_rad + huey_head
    (y[0] - huey_rad)*(y[1] - huey_head)

