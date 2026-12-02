"""Defunct hit loss function."""


def hit_loss(huey_rad: float, huey_head: float, y: tuple[float, float]) -> None:
    """DEFUNCT. Was meant to score a hit by comparing Huey's values to a target pair.

    It computes two expressions and throws both away, so calling it does nothing.

    Args:
        huey_rad: Huey's radius value.
        huey_head: Huey's heading value.
        y: Target (radius, heading) pair to compare against.
    """
    huey_rad + huey_head
    (y[0] - huey_rad) * (y[1] - huey_head)
