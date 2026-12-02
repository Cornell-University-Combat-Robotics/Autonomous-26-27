"""Drawing and scoring helpers for corner_testing_main.py's quantization tuning."""

import logging
import math

import cv2
import numpy as np

logger = logging.getLogger(__name__)

def draw_orientation_arrow(
    frame: np.ndarray,
    detected_bots_with_data: tuple[dict, int],
    arrow_length: int = 50,
    thickness: int = 2,
) -> None:
    """Draws a yellow arrow and angle label for each bot's detected orientation, in place.

    Args:
        frame: Image to draw on.
        detected_bots_with_data: corner_detection_main() output, ``(bots, confidence)``. Each
            bot needs "orientation" in degrees and "bbox" as ``(x, y, width, height)``.
        arrow_length: Arrow length in pixels.
        thickness: Line thickness in pixels.
    """
    for bot_name, data in detected_bots_with_data[0].items():
        if not data or 'orientation' not in data or 'bbox' not in data:
            continue

        x, y, w, h = data['bbox']
        cx = int(x + w / 2)
        cy = int(y + h / 2)

        angle_rad = math.radians(data['orientation'])
        ex = int(cx + arrow_length * math.cos(angle_rad))
        ey = int(cy - arrow_length * math.sin(angle_rad))

        cv2.arrowedLine(frame, (cx, cy), (ex, ey), (0, 255, 255), thickness, tipLength=0.3)
        cv2.putText(frame, f"{bot_name}: {data['orientation']:.1f}°",
                    (cx + 5, cy - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)

def draw_manual_arrow(
    frame: np.ndarray,
    cx: int,
    cy: int,
    theta: float,
    arrow_length: int = 50,
    thickness: int = 2,
) -> None:
    """Draws a magenta arrow for the hand-labeled orientation, in place.

    Args:
        frame: Image to draw on.
        cx: Arrow start x in pixels.
        cy: Arrow start y in pixels.
        theta: Labeled orientation in degrees, counterclockwise from the +x axis.
        arrow_length: Arrow length in pixels.
        thickness: Line thickness in pixels.
    """
    angle_rad = math.radians(theta)
    ex = int(cx + arrow_length * math.cos(angle_rad))
    ey = int(cy - arrow_length * math.sin(angle_rad))
    cv2.arrowedLine(frame, (cx, cy), (ex, ey), (255, 0, 255), thickness, tipLength=0.3)


def get_darkness_score(image: np.ndarray, selected_colors: list[list[int]]) -> None:
    """NOT IN USE -- BROKEN."""
    bot_color_rgb = np.array([selected_colors[0][0], selected_colors[0][1], selected_colors[0][2]])

    # bot_color_hsv = cv2.cvtColor(bot_color_rgb, cv2.COLOR_BGR2HSV)
    # hsv_image = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

    # mask = cv2.inRange(hsv_image, bot_color_hsv, bot_color_hsv)

    #TODO: Figure out masking? (display real version)

    mask = cv2.inRange(image, bot_color_rgb, bot_color_rgb)
    logger.debug(bot_color_rgb)

    # lower_green = np.array([0, 100, 0])
    # logger.debug(lower_green)
    # upper_green = np.array([100, 255, 100])
    # mask = cv2.inRange(image, lower_green, upper_green)

    cv2.imshow("Robot Mask", mask)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
    logger.debug(cv2.countNonZero(mask))

def angle_difference(a1: float, a2: float) -> float:
    """Returns the smallest difference between two angles (in degrees).

    Args:
        a1: First angle in degrees.
        a2: Second angle in degrees.

    Returns:
        float: The difference in degrees, always between 0 and 180.
    """
    diff = (a2 - a1) % 360
    if diff > 180:
        diff = 360 - diff
    return abs(diff)


