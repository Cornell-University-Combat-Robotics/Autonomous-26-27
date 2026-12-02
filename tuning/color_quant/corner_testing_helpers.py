"""Helpers for corner testing main."""

import logging
import math

import cv2
import numpy as np

logger = logging.getLogger(__name__)


def draw_orientation_arrow(
    frame: np.ndarray,
    detected_bots_with_data: list[dict[str, dict]],
    arrow_length: int = 50,
    thickness: int = 2,
) -> None:
    """Draw each detected bot's orientation as a yellow arrow, with a label, on the frame.

    Args:
        frame (np.ndarray) : BGR image to draw on. It is modified in place.
        detected_bots_with_data (list[dict[str, dict]]) : Output of
            RobotCornerDetection.corner_detection_main(). Only the first element
            is used. It maps each bot name (e.g. 'huey') to a dict with 'bbox'
            (x, y, w, h) and 'orientation' (degrees). Bots missing either key
            are skipped.
        arrow_length (int) : Length of the arrow in pixels.
        thickness (int) : Line thickness of the arrow in pixels.
    """
    for bot_name, data in detected_bots_with_data[0].items():
        if not data or "orientation" not in data or "bbox" not in data:
            continue

        x, y, w, h = data["bbox"]
        cx = int(x + w / 2)
        cy = int(y + h / 2)

        angle_rad = math.radians(data["orientation"])
        ex = int(cx + arrow_length * math.cos(angle_rad))
        ey = int(cy - arrow_length * math.sin(angle_rad))

        cv2.arrowedLine(frame, (cx, cy), (ex, ey), (0, 255, 255), thickness, tipLength=0.3)
        cv2.putText(
            frame,
            f"{bot_name}: {data['orientation']:.1f}°",
            (cx + 5, cy - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 255, 255),
            1,
        )


def draw_manual_arrow(
    frame: np.ndarray, cx: int, cy: int, theta: float, arrow_length: int = 50, thickness: int = 2
) -> None:
    """Draw a magenta arrow from (cx, cy) at angle theta, used to show the labeled true angle.

    Args:
        frame (np.ndarray) : BGR image to draw on. It is modified in place.
        cx (int) : x coordinate of the arrow's start, in pixels.
        cy (int) : y coordinate of the arrow's start, in pixels.
        theta (float) : Arrow direction in degrees.
        arrow_length (int) : Length of the arrow in pixels.
        thickness (int) : Line thickness of the arrow in pixels.

    """
    angle_rad = math.radians(theta)
    ex = int(cx + arrow_length * math.cos(angle_rad))
    ey = int(cy - arrow_length * math.sin(angle_rad))
    cv2.arrowedLine(frame, (cx, cy), (ex, ey), (255, 0, 255), thickness, tipLength=0.3)


def get_darkness_score(image: np.ndarray, selected_colors: list[list[int]]) -> None:
    """NOT IN USE -- BROKEN. Intended to measure how much of the image matches the bot's color.

    In its current state, it builds a mask of pixels that exactly match
    selected_colors[0], shows the mask in a window (blocks until a key is
    pressed), and logs the count of matching pixels at debug level. Nothing
    is returned.

    Args:
        image (np.ndarray) : BGR image to search.
        selected_colors (list[list[int]]) : Colors from make_new_colors(). The
            first entry is treated as the bot's color, in BGR order.

    Returns:
        None : Intended to eventually return a score, but currently returns nothing.
    """
    bot_color_rgb = np.array([selected_colors[0][0], selected_colors[0][1], selected_colors[0][2]])

    # bot_color_hsv = cv2.cvtColor(bot_color_rgb, cv2.COLOR_BGR2HSV)
    # hsv_image = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

    # mask = cv2.inRange(hsv_image, bot_color_hsv, bot_color_hsv)

    # TODO: Figure out masking? (display real version)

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
    """Return the smallest absolute difference between two angles, in degrees.

    Handles wraparound, so angle_difference(350, 10) == 20.

    Args:
        a1 (float) : First angle, in degrees. Any value works; it doesn't have
            to be in [0, 360).
        a2 (float) : Second angle, in degrees.

    Returns:
        float : The smallest angle between a1 and a2, always in [0, 180].
    """
    diff = (a2 - a1) % 360
    if diff > 180:
        diff = 360 - diff
    return abs(diff)
