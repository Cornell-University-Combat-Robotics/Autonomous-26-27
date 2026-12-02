"""Testing file for corner detection."""

import logging
import math
import os
import sys

import cv2
import pandas as pd

logger = logging.getLogger(__name__)

current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
sys.path.append(parent_dir)

from corner_detection.corner_detection import (  # noqa: E402 - needs sys.path set above
    RobotCornerDetection,
)
from corner_testing_helpers import (  # noqa: E402 - kept with the other local imports
    angle_difference,
    draw_manual_arrow,
    draw_orientation_arrow,
)
from main_helpers import (  # noqa: E402 - needs sys.path set above
    initialize_quantization,
    make_new_colors,
    quantize,
)

# Settings
DISPLAY_IMAGES = True  # Displays each image in window
NO_ORIENTATION_SCORE = 25  # Angle that is equivelently bad to no orientation
DATA_SET_NAME = "prince_full"  # Name of your dataset folder in "testing_data"
COLOR_SELECT_IMG = (
    "900.png"  # This should be the name of your image you want to do color selection on
)

# Folder paths
ALL_TRAINING_DATA_PATH = "testing_data/"
FOLDER_PATH = os.path.join(ALL_TRAINING_DATA_PATH, DATA_SET_NAME)
FIRST_HUEY_PATH = os.path.join(FOLDER_PATH, COLOR_SELECT_IMG)

LABELED_DATA_PATH = os.path.join(FOLDER_PATH, "angles_output.csv")
TESTING_DIR = os.getcwd()

# Set up angle lookup
df = pd.read_csv(LABELED_DATA_PATH)
angle_lookup = dict(zip(df["filename"], df["angle"], strict=False))

# Valid image file extensions
IMAGE_EXTENSIONS = ".png"

first_huey = cv2.imread(FIRST_HUEY_PATH)
selected_colors = make_new_colors(TESTING_DIR + "/selected_colors.txt", first_huey)
logger.info("Selected Colors:")
logger.info(selected_colors)

corner_detection = RobotCornerDetection(selected_colors, False, False)


def test_detect_corners(
    threshold: float,
    l_weight: float,
    rg_weight: float,
    by_weight: float,
    area_threshold: int,
    display_images: bool = DISPLAY_IMAGES,
    no_orientation_score: int = NO_ORIENTATION_SCORE,
) -> float:
    """Score one set of quantization and corner-detection settings against the labeled dataset.

    Quantizes every labeled image in FOLDER_PATH with the given settings, runs
    corner detection, and compares the detected orientation to the true angle in
    angles_output.csv. Each frame adds the squared angle error to the score. A
    frame with no detected orientation adds no_orientation_score squared instead.
    Lower scores are better.

    Args:
        threshold (float) : Color-distance threshold for quantization.
        l_weight (float) : Weight on the lightness (L) channel in the color-distance
            calculation.
        rg_weight (float) : Weight on the red-green (a) channel in the color-distance
            calculation.
        by_weight (float) : Weight on the blue-yellow (b) channel in the color-distance
            calculation.
        area_threshold (int) : Minimum blob area in pixels for a quantized region
            to count during quantization and corner detection.
        display_images (bool) : If True, logs per-frame results and shows each
            quantized image with the true arrow and the detected arrow. Press any
            key to go to the next image, or 'n' to stop early and return the
            score so far. Defaults to DISPLAY_IMAGES.
        no_orientation_score (int) : Angle error in degrees charged for a frame
            where no orientation is detected. It is squared like any other error,
            so it is the error treated as just as bad as a missed detection.
            Defaults to NO_ORIENTATION_SCORE.

    Returns:
        float : Mean squared score over all processed frames (lower is better).
            If display_images is True and 'n' is pressed, the mean covers only the
            frames seen so far.
    """
    # Format quantization settings
    # TODO: area_theshold is a typo
    quant_settings = {
        "threshold": threshold,
        "area_theshold": area_threshold,
        "quantization_weights": [l_weight, rg_weight, by_weight],
    }

    total_frames = 0
    frames_with_orientation = 0

    total_theta = 0  # Keeps track of true sum of angle differences

    total_score = 0  # If orientation, theta. If none, add selected score

    initialize_quantization()

    # Loop through all images in dataset folder
    for filename in os.listdir(FOLDER_PATH):
        if filename.lower().endswith(IMAGE_EXTENSIONS):
            image_path = os.path.join(FOLDER_PATH, filename)

            # Skip un-labeld images
            true_angle = angle_lookup.get(filename)
            if not true_angle:
                continue

            if display_images:
                logger.info(f"Processing: {image_path}")

            image = cv2.imread(image_path)

            if image is None:
                logger.warning(f"Failed to load: {image_path}")
                continue

            height, width = image.shape[:2]

            bbox = (0, 0, width, height)  # Fake bounding box for corner detection (the whole image)
            formated_image = {"bots": [{"img": image, "bbox": bbox}]}

            quantized_bots = quantize(
                formated_image, selected_colors, show=False, is_flipped=1, settings=quant_settings
            )  # Quantize with custom settings
            quantized_img = quantized_bots["bots"][0]["img"]

            corner_detection.set_bots(quantized_bots)
            detected_bots_with_data = corner_detection.corner_detection_main(area_threshold)

            bbox = detected_bots_with_data[0]["huey"]["bbox"]
            x, y, w, h = bbox
            cx = int(x + w / 2)
            cy = int(y + h / 2)

            total_frames += 1

            # Differs from main
            # Adds to score variable
            if detected_bots_with_data[0]["huey"]["orientation"] is not None:
                frames_with_orientation += 1
                current_angle_difference = angle_difference(
                    true_angle, detected_bots_with_data[0]["huey"]["orientation"]
                )  # Use squared difference ?
                total_theta += current_angle_difference
                total_score += math.pow(
                    current_angle_difference, 2
                )  # Score increases by angle difference
            else:
                total_score += math.pow(
                    no_orientation_score, 2
                )  # Score increases by arbitrary value

            if display_images:
                logger.info(f"Correct Angle: {angle_lookup.get(filename)}")
                logger.info(
                    f"Calculated Angle: {detected_bots_with_data[0]['huey']['orientation']}"
                )
                draw_manual_arrow(quantized_img, cx, cy, true_angle)
                if detected_bots_with_data[0]["huey"]["orientation"] is not None:
                    draw_orientation_arrow(quantized_img, detected_bots_with_data)

                    if true_angle:
                        logger.info(f"Angle difference: {current_angle_difference}")

                cv2.imshow("Image Viewer", quantized_img)
                logger.info(f"Showing: {filename} (quantized)")

                key = cv2.waitKey(0)  # Wait for key press
                if key == ord("n"):  # Press 'n' to move to next setting
                    logger.info("--------------------------------")
                    logger.info(f"Settings: {quant_settings}")
                    logger.info(
                        f"Frames with orientation: {frames_with_orientation} / {total_frames}"
                    )
                    logger.info(f"Average Theta: {total_theta / max(frames_with_orientation, 1)}")
                    logger.info(f"Score: {total_score / total_frames}")
                    logger.info("--------------------------------")
                    return total_score / total_frames
    if display_images:
        cv2.destroyAllWindows()

    return total_score / total_frames  # Return average score


if __name__ == "__main__":
    logger.info("PRESS 0 TO SWITCH IMAGES AND N TO ITERATE QUANTIZATION SETTINGS")

    orientation_scores = {}

    # for i in range(15, 25, 3):
    #     orientation_scores[i] = test_detect_corners(i, 0.1, 1.0, 1.0, area_threshold=15)

    for i in range(20, 4, -2):
        orientation_scores[i] = test_detect_corners(25, 0.1, 1.0, 1.0, area_threshold=i)

    logger.info(str(orientation_scores))
