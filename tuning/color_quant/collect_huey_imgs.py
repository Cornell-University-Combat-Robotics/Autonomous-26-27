"""Saves unquantized crops of Huey from a test video, for labeling and quantization tuning.

Runs object detection and corner detection on each frame to find Huey, and saves Huey's crop
from the warped frame every COLLECTION_FREQ frames.
"""

# INCREDIBLY IMPORTANT: run this from the repo root (python tuning/color_quant/collect_huey_imgs.py).
# The model and video paths are relative to the working directory, so predict breaks otherwise.

import logging
import os
import sys
import threading
import time
from pathlib import Path

import cv2

# Repo root (two folders up from tuning/color_quant/), so the root modules below import.
sys.path.append(str(Path(__file__).resolve().parents[2]))

from corner_detection.corner_detection import RobotCornerDetection
from main_helpers import (
    get_predictor,
    initialize_quantization,
    key_frame,
    make_new_colors,
    make_new_homography,
    quantize,
)
from warp_main import get_warp_maps, warp_map

logger = logging.getLogger(__name__)

folder = os.getcwd() + "/main_files"

CAMERA_STREAM = False               # Keep false when running on video
DISPLAY_SCALE = 1.0                 # Display frame smaller for selection with 1080p video, 1.0 default
OD_IMG_SIZE = 320                   # Image size for object detection model, lower number -> faster, slightly worse accuracy.
MODEL_NAME = "Nano320Temp"          # Model trained with Huey images from matches, trained at 320 image size
COLLECTION_FREQ = 10                # Collect image every x frames
VIDEO_NAME = "huey_hell.mp4"        # Name of video being used in main files

# time_string = datetime.now().strftime("%H:%M:%S")
time_string = str(int(time.time()))

camera_number = folder + "/test_videos/" + VIDEO_NAME
save_folder = os.path.join("testing", "testing_data", VIDEO_NAME + time_string)
os.makedirs(save_folder)

def main() -> None:
    """Picks the warp and colors on a key frame, then saves Huey's crop every COLLECTION_FREQ frames."""
    predictor = get_predictor(MODEL_NAME, OD_IMG_SIZE)

    cap = cv2.VideoCapture(camera_number)
    captured_image = key_frame(
        cap, CAMERA_STREAM, selection_scale=DISPLAY_SCALE)

    stop_event = threading.Event()

    warped_frame, homography_matrix = make_new_homography(
        captured_image, selection_scale=DISPLAY_SCALE)
    selected_colors = make_new_colors(
        folder + "/selected_colors.txt", warped_frame)

    initialize_quantization()

    frame_number = 0
    while not stop_event.is_set():
        map_x, map_y = get_warp_maps(homography_matrix)
        # initialize_quantization()
        ret, frame = cap.read()

        if not ret:
            logger.warning("Failed to capture image" + "\n")
            break

        warped_frame = warp_map(frame, map_x, map_y)

        detected_bots = predictor.predict(warped_frame)
        detected_bots = quantize(detected_bots, selected_colors, show=False, is_flipped=False)

        corner_detection = RobotCornerDetection(selected_colors, False, False)
        corner_detection.set_bots(detected_bots)

        detected_bots_with_data = corner_detection.corner_detection_main()
        logger.debug(detected_bots_with_data)

        # Differs from main
        # Here we collect an unquantized image of Huey using the bounding box we get from corner_detection_main()
        huey_bbox=detected_bots_with_data['huey']['bbox']
        x1, y1 = int(huey_bbox[0][0]), int(huey_bbox[0][1])
        x2, y2 = int(huey_bbox[1][0]), int(huey_bbox[1][1])
        cropped = warped_frame[y1:y2, x1:x2]

        if frame_number % COLLECTION_FREQ == 0:
            file_save_path = os.path.join(save_folder, f"{frame_number}.png")
            cv2.imwrite(file_save_path, cropped)
            logger.debug(f"Saved crop: x1={x1}, y1={y1}, x2={x2}, y2={y2}, shape={cropped.shape}")
        frame_number += 1

if __name__ == "__main__":
    main()
