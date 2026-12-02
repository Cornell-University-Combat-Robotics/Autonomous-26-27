"""Plays a test video through a YOLO segmentation model to check its masks by eye.

Standalone demo, not part of the match pipeline. Pick a key frame with '0' and click the
four arena corners; the warped video then plays with masks and boxes drawn. Press 'q' to
quit. The model and video paths are set at the top of main().
"""
import logging
import os
import sys

import cv2
from main_helpers import key_frame, make_new_homography
from ultralytics import YOLO
from warp_main import get_warp_maps, warp_map

logger = logging.getLogger(__name__)

# Add the project root to sys.path to allow imports
# This assumes segment.py is in the root directory 'Autonomous-25-26'
sys.path.append(os.path.dirname(os.path.abspath(__file__)))


def main() -> None:
    """Runs the segmentation demo: key frame, corner selection, then annotated playback.

    Logs why and returns early if the model file or video is missing, or if no frame is
    selected.
    """
    # --- Configuration ---
    # This script expects a YOLO segmentation model to be present at this path.
    model_name = "NanoSegHueyPrince"
    model_path = os.path.join("machine", "models", model_name, "640", model_name + ".mlpackage")
    # model_path = os.path.join(
        # "machine", "models", model_name, "640", model_name + ".pt")

    video_path = os.path.join(
        "main_files", "test_videos", "huey_vs_prince.mp4")

    # --- Model Loading ---
    if not os.path.exists(model_path):
        logger.warning(f"Error: Model file not found at {model_path}")
        logger.info(
            f"Please download a YOLO segmentation model (e.g., yolov8n-seg.pt) and place it in machine/models/ as {model_name}")
        return

    logger.info(f"Loading model from {model_path}...")
    model = YOLO(model_path, task='segment')
    logger.info("Model loaded.")

    # --- Video Input & Homography ---
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        logger.info(f"Error: Could not open video file {video_path}")
        return

    logger.info("\nPlease select a frame for homography by pressing '0'.")
    initial_frame = key_frame(cap, False, selection_scale=1.0)
    if initial_frame is None:
        logger.info("No frame selected. Exiting.")
        cap.release()
        cv2.destroyAllWindows()
        return

    logger.info("\nSelect the 4 arena corners for the homography matrix.")
    # make_new_homography returns the warped frame and the matrix
    _, homography_matrix = make_new_homography(
        initial_frame, selection_scale=1.0)

    if homography_matrix is None:
        logger.warning("Homography matrix generation failed. Exiting.")
        cap.release()
        cv2.destroyAllWindows()
        return

    # Get optimized warp maps and reset video
    map_x, map_y = get_warp_maps(homography_matrix)
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

    logger.info("\nStarting video playback with instance segmentation. Press 'q' to quit.")

    # --- Main Loop ---
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            logger.info("End of video.")
            break

        # 1. Warp the frame
        warped_frame = warp_map(frame, map_x, map_y)

        # 2. Run segmentation (verbose=False prevents console spam)
        results = model.predict(warped_frame, verbose=True, task='segment')

        # 3. Plot results on the frame (.plot() returns a BGR numpy array with masks and boxes drawn)
        annotated_frame = results[0].plot()

        # 4. Display the result
        cv2.imshow("Instance Segmentation", annotated_frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    # --- Cleanup ---
    cap.release()
    cv2.destroyAllWindows()
    logger.info("Playback finished.")


if __name__ == "__main__":
    main()
