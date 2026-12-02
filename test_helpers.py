"""CI copy of main_helpers.py, used by test.py for headless GitHub Actions runs.

Differs from main_helpers.py so it can run without a display: key_frame() takes the first frame
instead of waiting for a key press, first_run() doesn't open windows, and messages are printed
instead of logged. Copy changes from main_helpers.py over by hand.
"""

import logging
import math

import cv2
import numpy as np
import openvino as ov
import torch
from algorithm.ram import Ram
from color_quant.quantization import quantize_robot_colors
from corner_detection.color_picker import ColorPicker
from corner_detection.corner_detection import RobotCornerDetection
from machine.predict import YoloModel
from transmission.motors import Motor
from transmission.serial_conn import OurSerial
from warp_main import get_homography_mat, warp

logger = logging.getLogger(__name__)


def key_frame(stream: cv2.VideoCapture | None, camera_stream: bool) -> np.ndarray | None:
    """Reads the first frame of the stream and returns a copy of it.

    If the stream is None or the frame can't be read, prints the problem and returns None.

    Args:
        stream: Open video or camera to read from.
        camera_stream: Whether ``stream`` is a CameraStream. Unused.

    Returns:
        np.ndarray | None: Copy of the first BGR frame, or None if it couldn't be read.
    """
    captured_image = None

    if stream is None:
        print("Error opening camera stream\n")
        return captured_image

    # Read a single frame directly from the stream
    ret, frame = stream.read()

    if ret and frame is not None:
        captured_image = frame.copy()
    else:
        print("Failed to read frame\n")
    return captured_image


def read_prev_homography(
    captured_image: np.ndarray, file_path: str
) -> tuple[np.ndarray, np.ndarray]:
    """Loads a saved homography matrix and warps the captured frame with it.

    Args:
        captured_image: BGR frame from key_frame(), used for the first-run warp.
        file_path: Text file of 3 lines, each 3 floats separated by ", ", as written by
            get_homography_mat().

    Returns:
        tuple[np.ndarray, np.ndarray]: ``(warped_frame, homography_matrix)``: the 700x700
            warped BGR frame and the 3x3 float32 matrix.

    Raises:
        SystemExit: If the file is missing or isn't a 3x3 matrix (calls ``exit(1)``).
    """
    homography_matrix = []
    homography_matrix_file = file_path
    try:
        with open(homography_matrix_file) as file:
            for line in file:
                row = list(map(float, line.strip().split(", ")))
                homography_matrix.append(row)
        if len(homography_matrix) != 3 or len(homography_matrix[0]) != 3:
            raise ValueError("The file must represent a 3 x 3 matrix.")
        homography_matrix = np.array(
            homography_matrix, dtype=np.float32)
    except Exception as e:
        print(f"Error reading homography_matrix.txt: {e}" + "\n")
        exit(1)

    warped_frame = warp(captured_image, homography_matrix)
    return warped_frame, homography_matrix


def make_new_homography(
    captured_image: np.ndarray | None, selection_scale: float = 1.0
) -> tuple[np.ndarray, np.ndarray] | None:
    """Has the user click the four arena corners, then warps the captured frame with the result.

    Args:
        captured_image: BGR frame from key_frame(), or None if nothing was captured.
        selection_scale: Scale of the corner-clicking window. Clicks are mapped back to
            full-size coordinates.

    Returns:
        tuple[np.ndarray, np.ndarray] | None: ``(warped_frame, homography_matrix)``, or None
            if ``captured_image`` is None.
    """
    if captured_image is None:
        print("No image captured. Press '0' to capture image.")
        return

    homography_matrix = get_homography_mat(
        captured_image, display_scale=selection_scale)
    warped_frame = warp(captured_image, homography_matrix)

    return warped_frame, homography_matrix


def read_prev_colors(file_path: str) -> list[list[int]]:
    """Loads the three HSV colors saved by a previous run's color picker.

    Args:
        file_path: Text file of exactly 3 lines of "H, S, V" ints, as written by ColorPicker.

    Returns:
        list[list[int]]: Three [H, S, V] colors in [robot, front, back] order.

    Raises:
        SystemExit: If the file is missing, malformed, or doesn't have exactly 3 lines
            (calls ``exit(1)``).
    """
    selected_colors = []
    selected_colors_file = file_path
    try:
        with open(selected_colors_file) as file:
            for line in file:
                hsv = list(map(int, line.strip().split(", ")))
                selected_colors.append(hsv)
        if len(selected_colors) != 3:
            raise ValueError("The file must contain exactly 3 HSV values.")
    except Exception as e:
        print(f"Error reading selected_colors.txt: {e}" + "\n")
        exit(1)
    return selected_colors


def make_new_colors(output_file_path: str, warped_frame: np.ndarray) -> list[np.ndarray]:
    """Has the user pick the three colors, saves them to a file, and returns them.

    Args:
        output_file_path: Path to write, one "H, S, V" line per color.
        warped_frame: Warped BGR arena frame to pick colors from.

    Returns:
        list[np.ndarray]: Three [H, S, V] colors in [robot, front, back] order.
    """
    selected_colors = ColorPicker.pick_colors(warped_frame)
    with open(output_file_path, "w") as file:
        for color in selected_colors:
            file.write(f"{color[0]}, {color[1]}, {color[2]}\n")
    return selected_colors


def get_predictor(model_name: str, od_img_size: int, segment: bool = False) -> YoloModel:
    """Loads the object detection model in the fastest format this machine supports.

    Uses the first available of:
        1. NVIDIA GPU (CUDA): TensorRT.
        2. Apple silicon (MPS): CoreML.
        3. Intel GPU: OpenVINO.
        4. CPU that OpenVINO can use: OpenVINO.
        5. Otherwise: ONNX on CPU.

    Args:
        model_name: Model folder under machine/models/, e.g. "NanoSegAaron".
        od_img_size: Input size in pixels the model was exported at. Must be a multiple of 32.
        segment: Whether to load a segmentation model (masks) instead of a detection model.

    Returns:
        YoloModel: The loaded predictor.
    """
    if torch.cuda.is_available():
        print(f"Using {model_name} on CUDA for object detection.")
        predictor = YoloModel(model_name, "TensorRT",
                              od_img_size, device="cuda", segment=segment)

    elif torch.backends.mps.is_available():
        print(f"Using {model_name} with CoreML for object detection.")
        predictor = YoloModel(model_name, "CoreML", od_img_size, segment=segment)

    # CoreML is better for all Macs i'm pretty sure
    # elif torch.backends.mps.is_available():
    #     print(f"Using {model_name} on MPS for object detection.")
    #     predictor = YoloModel(model_name, "PT", od_img_size, device="mps")

    elif ov.Core().get_available_devices() and "GPU" in ov.Core().get_available_devices():
        print(f"Using {model_name} with OpenVINO on GPU for object detection.")
        predictor = YoloModel(model_name, "OpenVINO", od_img_size, device="intel:gpu", segment=segment)

    elif ov.Core().get_available_devices() and "CPU" in ov.Core().get_available_devices():
        print(f"Using {model_name} with OpenVINO on CPU for object detection.")
        predictor = YoloModel(model_name, "OpenVINO", od_img_size, device="cpu", segment=segment)

    else:
        print(f"Using {model_name} with ONNX on CPU for object detection.")
        predictor = YoloModel(model_name, "ONNX", od_img_size, device="cpu", segment=segment)
    return predictor


def get_motor_groups(
    jank_controller: bool,
    speed_motor_channel: int,
    turn_motor_channel: int,
    weapon_motor_channel: int,
) -> tuple[OurSerial, Motor, Motor]:
    """Opens the serial link to the Arduino at 115200 baud and creates the drive and weapon motors.

    Args:
        jank_controller: Whether we're using the deprecated backup controller, which starts
            the weapon motor at speed -1.
        speed_motor_channel: FlySky channel for forward/backward speed.
        turn_motor_channel: FlySky channel for turning.
        weapon_motor_channel: FlySky channel for the weapon.

    Returns:
        tuple[OurSerial, Motor, Motor]: ``(ser, motor_group, weapon_motor_group)``.
    """
    # 5.1: Defining Transmission Object if we're using a live video
    # Updated from 9600 to handle higher fps, push new arduino code 115200
    ser = OurSerial(baudrate=115200)
    motor_group = Motor(ser=ser, channel=speed_motor_channel,
                        channel2=turn_motor_channel)
    if jank_controller:
        weapon_motor_group = Motor(
            ser=ser, channel=weapon_motor_channel, speed=-1)
    else:
        weapon_motor_group = Motor(ser=ser, channel=weapon_motor_channel)
    return ser, motor_group, weapon_motor_group


def first_run(
    predictor: YoloModel,
    warped_frame: np.ndarray,
    show_frame: bool,
    corner_detection: RobotCornerDetection,
    selected_colors: list[list[int]],
    area_threshold: int,
) -> Ram:
    """Runs the whole pipeline once on the key frame and builds the algorithm from the result.

    Unlike main_helpers.first_run(), opens no windows.

    Args:
        predictor: Object detection model from get_predictor().
        warped_frame: Warped BGR key frame.
        show_frame: Passed to predictor.predict() as ``show``, which it currently ignores.
        corner_detection: Corner detection instance. This call sets its bots and initial
            color threshold.
        selected_colors: Three [H, S, V] colors in [robot, front, back] order.
        area_threshold: Minimum pixel area for a corner blob.

    Returns:
        Ram: Algorithm initialized with Huey's and the enemy's positions if both were found;
            otherwise a Ram with default positions.
    """
    # 6. Do an initial run of ML and Corner. Initialize Algo
    first_run_ml = predictor.predict(warped_frame, show=show_frame)
    first_run_ml = quantize(first_run_ml, selected_colors,
                            show=False, is_flipped=1)
    corner_detection.set_bots(first_run_ml)
    first_run_orientation, _confidence = corner_detection.corner_detection_main(area_threshold, threshold_set=False, previous_orientations=[])

    if first_run_orientation and first_run_orientation["huey"] and first_run_orientation["enemy"]:
        # Ensure single enemy
        # first_run_orientation["enemy"] = first_run_orientation["enemy"][0] # we just take the first enemy in the list
        algorithm = Ram(bots=first_run_orientation)
        first_move_dictionary = algorithm.ram_ram(first_run_orientation)

        num_housebots = len(first_run_ml["housebot"])
        num_bots = len(first_run_ml["bots"])
        print("Initial Object Detection: " + str(num_housebots) +
              " housebots, " + str(num_bots) + " bots detected")
        print("Initial Corner Detection Output: " + str(first_run_orientation))
        print("Initial Algorithm Output: " + str(first_move_dictionary))

        # display_angles(first_run_orientation, first_move_dictionary,
        #                warped_frame, True, centroids=corner_detection.centroids)
        # cv2.waitKey(0)
        # cv2.destroyAllWindows()
    else:
        algorithm = Ram()
        # cv2.imshow("", warped_frame)
        # cv2.waitKey(0)
        # cv2.destroyAllWindows()
        print("Warning: Initial detection of Huey and enemy robot failed." + "\n")

    return algorithm


def display_angles(
    detected_bots_with_data: dict | None,
    move_dictionary: dict[str, float] | None,
    image: np.ndarray,
    initial_run: bool = False,
    is_recovering: bool = False,
    is_backing: bool = False,
    against_wall: str = "",
    moving_forward: int = -1,
    is_flipped: int = 1,
    weapon_on: bool = False,
    centroids: np.ndarray | list | None = None,
    is_confident: int = 0,
    show: bool = True,
) -> np.ndarray:
    """Draws Huey's orientation, the algorithm's desired heading, and status labels on the frame.

    Same as main_helpers.display_angles() without the weapon speed label. Draws on ``image``
    in place.

    Args:
        detected_bots_with_data: corner_detection_main() output. Uses Huey's "center",
            "bbox", and "orientation".
        move_dictionary: ram_ram() output. Uses "turn".
        image: Warped BGR frame to draw on.
        initial_run: Whether this is called from first_run(). Only changes the window title.
        is_recovering: Ram.is_recovering.
        is_backing: Ram.is_backing, whether Huey is escaping a wall.
        against_wall: Ram.against_wall, "LEFT" or "RIGHT".
        moving_forward: Ram.moving_forward. Positive shows FORWARD, otherwise BACKWARD.
        is_flipped: -1 if Huey is upside down, 1 if right side up.
        weapon_on: Whether the weapon is on this frame.
        centroids: RobotCornerDetection.centroids, [front_points, back_points] in Huey-crop
            pixels. None draws none.
        is_confident: Corner detection confidence. 1 shows CORNER CONFIDENT.
        show: Whether to show the image in a window.

    Returns:
        np.ndarray: ``image``, with the overlays drawn.
    """
    if centroids is None:
        centroids = []
    if is_recovering:
        cv2.putText(image, "RECOVERING", (550, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.67, (0, 0, 255), 2)
    if is_flipped == -1:
        cv2.putText(image, "FLIPPED", (550, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.67, (0, 255, 0), 2)
    if is_confident == 1:
        cv2.putText(image, "CORNER CONFIDENT", (25, image.shape[0] - 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.67, (255, 19, 240), 2)

    if is_backing:
        if moving_forward > 0:
            cv2.putText(image, "FORWARD: " + against_wall, (450, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.67, (67, 150, 255), 2)
        else:
            cv2.putText(image, "BACKWARD: " + against_wall, (450, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.67, (150, 67, 255), 2)

    if weapon_on:
        cv2.putText(image, "WEAPON ON", (image.shape[1] - 150, image.shape[0] - 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.67, (0, 255, 0), 2)
    else:
        cv2.putText(image, "WEAPON OFF", (image.shape[1] - 150, image.shape[0] - 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.67, (0, 0, 255), 2)

    # BLUE line: Huey's Current Orientation according to Corner Detection

    if detected_bots_with_data and detected_bots_with_data["huey"]:
        start_x = int(detected_bots_with_data["huey"]["center"][0])
        start_y = int(detected_bots_with_data["huey"]["center"][1])

        cv2.putText(image, "HUEY", (start_x, start_y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)

        # Huey's corner points
        x_shift = int(detected_bots_with_data["huey"]['bbox'][0][0])
        y_shift = int(detected_bots_with_data["huey"]['bbox'][0][1])

        for i in range(len(centroids)):
            color = (255, 255, 0) if i == 0 else (0, 255, 255)
            for p in centroids[i]:
                cv2.circle(
                    image, (p[0] + x_shift, p[1] + y_shift), 8, color, -1)

        if detected_bots_with_data["huey"]["orientation"] is not None:
            orientation_degrees = detected_bots_with_data["huey"]["orientation"]

            # Components of current front arrow
            rad = math.radians(orientation_degrees)
            dx = math.cos(rad)
            dy = -1 * math.sin(rad)

            # Huey's center

            end_point = (int(start_x + 300 * dx), int(start_y + 300 * dy))
            cv2.arrowedLine(image, (start_x, start_y), end_point, (255, 0, 0), 2)

            # # Huey's corner points
            # x_shift = int(detected_bots_with_data["huey"]['bbox'][0][0])
            # y_shift = int(detected_bots_with_data["huey"]['bbox'][0][1])

            # for i in range(len(centroids)):
            #     color = (255, 255, 0) if i == 0 else (0, 255, 255)
            #     for p in centroids[i]:
            #         cv2.circle(image, (p[0] + x_shift, p[1] + y_shift), 8, color, -1)

            # RED line: Huey's Desired Orientation according to Algorithm
            if move_dictionary and (move_dictionary["turn"]):
                turn = move_dictionary["turn"]  # angle in degrees / 180
                new_orientation_degrees = orientation_degrees + (turn * 180)

                # Components of predicted turn
                new_rad = math.radians(new_orientation_degrees)
                dx = math.cos(new_rad)
                dy = -1 * math.sin(new_rad)

                end_point = (int(start_x + 300 * dx), int(start_y + 300 * dy))
                cv2.arrowedLine(image, (start_x, start_y),
                                end_point, (0, 0, 255), 2)

    if show:
        if initial_run:
            cv2.imshow(
                "Initial Run: Battle with Predictions. Press '0' to continue", image)
        else:
            cv2.imshow("Battle with Predictions", image)

    return image

    # cv2.waitKey(1)


def initialize_quantization() -> None:
    """Runs OpenCV's BGR->Lab and BGR->HSV conversions once on a dummy image.

    This pays their one-time setup cost before the match instead of on the first frame.
    """
    dummy = np.zeros((8, 8, 3), dtype=np.uint8)
    _ = cv2.cvtColor(dummy, cv2.COLOR_BGR2LAB)
    _ = cv2.cvtColor(dummy, cv2.COLOR_BGR2HSV)

def quantize(
    detected_bots: dict[str, list[dict]],
    selected_colors: list[list[int]],
    show: bool,
    is_flipped: int = 1,
    settings: dict | None = None,
) -> dict[str, list[dict]]:
    """Snaps each bot crop's colors to the selected colors so corner detection sees clean blobs.

    Pixels within the Lab distance threshold of a selected color become that color;
    everything else becomes black. Housebot crops are left alone.

    Threshold:
        - No settings: 18 right side up, 22 flipped.
        - With settings: ``settings["threshold"]``, times 1.1 if flipped.

    Args:
        detected_bots: predictor.predict() output. Each ``["bots"][i]["img"]`` is replaced
            in place.
        selected_colors: Three [H, S, V] colors in [robot, front, back] order.
        show: Whether quantize_robot_colors() shows each quantized crop in a window.
        is_flipped: -1 if Huey is upside down, 1 if right side up.
        settings: One entry from quant_settings.json, with "threshold" and
            "quantization_weights" ([L, a, b]). None uses the defaults above.

    Returns:
        dict[str, list[dict]]: ``detected_bots`` (the same dict), with quantized crops.
    """
    print(f"is_flipped: {is_flipped}")

    # Settings if no custom settings are input:
    custom_weights = None
    threshold = 18 if is_flipped == 1 else 22

    # Settings if we DO have custom settings
    if settings:
        threshold = settings['threshold']

        if(is_flipped == -1):
            threshold *= 1.1 #If we are flipped, increase threshold by 10% of current threshold

        custom_weights = settings['quantization_weights']

    colors_hsv_1x = np.array(selected_colors).reshape(1, -1, 3)

    # OpenCV expects uint8 or float32, not int32
    if colors_hsv_1x.dtype != np.uint8:
        colors_hsv_1x = np.clip(colors_hsv_1x, 0, 255).astype(np.uint8)

    bgr_colors_1x = cv2.cvtColor(colors_hsv_1x, cv2.COLOR_HSV2BGR)

    bgr_colors = bgr_colors_1x.reshape(-1, 3)  # (N_colors, 3)
    for bot in detected_bots["bots"]:
        bot["img"] = quantize_robot_colors(bot["img"], bgr_colors, thresh_lab=threshold,keep_background=False, show=show, custom_weights=custom_weights)

    return detected_bots

def draw_yaw_text(
    image: np.ndarray, yaw_value: float | None, unflipped: float, valid: bool = True
) -> None:
    """Draws the yaw value in degrees onto the OpenCV image window.

    Args:
        image: Frame to draw on, in place.
        yaw_value: IMU yaw in degrees. Draws nothing if None.
        unflipped: Shown as "Unflipped: ... deg".
        valid: Whether the IMU reading is trusted. Shown as "Valid sensor".
    """
    print(f"unflipped: {unflipped}")
    if yaw_value is None:
        return

    cv2.putText(
        image,
        f"Yaw: {yaw_value:.2f} deg, Unflipped: {unflipped:.2f} deg, Valid sensor: {valid}",
        (20, 40),                      # top-left
        cv2.FONT_HERSHEY_SIMPLEX,
        1.2,
        (0, 255, 255),                 # yellow
        3
    )


def draw_hud(
    image: np.ndarray | None,
    fps10: float | None = None,
    move_dictionary: dict[str, float] | None = None,
    iteration: int | None = None,
    playback_speed: float | None = None,
) -> np.ndarray | None:
    """Draw a heads-up display (HUD) showing real-time metrics on the image.

    Args:
        image: The image to draw the HUD on
        fps10: Rolling average FPS (10-frame average)
        move_dictionary: Dictionary containing 'speed' and 'turn' values
        iteration: Current frame iteration number
        playback_speed: Current playback speed multiplier (0.05 to 1.0)

    Returns:
        The image with HUD information drawn on it
    """
    if image is None:
        return image

    # HUD display configuration
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.6
    thickness = 2
    text_color = (0, 255, 0)  # Green color in BGR
    x_offset = 10
    y_offset = 30
    line_height = 28

    # Calculate number of lines to display
    num_lines = 0
    if fps10 is not None:
        num_lines += 1
    if move_dictionary is not None:
        num_lines += 2
    if iteration is not None:
        num_lines += 1



    # num_lines = 4
    if playback_speed is not None:
        num_lines += 1

    # Create semi-transparent background for HUD
    hud_height = 10 + (num_lines * line_height)

    # Optimization: Only process the ROI (Region of Interest) instead of the full image
    h, w = image.shape[:2]
    y2 = min(hud_height, h)
    x2 = min(350, w)

    if y2 > 5 and x2 > 5:
        roi = image[5:y2, 5:x2]
        # Create a black image for the background (bg_color is 0,0,0)
        # 0.3 * BG(0) + 0.7 * ROI = 0.7 * ROI
        black = np.zeros_like(roi)
        cv2.addWeighted(roi, 0.7, black, 0.3, 0, roi)

    line_num = 0

    # Display FPS
    if fps10 is not None:
        fps_text = f"FPS: {fps10:.1f}"
        cv2.putText(image, fps_text, (x_offset, y_offset + line_num *
                    line_height), font, font_scale, text_color, thickness)
        line_num += 1

    # Helper to draw bar
    def draw_bar_graphic(val: float, x_start: int, y_baseline: int) -> int:
        """Draws a bar centered on 0 showing a value from -1 to 1.

        Args:
            val: Value to show, clamped to [-1, 1]. Positive fills green to the right,
                negative fills red to the left.
            x_start: Left edge of the bar in pixels.
            y_baseline: Text baseline of the HUD line the bar sits on.

        Returns:
            int: x position just right of the bar, where the value text goes.
        """
        bar_width = 120
        bar_height = 14
        bar_y = y_baseline - bar_height + 3  # Shift up slightly from baseline

        # Background
        cv2.rectangle(image, (x_start, bar_y), (x_start + bar_width, bar_y + bar_height), (50, 50, 50), -1)
        cv2.rectangle(image, (x_start, bar_y), (x_start + bar_width, bar_y + bar_height), (150, 150, 150), 1)

        # Center line
        center_x = x_start + bar_width // 2
        cv2.line(image, (center_x, bar_y), (center_x, bar_y + bar_height), (200, 200, 200), 1)

        # Value bar
        max_val = 1.0
        val_clamped = max(min(val, max_val), -max_val)
        length = int((val_clamped / max_val) * (bar_width / 2))

        if length > 0:
            cv2.rectangle(image, (center_x, bar_y + 1), (center_x + length, bar_y + bar_height - 1), (0, 255, 0), -1)
        elif length < 0:
            # length is negative here, so center_x + length is to the left
            cv2.rectangle(image, (center_x + length, bar_y + 1), (center_x, bar_y + bar_height - 1), (0, 0, 255), -1)

        return x_start + bar_width + 10  # Return x position for next element

    # Display Speed
    if move_dictionary is not None and "speed" in move_dictionary:
        val = move_dictionary['speed']
        label = "Speed: "
        cv2.putText(image, label, (x_offset, y_offset + line_num * line_height), font, font_scale, text_color, thickness)

        next_x = draw_bar_graphic(val, x_offset + 90, y_offset + line_num * line_height)
        cv2.putText(image, f"{val:.2f}", (next_x, y_offset + line_num * line_height), font, font_scale, text_color, thickness)
        line_num += 1

    # Display Turn
    if move_dictionary is not None and "turn" in move_dictionary:
        val = move_dictionary['turn']
        label = "Turn: "
        cv2.putText(image, label, (x_offset, y_offset + line_num * line_height), font, font_scale, text_color, thickness)

        next_x = draw_bar_graphic(val, x_offset + 90, y_offset + line_num * line_height)
        cv2.putText(image, f"{val:.2f}", (next_x, y_offset + line_num * line_height), font, font_scale, text_color, thickness)
        line_num += 1

    # Display Iteration (frame number)
    if iteration is not None:
        iter_text = f"Frame: {iteration}"
        cv2.putText(image, iter_text, (x_offset, y_offset + line_num *
                    line_height), font, font_scale, text_color, thickness)
        line_num += 1

    # Display Playback Speed
    if playback_speed is not None:
        speed_mult_text = f"Speed: {playback_speed:.2f}x"
        cv2.putText(image, speed_mult_text, (x_offset, y_offset +
                    line_num * line_height), font, font_scale, text_color, thickness)

    return image
