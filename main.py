"""Main entry point for Huey's autonomous control loop.

Choose the run mode and settings in the GLOBAL SETTINGS block below, then run this file. Each
frame goes through: read frame -> warp -> object detection -> color quantization -> corner
detection -> algorithm -> motor transmission. Processing runs on a background thread. The main
thread shows the newest frames and handles key presses.
"""

import contextlib
import json
import logging
import os
import threading
import time
from collections import deque
from time import perf_counter as ptime

import cv2
import numpy as np
import pandas as pd
from camera_stream import CameraStream
from corner_detection.color_picker import ColorPicker
from corner_detection.corner_detection import RobotCornerDetection
from main_helpers import (
    display_angles,
    draw_hud,
    draw_yaw_text,
    first_run,
    get_motor_groups,
    get_predictor,
    initialize_quantization,
    key_frame,
    make_new_homography,
    quantize,
    read_prev_colors,
    read_prev_homography,
)
from runtimesheet.runtimesheet import RuntimeSheet
from sensors.imu_class import IMUReadError, IMUSensor
from warp_main import get_warp_maps, warp_map

logger = logging.getLogger(__name__)

# ------------------------------ GLOBAL SETTINGS ------------------------------
# Keep one option active per setting. Commented lines directly below are common alternatives.

# Run mode (uncomment exactly one)
# MODE = "comp"
# MODE = "live"
MODE = "video"
# MODE = "custom"

# Core behavior

SEGMENT = True  # Set to True to use segmentation model instead of detection model
WARP_AND_COLOR_PICKING = True
DISPLAY_SCALE = 0.5  # 1.0 for full-size display, 0.5 for easier 1080p selection
CAN_RECOVER = True
BLACKOUT = (
    True and not SEGMENT
)  # Segmentation models "blackout" by default, so always keep false with segmentation.
COLOR_QUANTIZATION = True  # Should almost always stay True
CAMERA_STREAM = False  # Frame capture thread (must be False for videos)
IMU_ENABLED = False  # Set to True to enable IMU integration (if hardware is available)
USE_TRACKING = True  # Use tracking-based predictor instead of running detection on every frame (requires more resources)
DETECTION_CONFIDENCE = 0.25  # Ultralytics default is 0.25; Try lower values

# Logging / debug outputs
SHEET_RUNTIME = True
rs = RuntimeSheet(use=SHEET_RUNTIME)

# Display toggles
SHOW_FRAME = True
DISPLAY_ANGLES = True  # Only applies when SHOW_FRAME is True
SHOW_HUD = True
SHOW_QUANTIZED_HUEY = True

# Hardware / controls
JANK_CONTROLLER = False  # Deprecated backup controller path
IS_TRANSMITTING = True
WEAPON_ON = False

# Frame timing
IS_ORIGINAL_FPS = True
FRAME_RATE = 120
# FRAME_RATE = 60  # Common for video testing

# Model selection
# MODEL_NAME = "SmallComp"       # Best accuracy if compute allows
# MODEL_NAME = "NanoSizeVariant" # Faster, slightly lower accuracy
# MODEL_NAME = "Nano320Temp"       # Trained with match images at 320 size
MODEL_NAME = "NanoSegAaron"  # Trained with match images at 320 size, segmentation model
OD_IMG_SIZE = 640  # Must be multiple of 32, avoid below 320

if MODE == "comp" or MODE == "live":
    IS_TRANSMITTING = True  # True to send transmissions to live Huey via Arduino
    IS_ORIGINAL_FPS = True  # Process every captured frame, False -> cap at FRAME_RATE, only TRUE for Live
    FRAME_RATE = 120  # Used in recovery/algo
    CAMERA_STREAM = (
        True  # True to run frame capture in a seperate thread, always false for videos
    )

    WEAPON_ON = MODE == "comp"  # On for comp, off for live

elif MODE == "video":
    IS_TRANSMITTING = False  # True to send transmissions to live Huey via Arduino
    WEAPON_ON = False
    IS_ORIGINAL_FPS = False  # Process every captured frame, False -> cap at FRAME_RATE, only TRUE for Live
    FRAME_RATE = 30  # Manually set frame rate for videos
    CAMERA_STREAM = (
        False  # True to run frame capture in a seperate thread, always false for videos
    )

elif MODE == "custom":
    # Custom mode allows you to specify all settings manually
    pass

else:
    raise ValueError(
        f"Invalid MODE '{MODE}'. Expected 'comp', 'live', 'video', or 'custom'."
    )

# ------------------------------ CAMERA / VIDEO INPUT ------------------------------

folder = os.getcwd() + "/main_files"
# Video options (uncomment one for MODE = "video")
# camera_number = folder + "/test_videos/crude_rot_huey.mp4"
camera_number = folder + "/test_videos/huey_vs_prince.mp4"
# camera_number = folder + "/test_videos/shorty_vs_prince.mp4"
# camera_number = folder + "/test_videos/blink224_huey.mp4"
# camera_number = folder + "/test_videos/huey_hell.mp4"
# camera_number = folder + "/test_videos/huey_in_n_out.mp4"
# camera_number = folder + "/test_videos/cicero_corners_bzone.mov"
# camera_number = folder + "/test_videos/orbital_huey.mp4"
# camera_number = folder + "/test_videos/diagona_huey.mp4"
# camera_number = folder + "/test_videos/huey_backs.mp4"

# Webcam index (used for MODE = "live" or MODE = "comp")
# camera_number = 0
# camera_number = 1

# Set to webcam if capturing frames in main loop.
camera_type = "Video"
# camera_type = "Webcam"

# ------------------------------ QUANTIZATION SETTINGS ------------------------------

quant_settings_file = "quant_settings.json"
with open(quant_settings_file) as f:
    all_settings = json.load(f)

# Quantization Settings
# quantization_settings = None
# quantization_settings = all_settings["Blue Comp"]
quantization_settings = all_settings["Green Comp"]

DEFAULT_AREA_THRESHOLD = 15
area_threshold = DEFAULT_AREA_THRESHOLD
if quantization_settings and "area_theshold" in quantization_settings:
    area_threshold = quantization_settings["area_theshold"]

# ------------------------------ BEFORE THE MATCH ------------------------------

if IS_TRANSMITTING:
    speed_motor_channel = 1
    turn_motor_channel = 3
    weapon_motor_channel = 4

# Threading globals
frame_buffer = deque(maxlen=1)
stop_event = threading.Event()
shared_state_lock = threading.Lock()
# Shared state for controls passed from UI thread to Perception thread
shared_state = {
    "key": None,
    "flipped": None,
    "paused": False,
    "skip_frame": False,
    "weapon_on": WEAPON_ON,
    "weapon_high_speed": True,
}

prev_sensor_val = 0
curr_sensor_val = 0
total_sensor_val = 0
cali_yaw = 0


def main() -> None:
    """Set up the pipeline, then run a match until the video ends or 'q' is pressed.

    Setup:
        1. Open the camera or video and let the user pick a starting frame
           (press '0').
        2. If WARP_AND_COLOR_PICKING is True, pick new arena corners and bot
           colors. Otherwise, load the saved ones from main_files/.
        3. Build the warp maps, load the detection model, and set up the IMU,
           corner detection, and motors as enabled.
        4. Run one frame through the whole pipeline to create the Ram algorithm.

    During the match, perception_pipeline() runs on a background thread and puts
    the newest display images in frame_buffer. The main thread shows them and
    handles keys:
        q: Quit.
        f: Toggle the manual flipped state.
        p: Pause or resume.
        w: Toggle the weapon.
        s: Switch weapon speed between high (0.75) and low (0.15).
        Any other key: Step one frame while paused.
    Every key is also passed to the algorithm.

    KeyboardInterrupt and other exceptions are logged, not re-raised. Cleanup
    always runs: color percentages are saved to color_output.csv, the motors are
    stopped, the camera is released, and the runtime sheet is saved as itertimes.
    """
    stream = None
    try:
        # 1. Start the capturing frame from the camera or pre-recorded video
        # 2. Capture initial frame by pressing '0'
        if CAMERA_STREAM:
            stream = CameraStream(camera_number).start()
            captured_image = key_frame(
                stream, CAMERA_STREAM, selection_scale=DISPLAY_SCALE
            )
        else:
            cap = cv2.VideoCapture(camera_number)

            if camera_type == "Webcam":
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
                cap.set(cv2.CAP_PROP_FPS, 60)
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

            captured_image = key_frame(
                cap, CAMERA_STREAM, selection_scale=DISPLAY_SCALE
            )

        # 3. Use the initial frame to get a new Homography Matrix and new colors
        if WARP_AND_COLOR_PICKING:
            warped_frame, homography_matrix = make_new_homography(
                captured_image, selection_scale=DISPLAY_SCALE
            )
            selected_colors = ColorPicker.make_new_colors(
                folder + "/selected_colors.txt", warped_frame
            )
        # 3. Or use the previously saved Homography Matrix and colors from the txt file
        else:
            warped_frame, homography_matrix = read_prev_homography(
                captured_image, folder + "/homography_matrix.txt"
            )
            selected_colors = read_prev_colors(folder + "/selected_colors.txt")

        # Build warp maps from homography matrix for faster warping in the main loop
        map_x, map_y = get_warp_maps(homography_matrix)

        # Initialize color quantization cv2
        initialize_quantization()

        # Get predictor, if anything goes wrong here, call Aaron #TODO: Document better
        predictor = get_predictor(MODEL_NAME, OD_IMG_SIZE, segment=SEGMENT)

        if IMU_ENABLED:
            imu_sensor = IMUSensor()
            # cali_yaw = 0

        # Initialize corner detection
        corner_detection = RobotCornerDetection(
            selected_colors,
            False,
            False,
            blackout=BLACKOUT,
            thresh=0.4,
            frame_rate=FRAME_RATE,
        )

        # Initialize transmission TODO: Figure out whether we need weapon_motor_group and JANK_CONTROLLER
        if IS_TRANSMITTING:
            ser, motor_group, weapon_motor_group = get_motor_groups(
                False, speed_motor_channel, turn_motor_channel, weapon_motor_channel
            )
            # if WEAPON_ON:
            #     weapon_motor_group.move(1)

        cv2.destroyAllWindows()

        # # Initialize algorithm
        # if WARP_AND_COLOR_PICKING:
        #     algorithm = first_run(predictor, warped_frame,
        #                           SHOW_FRAME, corner_detection, selected_colors)
        # else:
        #     algorithm = Ram()

        algorithm = first_run(
            predictor,
            warped_frame,
            SHOW_FRAME,
            corner_detection,
            selected_colors,
            area_threshold,
        )

        ### TODO: call dynamic threshold here

        # ----------------------------------------------------------------------
        # 8. Match begins
        if CAMERA_STREAM:
            if not stream.isOpened():
                logger.warning("Error opening video file" + "\n")
        else:
            if not cap.isOpened():
                logger.warning("Error opening video file" + "\n")

        # ----------------------------------------------------------------------
        # Define the Perception Pipeline (Runs in Background Thread)
        # This is all of our processing code minus the display of the images.
        # Any image displays should modify the frame that is returned at the end of the loop.
        def perception_pipeline() -> None:
            """Process frames until stop_event is set, the source closes, or a frame read fails.

            Runs on a background thread. Each frame is warped, run through object
            detection, color quantization, and corner detection, and passed to the
            algorithm. The motor commands are sent if IS_TRANSMITTING is True. The
            display images go into frame_buffer for the main thread to show. Pause,
            flip, and weapon state are read from shared_state under
            shared_state_lock. Unless IS_ORIGINAL_FPS is True, frames are capped at
            FRAME_RATE. Each stage's runtime is logged to the runtime sheet.

            Updates the IMU globals (prev_sensor_val, curr_sensor_val,
            total_sensor_val, cali_yaw) when IMU_ENABLED is True.
            """
            global prev_sensor_val, curr_sensor_val, total_sensor_val, cali_yaw

            prev = ptime()
            last_frame = 0
            iteration = 0
            start_time = ptime()

            while not stop_event.is_set():
                # Check if source is still open
                if CAMERA_STREAM and (not stream.isOpened() or stream.stopped):
                    break
                if not CAMERA_STREAM and not cap.isOpened():
                    break

                # Handle pause state with synchronized reads/writes.
                with shared_state_lock:
                    is_paused = shared_state["paused"]
                    should_skip_one = shared_state["skip_frame"]
                    if is_paused and should_skip_one:
                        shared_state["skip_frame"] = False
                if is_paused and not should_skip_one:
                    time.sleep(0.01)
                    continue

                time_elapsed = ptime() - prev

                rs.start_iter()
                # TODO: Fix frame rate logic
                if (IS_ORIGINAL_FPS or time_elapsed > 1.0 / FRAME_RATE) and (
                    not CAMERA_STREAM or stream.frameCount() > last_frame
                ):
                    prev = ptime()
                    iteration += 1

                    # Logs average of last 10 FPS
                    if SHEET_RUNTIME:
                        if iteration > 11:
                            fps10 = 1.0 / (
                                (prev - rs.get_row(-10)["Start Time"]) / 10.0
                            )
                        else:
                            fps10 = 1.0 / ((prev - start_time) / iteration)
                        rs.log("FPS10", fps10)
                    else:
                        fps10 = None

                    # Grabs frame from camera thread if using camera stream, otherwise reads from video
                    with rs.log_timing("Frame Read"):
                        if CAMERA_STREAM:
                            ret, frame = stream.read()
                            last_frame = stream.frameCount()
                        else:
                            ret, frame = cap.read()

                        if not ret:
                            logger.warning("Failed to capture image" + "\n")
                            break

                    # Get inputs from Shared State
                    with shared_state_lock:
                        key = shared_state["key"]
                        manual_is_flipped = -1 if shared_state["flipped"] else 1
                        weapon_on_this_frame = shared_state["weapon_on"]
                        weapon_high_speed = shared_state[
                            "weapon_high_speed"
                        ]  # ← add this line
                        shared_state["key"] = None

                    if IMU_ENABLED:
                        is_flipped = manual_is_flipped
                        try:
                            is_flipped = imu_sensor.get_upside_down_continuous()
                            with shared_state_lock:
                                shared_state["flipped"] = is_flipped == -1
                        except IMUReadError as ex:
                            logger.warning(
                                f"🟥 Error reading IMU flip state, using manual flip: {ex}"
                            )
                        except KeyError as ex:
                            logger.warning(
                                f"🟥 Error reading IMU flip state, using manual flip: {ex}"
                            )
                        except Exception as ex:
                            logger.warning(
                                f"🟥 Error reading IMU flip state, using manual flip: {ex}"
                            )
                    else:
                        is_flipped = manual_is_flipped

                    # Warp image to homography matrix using maps
                    with rs.log_timing("Warp"):
                        warped_frame = warp_map(frame, map_x, map_y)

                    if IMU_ENABLED:
                        try:
                            cali_yaw = imu_sensor.get_yaw_uncali()
                            curr_sensor_val = cali_yaw
                            logger.info(f"Total sensor value: {total_sensor_val}")
                            if prev_sensor_val == curr_sensor_val:
                                total_sensor_val += 1
                            else:
                                total_sensor_val = 0

                            prev_sensor_val = curr_sensor_val

                        except IMUReadError:
                            # logger.warning(f"🟥 Error: {ex}") xd rawr
                            pass
                        except KeyError:
                            # logger.warning(f"🟥 Error: {ex}")
                            pass
                        except KeyboardInterrupt as e:
                            raise (e)
                        except Exception as e:
                            logger.warning(f"error from imu: {e}")
                            pass

                    # 11. Run the Warped Image through Object Detection
                    # Internal timings (Preprocess, Inference, etc.) are handled inside predict()
                    with rs.log_timing("Object Detection"):
                        detected_bots = predictor.predict(
                            warped_frame,
                            confidence_threshold=DETECTION_CONFIDENCE,
                            track=USE_TRACKING,
                        )

                    # 11.5 Quantize Colors
                    with rs.log_timing("Color Quantization"):
                        detected_bots = quantize(
                            detected_bots,
                            selected_colors,
                            show=False,
                            is_flipped=is_flipped,
                            settings=quantization_settings,
                        )

                    # 12. Run Object Detection's results through Corner Detection
                    with rs.log_timing("Corner Detection"):
                        corner_detection.set_bots(detected_bots)
                        # logger.info("called corner main")
                        detected_bots_with_data, confidence = (
                            corner_detection.corner_detection_main(
                                area_threshold,
                                algorithm.huey_previous_orientations,
                                is_flipped=is_flipped,
                                tolerance=15,
                            )
                        )

                    # Prepare Quantized Huey Image (for display buffer)
                    huey_display_img = None
                    with rs.log_timing("Display Quantized Huey"):
                        if SHOW_QUANTIZED_HUEY and len(detected_bots["bots"]) > 0:
                            try:
                                if (
                                    detected_bots_with_data
                                    and detected_bots_with_data.get("huey")
                                    and detected_bots_with_data["huey"].get("bbox")
                                    is not None
                                ):
                                    huey_bbox = detected_bots_with_data["huey"]["bbox"]
                                    # Find which bot index has this bbox
                                    for _i, bot in enumerate(detected_bots["bots"]):
                                        if bot.get(
                                            "bbox"
                                        ) is not None and np.array_equal(
                                            bot["bbox"], huey_bbox
                                        ):
                                            if bot.get("img") is not None:
                                                huey_display_img = bot["img"]
                                            break
                            except Exception:
                                pass

                    if IMU_ENABLED:
                        try:
                            # logger.info("detected bots with data: ", detected_bots_with_data)

                            # if detected_bots_with_data.get("huey") is not None and detected_bots_with_data.get("huey") != {}:
                            # logger.info(q)
                            if (
                                total_sensor_val <= 400
                                and detected_bots_with_data
                                and detected_bots_with_data.get("huey")
                            ):
                                logger.info(
                                    f"DETECTED BOTS WITH DATA {detected_bots_with_data.get('huey')}"
                                )
                                if (
                                    detected_bots_with_data.get("huey").get(
                                        "orientation"
                                    )
                                    is not None
                                ) and confidence:
                                    # logger.info(f"before cali yaw: {cali_yaw} and {detected_bots_with_data.get("huey").get("orientation")}")
                                    imu_sensor.calibrate_yaw(
                                        detected_bots_with_data.get("huey").get(
                                            "orientation"
                                        ),
                                        cali_yaw,
                                    )
                                    logger.info("CALLIBRATING")
                                    yaw = 0
                                if (detected_bots_with_data.get("huey")) and (
                                    corner_detection.corner_method < 2
                                    or corner_detection.is_diagonal
                                ):
                                    logger.info(
                                        "USING SENSORS USING SENSORS USING SENSORS"
                                    )
                                    yaw = imu_sensor.get_yaw_continuous()
                                    detected_bots_with_data["huey"][
                                        "orientation"
                                    ] = yaw
                                    logger.info(f"yaw = {yaw}")
                                    draw_yaw_text(warped_frame, yaw, is_flipped)
                            # is_flipped = imu_sensor.get_upside_down_continuous()
                            logger.info(f"flipped = {is_flipped}")
                            # logger.info("detected bots with data: ", detected_bots_with_data)

                            # draw_yaw_text(warped_frame,yaw,is_flipped)
                        except IMUReadError as ex:
                            logger.warning(f"🟥 Error: {ex}")
                            logger.warning(" 🟢 using cd orientation 🟢 ")
                            pass
                        except KeyError as ex:
                            logger.warning(f"🟥 Error: {ex}")
                            pass
                        except Exception as ex:
                            logger.warning("🦅 WTF is Happening 🦅")
                            template = (
                                "An exception of type {0} occurred. Arguments:\n{1!r}"
                            )
                            message = template.format(type(ex).__name__, ex.args)
                            logger.warning(message)
                            raise (ex)

                    with rs.log_timing("Algorithm"):
                        move_dictionary = algorithm.ram_ram(
                            detected_bots_with_data,
                            CAN_RECOVER,
                            fps=FRAME_RATE,
                            key=key,
                        )

                        heading = algorithm.huey_enemy_heading() / 180
                        radius = algorithm.huey_enemy_radius() / 990
                        hit_loss = heading * radius
                        thresholds = {"rad": 0.15, "head": 0.30, "loss": 0.05}
                        hit_incoming = algorithm.hit_pred(thresholds)

                        logger.debug(f"Heading 🫪 {heading}")
                        logger.debug(f"Radius ⚾️ {radius}")
                        logger.debug(f"Score 🦋 {hit_loss}")
                        logger.debug(f"Hit Incoming? 💥 {hit_incoming}")
                        # cv2.putText(warped_frame, f"Head: {heading}", (550, 100),
                        #                     cv2.FONT_HERSHEY_SIMPLEX, 0.67, (0, 0, 255), 2)
                        # cv2.putText(warped_frame, f"Rad: {radius}", (550, 200),
                        #                                             cv2.FONT_HERSHEY_SIMPLEX, 0.69, (0, 255, 255), 2)
                        # cv2.putText(warped_frame, f"Loss: {hit_loss}", (550, 300),
                        #                                                                     cv2.FONT_HERSHEY_SIMPLEX, 0.69, (244, 255, 255), 2)
                        # cv2.putText(warped_frame, f"Hit?: {hit_incoming}", (550, 400),
                        #                                                                                             cv2.FONT_HERSHEY_SIMPLEX, 0.69, (244, 255, 255), 2)

                    # 14. Transmitting the motor values to Huey's if we're using a live video
                    with rs.log_timing("Transmission"):
                        if IS_TRANSMITTING:
                            speed = move_dictionary["speed"]
                            turn = move_dictionary["turn"]
                            motor_group.move(speed * is_flipped, turn * -1)
                            if WEAPON_ON:
                                weapon_speed_val = 0.75 if weapon_high_speed else 0.15
                                weapon_motor_group.move(
                                    weapon_speed_val if weapon_on_this_frame else 0
                                )

                    # Prepare Main Display Image
                    main_display_img = None
                    with rs.log_timing("Display"):
                        if DISPLAY_ANGLES:
                            warped_frame = predictor.show_predictions(
                                warped_frame, detected_bots
                            )
                            if SHOW_HUD:
                                # Uncomment this to get all the stats
                                warped_frame = draw_hud(
                                    warped_frame,
                                    fps10=fps10,
                                    move_dictionary=move_dictionary,
                                    iteration=iteration,
                                )
                                # Uncomment this to get only frame rate:
                                # warped_frame = draw_hud(
                                #     warped_frame, iteration=iteration)

                            # Call display_angles with show=False to get the image without displaying
                            main_display_img = display_angles(
                                detected_bots_with_data,
                                move_dictionary,
                                warped_frame,
                                is_recovering=algorithm.is_recovering,
                                is_backing=algorithm.is_backing,
                                against_wall=algorithm.against_wall,
                                moving_forward=algorithm.moving_forward,
                                is_flipped=is_flipped,
                                weapon_on=weapon_on_this_frame,
                                weapon_high_speed=weapon_high_speed,
                                centroids=corner_detection.centroids,
                                is_confident=confidence,
                                show=False,
                            )
                        elif SHOW_FRAME:
                            display_frame = warped_frame
                            if SHOW_HUD:
                                display_frame = draw_hud(
                                    display_frame,
                                    fps10=fps10,
                                    move_dictionary=move_dictionary,
                                    iteration=iteration,
                                )
                            main_display_img = display_frame

                    # Update Frame Buffer
                    frame_buffer.append(
                        {"main": main_display_img, "huey": huey_display_img}
                    )
                    rs.dump()
                else:
                    # Prevent hot-spin while waiting for next frame/time budget.
                    # Without this, the loop burns CPU doing no useful work.
                    time.sleep(0.001)

        # Start the Perception Thread
        perception_thread = threading.Thread(target=perception_pipeline, daemon=True)
        perception_thread.start()

        # ----------------------------------------------------------------------
        # Display UI Loop (Runs in Main Thread)
        while not stop_event.is_set():
            if frame_buffer:
                frames = frame_buffer[0]

                if frames["main"] is not None and SHOW_FRAME:
                    name = (
                        "Battle with Predictions"
                        if DISPLAY_ANGLES
                        else "Bounding boxes (no angles)"
                    )
                    cv2.imshow(name, frames["main"])
                    # cv2.waitKey(0)
                    # cv2.destroyAllWindows()

                if frames["huey"] is not None and SHOW_QUANTIZED_HUEY:
                    cv2.imshow("Quantized Huey", frames["huey"])

            # waitKeyEx(1) pumps GUI events reliably and captures key presses.
            key = cv2.pollKey()

            if key != -1:
                key_8bit = key & 0xFF
                if key_8bit == ord("q"):
                    stop_event.set()
                elif key_8bit == ord("f"):
                    logger.info("Backup flipped key pressed")
                    with shared_state_lock:
                        if shared_state["flipped"] is None:
                            shared_state["flipped"] = True
                        else:
                            shared_state["flipped"] = not shared_state["flipped"]
                        if shared_state["paused"]:
                            shared_state["skip_frame"] = True
                elif key_8bit == ord("p"):
                    with shared_state_lock:
                        shared_state["paused"] = not shared_state["paused"]
                        shared_state["skip_frame"] = False
                        paused_now = shared_state["paused"]
                    logger.info(f"Playback {'paused' if paused_now else 'resumed'}")
                elif key_8bit == ord("w"):
                    with shared_state_lock:
                        shared_state["weapon_on"] = not shared_state["weapon_on"]
                        weapon_now = shared_state["weapon_on"]
                    logger.info(f"Weapon {'ON' if weapon_now else 'OFF'}")
                elif key_8bit == ord("s"):
                    with shared_state_lock:
                        shared_state["weapon_high_speed"] = not shared_state[
                            "weapon_high_speed"
                        ]
                        speed_now = shared_state["weapon_high_speed"]
                    logger.info(
                        f"Weapon speed {'HIGH (0.75)' if speed_now else 'LOW (0.15)'}"
                    )
                else:
                    with shared_state_lock:
                        if shared_state["paused"]:
                            # Any other key while paused skips one frame.
                            shared_state["skip_frame"] = True

                # Pass key to perception thread for algorithm hooks.
                with shared_state_lock:
                    shared_state["key"] = key_8bit

            # Check if thread died
            if not perception_thread.is_alive():
                break

        # Wait for the background perception thread to finish its current iteration and exit
        perception_thread.join()

        if CAMERA_STREAM:
            stream.stop()
        logger.info("============================")
        logger.info("Video finished successfully!")

        if SHOW_FRAME:
            cv2.destroyAllWindows()
            if SHOW_QUANTIZED_HUEY:
                with contextlib.suppress(BaseException):
                    cv2.destroyWindow("Quantized Huey")

    except KeyboardInterrupt:
        logger.warning("KEYBOARD INTERRUPT CLEAN UP")
    except Exception as exception:
        logger.warning(
            f"UNKNOWN EXCEPTION FAILURE. PROCEEDING TO CLEAN UP: {exception}"
        )
    finally:

        # Newbie squadron trial
        try:
            color_df = pd.DataFrame(corner_detection.color_percentage_rows)
            color_df.to_csv("color_output.csv", index=True)
            # color_percentages_graphing.make_graph()
        except Exception as color_exception:
            logger.warning(f"Data collection failed: {color_exception}")

        if IS_TRANSMITTING:  # Motors need to be cleaned up correctly
            try:
                if "motor_group" in locals():
                    motor_group.stop()
                if "weapon_motor_group" in locals():
                    weapon_motor_group.stop()
                if "ser" in locals():
                    ser.cleanup()
            except Exception as motor_exception:
                logger.warning(f"Motor cleanup failed: {motor_exception}")

        if CAMERA_STREAM:
            if stream:
                stream.stop()
                cv2.destroyAllWindows()
        elif cap is not None:
            cap.release()
            cv2.destroyAllWindows()

        rs.save("itertimes")


if __name__ == "__main__":
    main()
