"""Reads Huey's orientation and flip state from the ESP32 IMU over serial.

The ESP32 sends one JSON reading per line. IMUSensor parses them on a background thread, so
main.py can read the latest yaw and upside-down state without blocking.
"""

import json
import logging
import math
import threading
import time
from typing import Any

import serial
import serial.tools.list_ports

logger = logging.getLogger(__name__)

class IMUReadError(Exception):
    """Base exception for IMU serial read issues."""
    pass


class IMUSensor:
    """Connects to the ESP32 IMU and keeps its latest reading up to date on a background thread.

    Attributes:
        ser (serial.Serial) : Serial connection to the ESP32.
        dict (dict) : Latest parsed JSON reading. Uses ``["rot"]`` (quaternion with keys r, i,
            j, k) and ``["acc"]["z"]`` (gravity along the IMU's z axis).
        roll (float) : Last roll from quaternion_to_euler(), in radians. Only set when
            ``yaw_only`` is False.
        pitch (float) : Last pitch from quaternion_to_euler(), in radians. Only set when
            ``yaw_only`` is False.
        yaw (float) : Last yaw read, in degrees from 0 to 360. quaternion_to_euler() briefly
            stores radians here before the get_yaw methods convert it.
        dict_lock (threading.Lock) : Guards ``dict`` between the reader thread and callers.
        error_lock (threading.Lock) : Guards ``errorCounter`` and ``goodTime``.
        errorCounter (int) : Consecutive lines the reader thread failed to decode or parse.
        goodTime (float) : time.time() of the last successfully parsed reading.
        cali_angle (float) : IMU yaw minus camera orientation at the last calibrate_yaw(), in
            degrees. Subtracted by get_yaw_continuous().
        cali_lock (threading.Lock) : Guards ``cali_angle``.
    """

    def __init__(self, port: str | None = None, baud_rate: int = 115200, timeout: float = 1) -> None:
        """Opens the serial connection and starts the background reader thread.

        Waits 2 seconds for the connection to initialize.

        Args:
            port: Serial port the ESP32 is on, e.g. "COM3". If None, asks the user to pick one
                with choose_port().
            baud_rate: Serial data rate. Must match the ESP32's.
            timeout: Seconds to wait for a line before a serial read gives up.
        """
        if port is None:
            port = self.choose_port()
        self.ser = serial.Serial(port, baud_rate, timeout=timeout)
        self.dict = {}
        self.roll = 0
        self.pitch = 0
        self.yaw = 0
        self.dict_lock = threading.Lock()
        self.error_lock = threading.Lock()
        self.errorCounter = 0
        self.goodTime = time.time()
        time.sleep(2)  # Wait for the serial connection to initialize
        self.update_continuous_dict()
        self.cali_angle = 0
        self.cali_lock = threading.Lock()

    def choose_port(self) -> str:
        """Allows user to determine what port the esp32 is on.

        User Guide:
        1. Look at port list logged by choose_port
        2. unplug esp32 and press '0' to refresh list
        3. Look to see which port is missing
        4. replug esp32 and refresh port list
        6. select index of esp32 port

        Returns:
            str: Port name of the selected port (ex. "COM3").
        """

        def get_ports() -> tuple[str, dict[str, str]]:
            """Logs the available serial ports and asks the user to pick one.

            Returns:
                tuple[str, dict[str, str]]: ``(selection, port_dic)``: the user's raw input, and
                    each menu number mapped to its port name.
            """
            available_ports = serial.tools.list_ports.comports()
            port_dic = {}
            if len(available_ports) == 0:
                logger.info("No ports found")
            else:
                logger.info("Choose a port for the SENSORS/ESP from the options below:")
                for i in range(len(available_ports)):
                    port = available_ports[i]
                    port_dic[str(i+1)] = port.device
                    logger.info(f"{i+1!s} : {port}")
            logger.info("Choose 0 to refresh your options")

            selection = input("Enter your selection here: ")
            return selection, port_dic

        def check_validity(selection: str) -> str:
            """Asks again until the selection is a listed port number or "0".

            Args:
                selection: The user's input from get_ports().

            Returns:
                str: A valid selection: a key of ``port_dic``, or "0" to refresh the list.
            """
            while selection != "0" and selection not in port_dic:
                logger.info("Selection invalid. Choose one of the following or 0 to refresh options:",
                      list(port_dic.keys()))
                selection = input("Enter your selection here: ")
            return selection

        selection, port_dic = get_ports()
        selection = check_validity(selection)

        while (selection == '0'):
            selection, port_dic = get_ports()
            selection = check_validity(selection)

        return port_dic[selection]

    def update_dict(self) -> None:
        """Updates dict field with the latest reading from the IMU.

        Raises:
            IMUReadError: If the line from the IMU can't be decoded or parsed as JSON.
        """
        try:
            json_string = self.ser.readline().decode('utf-8').strip()
            self.dict = json.loads(json_string)
        except UnicodeDecodeError as e:
            raise IMUReadError("IMU error: " + str(e)) from e
        except json.decoder.JSONDecodeError as e:
            raise IMUReadError("IMU error: " + str(e)) from e

    def update_continuous_dict(self) -> None:
        """Continuously updates dict field with the latest reading from the IMU in a separate thread.

        Bad lines are not raised; they increment ``errorCounter`` instead, and ``goodTime`` is
        only updated on a good reading.
        """
        def update_dict() -> None:
            """Reads and parses lines forever, keeping the newest good reading in ``dict``."""
            while True:
                try:
                    # logger.debug(f"error count: {self.errorCounter}")
                    json_string = self.ser.readline().decode('utf-8').strip()
                    new_dict = json.loads(json_string)
                    with self.dict_lock:
                        self.dict = new_dict
                    with self.error_lock:
                        self.errorCounter = 0
                        self.goodTime = time.time()
                except UnicodeDecodeError:
                    # logger.warning("IMU error: " + str(e))
                    with self.error_lock:
                        self.errorCounter += 1
                        # logger.debug(f"time since good: {time.time()-self.goodTime}")
                except json.decoder.JSONDecodeError:
                    # logger.warning("JSON error: " + str(e))
                    with self.error_lock:
                        self.errorCounter += 1
                        # logger.debug(f"time since good: {time.time()-self.goodTime}")
        thread = threading.Thread(target=update_dict, daemon=True)
        thread.start()

    def check_valid(self, threshold: float) -> bool:
        """Returns whether the IMU has sent a good reading recently.

        Args:
            threshold: Maximum age in seconds of the last good reading.

        Returns:
            bool: True if the last good reading was at most ``threshold`` seconds ago.
        """
        with self.error_lock:
            return time.time()-self.goodTime <= threshold

    def calibrate_yaw(self, camera_read: float, sensor_read: float) -> None:
        """Calibrates the imu orientation to be aligned with the camera orientation.

        Args:
            camera_read: Huey's orientation from corner detection, in degrees.
            sensor_read: Uncalibrated IMU yaw from get_yaw_uncali(), in degrees.
        """
        with self.cali_lock:
            self.cali_angle = sensor_read - camera_read

    def get_yaw_uncali(self) -> float:
        """Read the yaw value from continuously updated dict field, without calibration.

        Returns:
            float: Yaw in degrees from 0 to 360.
        """
        with self.dict_lock:
            _, _, yaw = self.quaternion_to_euler(self.dict["rot"]["r"], self.dict["rot"]["i"], self.dict["rot"]["j"], self.dict["rot"]["k"])
        self.yaw = (yaw / math.pi) * 180
        if self.yaw < 0:
            self.yaw += 360
            logger.debug(f"UNCALIBRATED YAW: {self.yaw}")
        return self.yaw

    def get_yaw_continuous(self) -> float:
        """Read the yaw value from continuously updated dict field, calibrated to the camera.

        Returns:
            float: Yaw in degrees from 0 to 360, minus ``cali_angle``.
        """
        with self.dict_lock:
            _, _, yaw = self.quaternion_to_euler(self.dict["rot"]["r"], self.dict["rot"]["i"], self.dict["rot"]["j"], self.dict["rot"]["k"])
        self.yaw = (yaw / math.pi) * 180
        if self.yaw < 0:
            self.yaw += 360
            # logger.debug(f"UNCALIBRATED YAW: {self.yaw}")
        with self.cali_lock:
            self.yaw = (self.yaw - self.cali_angle) % 360
            # logger.debug(f"CALIBRATED YAW: {self.yaw}")
        return self.yaw

    def get_field_continuous(self, field: str, subfield: str) -> Any:
        """Read [field][subfield] from continuously updated dict field.

        Args:
            field: Top-level key of the reading, e.g. "acc".
            subfield: Key inside that field, e.g. "z".

        Returns:
            Any: The value as parsed from the ESP32's JSON.
        """
        with self.dict_lock:
            return self.dict[field][subfield]


    def get_upside_down_continuous(self) -> int:
        """Read the upside down value from continuously updated dict field.

        Returns:
            int: -1 if bot is upside down and 1 if the bot is right side up.
        """
        with self.dict_lock:
            gravity_z = self.dict["acc"]["z"]
        return 1 if gravity_z >= 0 else -1


    def is_upside_down(self) -> int:
        """Returns: -1 if bot is upside down and 1 if the bot is right side up."""
        self.update_dict()
        return 1 if self.dict["acc"]["z"] >= 0 else -1

    def get_yaw(self) -> float:
        """Reads a new line from the IMU and returns its uncalibrated yaw.

        Returns:
            float: Yaw in degrees from 0 to 360.

        Raises:
            IMUReadError: If the line from the IMU can't be decoded or parsed as JSON.
        """
        # try to get a new reading for yaw
        self.update_dict()

        _, _, yaw = self.quaternion_to_euler(self.dict["rot"]["r"], self.dict["rot"]["i"], self.dict["rot"]["j"], self.dict["rot"]["k"])
        self.yaw = (yaw / math.pi) * 180
        if self.yaw < 0:
            self.yaw += 360
        return self.yaw

    def quaternion_to_euler(
        self, q_w: float, q_x: float, q_y: float, q_z: float, yaw_only: bool = True
    ) -> tuple[float, float, float]:
        """Converts an orientation quaternion to roll, pitch, and yaw.

        Also stores the results in ``self.roll``, ``self.pitch``, and ``self.yaw``.

        Args:
            q_w: Real part of the quaternion ("r" in the ESP32's JSON).
            q_x: i component.
            q_y: j component.
            q_z: k component.
            yaw_only: Whether to skip roll and pitch. Pitch can fail with a math domain error
                from rounding, so only turn this off if you need it.

        Returns:
            tuple[float, float, float]: ``(roll, pitch, yaw)`` in radians. Roll and pitch are 0
                if ``yaw_only``.
        """
        self.yaw = math.atan2(2 * (q_w * q_z + q_x * q_y), 1 - 2 * (q_y**2 + q_z**2))
        if yaw_only:
            return 0, 0, self.yaw
        # Roll (x-axis rotation)
        self.roll = math.atan2(2 * (q_w * q_x + q_y * q_z), 1 - 2 * (q_x**2 + q_y**2))

        # Pitch (y-axis rotation)
        # TS BREAKS BTW SO FIX IT IF YOU WANT PITCH, 2 * (q_w * q_y - q_z * q_x) > 1 which is outside of asin domain (rounding error)
        self.pitch = math.asin(2 * (q_w * q_y - q_z * q_x))

        # Yaw (z-axis rotation)

        return self.roll, self.pitch, self.yaw
