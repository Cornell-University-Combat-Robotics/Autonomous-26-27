"""Manual check of the IMU: connects with IMUSensor and logs the calibrated yaw in a loop.

Run from the sensors/ folder with the ESP32 plugged in. Press Ctrl+C to stop.
"""

import logging

import imu_class as imu_class

logger = logging.getLogger(__name__)

windows = "COM3"
mac = "/dev/tty.usbserial-0001"

sensor = imu_class.IMUSensor()

while True:
    try:
        # sensor.get_yaw_continuous()
        logger.debug(f"yaw: {sensor.get_yaw_continuous()}")
        # logger.debug(f"is upside down: {sensor.get_upside_down_continuous()}")
        # logger.debug(f"Z: {sensor.get_field_continuous("gyroscope", "z")}")
    except KeyboardInterrupt:
        break
    except Exception as e:
        logger.warning(e)
        continue

