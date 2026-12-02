# Sensors

## Description
This code contains ESP to ESP communication, as well as a class that reads data from our IMU.

## Hardware Setup

![Sensor + IMU setup](sensordiagram.jpg)

## Software Setup

1. Create an `IMU_Sensor` object.
    - If you don't know what port the ESP is on, leave port as None (default) and respond to prompt in terminal when code is run

2. Use `sensor.get_yaw()` to retrieve the robot’s orientation.  
   - Returns a value between **0° and 360°**, representing the yaw angle.

3. Use `sensor.is_upside_down()` to determine the robot’s physical orientation.  
   - Returns **1** if the robot is upright.  
   - Returns **-1** if the robot is upside down.

## Use in `main.py` (as of 12/01/2026)

When `IMU_ENABLED` is enabled, `main.py` creates an `IMU_sensor` at startup. The sensor reads serial data continuously in a background thread. The perception loop uses the following methods to access the latest stored readings without waiting for a new serial message:

- **`get_upside_down_continuous()`** returns `1` when upright and `-1` when upside down. Each frame, `main.py` uses this as `is_flipped` for color quantization, corner detection, and the display. It also multiplies the commanded driving speed by this value so driving direction adjusts when the robot is flipped. If the IMU is disabled or the flip read fails, the loop uses the flip state stored in the UI, which can be toggled manually.

- **`get_yaw_continuous()`** returns the calibrated heading in degrees, from `0` up to (but not including) `360`. Confident camera orientation readings calibrate the IMU using `calibrate_yaw()` and the uncalibrated sensor yaw. When Huey is detected and `corner_detection.corner_method < 2` or `corner_detection.is_diagonal` is true, the loop substitutes the calibrated IMU yaw for Huey's detected orientation before passing the detection data to the movement algorithm. This provides a heading when corner detection needs sensor support. The substitution is skipped if the unchanged-yaw counter exceeds `400`.



