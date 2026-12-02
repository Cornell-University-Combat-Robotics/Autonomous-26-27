"""Prints the rotation-vector and game-rotation yaw read straight from the ESP32 over serial.

Standalone test without IMUSensor. Set the port at the top of the file; press Ctrl+C to stop.
"""

import json
import math

import serial

windows = "COM3"
mac = "/dev/tty.usbserial-0001"
ser = serial.Serial(mac, 115200, timeout=1)  # use /dev/ttyUSB0 on Linux
ser.write(b"get_imu\n")
line = ser.readline().decode('utf-8').strip()


def quaternion_to_euler(
    q_w: float, q_x: float, q_y: float, q_z: float
) -> tuple[float, float, float]:
    """Converts an orientation quaternion to roll, pitch, and yaw.

    Args:
        q_w: Real part of the quaternion ("r" in the ESP32's JSON).
        q_x: i component.
        q_y: j component.
        q_z: k component.

    Returns:
        tuple[float, float, float]: ``(roll, pitch, yaw)`` in radians.
    """
    # Roll (x-axis rotation)
    roll = math.atan2(2 * (q_w * q_x + q_y * q_z), 1 - 2 * (q_x**2 + q_y**2))

    # Pitch (y-axis rotation)
    pitch = math.asin(2 * (q_w * q_y - q_z * q_x))

    # Yaw (z-axis rotation)
    yaw = math.atan2(2 * (q_w * q_z + q_x * q_y), 1 - 2 * (q_y**2 + q_z**2))

    return roll, pitch, yaw


while (True):
    #print(ser.readline().decode('utf-8').strip())
    try:
        json_string = ser.readline().decode('utf-8').strip()
        dict = json.loads(json_string)
        roll, pitch, yaw = quaternion_to_euler(dict["rotation"]["r"], dict["rotation"]["i"], dict["rotation"]["j"], dict["rotation"]["k"])
        groll, gpitch, gyaw = quaternion_to_euler(dict["game"]["r"], dict["game"]["i"], dict["game"]["j"], dict["game"]["k"])
        #print(f"dict: {dict}")
        yaw_to_deg = (yaw / math.pi) * 180
        gyaw_to_deg = (gyaw / math.pi) * 180
        print(f"yaw: {yaw_to_deg}")
        print(f"game yaw: {gyaw_to_deg}")
        # print(f"gravity: {dict["accelerometer"]["gravity_z"]}")
    except KeyboardInterrupt:
        break
    except Exception as e:
        print(e)
        continue
    #time.sleep(0.5)
