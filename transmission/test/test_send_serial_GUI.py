"""Tkinter GUI with steering and throttle sliders that sends their values to the Arduino.

Pick a serial port and press Connect; moving a slider sends "steering throttle" over serial.
Without a connection, values are printed instead (debug mode).
"""

import time
import tkinter as tk
from tkinter import ttk

import serial.tools.list_ports


# Initialize the serial connection
def init_serial(port: str, baudrate: int = 115200, timeout: float = 1) -> serial.Serial:
    """Opens a serial connection, then waits 2 seconds for it to initialize.

    Args:
        port: Serial port to open, e.g. "COM3".
        baudrate: Serial data rate. Must match the Arduino's.
        timeout: Seconds to wait before a serial read gives up.

    Returns:
        serial.Serial: The open connection.
    """
    ser = serial.Serial(port, baudrate, timeout=timeout)
    time.sleep(2)  # Wait for the serial connection to initialize
    return ser

# Send data to the Arduino


def send_data(ser: serial.Serial | None, steering: float, throttle: float) -> None:
    """Sends steering and throttle to the Arduino as "steering throttle", 2 decimals each.

    Args:
        ser: Open serial connection. If None, prints the values instead (debug mode).
        steering: Steering value from -1 to 1.
        throttle: Throttle value from -1 to 1.
    """
    if ser is None:
        print(f"Debug Mode: Steering: {steering}, Throttle: {throttle}")
        return
    # Send as floating-point values with 2 decimal places
    data = f"{steering:.2f} {throttle:.2f}\n"
    ser.write(data.encode())
    # Debugging statement to print what was sent
    print(f"Sent data: {data.strip()}")

# Update the labels and send the data


def update_values(event: str | None = None) -> None:
    """Updates the slider labels and sends the current values. Called whenever a slider moves.

    Args:
        event: New slider value as a string, passed by tk.Scale. Unused; both sliders are read
            directly.
    """
    steering = steering_scale.get()  # No rounding, keep floating-point
    throttle = throttle_scale.get()
    steering_label.config(text=f"Steering: {steering:.2f}")
    throttle_label.config(text=f"Throttle: {throttle:.2f}")
    send_data(serial_conn, steering, throttle)

# List available serial ports


def list_serial_ports() -> list[str]:
    """Returns the names of the available serial ports.

    Returns:
        list[str]: Port names, e.g. ["COM3"]. Empty if none are found.
    """
    ports = serial.tools.list_ports.comports()
    return [port.device for port in ports]

# Connect to the selected port


def connect_port() -> None:
    """Connects to the port picked in the dropdown ("None" stays in debug mode), then disables the button."""
    global serial_conn
    port = port_var.get()
    serial_conn = None if port == "None" else init_serial(port)
    connect_button.config(state=tk.DISABLED)


# Initialize the GUI
root = tk.Tk()
root.title("Universal RC Controller")

# Create and place the port selection dropdown
port_label = ttk.Label(root, text="Select Serial Port:")
port_label.pack(pady=10)

available_ports = list_serial_ports()
if not available_ports:
    available_ports = ["None"]

port_var = tk.StringVar(value=available_ports[0])
port_menu = ttk.Combobox(root, textvariable=port_var,
                         values=available_ports, state="readonly")
port_menu.pack(pady=10)

connect_button = ttk.Button(root, text="Connect", command=connect_port)
connect_button.pack(pady=10)

# Create and place the steering control
steering_label = ttk.Label(root, text="Steering: 0.00")
steering_label.pack(pady=10)

# Use tk.Scale instead of ttk.Scale and add 'resolution' option
steering_scale = tk.Scale(
    root, from_=-1, to=1, orient='horizontal', length=300, command=update_values, resolution=0.01)
steering_scale.set(0)
steering_scale.pack(pady=10)

# Create and place the throttle control
throttle_label = ttk.Label(root, text="Throttle: 0.00")
throttle_label.pack(pady=10)

throttle_scale = tk.Scale(
    root, from_=-1, to=1, orient='horizontal', length=300, command=update_values, resolution=0.01)
throttle_scale.set(0)
throttle_scale.pack(pady=10)

# No connection until Connect is pressed, so sliders only print (debug mode) until then.
# update_values() and connect_port() read this global, so it must exist before mainloop().
serial_conn = None

# Start the GUI event loop
root.mainloop()

# Close the serial connection when the program ends
if serial_conn:
    send_data(serial_conn, 0, 0)
    serial_conn.close()
