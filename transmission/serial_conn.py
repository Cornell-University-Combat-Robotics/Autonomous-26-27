"""Serial connection from the laptop to the Arduino that drives the transmitter."""

import logging
import time

import serial
import serial.tools.list_ports

logger = logging.getLogger(__name__)


class OurSerial:
    """The OurSerial module is used to establish connection with the arduino over serial communication.

    Attributes:
    ----------
    ser : serial.Serial
        a serial.Serial object that sets up the connection to the arduino

    Methods:
        -------
        choose_port()
            used for user to select port for serial connection

        send_data(channel, speed)
            Sets [channel] to [speed]

        cleanup()
            Closes serial connection

    """

    def __init__(self, baudrate: int = 115200, timeout: float = 1, port: str | None = None) -> None:
        """Opens the serial connection to the Arduino, then waits 2 seconds for it to initialize.

        Args:
            baudrate: Serial data rate. Must match the Arduino's.
            timeout: Seconds to wait before a serial read gives up.
            port: Port the Arduino is connected to, e.g. "COM3". If None, asks the user to pick
                one with choose_port().
        """
        if port is None:
            port = self.choose_port()
        self.ser = serial.Serial(port, baudrate, timeout=timeout)
        time.sleep(2)  # Wait for the serial connection to initialize

    def choose_port(self) -> str:
        """Allows user to determine what port the arduino is on.

        User Guide:
        1. Look at port list logged by choose_port
        2. unplug arduino and press '0' to refresh list
        3. Look to see which port is missing
        4. replug arduino and refresh port list
        6. select index of arduino port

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
                logger.info("Choose a port from the options below:")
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

    def send_data(
        self,
        channel1: int,
        speed1: float,
        channel2: int | None = None,
        speed2: float | None = None,
    ) -> None:
        """Sets one or two channels to specified speeds.

        Parameters
        ----------
        channel1 : int
            First channel to set
        speed1 : float
            Value for first channel (-1.0 to 1.0)
        channel2 : int, optional
            Second channel to set
        speed2 : float, optional
            Value for second channel (-1.0 to 1.0)
        """
        data = f"{channel1} {speed1:.2f}"
        if channel2 is not None and speed2 is not None:
            data += f" {channel2} {speed2:.2f}"
        data += "\n"
        self.ser.write(data.encode())

    def cleanup(self) -> None:
        """Closes serial connection."""
        self.ser.close()
