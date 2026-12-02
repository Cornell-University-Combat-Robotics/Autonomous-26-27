"""Reads camera frames on a background thread so the main loop always gets the newest one.

Opens the camera with the OpenCV backend for the OS (AVFoundation on Mac, default elsewhere),
requests 1280x720 MJPG at 120 FPS with a one-frame buffer, then a daemon thread keeps
overwriting the latest frame. Used only when main.py's CAMERA_STREAM is True (live/comp);
videos are read directly with cv2.VideoCapture.

Run this file directly to preview a camera. Press 'q' to quit.
"""

import logging
import platform
import threading
import time
from typing import Self

import cv2
import numpy as np

logger = logging.getLogger(__name__)


class CameraStream:
    """Captures frames from a camera on a background thread, keeping only the newest one.

    Matches cv2.VideoCapture's read()/isOpened(), so key_frame() accepts either one. read()
    never blocks and can return the same frame twice; compare frameCount() between calls to
    tell whether a new frame has arrived.

    Attributes:
        cap (cv2.VideoCapture) : Underlying capture, set to MJPG, 1280x720, 120 FPS, buffer
            size 1. The camera may not honor these; the actual values are logged on init.
        ret (bool) : Whether a frame has been read successfully. Set by the read in __init__,
            then overwritten only by successful reads in update(), so once True it stays True.
        frame (np.ndarray | None) : Newest BGR frame, shape (720, 1280, 3) if the camera
            honored the requested size. None until a read succeeds.
        frame_count (int) : Frames captured by update() since start(). Does not count the
            frame read in __init__.
        stopped (bool) : Set True by stop() or when the camera closes. Ends the update() loop.
    """

    def __init__(self, src: int | str) -> None:
        """Opens the camera, applies the capture settings, and reads one frame.

        Does not start the capture thread; call start() for that.

        Args:
            src: Camera index (e.g. 0) or a video path, passed to cv2.VideoCapture.
        """
        # Use CAP_DSHOW if on Windows, if on Mac use AVFoundation, otherwise use default
        if platform.system() == "Windows":
            # logger.info("Using DSHOW for Windows")
            # self.cap = cv2.VideoCapture(src, cv2.CAP_DSHOW)
            logger.info(
                "Temporarily using default backend for Windows (not DSHOW) due to issues."
            )
            self.cap = cv2.VideoCapture(src)
        elif platform.system() == "Darwin":
            logger.info("Using AVFoundation for Mac")
            self.cap = cv2.VideoCapture(src, cv2.CAP_AVFOUNDATION)
        else:
            self.cap = cv2.VideoCapture(src)

        # 2. Set Codec FIRST (Essential for Elgato bandwidth)
        self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))

        # Elgato FaceCam Mk2 can capture at 1080p 60fps or 720p 120fps, among others

        # 3. Set Resolution
        # self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
        # self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        # self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 960)
        # self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 540)

        # 4. Set Frame Rate
        # self.cap.set(cv2.CAP_PROP_FPS, 60)
        self.cap.set(cv2.CAP_PROP_FPS, 120)

        # 5. Buffer size (keep at 1 for low latency)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        self.ret, self.frame = self.cap.read()
        self.frame_count = 0
        self.stopped = False

        # Log FPS, frame width, frame height of self.cap object
        logger.info(f"Capture FPS: {self.cap.get(cv2.CAP_PROP_FPS)}")
        logger.info(f"Capture Frame Width: {self.cap.get(cv2.CAP_PROP_FRAME_WIDTH)}")
        logger.info(f"Capture Frame Height: {self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT)}")

    def start(self) -> Self:
        """Starts update() on a daemon thread, so it stops when the main program exits.

        Returns:
            CameraStream: This instance, so construction can be chained:
                ``CameraStream(0).start()``.
        """
        # Using daemon=True so the thread stops when main.py exits
        t = threading.Thread(target=self.update, args=(), daemon=True)
        t.start()
        return self

    def update(self) -> None:
        """Reads frames in a loop until stopped, keeping only the newest one.

        Runs on the thread from start(); don't call it directly. Failed reads are skipped,
        so ``frame`` keeps the last good frame. Sets ``stopped`` if the camera closes.
        """
        time.time()
        while not self.stopped:
            if not self.cap.isOpened():
                self.stopped = True

            ret, frame = self.cap.read()
            if ret:
                self.ret, self.frame = ret, frame
                self.frame_count = self.frame_count + 1

    def read(self) -> tuple[bool, np.ndarray | None]:
        """Returns the newest captured frame without waiting for a new one.

        Returns:
            tuple[bool, np.ndarray | None]: ``(ret, frame)``, in the same form as
                cv2.VideoCapture.read(). May be the same frame as the last call; check
                frameCount() to tell.
        """
        return self.ret, self.frame

    def stop(self) -> None:
        """Stops the capture loop and releases the camera."""
        self.stopped = True
        if self.cap.isOpened():
            self.cap.release()

    def isOpened(self) -> bool:  # noqa: N802 - matches cv2.VideoCapture so callers take either
        """Returns whether the camera is still open.

        Returns:
            bool: True if the camera is open.
        """
        return self.cap.isOpened()

    def frameCount(self) -> int:  # noqa: N802 - camelCase to match isOpened()
        """Returns how many frames the background thread has captured since start().

        Returns:
            int: Frames captured. main.py compares it between iterations so it never
                processes the same frame twice.
        """
        return self.frame_count


if __name__ == "__main__":
    # Initialize the stream
    # Change '0' to your specific camera index if needed

    camera_number = 0

    cam = CameraStream(src=camera_number).start()

    logger.info("Camera Stream Started. Press 'q' to quit.")

    try:
        while True:
            # 1. Grab the most recent frame
            ret, frame = cam.read()

            # 2. Display if the frame is valid
            if ret and frame is not None:
                cv2.imshow("120FPS Camera Stream", frame)

            # 3. Use pollKey() for non-blocking input check
            # pollKey() returns -1 if no key is pressed
            key = cv2.pollKey() & 0xFF
            if key == ord("q"):
                break

    except Exception as e:
        logger.info(f"UNKNOWN EXCEPTION FAILURE. PROCEEDING TO CLEAN UP: {e}")

    finally:
        # 4. Clean up resources
        logger.info("Cleaning up...")
        cam.stop()
        cv2.destroyAllWindows()
