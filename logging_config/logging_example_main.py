"""Example of using the custom logger from a main module.

Logs at each level, calls a service that logs to its own file, and raises two errors on purpose
to show how caught exceptions are logged.
"""

import logging

from logging_example_service import log_service

# Importing logging_config is what installs the custom Logger class
logger = logging.getLogger("example_main")

logger.info("This is an info message from the main module.")

log_service()


def example_fn(x: int) -> int:
    """Adds one to a number, as a stand-in for real work inside the example loop.

    Args:
        x: Number to increment.

    Returns:
        int: ``x + 1``.
    """
    return x + 1


error_example = True

def main() -> None:
    """Logs at each level from nested blocks, raising errors on purpose if error_example is True."""
    try:
        # Initialize camera
        logger.info("Initializing camera...")
        cam = 1

        # Run object detection
        logger.debug(f"Object detection found {cam} objects.")

        try:
            logger.debug("Entered Corner Block")
            if error_example:
                cam = 1 / 0

            # Example Loop
            logger.trace("Pre Loop")
            corners = 0
            for _i in range(10):
                corners = example_fn(corners)
                logger.trace("in loop line 31, iteration")

            logger.trace("Exited corner loop")

        except Exception as e:
            logger.warning(f"Corner Errored Out with {e}")

        if error_example:
            # This should throw an error and be caught by the main try/except block
            cam = 1 / "hello"

    except Exception as e:
        logger.error(f"Main Errored out with {e}")


if __name__ == "__main__":
    main()
