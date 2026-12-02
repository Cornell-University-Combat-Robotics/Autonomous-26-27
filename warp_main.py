"""Perspective warp from the camera's view of the arena to a flat, top-down square image.

The user clicks the four arena corners once to make a homography matrix. Each frame is then warped
to an ARENA_WIDTH x ARENA_WIDTH image. For the main loop, build remap tables once with
get_warp_maps() and call warp_map() on each frame, since that is much faster than warp().
"""

import logging
import os

import cv2
import numpy as np
import torch

ARENA_WIDTH = 700

folder = os.getcwd() + "/main_files"

logger = logging.getLogger(__name__)

def get_homography_mat(frame: np.ndarray, display_scale: float = 1.0) -> np.ndarray:
    """Has the user click the four arena corners and returns the matrix that warps them top-down.

    Click top left, top right, bottom right, then bottom left; press 'z' to undo a click. The
    frame is shown with a 150 px black border, so corners just outside the camera's view can
    still be clicked. Clicks in the outer 50 px are ignored. The matrix is also saved to
    main_files/homography_matrix.txt for read_prev_homography().

    Args:
        frame: Full BGR camera frame of the arena. Not resized.
        display_scale: Scale of the clicking window (0.5 fits 1080p on a laptop). Clicks are
            mapped back to full-size coordinates.

    Returns:
        np.ndarray: 3x3 homography mapping pixel coordinates in ``frame`` (without the border)
            to the 700x700 top-down arena. Use it with get_warp_maps() or warp().
    """
    corners = []
    outer_padding = 50
    clickable_padding = 150
    total_padding = clickable_padding + outer_padding

    # Add black border around the frame.
    padded_frame = cv2.copyMakeBorder(frame, total_padding, total_padding, total_padding, total_padding, cv2.BORDER_CONSTANT, value=(0, 0, 0))

    # Resize for display
    h, w = padded_frame.shape[:2]
    display_frame = cv2.resize(padded_frame, (int(w * display_scale), int(h * display_scale)))

    def click_event(event: int, x: int, y: int, flags: int, param: object) -> None:
        """Adds a corner where the user left-clicks, unless the click is in the outer border.

        Args:
            event: OpenCV mouse event. Only cv2.EVENT_LBUTTONDOWN is handled.
            x: Click x in display-window pixels.
            y: Click y in display-window pixels.
            flags: Unused; required by cv2.setMouseCallback.
            param: Unused; required by cv2.setMouseCallback.
        """
        if event == cv2.EVENT_LBUTTONDOWN:
            # Map display coordinates back to original frame coordinates
            orig_x = int(x / display_scale)
            orig_y = int(y / display_scale)

            if orig_x < outer_padding or orig_y < outer_padding or orig_x >= padded_frame.shape[1] - outer_padding or orig_y >= padded_frame.shape[0] - outer_padding:
                logger.info(f"Clicked outside valid area: ({orig_x}, {orig_y})")
                return

            corners.append([orig_x - outer_padding, orig_y - outer_padding])  # Save coords relative to original frame
            logger.info(f"Point added: {orig_x - outer_padding}, {orig_y - outer_padding}")
            draw_corners()

    def draw_corners() -> None:
        """Redraws the window with a dot and coordinate label at each corner clicked so far."""
        frame_copy = display_frame.copy()
        for point in corners:
            # Map original coordinates to display coordinates for drawing
            draw_x = int((point[0] + outer_padding) * display_scale)
            draw_y = int((point[1] + outer_padding) * display_scale)
            draw_point = (draw_x, draw_y)
            cv2.circle(frame_copy, draw_point, 5, (0, 255, 0), -1)
            cv2.putText(frame_copy, str(point), draw_point, cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 1)

        cv2.imshow("Warp: Select arena corners from top left, top right, bottom right to bottom left. Press 'z' to undo click", frame_copy)

    cv2.imshow("Warp: Select arena corners from top left, top right, bottom right to bottom left. Press 'z' to undo click", display_frame)
    cv2.setMouseCallback("Warp: Select arena corners from top left, top right, bottom right to bottom left. Press 'z' to undo click", click_event)

    key = cv2.waitKey(1) & 0xFF
    while len(corners) < 4 and key != 27:
        if key == ord('z'):
            if corners:
                removed = corners.pop()
                logger.info(f"Point removed: {removed}")
                draw_corners()
            else:
                logger.info("No points to remove.")
        key = cv2.waitKey(1) & 0xFF

    logger.info(f"Final Selected Points: {corners}")
    dest_pts = [[0, 0], [ARENA_WIDTH, 0], [ARENA_WIDTH, ARENA_WIDTH], [0, ARENA_WIDTH]]
    matrix, _ = cv2.findHomography(np.array(corners), np.array(dest_pts))
    cv2.destroyAllWindows()

    # 1. Create a translation matrix to account for the "missing" padding
    # This shifts the coordinate system of the homography
    translation = np.array([[1, 0, clickable_padding],
                            [0, 1, clickable_padding],
                            [0, 0, 1]], dtype=np.float32)

    # 2. Combine them: New_H = H * translation
    # This effectively tells the warp to look "outside" the 0,0 bounds
    matrix = matrix @ translation


    output_file = folder + "/homography_matrix.txt"
    with open(output_file, "w") as file:
        for row in matrix:
            file.write(", ".join(map(str, row)) + "\n")
    logger.info(f"Homography matrix has been saved to '{output_file}'.")

    return matrix

# def warp(frame, h_mat):
#     clickable_padding = 150
#     padded_frame = cv2.copyMakeBorder(frame, clickable_padding, clickable_padding, clickable_padding, clickable_padding, cv2.BORDER_CONSTANT, value=(0, 0, 0))

#     if torch.cuda.is_available():
#         gpu_frame = cv2.UMat(padded_frame)
#         return cv2.warpPerspective(gpu_frame, h_mat, (ARENA_WIDTH, ARENA_WIDTH)).get()
#     else:
#         frame = padded_frame
#         return cv2.warpPerspective(frame, h_mat, (ARENA_WIDTH, ARENA_WIDTH))

def warp(frame: np.ndarray, h_mat: np.ndarray) -> np.ndarray:
    """Warps a frame to the 700x700 top-down arena view using the homography matrix.

    Deprecated: it recomputes the mapping and logs a warning on every call. For repeated warps
    with the same matrix, call get_warp_maps() once and warp_map() per frame. Still used for
    the one-time warp of the key frame.

    Nearest-neighbor sampling keeps quantized color blobs sharp. Areas outside the camera's
    view are black. Uses OpenCL (cv2.UMat) when torch reports CUDA.

    Args:
        frame: Full BGR camera frame.
        h_mat: 3x3 homography from get_homography_mat().

    Returns:
        np.ndarray: 700x700 warped BGR frame.
    """
    # DEPRECATED: Use warp_map with precomputed maps instead for better performance if doing multiple warps with the same homography
    logger.warning("WARNING: Using warp() which is significantly slower than warp_map() with precomputed maps. Consider using get_warp_maps() and warp_map() for better performance if warping multiple frames with the same homography.")

    if torch.cuda.is_available():
        gpu_frame = cv2.UMat(frame)
        return cv2.warpPerspective(
            gpu_frame,
            h_mat,
            (ARENA_WIDTH, ARENA_WIDTH),
            flags=cv2.INTER_NEAREST,        # Keeps your clusters sharp, try INTER_CUBIC
            borderMode=cv2.BORDER_CONSTANT,   # Fills the "off-camera" corners with black
            borderValue=(0, 0, 0)
        ).get()
    # 3. Perform the warp in one shot
    else:
        return cv2.warpPerspective(
            frame,
            h_mat,
            (ARENA_WIDTH, ARENA_WIDTH),
            flags=cv2.INTER_NEAREST,        # Keeps your clusters sharp, try INTER_CUBIC
            borderMode=cv2.BORDER_CONSTANT,   # Fills the "off-camera" corners with black
            borderValue=(0, 0, 0)
        )

def get_warp_maps(
    h_mat: np.ndarray, dst_size: tuple[int, int] = (ARENA_WIDTH, ARENA_WIDTH)
) -> tuple[np.ndarray, np.ndarray]:
    """Precomputes, for each pixel of the warped image, which source pixel it comes from.

    Call once per homography, then pass the maps to warp_map() each frame.

    Args:
        h_mat: 3x3 homography from get_homography_mat().
        dst_size: (width, height) of the warped image in pixels.

    Returns:
        tuple[np.ndarray, np.ndarray]: ``(map_x, map_y)``, float32 arrays of shape
            (height, width) holding the source x and y of each warped pixel, in the form
            cv2.remap expects.
    """
    # Calculate the inverse homography
    h_inv = np.linalg.inv(h_mat)

    # Create a grid of coordinates for the destination image
    w, h = dst_size
    grid_x, grid_y = np.meshgrid(np.arange(w), np.arange(h))

    # Flatten and add the '1' for homogeneous coordinates
    coords = np.stack([grid_x.ravel(), grid_y.ravel(), np.ones_like(grid_x.ravel())])

    # Map back to the source image coordinates
    src_coords = h_inv @ coords
    src_coords /= src_coords[2] # Normalize (Perspective division)

    # Reshape back to the image grid
    map_x = src_coords[0].reshape(h, w).astype(np.float32)
    map_y = src_coords[1].reshape(h, w).astype(np.float32)

    return map_x, map_y

def warp_map(frame: np.ndarray, map_x: np.ndarray, map_y: np.ndarray) -> np.ndarray:
    """Warps a frame to the top-down arena view using maps from get_warp_maps().

    Nearest-neighbor sampling keeps quantized color blobs sharp. Areas outside the camera's
    view are black.

    Args:
        frame: Full BGR camera frame.
        map_x: Source x of each warped pixel, from get_warp_maps().
        map_y: Source y of each warped pixel, from get_warp_maps().

    Returns:
        np.ndarray: Warped BGR frame, the same size as the maps (700x700 by default).
    """
    # This is significantly faster than warpPerspective for repeated transforms
    return cv2.remap(
        frame,
        map_x,
        map_y,
        interpolation=cv2.INTER_NEAREST, # Keeps clusters sharp
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0)
    )


if __name__ == "__main__":
    frame = cv2.imread('./vid_and_img_processing/sample_cage_ss.png')
    h_mat = get_homography_mat(frame)
    warped_frame = warp(frame, h_mat)
    cv2.imshow("Warped cage", warped_frame)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
    warped_frame = warp(frame, h_mat)
    cv2.imshow("Warped cage", warped_frame)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
