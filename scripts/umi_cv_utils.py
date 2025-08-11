"""
Author: junhao.tu junhao.tu@astrabot.com
Date: 2025-07-23 18:26:35
LastEditors: junhao.tu junhao.tu@astrabot.com
LastEditTime: 2025-08-11 18:50:05
FilePath: /rndcode/projects/robot_data_collection/scripts/umi_cv_utils.py
Description:
"""

import numpy as np
import pyarrow as pa
from functools import wraps
import cv2
import click
import time
import yaml
from termcolor import colored
import matplotlib.pyplot as plt
import timeit
from collections import deque
import threading


class RealTimeGripperInterpolator:
    """
    Real-time interpolator for gripper state to smooth transitions and prevent sudden changes.
    """

    def __init__(
        self,
        buffer_size: int = 10,
        max_change_rate: float = 0.1,
        default_gripper_state: float = 0.0,
        interpolation_window: float = 0.5,
        enable_performance_monitoring: bool = False,
    ):
        """
        Initialize the gripper interpolator.

        Args:
            buffer_size: Number of recent gripper states to keep in buffer
            max_change_rate: Maximum allowed change per second
            default_gripper_state: Default state when no valid detection
            interpolation_window: Time window for interpolation in seconds
        """
        self.buffer_size = buffer_size
        self.max_change_rate = max_change_rate
        self.default_gripper_state = default_gripper_state
        self.interpolation_window = interpolation_window

        # State buffers
        self.gripper_buffer = deque(maxlen=buffer_size)
        self.timestamp_buffer = deque(maxlen=buffer_size)

        # Current state
        self.current_gripper_state = default_gripper_state
        self.last_update_time = time.time()

        # Thread safety
        self.lock = threading.Lock()

        # Performance monitoring for 60Hz
        self.enable_performance_monitoring = enable_performance_monitoring
        self.update_count = 0
        self.last_performance_log = time.time()

    def update(self, new_gripper_state: float, timestamp: float = None) -> float:
        """
        Update the interpolator with a new gripper state.
        Optimized for 60Hz frame rate.

        Args:
            new_gripper_state: New detected gripper state
            timestamp: Current timestamp (uses time.time() if None)

        Returns:
            float: Interpolated gripper state
        """
        if timestamp is None:
            timestamp = time.time()

        with self.lock:
            # Add to buffer
            self.gripper_buffer.append(new_gripper_state)
            self.timestamp_buffer.append(timestamp)

            # Check if we have enough data for interpolation
            if len(self.gripper_buffer) < 2:
                self.current_gripper_state = new_gripper_state
                self.last_update_time = timestamp
                return self.current_gripper_state

            # Calculate time since last update (should be ~16.67ms for 60Hz)
            dt = timestamp - self.last_update_time
            if dt <= 0:
                return self.current_gripper_state

            # Rate limiting for 60Hz (allow faster changes)
            max_change = self.max_change_rate * dt
            state_change = new_gripper_state - self.current_gripper_state

            if abs(state_change) > max_change:
                # Apply rate limiting
                if state_change > 0:
                    new_gripper_state = self.current_gripper_state + max_change
                else:
                    new_gripper_state = self.current_gripper_state - max_change

            # Enhanced interpolation for 60Hz
            if len(self.gripper_buffer) >= 6:  # At least 100ms of data at 60Hz
                # Use exponential weighted average with more recent bias
                weights = np.exp(
                    -np.arange(len(self.gripper_buffer)) * 0.3
                )  # Faster decay for 60Hz
                weights = weights / np.sum(weights)
                interpolated_state = np.average(
                    list(self.gripper_buffer), weights=weights
                )

                # Adaptive smoothing based on detection confidence
                # If recent values are stable, use more smoothing
                recent_values = list(self.gripper_buffer)[-6:]  # Last 100ms
                variance = np.var(recent_values)

                if variance < 0.01:  # Low variance, high confidence
                    alpha = min(0.3, dt / self.interpolation_window)  # More smoothing
                else:  # High variance, low confidence
                    alpha = min(0.8, dt / self.interpolation_window)  # Less smoothing

                self.current_gripper_state = (
                    1 - alpha
                ) * self.current_gripper_state + alpha * interpolated_state
            else:
                # Simple smoothing for initial frames
                alpha = min(0.5, dt / self.interpolation_window)
                self.current_gripper_state = (
                    1 - alpha
                ) * self.current_gripper_state + alpha * new_gripper_state

            self.last_update_time = timestamp

            # Performance monitoring for 60Hz
            if self.enable_performance_monitoring:
                self.update_count += 1
                current_time = time.time()
                if (
                    current_time - self.last_performance_log >= 5.0
                ):  # Log every 5 seconds
                    fps = self.update_count / (current_time - self.last_performance_log)
                    print(
                        f"[GripperInterpolator] Performance: {fps:.1f} FPS, Buffer: {len(self.gripper_buffer)}"
                    )
                    self.update_count = 0
                    self.last_performance_log = current_time

            return self.current_gripper_state

    def get_smoothed_state(self) -> float:
        """
        Get the current smoothed gripper state.

        Returns:
            float: Current interpolated gripper state
        """
        with self.lock:
            return self.current_gripper_state

    def reset(self, gripper_state: float = None):
        """
        Reset the interpolator to a specific state.

        Args:
            gripper_state: State to reset to (uses default if None)
        """
        with self.lock:
            if gripper_state is None:
                gripper_state = self.default_gripper_state

            self.gripper_buffer.clear()
            self.timestamp_buffer.clear()
            self.current_gripper_state = gripper_state
            self.last_update_time = time.time()


# Global interpolator instance optimized for 60Hz frame rate
_gripper_interpolator = RealTimeGripperInterpolator(
    buffer_size=30,  # Keep more samples for 60Hz (0.5 seconds of data)
    max_change_rate=2.0,  # Allow faster changes for 60Hz
    default_gripper_state=0.0,
    interpolation_window=0.1,  # Shorter window for faster response at 60Hz
    enable_performance_monitoring=True,  # Monitor performance at 60Hz
)


def image_check(shape: tuple):
    def decorator(func):
        @wraps(func)
        def wrapper(image: np.ndarray | pa.Array, *args, **kwargs):
            # Convert pyarrow.Array to numpy
            if isinstance(image, pa.Array):
                image = image.to_numpy()

            # Ensure it's a numpy array
            if not isinstance(image, np.ndarray):
                raise TypeError("Image must be a NumPy array or PyArrow Array.")

            # Attempt reshape if flat with known channel count
            if image.ndim == 1 and shape[-1] == 3:
                if image.size % 3 != 0:
                    raise ValueError("Flat image array size is not divisible by 3.")
                image = image.reshape((-1, 3))

            # Validate shape ends with desired channel dimension
            if image.shape[-1] != shape[-1]:
                raise ValueError(
                    f"Image must end with shape[-1]={shape[-1]}, got {image.shape}"
                )

            return func(image, *args, **kwargs)

        return wrapper

    return decorator


@image_check(shape=(..., 3))
def detect_gripper_from_image(
    image: np.ndarray,
    camera_info: dict,
    marker_length: float = 16.0,
    umi_min_width: float = 45.0,
    umi_max_width: float = 130.0,
    # wsg_min_width: float = 45.0,
    # wsg_max_width: float = 145.0,
    if_debug: bool = False,
    use_interpolation: bool = True,
    interpolator: RealTimeGripperInterpolator = None,
) -> float:
    """
    Detect the gripper from the image using ArUco markers with real-time interpolation.

    Args:
        image (np.ndarray): The input image.
        camera_info (dict): Camera intrinsics with 'camera_matrix' and 'distortion_coefficients'.
        marker_length (float): Physical size of ArUco marker (in mm).
        umi_max_width (float): Maximum width of UMI gripper (in mm).
        wsg_max_width (float): Maximum width of WSG gripper (in mm).
        if_debug (bool): Whether to visualize marker detection and distance.
        use_interpolation (bool): Whether to use real-time interpolation for smooth transitions.
        interpolator (RealTimeGripperInterpolator): Custom interpolator instance. If None and use_interpolation is True, uses global interpolator.

    Returns:
        float: Gripper state in [0, 1] based on real-world distance between two markers.
    """

    # Intrinsics
    K = np.array(camera_info["camera_matrix"]).reshape(3, 3)
    D = np.array(camera_info["distortion_coefficients"])

    # Undistort image
    h, w = image.shape[:2]
    new_K, _ = cv2.getOptimalNewCameraMatrix(K, D, (w, h), 1, (w, h))
    # undistorted = cv2.undistort(image, K, D, None, new_K)

    # ArUco detection
    aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    aruco_params = cv2.aruco.DetectorParameters()
    detector = cv2.aruco.ArucoDetector(aruco_dict, aruco_params)
    corners, ids, _ = detector.detectMarkers(image)

    if ids is None or len(ids) < 2:
        print(colored("Less than two ArUco markers detected.", "red"))
        if use_interpolation:
            # Use interpolated state when detection fails
            if interpolator is not None:
                return interpolator.get_smoothed_state()
            else:
                return _gripper_interpolator.get_smoothed_state()
        return 0.0

    # Pose estimation
    try:
        rvecs, tvecs, _ = cv2.aruco.estimatePoseSingleMarkers(
            corners, marker_length, K, D
        )
        if len(tvecs) < 2:
            print(colored("Failed to estimate pose for at least 2 markers.", "red"))
            if use_interpolation:
                if interpolator is not None:
                    return interpolator.get_smoothed_state()
                else:
                    return _gripper_interpolator.get_smoothed_state()
            return 0.0
        tvec1, tvec2 = tvecs[0][0], tvecs[1][0]
    except Exception as e:
        print(colored(f"Error in pose estimation: {e}", "red"))
        if use_interpolation:
            if interpolator is not None:
                return interpolator.get_smoothed_state()
            else:
                return _gripper_interpolator.get_smoothed_state()
        return 0.0

    # Distance calculation
    try:
        real_distance = np.linalg.norm(tvec1 - tvec2)
        gripper_state = np.clip(
            (umi_max_width - real_distance) / (umi_max_width - umi_min_width), 0.0, 1.0
        )
    except Exception as e:
        print(colored(f"Error in distance calculation: {e}", "red"))
        if use_interpolation:
            if interpolator is not None:
                return interpolator.get_smoothed_state()
            else:
                return _gripper_interpolator.get_smoothed_state()
        return 0.0

    # Apply real-time interpolation if enabled
    if use_interpolation:
        if interpolator is not None:
            gripper_state = interpolator.update(gripper_state)
        else:
            gripper_state = _gripper_interpolator.update(gripper_state)

    if if_debug:
        vis = image.copy()
        cv2.aruco.drawDetectedMarkers(vis, corners, ids)

        for i in range(min(2, len(corners))):
            cv2.drawFrameAxes(vis, K, D, rvecs[i], tvecs[i], marker_length * 0.5)

        center1 = tuple(np.mean(corners[0][0], axis=0).astype(int))
        center2 = tuple(np.mean(corners[1][0], axis=0).astype(int))
        cv2.line(vis, center1, center2, (0, 255, 0), 2)
        cv2.putText(
            vis,
            f"{real_distance:.1f} mm",
            (center1[0] + 200, center1[1]),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 0, 0),
            2,
        )

        print(colored(f"Detected gripper distance: {real_distance:.1f} mm", "green"))
        print(colored(f"Normalized gripper state: {gripper_state:.2f}", "cyan"))

        # Show using matplotlib (non-blocking)
        vis_rgb = cv2.cvtColor(vis, cv2.COLOR_BGR2RGB)
        plt.imshow(vis_rgb)
        plt.title(f"Gripper State: {gripper_state:.2f}")
        plt.axis("off")
        plt.tight_layout()
        plt.show()

    return float(gripper_state)


def reset_gripper_interpolator(gripper_state: float = None):
    """
    Reset the global gripper interpolator.

    Args:
        gripper_state: State to reset to (uses default if None)
    """
    global _gripper_interpolator
    _gripper_interpolator.reset(gripper_state)


def create_gripper_interpolator(
    buffer_size: int = 30,
    max_change_rate: float = 2.0,
    default_gripper_state: float = 0.0,
    interpolation_window: float = 0.1,
    enable_performance_monitoring: bool = False,
) -> RealTimeGripperInterpolator:
    """
    Create a new gripper interpolator instance for independent gripper detection.

    Args:
        buffer_size: Number of recent gripper states to keep in buffer (default optimized for 60Hz)
        max_change_rate: Maximum allowed change per second (default optimized for 60Hz)
        default_gripper_state: Default state when no valid detection
        interpolation_window: Time window for interpolation in seconds (default optimized for 60Hz)
        enable_performance_monitoring: Whether to enable performance monitoring

    Returns:
        RealTimeGripperInterpolator: New interpolator instance
    """
    return RealTimeGripperInterpolator(
        buffer_size=buffer_size,
        max_change_rate=max_change_rate,
        default_gripper_state=default_gripper_state,
        interpolation_window=interpolation_window,
        enable_performance_monitoring=enable_performance_monitoring,
    )


@click.command()
@click.option(
    "--chessboard-size",
    nargs=2,
    type=int,
    default=(10, 7),
    metavar="<width> <height>",
    show_default=True,
    help="Number of inner corners per chessboard row and column",
)
@click.option(
    "--square-size",
    type=float,
    default=23,
    show_default=True,
    help="Chessboard square size in mm",
)
@click.option(
    "--show-corners/--no-show-corners",
    default=True,
    show_default=True,
    help="Show detected corners",
)
@click.option(
    "--max-images",
    type=int,
    default=20,
    show_default=True,
    help="Maximum number of images to capture",
)
def calibrate_camera(chessboard_size, square_size, show_corners, max_images):
    """
    Two-stage camera calibration:
    1. Take exactly #max_images images by pressing Enter to save each.
    2. Automatically proceed to calibration using these 15 images.
    """
    print("Two-stage Camera Calibration")
    print(f"Chessboard inner corners: {chessboard_size}")
    print(f"Chessboard square size: {square_size} mm")
    print("Instructions:")
    print(
        f"  - Press Enter to capture and save a frame for calibration ({max_images} required)."
    )
    print("  - Press 'q' to quit early.")
    print("-" * 30)

    images = []  # Saved images for calibration
    max_retries = 100
    retries = 0
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not open camera.")
        return

    print("Camera opened. Ready to capture frames.")
    while len(images) < max_images and retries < max_retries:
        ret, img = cap.read()
        if not ret:
            print("Warning: Could not read frame from camera.")
            time.sleep(0.1)
            retries += 1
            continue
        retries = 0
        h, w = img.shape[:2]
        scale_factor = 800 / w if w > 800 else 1.0
        display_img = cv2.resize(img, None, fx=scale_factor, fy=scale_factor)
        cv2.imshow("Camera Preview", display_img)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            print("Quitting without calibration.")
            cap.release()
            cv2.destroyAllWindows()
            return
        elif key == 13 or key == 10:  # Enter key (cross-platform)
            images.append(img.copy())
            print(f"Captured frame {len(images)}/{max_images} for calibration.")
            # Give a short visual feedback
            cv2.waitKey(200)
    print(f"\n{max_images} images captured. Proceeding to calibration...")
    cap.release()
    cv2.destroyAllWindows()

    # Only now do detection and calibration
    objp = np.zeros((chessboard_size[0] * chessboard_size[1], 3), np.float32)
    objp[:, :2] = np.mgrid[0 : chessboard_size[0], 0 : chessboard_size[1]].T.reshape(
        -1, 2
    )
    objp = objp * square_size
    objpoints = []  # 3D points in real world space
    imgpoints = []  # 2D points in image plane.
    image_size = None

    print("\nDetecting chessboard corners in saved frames...")
    for idx, img in enumerate(images):
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        if image_size is None:
            image_size = gray.shape[::-1]
        found, corners = cv2.findChessboardCorners(
            gray,
            chessboard_size,
            cv2.CALIB_CB_ADAPTIVE_THRESH
            + cv2.CALIB_CB_FAST_CHECK
            + cv2.CALIB_CB_NORMALIZE_IMAGE,
        )
        if found:
            objpoints.append(objp)
            criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
            corners2 = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
            imgpoints.append(corners2)
            print(f"  [Valid] Frame {idx + 1}: Corners found!")
            if show_corners:
                cv2.drawChessboardCorners(img, chessboard_size, corners2, found)
                h, w = img.shape[:2]
                scale_factor = 800 / w if w > 800 else 1.0
                display_img = cv2.resize(img, None, fx=scale_factor, fy=scale_factor)
                cv2.imshow("Detected Corners", display_img)
                cv2.waitKey(200)
        else:
            print(f"  [Invalid] Frame {idx + 1}: No corners detected.")
    if show_corners:
        cv2.destroyAllWindows()

    if len(objpoints) < 5:
        print(
            "\nError: Not enough valid images for calibration (less than 5). Please provide more clear chessboard images."
        )
        return

    print(f"\nCalibrating camera using {len(objpoints)} valid images...")
    ret, mtx, dist, rvecs, tvecs = cv2.calibrateCamera(
        objpoints, imgpoints, image_size, None, None
    )

    if ret:
        print("\nCalibration successful!")
        print("=" * 50)
        print("Camera Intrinsic Matrix:")
        print(np.round(mtx, 4))
        print("\nDistortion Coefficients:")
        print(np.round(dist, 4))
        print("=" * 50)
        mean_error = 0
        for i in range(len(objpoints)):
            imgpoints2, _ = cv2.projectPoints(
                objpoints[i], rvecs[i], tvecs[i], mtx, dist
            )
            error = cv2.norm(imgpoints[i], imgpoints2, cv2.NORM_L2) / len(imgpoints2)
            mean_error += error
        reprojection_error = mean_error / len(objpoints)
        print(f"\nMean Reprojection Error: {reprojection_error:.4f} pixels")
        print("(The closer this value is to 0, the more accurate the calibration)")
        data = {"camera_matrix": mtx.tolist(), "distortion_coefficients": dist.tolist()}
        with open("camera_info.yaml", "w") as f:
            yaml.dump(data, f, sort_keys=False)
        print(
            "\nCalibration results have been saved to 'camera_info.yaml' in OpenCV YAML format."
        )
    else:
        print(
            "\nCalibration failed. Please check the chessboard parameters and image quality."
        )


def test_detect_gripper_from_image():
    image = cv2.imread(
        "/home/house1/junhao/rndcode/projects/robot_data_collection/scripts/test2.png"
    )
    camera_info = yaml.load(
        open(
            "/home/house1/junhao/rndcode/projects/robot_data_collection/config/umi/camera_info.yaml"
        ),
        Loader=yaml.SafeLoader,
    )
    image = np.array(image)
    detect_gripper_from_image(image, camera_info, if_debug=True)


def test_detect_gripper_from_image_with_interpolation():
    image = cv2.imread(
        "/home/house1/junhao/rndcode/projects/robot_data_collection/scripts/test2.png"
    )
    camera_info = yaml.load(
        open(
            "/home/house1/junhao/rndcode/projects/robot_data_collection/config/umi/camera_info.yaml"
        ),
        Loader=yaml.SafeLoader,
    )
    image = np.array(image)
    detect_gripper_from_image(image, camera_info, if_debug=True, use_interpolation=True)


def test_multiple_interpolators():
    """Test that multiple interpolator instances work independently."""
    # Create two separate interpolator instances
    interpolator_left = create_gripper_interpolator(enable_performance_monitoring=False)
    interpolator_right = create_gripper_interpolator(
        enable_performance_monitoring=False
    )

    # Test that they maintain independent states
    left_state = interpolator_left.update(0.8)
    right_state = interpolator_right.update(0.2)

    print(f"Left interpolator state: {left_state:.3f}")
    print(f"Right interpolator state: {right_state:.3f}")

    # Update them with different values
    left_state = interpolator_left.update(0.9)
    right_state = interpolator_right.update(0.1)

    print(f"Left interpolator state after update: {left_state:.3f}")
    print(f"Right interpolator state after update: {right_state:.3f}")

    # Verify they are different
    assert abs(left_state - right_state) > 0.1, (
        "Interpolators should maintain independent states"
    )
    print("✓ Multiple interpolator instances work independently!")


if __name__ == "__main__":
    # 60fps takes 0.047 seconds at house1
    duration = timeit.timeit(
        test_detect_gripper_from_image_with_interpolation, number=10
    )
    print(f"Average time per call: {duration / 10:.6f} seconds")
