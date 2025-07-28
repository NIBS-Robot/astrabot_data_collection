"""
Author: junhao.tu junhao.tu@astrabot.com
Date: 2025-07-23 18:26:35
LastEditors: junhao.tu junhao.tu@astrabot.com
LastEditTime: 2025-07-24 14:39:06
FilePath: /rndcode/projects/robot_data_collection/scripts/cv_utils.py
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
    umi_max_width: float = 127.0,
    wsg_max_width: float = 145.0,
    if_debug: bool = False,
) -> float:
    """
    Detect the gripper from the image using ArUco markers.

    Args:
        image (np.ndarray): The input image.
        camera_info (dict): Camera intrinsics with 'camera_matrix' and 'distortion_coefficients'.
        marker_length (float): Physical size of ArUco marker (in mm).
        umi_max_width (float): Maximum width of UMI gripper (in mm).
        wsg_max_width (float): Maximum width of WSG gripper (in mm).
        if_debug (bool): Whether to visualize marker detection and distance.

    Returns:
        float: Gripper state in [0, 1] based on real-world distance between two markers.
    """
    # Gripper parameters
    width_ratio = wsg_max_width / umi_max_width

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
        return 0.0

    # Pose estimation
    rvecs, tvecs, _ = cv2.aruco.estimatePoseSingleMarkers(corners, marker_length, K, D)
    tvec1, tvec2 = tvecs[0][0], tvecs[1][0]

    # Distance calculation
    real_distance = np.linalg.norm(tvec1 - tvec2)
    gripper_state = np.clip(1 - real_distance * width_ratio / wsg_max_width, 0.0, 1.0)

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
    detect_gripper_from_image(image, camera_info, if_debug=True)


if __name__ == "__main__":
    # 60fps takes 0.047 seconds at house1
    duration = timeit.timeit(test_detect_gripper_from_image, number=10000)
    print(f"Average time per call: {duration / 10:.6f} seconds")
