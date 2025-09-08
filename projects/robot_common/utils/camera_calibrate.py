"""
Author: JihaiZhao jihai518@gmail.com
Date: 2025-03-18 17:32:01
LastEditors: JihaiZhao jihai518@gmail.com
LastEditTime: 2025-06-02 17:54:43
FilePath: /code/projects/robot_learning/robot_learning/utils/camera_calibrate.py
Description: support hand-eye calibration (for both eye in hand and eye to hand)
"""

# Import required modules
import cv2
import numpy as np

# Hand-eye calibration implementation
import pupil_apriltags as apriltag
import json

# Some default camera matrix and distortion coefficients for testing
MATRIX = np.array(
    [
        [653.3226928710938, 0.0, 644.3838500976562],
        [0.0, 653.3226928710938, 360.13995361328125],
        [0.0, 0.0, 1.0],
    ],
    dtype=np.float32,
)
DISTORTION = np.zeros((4, 1), dtype=np.float32)

# Constants for calibration type
EYE_IN_HAND = "eye_in_hand"
EYE_TO_HAND = "eye_to_hand"

# Constants for target type
TARGET_APRILTAG = "apriltag"
TARGET_CHESSBOARD = "chessboard"


class HandEyeCalibrator:
    def __init__(self, camera_matrix, dist_coeffs, target_type=TARGET_APRILTAG):
        """Initialize the hand-eye calibrator.

        Args:
            camera_matrix: 3x3 camera intrinsic matrix
            dist_coeffs: Camera distortion coefficients
            target_type: Type of calibration target (TARGET_APRILTAG or TARGET_CHESSBOARD)
        """
        self.camera_matrix = camera_matrix
        self.dist_coeffs = dist_coeffs
        self.target_type = target_type

        if target_type == TARGET_APRILTAG:
            self.detector = apriltag.Detector(families="tag36h11")

        # Lists to store transformations
        self.robot_poses = []  # Robot base to end-effector
        self.target_poses = []  # Camera to target (tag or chessboard)

    def detect_target(
        self, image, target_size=0.058, chessboard_size=(9, 6), square_size=0.025
    ):
        """Detect calibration target (AprilTag or chessboard) and estimate its pose.

        Args:
            image: Input image
            target_size: Size of the AprilTag in meters (ignored for chessboard)
            chessboard_size: Tuple of (cols, rows) for chessboard pattern
            square_size: Size of each chessboard square in meters

        Returns:
            transformation: 4x4 transformation matrix from camera to target
        """
        if self.target_type == TARGET_APRILTAG:
            return self._detect_apriltag(image, target_size)
        elif self.target_type == TARGET_CHESSBOARD:
            return self._detect_chessboard(image, chessboard_size, square_size)
        else:
            raise ValueError(f"Unknown target type: {self.target_type}")

    def _detect_apriltag(self, image, tag_size):
        """Detect AprilTag and estimate its pose."""
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        # Get camera parameters in the format expected by the detector
        fx, fy = self.camera_matrix[0, 0], self.camera_matrix[1, 1]
        cx, cy = self.camera_matrix[0, 2], self.camera_matrix[1, 2]
        camera_params = [fx, fy, cx, cy]

        # Detect tags with pose estimation
        results = self.detector.detect(
            gray, estimate_tag_pose=True, camera_params=camera_params, tag_size=tag_size
        )

        if not results:
            return None

        # Get the first detected tag
        tag = results[0]

        # Get pose information directly from detector
        pose_m = np.eye(4)
        pose_m[:3, :3] = tag.pose_R
        pose_m[:3, 3] = tag.pose_t.flatten()

        return pose_m

    def _detect_chessboard(self, image, chessboard_size, square_size):
        """Detect chessboard and estimate its pose."""
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        # Find chessboard corners
        ret, corners = cv2.findChessboardCorners(gray, chessboard_size, None)

        if not ret:
            return None

        # Refine corner positions
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
        corners_refined = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)

        # Generate 3D object points for the chessboard
        # Chessboard coordinate system: origin at top-left corner, Z=0
        objp = np.zeros((chessboard_size[0] * chessboard_size[1], 3), np.float32)
        objp[:, :2] = np.mgrid[
            0 : chessboard_size[0], 0 : chessboard_size[1]
        ].T.reshape(-1, 2)
        objp *= square_size

        # Solve PnP to get pose
        success, rvec, tvec = cv2.solvePnP(
            objp, corners_refined, self.camera_matrix, self.dist_coeffs
        )

        if not success:
            return None

        # Convert rotation vector to rotation matrix
        R, _ = cv2.Rodrigues(rvec)

        # Create transformation matrix
        pose_m = np.eye(4)
        pose_m[:3, :3] = R
        pose_m[:3, 3] = tvec.flatten()

        return pose_m

    # Keep backward compatibility
    def detect_tag(self, image, tag_size=0.058):
        """Deprecated: Use detect_target instead."""
        return self.detect_target(image, tag_size)

    def add_pose_pair(
        self,
        image,
        robot_pose,
        target_size=0.058,
        chessboard_size=(9, 6),
        square_size=0.025,
    ):
        """Add a new pose pair for calibration.

        Args:
            image: Current camera image
            robot_pose: 4x4 transformation matrix from robot base to end-effector
            target_size: Size of the AprilTag in meters (ignored for chessboard)
            chessboard_size: Tuple of (cols, rows) for chessboard pattern
            square_size: Size of each chessboard square in meters

        Returns:
            bool: True if pose pair was successfully added
        """
        target_pose = self.detect_target(
            image, target_size, chessboard_size, square_size
        )
        if target_pose is None:
            return False

        self.robot_poses.append(robot_pose)
        self.target_poses.append(target_pose)
        return True

    def compute_calibration(self, calibration_type):
        """Compute the hand-eye calibration.

        Args:
            calibration_type: Either EYE_IN_HAND or EYE_TO_HAND
            method: OpenCV calibration method (only used for EYE_IN_HAND)

        Returns:
            X: 4x4 transformation matrix
               - For EYE_TO_HAND: camera to robot base transformation
               - For EYE_IN_HAND: camera to end-effector transformation
        """
        if len(self.robot_poses) < 3:
            raise ValueError("Need at least 3 pose pairs for calibration")

        print(f"calibration_type: {calibration_type}")
        if calibration_type == EYE_IN_HAND or calibration_type == "EYE_IN_HAND":
            print("Eye-in-hand calibration")
            # Convert poses to rotation and translation components
            R_robot = []
            t_robot = []
            R_tag = []
            t_tag = []

            for robot_pose, target_pose in zip(self.robot_poses, self.target_poses):
                R_robot.append(robot_pose[:3, :3])
                t_robot.append(robot_pose[:3, 3])
                R_tag.append(target_pose[:3, :3])
                t_tag.append(target_pose[:3, 3])

            # Use cv2's calibration function with method suitable for eye-in-hand
            R_result, t_result = cv2.calibrateHandEye(
                R_robot, t_robot, R_tag, t_tag, cv2.CALIB_HAND_EYE_TSAI
            )

            # Create final transformation matrix
            X = np.eye(4)
            X[:3, :3] = R_result
            X[:3, 3] = t_result.flatten()

            return X

        elif calibration_type == EYE_TO_HAND or calibration_type == "EYE_TO_HAND":
            print("Eye-to-hand calibration")
            # For eye-to-hand, we need to prepare the data differently
            # The relationship is: X * B_i = A_i * X where X is camera-to-base transform
            # We need to compute relative motions between poses

            R_robot = []
            t_robot = []
            R_tag = []
            t_tag = []

            for robot_pose, target_pose in zip(self.robot_poses, self.target_poses):
                R_robot.append(robot_pose[:3, :3])
                t_robot.append(robot_pose[:3, 3])
                R_tag.append(target_pose[:3, :3])
                t_tag.append(target_pose[:3, 3])

            R_robot_inv = [R.T for R in R_robot]
            # For translation vectors:
            t_robot_inv = [-R.T @ t for R, t in zip(R_robot, t_robot)]

            # Use cv2's calibration function with method suitable for eye-to-hand
            R_result, t_result = cv2.calibrateHandEye(
                R_robot_inv, t_robot_inv, R_tag, t_tag, cv2.CALIB_HAND_EYE_TSAI
            )

            # Create final transformation matrix
            X = np.eye(4)
            X[:3, :3] = R_result
            X[:3, 3] = t_result.flatten()

            return X

    def save_calibration(self, filename, transformation, calibration_type=EYE_TO_HAND):
        """Save calibration results to a file.

        Args:
            filename: Output JSON filename
            transformation: 4x4 transformation matrix to save
            calibration_type: Type of calibration performed
        """
        data = {
            "transformation_matrix": transformation.tolist(),
            "camera_matrix": self.camera_matrix.tolist(),
            "distortion_coefficients": self.dist_coeffs.tolist(),
            "calibration_type": calibration_type,
        }

        with open(filename, "w") as f:
            json.dump(data, f, indent=4)


def main(target_type=TARGET_APRILTAG):
    # Camera calibration parameters
    camera_matrix = np.array(
        [
            [731.6680297851562, 0.0, 627.3653564453125],
            [0.0, 731.6680297851562, 369.9858703613281],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float32,
    )
    dist_coeffs = np.zeros((4, 1), dtype=np.float32)

    # Initialize calibrator with specified target type
    calibrator = HandEyeCalibrator(camera_matrix, dist_coeffs, target_type)

    # Calibration data paths
    base_path = "/home/qtus/Downloads/calibration_data"

    # Target-specific parameters
    if target_type == TARGET_APRILTAG:
        target_size = 0.06  # Tag size in meters
        chessboard_size = None
        square_size = None
        print("Using AprilTag calibration target")
    else:  # TARGET_CHESSBOARD
        target_size = None
        chessboard_size = (9, 6)  # 9x6 chessboard pattern
        square_size = 0.025  # 25mm squares
        print(
            f"Using chessboard calibration target: {chessboard_size[0]}x{chessboard_size[1]}, square size: {square_size}m"
        )

    # Load all images and poses from directories
    import os
    import glob

    images_path = f"{base_path}/images"
    poses_path = f"{base_path}/poses"

    # Get all PNG files in images directory
    image_files = glob.glob(os.path.join(images_path, "*.png"))
    image_files.sort()  # Sort to ensure consistent ordering

    # Get all NPY files in poses directory
    pose_files = glob.glob(os.path.join(poses_path, "*.npy"))
    pose_files.sort()  # Sort to ensure consistent ordering

    # Check if we have matching number of files
    if len(image_files) != len(pose_files):
        print(f"Warning: Found {len(image_files)} images but {len(pose_files)} poses")
        min_files = min(len(image_files), len(pose_files))
    else:
        min_files = len(image_files)

    print(f"Loading {min_files} pose pairs...")

    # Load all available pose pairs
    for i in range(min_files):
        image_path = image_files[i]
        pose_path = pose_files[i]

        # Load image and pose
        image = cv2.imread(image_path)
        robot_pose = np.load(pose_path)

        if image is not None and robot_pose is not None:
            if target_type == TARGET_APRILTAG:
                success = calibrator.add_pose_pair(
                    image, robot_pose, target_size=target_size
                )
            else:
                success = calibrator.add_pose_pair(
                    image,
                    robot_pose,
                    chessboard_size=chessboard_size,
                    square_size=square_size,
                )

            if success:
                print(
                    f"Added pose pair {i + 1}/{min_files}: {os.path.basename(image_path)}"
                )
            else:
                target_name = "tag" if target_type == TARGET_APRILTAG else "chessboard"
                print(
                    f"Failed to add pose pair {i + 1}: {target_name} not detected in {os.path.basename(image_path)}"
                )
        else:
            print(
                f"Failed to load data for pose {i + 1}: {os.path.basename(image_path)} or {os.path.basename(pose_path)}"
            )

    # Compute eye-to-hand calibration
    if len(calibrator.robot_poses) >= 3:
        X_eye_to_hand = calibrator.compute_calibration(EYE_TO_HAND)
        print(f"X_eye_to_hand: {X_eye_to_hand}")
        calibrator.save_calibration(
            "eye_to_hand_calibration.json", X_eye_to_hand, EYE_TO_HAND
        )
        print("Eye-to-hand calibration completed and saved")
    else:
        print("Not enough pose pairs for calibration")


if __name__ == "__main__":
    main()
