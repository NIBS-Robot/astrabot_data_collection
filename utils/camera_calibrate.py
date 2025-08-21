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


class HandEyeCalibrator:
    def __init__(self, camera_matrix, dist_coeffs):
        """Initialize the hand-eye calibrator.

        Args:
            camera_matrix: 3x3 camera intrinsic matrix
            dist_coeffs: Camera distortion coefficients
        """
        self.camera_matrix = camera_matrix
        self.dist_coeffs = dist_coeffs
        self.detector = apriltag.Detector(families="tag36h11")

        # Lists to store transformations
        self.robot_poses = []  # Robot base to end-effector
        self.tag_poses = []  # Camera to tag

    def detect_tag(self, image, tag_size=0.058):
        """Detect AprilTag and estimate its pose.

        Args:
            image: Input image
            tag_size: Size of the tag in meters

        Returns:
            transformation: 4x4 transformation matrix from camera to tag
        """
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

    def add_pose_pair(self, image, robot_pose, tag_size):
        """Add a new pose pair for calibration.

        Args:
            image: Current camera image
            robot_pose: 4x4 transformation matrix from robot base to end-effector
            tag_size: Size of the tag in meters

        Returns:
            bool: True if pose pair was successfully added
        """
        tag_pose = self.detect_tag(image, tag_size)
        if tag_pose is None:
            return False

        self.robot_poses.append(robot_pose)
        self.tag_poses.append(tag_pose)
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

            for robot_pose, tag_pose in zip(self.robot_poses, self.tag_poses):
                R_robot.append(robot_pose[:3, :3])
                t_robot.append(robot_pose[:3, 3])
                R_tag.append(tag_pose[:3, :3])
                t_tag.append(tag_pose[:3, 3])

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

            for robot_pose, tag_pose in zip(self.robot_poses, self.tag_poses):
                R_robot.append(robot_pose[:3, :3])
                t_robot.append(robot_pose[:3, 3])
                R_tag.append(tag_pose[:3, :3])
                t_tag.append(tag_pose[:3, 3])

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


def main():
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

    # Initialize calibrator
    calibrator = HandEyeCalibrator(camera_matrix, dist_coeffs)

    # Calibration data paths
    base_path = "/home/qtus/calibration_data"
    tag_size = 0.06  # Tag size in meters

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
            success = calibrator.add_pose_pair(image, robot_pose, tag_size)
            if success:
                print(
                    f"Added pose pair {i + 1}/{min_files}: {os.path.basename(image_path)}"
                )
            else:
                print(
                    f"Failed to add pose pair {i + 1}: tag not detected in {os.path.basename(image_path)}"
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
