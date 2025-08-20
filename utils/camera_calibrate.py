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
            # Eye-in-hand calibration uses OpenCV's calibrateHandEye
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

            # Use cv2's calibration function with the specified method
            R_result, t_result = cv2.calibrateHandEye(
                R_robot, t_robot, R_tag, t_tag, method=0
            )

            # Create final transformation matrix
            X = np.eye(4)
            X[:3, :3] = R_result
            X[:3, 3] = t_result.flatten()

            return X

        else:
            return self._compute_eye_to_hand_p3p()

    def _compute_eye_to_hand_p3p(self):
        """Eye-to-hand calibration using P3P approach.

        This method directly correlates:
        - Tag poses in camera frame (from P3P/PnP detection)
        - End-effector poses in robot base frame (from kinematics)

        The key insight: tag moves with robot, so we can establish
        the relationship between camera and robot base coordinates
        without knowing the exact tag-to-end-effector transformation.
        """
        print("Eye-to-hand calibration using P3P approach")

        if len(self.robot_poses) < 3:
            raise ValueError("Need at least 3 pose pairs for P3P calibration")

        # Use relative motion approach similar to MATLAB's estimateWorldCameraPose
        # We'll solve for camera-to-base transformation using motion correlation

        # Method: Use relative motions between pose pairs
        # If tag moves from pose A to B, and robot moves from pose A to B,
        # these motions should be consistent through the camera-to-base transform

        relative_motions = []

        for i in range(len(self.robot_poses) - 1):
            for j in range(i + 1, len(self.robot_poses)):
                # Relative robot motion (in base frame)
                robot_rel = np.linalg.inv(self.robot_poses[i]) @ self.robot_poses[j]

                # Relative tag motion (in camera frame)
                tag_rel = np.linalg.inv(self.tag_poses[i]) @ self.tag_poses[j]

                # Store these relative motions for solving
                relative_motions.append((robot_rel, tag_rel))

        # Now solve for X such that: X @ tag_rel @ inv(X) ≈ robot_rel
        # This is the classic AX = XB formulation but using relative motions

        A_matrices = []  # robot relative motions
        B_matrices = []  # tag relative motions

        for robot_rel, tag_rel in relative_motions:
            A_matrices.append(robot_rel)
            B_matrices.append(tag_rel)

        # Convert to rotation and translation components for solving
        R_A = [A[:3, :3] for A in A_matrices]
        t_A = [A[:3, 3] for A in A_matrices]
        R_B = [B[:3, :3] for B in B_matrices]
        t_B = [B[:3, 3] for B in B_matrices]

        # Solve using least squares approach for AX = XB
        X = self._solve_axb_eye_to_hand(R_A, t_A, R_B, t_B)

        print(f"P3P-based eye-to-hand calibration completed")
        print(f"Camera-to-base translation: {X[:3, 3]}")

        return X

    def _solve_axb_eye_to_hand(self, R_A, t_A, R_B, t_B):
        """Solve AX = XB for eye-to-hand configuration using relative motions."""

        # For eye-to-hand, we solve for X (camera-to-base transform)
        # Using the constraint that relative motions should be consistent

        n = len(R_A)
        if n < 2:
            raise ValueError("Need at least 2 relative motions")

        # Step 1: Solve for rotation using Kronecker product method
        # The rotation constraint is: R_A @ R_X = R_X @ R_B
        # Which can be written as: (R_A ⊗ I - I ⊗ R_B^T) vec(R_X) = 0

        # Build the constraint matrix
        K = np.zeros((9 * n, 9))
        for i in range(n):
            row_start = i * 9
            K[row_start : row_start + 9, :] = np.kron(R_A[i], np.eye(3)) - np.kron(
                np.eye(3), R_B[i].T
            )

        # Solve using SVD - the solution is the last column of V
        U, S, Vt = np.linalg.svd(K)
        R_X_vec = Vt[-1, :]
        R_X = R_X_vec.reshape(3, 3)

        # Ensure R_X is a proper rotation matrix
        U_r, S_r, Vt_r = np.linalg.svd(R_X)
        R_X = U_r @ Vt_r
        if np.linalg.det(R_X) < 0:
            R_X = U_r @ np.diag([1, 1, -1]) @ Vt_r

        # Step 2: Solve for translation using the rotation
        # The translation constraint is: t_A + R_A @ t_X = t_X + R_X @ t_B
        # Rearranging: (R_A - I) @ t_X = t_X - R_X @ t_B
        # Which gives: (R_A - I) @ t_X = t_X - R_X @ t_B

        A_t = np.zeros((3 * n, 3))
        b_t = np.zeros(3 * n)

        for i in range(n):
            row_start = i * 3
            A_t[row_start : row_start + 3, :] = R_A[i] - np.eye(3)
            b_t[row_start : row_start + 3] = t_A[i] - R_X @ t_B[i]

        # Solve for translation using least squares
        t_X, residuals, rank, s = np.linalg.lstsq(A_t, b_t, rcond=None)

        # Construct final transformation matrix
        X = np.eye(4)
        X[:3, :3] = R_X
        X[:3, 3] = t_X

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
    pass

    # In practice, you would:
    # 1. Move robot to different poses
    # 2. Capture images at each pose
    # 3. Get robot pose from robot controller
    # 4. Add pose pairs using calibrator.add_pose_pair()
    # 5. Compute and save calibration

    # Example with dummy data:
    """
    for i in range(5):
        image = cv2.imread(f'pose_{i}.jpg')
        robot_pose = np.load(f'robot_pose_{i}.npy')  # 4x4 transformation matrix
        calibrator.add_pose_pair(image, robot_pose)

    # For eye-to-hand (camera fixed in world)
    X_eye_to_hand = calibrator.compute_eye_to_hand_calibration()
    calibrator.save_calibration('eye_to_hand_calibration.json', X_eye_to_hand, EYE_TO_HAND)

    # For eye-in-hand (camera mounted on robot)
    X_eye_in_hand = calibrator.compute_eye_in_hand_calibration()
    calibrator.save_calibration('eye_in_hand_calibration.json', X_eye_in_hand, EYE_IN_HAND)
    """


if __name__ == "__main__":
    main()
