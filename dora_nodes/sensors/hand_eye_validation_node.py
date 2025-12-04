"""
Real-time hand-eye calibration validation node.

This Dora node validates hand-eye calibration in real-time by:
1. Receiving camera images from both top and bottom wrist cameras
2. Receiving robot end-effector pose
3. Projecting the fingertip position onto both camera views
4. Visualizing the projected fingertip with a marker overlay

This allows you to visually verify calibration quality by moving the robot
and checking if the projected fingertip matches the actual fingertip location.
"""

from dora import Node
import numpy as np
import cv2
import json
import os
from scipy.spatial.transform import Rotation
import pyarrow as pa


# Environment variables
VISUALIZE = int(os.getenv("VISUALIZE", "1"))
FINGERTIP_OFFSET = float(os.getenv("FINGERTIP_OFFSET", "0.245"))  # meters
TOP_CALIB_PATH = os.getenv("TOP_CALIB_PATH", "")
BOT_CALIB_PATH = os.getenv("BOT_CALIB_PATH", "")


class HandEyeValidator:
    def __init__(self, calibration_file: str, camera_name: str, fingertip_offset: float = 0.245):
        """
        Initialize validator for a single camera.

        Args:
            calibration_file: Path to eye_in_hand_calibration.json
            camera_name: Name of the camera (for display)
            fingertip_offset: Distance from end-effector to fingertip along Z axis (meters)
        """
        self.camera_name = camera_name

        # Load calibration data
        if not os.path.exists(calibration_file):
            raise FileNotFoundError(f"Calibration file not found: {calibration_file}")

        with open(calibration_file, 'r') as f:
            calib_data = json.load(f)

        # Extract transformation matrix (end-effector -> camera)
        self.T_ee_to_camera = np.array(calib_data['transformation_matrix'])

        # Extract camera intrinsics
        self.camera_matrix = np.array(calib_data['camera_matrix'])
        self.dist_coeffs = np.array(calib_data['distortion_coefficients'])

        # Define fingertip transformation (end-effector -> fingertip)
        self.T_ee_to_fingertip = np.array([
            [1, 0, 0, 0],
            [0, 1, 0, 0],
            [0, 0, 1, fingertip_offset],
            [0, 0, 0, 1]
        ])

        print(f"[{camera_name}] Loaded calibration from: {calibration_file}")
        print(f"[{camera_name}] Fingertip offset: {fingertip_offset*1000:.1f}mm")

        # Store latest data
        self.current_image = None
        self.current_ee_pose = None

    def project_fingertip(self, ee_pose_6d: np.ndarray) -> tuple:
        """
        Project fingertip to image coordinates given end-effector pose.

        Args:
            ee_pose_6d: End-effector pose [x, y, z, rx, ry, rz] (xyz in mm, rpy in radians)

        Returns:
            (u, v, depth): Pixel coordinates and depth in meters
        """
        # Convert from mm to meters
        ee_pose_m = ee_pose_6d.copy()
        ee_pose_m[:3] /= 1000.0

        # Point at fingertip origin in ee frame
        point_ee = self.T_ee_to_fingertip @ np.array([0, 0, 0, 1])

        # Transform to camera frame
        point_cam = self.T_ee_to_camera @ point_ee

        # Extract 3D coordinates
        x_cam, y_cam, z_cam = point_cam[:3]

        # Check if point is behind camera
        if z_cam <= 0:
            return None, None, z_cam

        # Project to image using camera intrinsics
        fx, fy = self.camera_matrix[0, 0], self.camera_matrix[1, 1]
        cx, cy = self.camera_matrix[0, 2], self.camera_matrix[1, 2]

        u = fx * x_cam / z_cam + cx
        v = fy * y_cam / z_cam + cy

        return abs(u), abs(v), z_cam
    
    def print_debug_info(self):
        """Print calibration details for debugging."""
        print(f"\n[{self.camera_name}] Calibration Debug Info:")
        print(f"  T_ee_to_camera:\n{self.T_ee_to_camera}")
        print(f"  Camera matrix:\n{self.camera_matrix}")
        print(f"  Distortion coeffs: {self.dist_coeffs}")
        print(f"  Fingertip offset: {self.T_ee_to_fingertip[2,3]*1000:.1f}mm\n")

    def visualize(self, image: np.ndarray, ee_pose_6d: np.ndarray) -> np.ndarray:
        """
        Draw projected fingertip on the image.

        Args:
            image: Camera image (BGR)
            ee_pose_6d: End-effector pose [x, y, z, rx, ry, rz]

        Returns:
            Annotated image
        """
        img_vis = image.copy()
        img_height, img_width = image.shape[:2]

        # Project fingertip
        u, v, depth = self.project_fingertip(ee_pose_6d)

        if u is not None:
            u_int, v_int = int(u), int(v)
            
            # Check if projection is within image bounds (with margin)
            margin = 50
            in_bounds = (-margin < u < img_width + margin) and (-margin < v < img_height + margin)

            if in_bounds:
                # Draw crosshair at projected location
                color = (0, 255, 0)  # Green
                thickness = 2
                size = 20

                # Draw cross
                cv2.line(img_vis, (u_int - size, v_int), (u_int + size, v_int), color, thickness)
                cv2.line(img_vis, (u_int, v_int - size), (u_int, v_int + size), color, thickness)

                # Draw circle
                cv2.circle(img_vis, (u_int, v_int), size, color, thickness)

                # Add text labels
                cv2.putText(
                    img_vis,
                    f"Fingertip (projected)",
                    (u_int + size + 5, v_int - 5),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    color,
                    2
                )

                cv2.putText(
                    img_vis,
                    f"Depth: {depth*1000:.1f}mm",
                    (u_int + size + 5, v_int + 20),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    color,
                    2
                )

                cv2.putText(
                    img_vis,
                    f"Pixel: ({u:.1f}, {v:.1f})",
                    (u_int + size + 5, v_int + 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    color,
                    2
                )
            else:
                # Projection is outside image bounds
                cv2.putText(
                    img_vis,
                    f"Fingertip OUT OF BOUNDS",
                    (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 0, 255),
                    2
                )
                cv2.putText(
                    img_vis,
                    f"Projected: ({u:.0f}, {v:.0f}) | Image: {img_width}x{img_height}",
                    (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 0, 255),
                    2
                )
                cv2.putText(
                    img_vis,
                    f"Depth: {depth*1000:.1f}mm",
                    (10, 90),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 0, 255),
                    2
                )
                print(f"[{self.camera_name}] OUT OF BOUNDS: u={u:.1f}, v={v:.1f}, depth={depth*1000:.1f}mm")
        else:
            # Point behind camera
            cv2.putText(
                img_vis,
                "Fingertip BEHIND CAMERA",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 0, 255),
                2
            )
            cv2.putText(
                img_vis,
                f"Depth: {depth*1000:.1f}mm (negative)",
                (10, 60),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 0, 255),
                2
            )
            print(f"[{self.camera_name}] BEHIND CAMERA: depth={depth*1000:.1f}mm")

        # Add camera name
        cv2.putText(
            img_vis,
            f"Camera: {self.camera_name}",
            (10, img_vis.shape[0] - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2
        )

        return img_vis


def main():
    # Check required environment variables
    if not TOP_CALIB_PATH or not BOT_CALIB_PATH:
        print("ERROR: Must set TOP_CALIB_PATH and BOT_CALIB_PATH environment variables")
        print("Example:")
        print("  TOP_CALIB_PATH=calibration_data_top_wrist/eye_in_hand_calibration.json")
        print("  BOT_CALIB_PATH=calibration_data_bot_wrist/eye_in_hand_calibration.json")
        return

    # Initialize validators for both cameras
    print("\n" + "="*60)
    print("Hand-Eye Calibration Validation Node")
    print("="*60)

    validator_top = HandEyeValidator(
        calibration_file=TOP_CALIB_PATH,
        camera_name="Top Wrist",
        fingertip_offset=FINGERTIP_OFFSET
    )

    validator_bot = HandEyeValidator(
        calibration_file=BOT_CALIB_PATH,
        camera_name="Bottom Wrist",
        fingertip_offset=FINGERTIP_OFFSET
    )

    # Print debug info for both cameras
    validator_top.print_debug_info()
    validator_bot.print_debug_info()

    print("\nValidation node ready!")
    print("Move the robot and check if the green crosshair matches the actual fingertip.")
    print("="*60 + "\n")

    # Create windows if visualization enabled
    if VISUALIZE:
        cv2.namedWindow("Top Wrist - Validation", cv2.WINDOW_NORMAL)
        cv2.namedWindow("Bottom Wrist - Validation", cv2.WINDOW_NORMAL)

    # Dora node
    node = Node()

    # State tracking
    latest_images = {'top': None, 'bot': None}
    latest_ee_pose = None
    frame_count = 0

    for event in node:
        if event["type"] == "INPUT":
            event_id = event["id"]

            if event_id == "top_image":
                try:
                    # Get image shape from metadata
                    shape = event["metadata"]["shape"]
                    # Convert PyArrow array to numpy array and reshape
                    image_data = event["value"].to_numpy()
                    image = image_data.reshape(shape)
                    latest_images['top'] = image
                except Exception as e:
                    print(f"Error processing top image: {str(e)}")
                    continue

            elif event_id == "bot_image":
                try:
                    # Get image shape from metadata
                    shape = event["metadata"]["shape"]
                    # Convert PyArrow array to numpy array and reshape
                    image_data = event["value"].to_numpy()
                    image = image_data.reshape(shape)
                    latest_images['bot'] = image
                except Exception as e:
                    print(f"Error processing bot image: {str(e)}")
                    continue

            elif event_id == "ee_pose":
                try:
                    # Convert PyArrow array to numpy array
                    ee_pose = event["value"].to_numpy()
                    latest_ee_pose = ee_pose
                except Exception as e:
                    print(f"Error processing ee pose: {str(e)}")
                    continue

            # Visualize when we have both images and pose
            if VISUALIZE and latest_ee_pose is not None:
                frame_count += 1
                
                # Print debug info every 30 frames
                if frame_count % 30 == 1:
                    print(f"\n[Frame {frame_count}] EE Pose: {latest_ee_pose}")
                    print(f"  Top image: {latest_images['top'].shape if latest_images['top'] is not None else 'None'}")
                    print(f"  Bot image: {latest_images['bot'].shape if latest_images['bot'] is not None else 'None'}")
                
                if latest_images['top'] is not None:
                    img_top_vis = validator_top.visualize(
                        latest_images['top'],
                        latest_ee_pose
                    )
                    cv2.imshow("Top Wrist - Validation", img_top_vis)

                if latest_images['bot'] is not None:
                    img_bot_vis = validator_bot.visualize(
                        latest_images['bot'],
                        latest_ee_pose
                    )
                    cv2.imshow("Bottom Wrist - Validation", img_bot_vis)

                cv2.waitKey(1)

        elif event["type"] == "STOP":
            break

    # Cleanup
    if VISUALIZE:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
