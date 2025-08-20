import cv2
import numpy as np
import yaml
from robot_data_collection.umi.common.cv_utils import detect_tags_and_estimate_poses

# 1. calibrate intrinsic matrix of the camera {K_right_camera} / {D_right_camera}
# 2. detect the tag at right finger and get {T_tag_to_camera_frame}
# 3. measured the coodinates of the right finger tip at the tag frame {T_right_finger_tip_to_tag_frame}
# 4. output the transformation matrix {T_right_finger_tag_to_camera_frame}
# 5. plot finger tip at camera image


def run_realtime_detection(camera_info_path: str, camera_index: int = 0):
    # 1. Load camera parameters
    try:
        with open(camera_info_path) as f:
            camera_info = yaml.safe_load(f)
    except FileNotFoundError:
        print(f"Error: Camera configuration file not found at {camera_info_path}")
        return

    K = np.array(camera_info["camera_matrix"]).reshape(3, 3)
    D = np.array(camera_info["distortion_coefficients"])
    marker_length = 16.0  # mm

    # --- Configuration section ---
    # Define which ID corresponds to which gripper. Please modify according to your physical Tags.
    TAG_TO_GRIPPER_ID = {
        0: "left",  # Assume ID 0 is left gripper
        1: "right",  # Assume ID 1 is right gripper
    }

    # Define 3D offset of each gripper tip relative to its corresponding Tag (x, y, z)
    TIP_OFFSETS_IN_TAG_FRAME = {
        "left": np.array([22.0, 114.0, -15.0], dtype=np.float32),
        "right": np.array([-22.0, 114.0, -15.0], dtype=np.float32),
    }

    # Define different display colors for different grippers (B, G, R)
    GRIPPER_COLORS = {
        "left": (0, 255, 0),  # Green
        "right": (255, 0, 0),  # Blue
    }
    # --- Configuration end ---

    # 2. Initialize camera
    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        print(f"Error: Unable to open camera {camera_index}")
        return

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Unable to receive frame, exiting...")
            break

        # 3. Detect all Tags and estimate poses
        corners, ids, rvecs, tvecs = detect_tags_and_estimate_poses(
            frame, K, D, marker_length
        )

        vis = frame.copy()
        tip_poses_in_camera = {}  # Store calculated tip pose matrices

        # 4. Process each detected Tag
        if ids is not None:
            for i in range(len(ids)):
                tag_id = ids[i][0]

                # Check if this Tag ID is one of our defined gripper Tags
                if tag_id in TAG_TO_GRIPPER_ID:
                    gripper_name = TAG_TO_GRIPPER_ID[tag_id]
                    p_tip_in_tag_frame = TIP_OFFSETS_IN_TAG_FRAME[gripper_name]
                    color = GRIPPER_COLORS[gripper_name]

                    rvec_tag = rvecs[i]
                    tvec_tag = tvecs[i]

                    # Visualize the Tag itself
                    cv2.aruco.drawDetectedMarkers(vis, corners[i : i + 1])
                    cv2.drawFrameAxes(
                        vis, K, D, rvec_tag, tvec_tag, marker_length * 0.75, 2
                    )

                    # --- Calculate and visualize corresponding gripper tip coordinate system ---
                    # a. Calculate 4x4 matrix from Tag to camera
                    R_tag_to_camera, _ = cv2.Rodrigues(rvec_tag)
                    T_tag_to_camera = np.eye(4)
                    T_tag_to_camera[:3, :3] = R_tag_to_camera
                    T_tag_to_camera[:3, 3] = tvec_tag.flatten()

                    # b. Calculate 4x4 matrix from gripper tip to Tag (pure translation)
                    T_tip_to_tag = np.eye(4)
                    T_tip_to_tag[:3, 3] = p_tip_in_tag_frame

                    # c. Calculate final gripper tip to camera 4x4 matrix
                    T_tip_to_camera = T_tag_to_camera @ T_tip_to_tag
                    tip_poses_in_camera[gripper_name] = T_tip_to_camera

                    # d. Extract rvec and tvec for drawing
                    R_tip = T_tip_to_camera[:3, :3]
                    tvec_tip = T_tip_to_camera[:3, 3]
                    rvec_tip, _ = cv2.Rodrigues(R_tip)

                    # e. Draw gripper tip coordinate system
                    cv2.drawFrameAxes(vis, K, D, rvec_tip, tvec_tip, 10.0, 3)

                    # f. Add text label
                    label_pos_2d, _ = cv2.projectPoints(
                        tvec_tip, np.zeros(3), np.zeros(3), K, D
                    )
                    label_pos_2d = tuple(label_pos_2d[0][0].astype(int))
                    cv2.putText(
                        vis,
                        f"{gripper_name.capitalize()} Tip",
                        (label_pos_2d[0] + 10, label_pos_2d[1]),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        color,
                        2,
                    )

        # 5. Output calculated pose matrices to terminal
        print("\033[H\033[J", end="")
        print("--- Gripper Tip Poses in Camera Frame ---")
        if "left" in tip_poses_in_camera:
            print("\nLeft Tip Pose (T_left_tip_to_camera):")
            print(np.round(tip_poses_in_camera["left"], 2))
        else:
            print("\nLeft Tip Pose: Not Detected")

        if "right" in tip_poses_in_camera:
            print("\nRight Tip Pose (T_right_tip_to_camera):")
            print(np.round(tip_poses_in_camera["right"], 2))
        else:
            print("\nRight Tip Pose: Not Detected")
        print("\nPress 'q' in the camera window to quit.")

        # 6. Display result image
        cv2.imshow("Dual Gripper Tip Tracking", vis)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    # Release resources
    cap.release()
    cv2.destroyAllWindows()
