import yaml
import numpy as np
import cv2

# 1. calibrate intrinsic matrix of the camera {K_right_camera} / {D_right_camera}
# 2. detect the tag at right finger and get {T_tag_to_camera_frame}
# 3. measured the coodinates of the right finger tip at the tag frame {T_right_finger_tip_to_tag_frame}
# 4. output the transformation matrix {T_right_finger_tag_to_camera_frame}
# 5. plot finger tip at camera image


def detect_tag_pose(
    image: np.ndarray, K: np.ndarray, D: np.ndarray, marker_length: float = 16.0
):
    """
    Detect ArUco tag and estimate its pose relative to camera.

    Args:
        image: Input image
        K: Camera intrinsic matrix (3x3)
        D: Camera distortion coefficients
        marker_length: Physical size of ArUco marker (in mm)

    Returns:
        tuple: (transformation_matrix, corners, ids, rvecs, tvecs) or (None, None, None, None, None) if no tag detected
    """
    # ArUco detection
    aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    aruco_params = cv2.aruco.DetectorParameters()
    detector = cv2.aruco.ArucoDetector(aruco_dict, aruco_params)
    corners, ids, _ = detector.detectMarkers(image)

    if ids is None or len(ids) == 0:
        print("No ArUco tags detected")
        return None, None, None, None, None

    # Pose estimation for all detected markers
    rvecs, tvecs, _ = cv2.aruco.estimatePoseSingleMarkers(corners, marker_length, K, D)

    # Use the first detected tag
    rvec = rvecs[0][0]
    tvec = tvecs[0][0]

    # Convert rotation vector to rotation matrix
    R, _ = cv2.Rodrigues(rvec)

    # Create 4x4 transformation matrix
    T_tag_to_camera = np.eye(4)
    T_tag_to_camera[:3, :3] = R
    T_tag_to_camera[:3, 3] = tvec

    return T_tag_to_camera, corners, ids, rvecs, tvecs


def main(camera_info_path: str, image_path: str):
    # Validate input files
    if not image_path:
        print("Error: Please provide an image path")
        return

    # get intrinsic matrix of the camera {K_right_camera} / {D_right_camera}
    camera_info = yaml.load(
        open(camera_info_path),
        Loader=yaml.SafeLoader,
    )
    K = np.array(camera_info["camera_matrix"]).reshape(3, 3)
    D = np.array(camera_info["distortion_coefficients"])
    print(f"camera_matrix: {K}")
    print(f"distortion_coefficients: {D}")

    # detect the tag at right finger and get {T_tag_to_camera_frame}
    image = cv2.imread(image_path)
    if image is None:
        print(f"Error: Could not load image from {image_path}")
        return

    marker_length = 16.0  # mm
    detection_result = detect_tag_pose(image, K, D, marker_length)
    T_tag_to_camera_frame, corners, ids, rvecs, tvecs = detection_result

    if T_tag_to_camera_frame is None:
        print(
            "Failed to detect ArUco tag. Please check the image and ensure the tag is visible."
        )
        return

    print(f"Detected tag ID: {ids[0][0]}")
    print(f"T_tag_to_camera_frame:\n{T_tag_to_camera_frame}")

    # measured the coodinates of the right finger tip at the tag frame {T_right_finger_tip_to_tag_frame}
    # Note: These measurements should be calibrated based on the actual physical setup
    T_right_finger_tip_to_tag_frame = np.array(
        [
            [1, 0, 0, -20],  # -20mm in x direction
            [0, 1, 0, 114],  # +114mm in y direction
            [0, 0, 1, -15],  # -15mm in z direction
            [0, 0, 0, 1],
        ],
        dtype=np.float64,
    )

    # output the transformation matrix {T_right_finger_tip_to_camera_frame}
    T_right_finger_tip_to_camera_frame = (
        T_tag_to_camera_frame @ T_right_finger_tip_to_tag_frame
    )
    print(f"T_right_finger_tip_to_camera_frame:\n{T_right_finger_tip_to_camera_frame}")

    # plot finger tip at camera image
    vis = image.copy()

    # Draw detected markers
    cv2.aruco.drawDetectedMarkers(vis, corners, ids)

    # Draw coordinate axes for each detected tag
    for i in range(len(rvecs)):
        cv2.drawFrameAxes(vis, K, D, rvecs[i], tvecs[i], marker_length * 0.5)

    # Project finger tip position to image plane
    finger_tip_pos = T_right_finger_tip_to_camera_frame[:3, 3].reshape(1, 1, 3)
    finger_tip_2d, _ = cv2.projectPoints(finger_tip_pos, np.zeros(3), np.zeros(3), K, D)
    finger_tip_2d = finger_tip_2d[0][0].astype(int)

    # Draw finger tip position
    cv2.circle(vis, tuple(finger_tip_2d), 10, (0, 0, 255), -1)  # Red circle
    cv2.putText(
        vis,
        "Finger Tip",
        (finger_tip_2d[0] + 15, finger_tip_2d[1]),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 0, 255),
        2,
    )

    # Display results
    cv2.imshow("ArUco Detection and Finger Tip", vis)
    print("Press any key to close the visualization window...")
    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    camera_info_path = "/home/house1/junhao/rndcode/projects/robot_data_collection/config/xarm_umi/camera_info.yaml"
    image_path = ""  # TODO: Set this to your test image path
    main(camera_info_path, image_path)
