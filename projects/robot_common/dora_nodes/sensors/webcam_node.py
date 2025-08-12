"""
Author: Si-Yuan Huang siyuan.huang@quantgroup.com
Date: 2024-12-30 11:29:46
LastEditors: C.C che.chen@quantgroup.com
LastEditTime: 2025-06-09 17:55:31
FilePath: /code/policy_learning_pipline/robot_learning/dora_node/sensors/webcam_node.py
Description: Node for capturing images from a webcam w/ opencv.

"""

import os

# import time
import numpy as np
import cv2
from robot_common.utils.dora import DoraImageCodec, RGB8
from robot_common.robot_setups import RobotSetupConfig
from robot_common.constants import OBS_IMAGE_PREFIX

from dora import Node

# =============Dynamic Configuration=============

def parse_node_id_and_get_config():
    """
    Parse NODE_ID environment variable to extract robot type and observation key,
    then get the corresponding configuration from robot setup.
    
    Expected NODE_ID format: {robot_type}_{observation_key}
    e.g., "xarm_dual_observation_images_chest"
    
    Returns:
        tuple: (IMAGE_WIDTH, IMAGE_HEIGHT, FPS) from robot config
    """
    node_id = os.getenv("NODE_ID", "")
    
    # Default fallback values
    default_width, default_height, default_fps = 640, 480, 30
    
    if not node_id:
        print("[WARN] NODE_ID not set, using default camera configuration")
        return default_width, default_height, default_fps
    
    try:
        # Parse NODE_ID to extract robot type and observation key
        # Expected format: {robot_type}_{observation_key}
        # e.g., "xarm_dual_observation_images_chest"
        
        # Find the robot type by looking for known robot types
        known_robot_types = ["xarm_dual", "xarm_wsg", "xarm_mobile_dual", "xarm_mobile_dual_mask", "evt1c_arm"]
        robot_type = None
        observation_key = None
        
        for rt in known_robot_types:
            if node_id.startswith(rt + "_"):
                robot_type = rt
                observation_key = node_id[len(rt) + 1:]  # Remove robot_type + "_"
                break
        
        if not robot_type or not observation_key:
            print(f"[WARN] Could not parse NODE_ID '{node_id}', using default camera configuration")
            return default_width, default_height, default_fps
        
        # Get robot setup configuration
        robot_setup_config = RobotSetupConfig.get_task_config(robot_type)
        
        # Look for the observation key in sensor features
        sensor_features = robot_setup_config.sensor_features
        
        if observation_key in sensor_features:
            feature_meta = sensor_features[observation_key]
            height, width, channels = feature_meta.shape  # Shape is (height, width, channels)
            fps = feature_meta.fps
            
            print(f"[INFO] Loaded webcam config from robot setup '{robot_type}':")
            print(f"  Observation key: {observation_key}")
            print(f"  Resolution: {width}x{height}")
            print(f"  FPS: {fps}")
            
            return width, height, fps
        else:
            print(f"[WARN] Observation key '{observation_key}' not found in robot config '{robot_type}'")
            print(f"  Available keys: {list(sensor_features.keys())}")
            return default_width, default_height, default_fps
            
    except Exception as e:
        print(f"[ERROR] Failed to parse robot config from NODE_ID '{node_id}': {e}")
        return default_width, default_height, default_fps

# Get dynamic configuration from robot setup
CAMERA_WIDTH, CAMERA_HEIGHT, FPS = parse_node_id_and_get_config()

# =============Initialize Camera=============
CAMERA_ID = os.getenv("CAMERA_ID", "/dev/video18")
# If CAMERA_ID starts with /dev/, use it as is, otherwise convert to int
CAMERA_ID = (
    CAMERA_ID
    if isinstance(CAMERA_ID, str) and CAMERA_ID.startswith("/dev/")
    else int(CAMERA_ID)
)

VISUALIZE = bool(int(os.getenv("VISUALIZE", 0)))
video_capture = cv2.VideoCapture(CAMERA_ID)
font = cv2.FONT_HERSHEY_SIMPLEX

try:
    video_capture.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_WIDTH)
    video_capture.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_HEIGHT)
    video_capture.set(cv2.CAP_PROP_FPS, FPS)
except Exception as e:
    print(e)


# print("================================================")
# print("Webcam ID:", CAMERA_ID)
# print(f"Webcam fps: {video_capture.get(cv2.CAP_PROP_FPS)}, width: {video_capture.get(cv2.CAP_PROP_FRAME_WIDTH)}, height: {video_capture.get(cv2.CAP_PROP_FRAME_HEIGHT)}")
# print("================================================")
# =============Initialize Node=============
node = Node()
# nodes_config = node.dataflow_descriptor()["nodes"]
# print(nodes_config)
cv2.setNumThreads(1)
# =============Main Loop=============
for event in node:
    if event["id"] == "stop":
        break
    ret, frame = video_capture.read()
    # current_t = time.time()
    if not ret:
        frame = np.zeros((CAMERA_HEIGHT, CAMERA_WIDTH, 3), dtype=np.uint8)
        cv2.putText(
            frame,
            f"No Webcam was found at: {CAMERA_ID}",
            (int(30), int(30)),
            font,
            0.75,
            (255, 255, 255),
            2,
            1,
        )
    else:
        frame = cv2.resize(frame, (CAMERA_WIDTH, CAMERA_HEIGHT))

    image, meta = DoraImageCodec.encode_array(
        frame, encoding=RGB8(), src_color_format="bgr"
    )

    node.send_output("image", image, metadata=meta)
    if VISUALIZE:
        display_frame = frame  # Convert back to BGR for display
        cv2.imshow(str(CAMERA_ID), display_frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

video_capture.release()
print("Webcam released")
