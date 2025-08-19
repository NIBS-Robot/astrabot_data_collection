"""
3D Bounding Box Detection Dora Node

A Dora node that provides 3D object detection services using the 3D_bbox helper functions.
This node can process RGB-D data streams and detect 3D bounding boxes for specified objects.

Author: JihaiZhao jihai518@gmail.com
Date: 2025-08-11 17:45:55
LastEditors: JihaiZhao jihai518@gmail.com
LastEditTime: 2025-08-18 20:35:00
FilePath: /rndcode/projects/robot_common/dora_nodes/perception/3D_bbox_node.py
Description: a node to draw 3D bounding box on image: GroundSAM (by cloud_intelligence) for object detection with ZED depth
"""

from dora import Node
import numpy as np
import pyarrow as pa
import cv2
# cv2.namedWindow("annotated_image", cv2.WINDOW_NORMAL)
import os
import json
from robot_common.utils.ThreeD_bbox import Object3DDetector, draw_3d_bbox_on_image


def main():
    detector = Object3DDetector()
    node = Node()

    current_image = None
    current_depth = None
    current_intrinsics = None
    visualize = bool(int(os.getenv("VISUALIZE", "0")))

    for event in node:
        if event["id"] == "tick":
            # Process when we have all required data
            if (
                current_image is not None
                and current_depth is not None
                and current_intrinsics is not None
            ):
                # Convert image format for detection
                from PIL import Image

                if current_image.dtype != np.uint8:
                    current_image = (current_image * 255).astype(np.uint8)
                pil_image = Image.fromarray(current_image)

                # Use prompt-based detection
                prompt = "flower pot. pink bowl."  # Can be made configurable
                detections_3d = detector.detect_3d_objects(
                    pil_image, current_depth, current_intrinsics, prompt
                )

                if detections_3d:
                    # Send 3D detection results
                    detection_data = []
                    for detection in detections_3d:
                        detection_data.extend(
                            [
                                detection["score"],
                                *detection["bbox_3d"]["center"],
                                *detection["bbox_3d"]["dimensions"],
                            ]
                        )

                    node.send_output("detections_3d", pa.array(detection_data))

                    # Send annotated image
                    annotated_image = draw_3d_bbox_on_image(
                        current_image, detections_3d, current_intrinsics
                    )
                    if visualize:
                        # Convert RGB to BGR for OpenCV display (cv2.imshow expects BGR)
                        annotated_image_bgr = cv2.cvtColor(
                            annotated_image, cv2.COLOR_RGB2BGR
                        )
                        cv2.imshow("annotated_image", annotated_image_bgr)
                        if cv2.waitKey(1) & 0xFF == ord("q"):
                            break

                    node.send_output(
                        "annotated_image",
                        pa.array(annotated_image.flatten()),
                        {"shape": annotated_image.shape},
                    )

                    # Print detection info
                    print(f"Found {len(detections_3d)} objects:")
                    for detection in detections_3d:
                        center = detection["bbox_3d"]["center"]
                        dims = detection["bbox_3d"]["dimensions"]
                        print(
                            f"  {detection['label']}: pos=({center[0]:.2f},{center[1]:.2f},{center[2]:.2f}) "
                            f"size=({dims[0]:.2f},{dims[1]:.2f},{dims[2]:.2f}) conf={detection['score']:.3f}"
                        )
        elif event["id"] == "left_image" or event["id"] == "right_image":
            current_image = event["value"].to_numpy(zero_copy_only=False)
            current_image = current_image.reshape(event["metadata"]["shape"])
        elif event["id"] == "depth":
            current_depth = event["value"].to_numpy(zero_copy_only=False)
            current_depth = current_depth.reshape(event["metadata"]["shape"])
        elif event["id"] == "intrinsics":
            intrinsics_data = event["value"].to_numpy(zero_copy_only=False)
            current_intrinsics = json.loads(intrinsics_data[0])
        elif event["id"] == "stop":
            break


if __name__ == "__main__":
    main()
