"""
Author: JihaiZhao jihai518@gmail.com
Date: 2025-08-11 17:45:55
LastEditors: JihaiZhao jihai518@gmail.com
LastEditTime: 2025-08-11 19:01:20
FilePath: /rndcode/projects/robot_common/dora_nodes/perception/3D_bbox.py
Description: a node to draw 3D bounding box on image: GroundDino for object detection with ZED depth
"""

from dora import Node
import numpy as np
import pyarrow as pa
import cv2

import torch
from PIL import Image
from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection


class Object3DDetector:
    def __init__(self, model_id="IDEA-Research/grounding-dino-tiny", device="cuda"):
        self.model_id = model_id
        self.device = device
        self.processor = AutoProcessor.from_pretrained(model_id)
        self.model = AutoModelForZeroShotObjectDetection.from_pretrained(model_id).to(
            device
        )
        self.current_depth = None
        self.camera_intrinsics = None

    def detect_objects(self, image, text_labels, threshold=0.4, text_threshold=0.3):
        if isinstance(image, np.ndarray):
            image = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))

        inputs = self.processor(images=image, text=text_labels, return_tensors="pt").to(
            self.device
        )
        with torch.no_grad():
            outputs = self.model(**inputs)

        results = self.processor.post_process_grounded_object_detection(
            outputs,
            threshold=threshold,
            text_threshold=text_threshold,
            target_sizes=[(image.height, image.width)],
        )
        return results[0]

    def draw_detections(self, image, detections, save_path=None):
        if isinstance(image, Image.Image):
            image_np = np.array(image)
            image_cv = cv2.cvtColor(image_np, cv2.COLOR_RGB2BGR)
        else:
            image_cv = image.copy()

        for i, (box, score, text_label) in enumerate(
            zip(detections["boxes"], detections["scores"], detections["text_labels"])
        ):
            x1, y1, x2, y2 = [int(coord) for coord in box.tolist()]

            cv2.rectangle(image_cv, (x1, y1), (x2, y2), (0, 0, 255), 2)

            label = f"{text_label}: {round(score.item(), 3)}"
            cv2.putText(
                image_cv,
                label,
                (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 0, 255),
                2,
            )

        if save_path:
            cv2.imwrite(save_path, image_cv)

        return image_cv

    def project_2d_to_3d(self, x, y, depth_value):
        if self.camera_intrinsics is None:
            return None

        fx, fy = self.camera_intrinsics["fx"], self.camera_intrinsics["fy"]
        cx, cy = self.camera_intrinsics["cx"], self.camera_intrinsics["cy"]

        z = depth_value / 1000.0  # Convert mm to meters
        x_3d = (x - cx) * z / fx
        y_3d = (y - cy) * z / fy

        return np.array([x_3d, y_3d, z])

    def estimate_3d_bbox(self, bbox_2d, depth_map):
        x1, y1, x2, y2 = bbox_2d

        # Sample depth values from the bounding box region
        depth_region = depth_map[int(y1) : int(y2), int(x1) : int(x2)]
        depth_region = depth_region[depth_region > 0]  # Remove invalid depths

        if len(depth_region) == 0:
            return None

        # Use median depth for robustness
        median_depth = np.median(depth_region)
        min_depth = np.min(depth_region)
        max_depth = np.max(depth_region)

        # Project 2D bbox corners to 3D
        corners_2d = [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]

        corners_3d = []
        for x, y in corners_2d:
            point_3d_near = self.project_2d_to_3d(x, y, min_depth)
            point_3d_far = self.project_2d_to_3d(x, y, max_depth)
            if point_3d_near is not None and point_3d_far is not None:
                corners_3d.extend([point_3d_near, point_3d_far])

        if len(corners_3d) < 8:
            return None

        corners_3d = np.array(corners_3d)

        # Calculate 3D bounding box
        min_coords = np.min(corners_3d, axis=0)
        max_coords = np.max(corners_3d, axis=0)

        center = (min_coords + max_coords) / 2
        dimensions = max_coords - min_coords

        return {
            "center": center,
            "dimensions": dimensions,
            "corners": corners_3d,
            "median_depth": median_depth,
        }

    def detect_3d_objects(
        self,
        image,
        depth_map,
        camera_intrinsics,
        text_labels,
        threshold=0.4,
        text_threshold=0.3,
    ):
        self.current_depth = depth_map
        self.camera_intrinsics = camera_intrinsics

        # Get 2D detections
        detections_2d = self.detect_objects(
            image, text_labels, threshold, text_threshold
        )

        # Convert to 3D
        detections_3d = []
        for i, (box, score, text_label) in enumerate(
            zip(
                detections_2d["boxes"],
                detections_2d["scores"],
                detections_2d["text_labels"],
            )
        ):
            bbox_3d = self.estimate_3d_bbox(box.tolist(), depth_map)
            if bbox_3d is not None:
                detections_3d.append(
                    {
                        "bbox_2d": box.tolist(),
                        "bbox_3d": bbox_3d,
                        "score": score.item(),
                        "label": text_label,
                    }
                )

        return detections_3d


def draw_3d_bbox_on_image(image, detections_3d, camera_intrinsics):
    image_with_3d = image.copy()

    for detection in detections_3d:
        bbox_3d = detection["bbox_3d"]
        label = detection["label"]
        score = detection["score"]

        # Project 3D corners back to 2D for visualization
        corners_3d = bbox_3d["corners"]
        fx, fy = camera_intrinsics["fx"], camera_intrinsics["fy"]
        cx, cy = camera_intrinsics["cx"], camera_intrinsics["cy"]

        corners_2d = []
        for corner in corners_3d:
            x_3d, y_3d, z_3d = corner
            if z_3d > 0:
                x_2d = int(fx * x_3d / z_3d + cx)
                y_2d = int(fy * y_3d / z_3d + cy)
                corners_2d.append([x_2d, y_2d])

        if len(corners_2d) >= 4:
            corners_2d = np.array(corners_2d[:8])  # Max 8 corners

            # Draw 3D wireframe
            for i in range(0, len(corners_2d), 2):
                if i + 1 < len(corners_2d):
                    pt1 = tuple(corners_2d[i])
                    pt2 = tuple(corners_2d[i + 1])
                    cv2.line(image_with_3d, pt1, pt2, (0, 255, 0), 2)

            # Draw connections between front and back faces
            for i in range(0, min(4, len(corners_2d) // 2)):
                if 2 * i < len(corners_2d) and 2 * i + 1 < len(corners_2d):
                    front = tuple(corners_2d[2 * i])
                    back = tuple(corners_2d[2 * i + 1])
                    cv2.line(image_with_3d, front, back, (255, 0, 0), 2)

        # Add 3D info text
        center = bbox_3d["center"]
        dimensions = bbox_3d["dimensions"]
        # depth = bbox_3d["median_depth"] / 1000.0  # Convert to meters

        text = f"{label}: {score:.3f}"
        text2 = f"Pos: ({center[0]:.2f}, {center[1]:.2f}, {center[2]:.2f})"
        text3 = f"Size: ({dimensions[0]:.2f}, {dimensions[1]:.2f}, {dimensions[2]:.2f})"

        # Draw 2D bbox for reference
        bbox_2d = detection["bbox_2d"]
        x1, y1, x2, y2 = [int(coord) for coord in bbox_2d]
        cv2.rectangle(image_with_3d, (x1, y1), (x2, y2), (0, 255, 255), 1)

        cv2.putText(
            image_with_3d,
            text,
            (x1, y1 - 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 0),
            1,
        )
        cv2.putText(
            image_with_3d,
            text2,
            (x1, y1 - 15),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            (255, 255, 0),
            1,
        )
        cv2.putText(
            image_with_3d,
            text3,
            (x1, y1 - 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            (255, 255, 0),
            1,
        )

    return image_with_3d


def main():
    detector = Object3DDetector()
    node = Node()

    current_image = None
    current_depth = None
    current_intrinsics = None

    for event in node:
        if event["id"] == "stop":
            break
        elif event["id"] == "image":
            current_image = event["value"].to_numpy(zero_copy_only=False)
            current_image = current_image.reshape(event["metadata"]["shape"])
        elif event["id"] == "depth":
            current_depth = event["value"].to_numpy(zero_copy_only=False)
            current_depth = current_depth.reshape(event["metadata"]["shape"])
        elif event["id"] == "intrinsics":
            intrinsics_data = event["value"].to_numpy(zero_copy_only=False)
            current_intrinsics = {
                "fx": intrinsics_data[0],
                "fy": intrinsics_data[1],
                "cx": intrinsics_data[2],
                "cy": intrinsics_data[3],
            }

        # Process when we have all required data
        if (
            current_image is not None
            and current_depth is not None
            and current_intrinsics is not None
        ):
            text_labels = [["chessboard", "scissors"]]
            detections_3d = detector.detect_3d_objects(
                current_image, current_depth, current_intrinsics, text_labels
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
                node.send_output(
                    "annotated_image",
                    pa.array(annotated_image.flatten()),
                    {"shape": annotated_image.shape},
                )


if __name__ == "__main__":
    main()
