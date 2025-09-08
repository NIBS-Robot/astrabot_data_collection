"""
Author: JihaiZhao jihai518@gmail.com
Date: 2025-03-14 12:15:21
LastEditors: JihaiZhao jihai518@gmail.com
LastEditTime: 2025-09-03 15:20:46
FilePath: /code/policy_learning_pipline/robot_learning/dora_node/sensors/foundationstereo.py
Description: Foundation Stereo processing class
"""

import os
import sys
import logging
import numpy as np
import torch
import cv2
from PIL import Image

from dora import Node
import pyarrow as pa
import open3d as o3d
import json
import time

# Add the cloud_intelligence module to path
sys.path.append("/home/qtus/rndcode/projects/model_runtime/cloud_intelligence")

from cloud_intelligence.adapters.foundation_stereo_adapter import (  # noqa: E402
    FoundationStereoAdapter,
)

VISUALIZE = bool(int(os.getenv("VISUALIZE", "0")))


def load_camera_config(config_path: str):
    """Load camera intrinsic and extrinsic parameters from JSON file.

    Expected JSON format:
    {
        "camera_matrix": [[fx, 0, cx], [0, fy, cy], [0, 0, 1]],
        "distortion_coefficients": [k1, k2, p1, p2, k3],
        "transformation_matrix": [[r11, r12, r13, tx], [r21, r22, r23, ty], [r31, r32, r33, tz], [0, 0, 0, 1]]
    }
    """
    with open(config_path, "r") as f:
        config = json.load(f)

    camera_matrix = np.array(config["camera_matrix"], dtype=np.float32)
    # Pay attention to the camera matrix scaling
    camera_matrix[0, 0] = camera_matrix[0, 0]
    camera_matrix[1, 1] = camera_matrix[1, 1]
    camera_matrix[0, 2] = camera_matrix[0, 2]
    camera_matrix[1, 2] = camera_matrix[1, 2]
    dist_coeffs = np.array(config["distortion_coefficients"], dtype=np.float32)

    # Transformation matrix from the calibration (typically camera-to-robot or robot-to-camera)
    # This needs to be verified based on your calibration setup
    if "transformation_matrix" in config:
        transformation_matrix = np.array(
            config["transformation_matrix"], dtype=np.float32
        )
    else:
        transformation_matrix = np.eye(4)

    return camera_matrix, dist_coeffs, transformation_matrix


class FoundationStereoProcessor:
    def __init__(self, config=None):
        # Configuration with environment variable overrides
        self.args = {
            "ckpt_dir": os.getenv(
                "FOUNDATIONSTEREO_CKPT_DIR",
                "/home/qtus/rndcode/projects/model_runtime/cloud_intelligence/cloud_intelligence/models/FoundationStereo/pretrained_models/model_best_bp2.pth",
            ),
            "intrinsic_file": os.getenv(
                "INTRINSIC_FILE",
            ),
            "out_dir": os.getenv(
                "FOUNDATIONSTEREO_OUT_DIR", "/tmp/foundationstereo_output/"
            ),
            "scale": float(os.getenv("SCALE", "1.0")),
            "hiera": int(os.getenv("HIERA", "0")),
            "z_far": float(os.getenv("Z_FAR", "10.0")),
            "valid_iters": int(os.getenv("VALID_ITERS", "32")),
            "get_pc": int(os.getenv("GET_PC", "1")),
            "remove_invisible": int(os.getenv("REMOVE_INVISIBLE", "1")),
            "denoise_cloud": int(os.getenv("DENOISE_CLOUD", "1")),
            "denoise_nb_points": int(os.getenv("DENOISE_NB_POINTS", "30")),
            "denoise_radius": float(os.getenv("DENOISE_RADIUS", "3")) / 1000.0,
        }
        self.need_rectification = int(os.getenv("NEED_RECTIFICATION", "0"))

        # Override with config parameter if provided
        if config:
            self.args.update(config)
        # Provide default values for height and width
        self.HEIGHT = 480
        self.WIDTH = 640
        self.CHANNELS = 3

        # Initialize the FoundationStereo adapter
        adapter_config = {
            "ckpt_dir": self.args["ckpt_dir"],
            "scale": self.args["scale"],
            "valid_iters": self.args["valid_iters"],
            "hiera": self.args["hiera"],
            "z_far": self.args["z_far"],
            "device": "cuda" if torch.cuda.is_available() else "cpu",
        }
        self.adapter = FoundationStereoAdapter(adapter_config)

        # Load camera intrinsics if available
        self.intrinsic_matrix = None
        self.dist_coeffs = None
        self.transformation_matrix = None
        # convert baseline to meters
        self.baseline = float(os.getenv("BASELINE", "63")) / 1000.0

        logging.info(f"*** CHECKING INTRINSIC FILE: {self.args['intrinsic_file']} ***")
        if self.args["intrinsic_file"] is not None:
            logging.info(
                f"*** FILE EXISTS: {os.path.exists(self.args['intrinsic_file'])} ***"
            )
        if self.args["intrinsic_file"] is not None and os.path.exists(
            self.args["intrinsic_file"]
        ):
            try:
                logging.info("*** CALLING load_camera_config ***")
                self.intrinsic_matrix, self.dist_coeffs, self.transformation_matrix = (
                    load_camera_config(self.args["intrinsic_file"])
                )
                # Scale intrinsics if needed
                if self.args["scale"] != 1.0:
                    self.intrinsic_matrix = self.intrinsic_matrix.copy()
                    self.intrinsic_matrix[:2] *= self.args["scale"]

            except Exception as e:
                logging.warning(f"Failed to load intrinsics: {e}")
                logging.info("Using fallback intrinsic parameters")

        if self.need_rectification:
            # Initialize stereo rectification maps if calibration data is available
            self.map1_left = None
            self.map2_left = None
            self.map1_right = None
            self.map2_right = None
            self.Q = None
            self._init_stereo_rectification()

    def _init_stereo_rectification(self):
        """Initialize stereo rectification maps using same intrinsic parameters for both cameras"""

        # Use the same intrinsic parameters for both cameras
        if self.intrinsic_matrix is not None:
            image_size = (self.WIDTH, self.HEIGHT)

            # Use the same camera matrix and distortion coefficients for both cameras
            K_left = K_right = self.intrinsic_matrix
            D_left = D_right = (
                self.dist_coeffs if self.dist_coeffs is not None else np.zeros(5)
            )
            logging.info(f"K_left: {K_left}")
            logging.info(f"D_left: {D_left}")
            logging.info(f"K_right: {K_right}")
            logging.info(f"D_right: {D_right}")

            # Stereo setup parameters - assuming horizontal stereo rig
            # Identity rotation (cameras are aligned)
            R = np.eye(3, dtype=np.float64)
            # Translation vector (baseline in x-direction)
            T = np.array([self.baseline, 0.0, 0.0], dtype=np.float64)

            # Compute rectification transforms
            R1, R2, P1, P2, self.Q, _, _ = cv2.stereoRectify(
                K_left,
                D_left,
                K_right,
                D_right,
                image_size,
                R,
                T,
                alpha=0.0,  # 0 = crop to valid pixels, 1 = keep all pixels
            )
            logging.info(f"R1: {R1}")
            logging.info(f"R2: {R2}")
            logging.info(f"P1: {P1}")
            logging.info(f"P2: {P2}")
            logging.info(f"Q: {self.Q}")

            # Compute rectification maps
            self.map1_left, self.map2_left = cv2.initUndistortRectifyMap(
                K_left, D_left, R1, P1, image_size, cv2.CV_32FC1
            )
            self.map1_right, self.map2_right = cv2.initUndistortRectifyMap(
                K_right, D_right, R2, P2, image_size, cv2.CV_32FC1
            )

            logging.info(
                f"Stereo rectification initialized with baseline: {self.baseline:.3f}m"
            )

    def _rectify_stereo_pair(self, left_img, right_img):
        """Rectify and undistort stereo image pair"""
        if self.map1_left is not None and self.map1_right is not None:
            left_rect = cv2.remap(
                left_img, self.map1_left, self.map2_left, cv2.INTER_LINEAR
            )
            right_rect = cv2.remap(
                right_img, self.map1_right, self.map2_right, cv2.INTER_LINEAR
            )
            return left_rect, right_rect
        else:
            # If no rectification maps available, return original images
            logging.warning("No rectification maps available, using original images")
            return left_img, right_img

    def _create_disparity_visualization(self, disparity):
        """Create disparity visualization"""
        # Normalize disparity for visualization (similar to vis_disparity)
        valid_mask = (disparity != np.inf) & (disparity > 0)
        if not np.any(valid_mask):
            return np.zeros_like(disparity)

        disp_vis = disparity.copy()
        disp_vis[~valid_mask] = 0

        # Normalize to 0-255
        if np.any(valid_mask):
            disp_min = disp_vis[valid_mask].min()
            disp_max = disp_vis[valid_mask].max()
            if disp_max > disp_min:
                disp_vis = (disp_vis - disp_min) / (disp_max - disp_min) * 255

        disp_vis = disp_vis.astype(np.uint8)
        # Convert to RGB
        disp_vis = cv2.applyColorMap(disp_vis, cv2.COLORMAP_PLASMA)

        return disp_vis

    def _remove_invisible_points(self, disparity):
        """Remove non-overlapping points (in-place modification)"""
        h, w = disparity.shape
        yy, xx = np.meshgrid(np.arange(h), np.arange(w), indexing="ij")
        us_right = xx - disparity
        invalid = us_right < 0
        disparity[invalid] = np.inf

    def _create_point_cloud_from_depth(self, depth, left_image):
        """Create point cloud from depth map"""
        if self.intrinsic_matrix is None:
            return None

        h, w = depth.shape
        u, v = np.meshgrid(np.arange(w), np.arange(h))

        # Get intrinsic parameters
        fx, fy = self.intrinsic_matrix[0, 0], self.intrinsic_matrix[1, 1]
        cx, cy = self.intrinsic_matrix[0, 2], self.intrinsic_matrix[1, 2]

        # Create 3D coordinates
        x = (u - cx) * depth / fx
        y = (v - cy) * depth / fy
        z = depth

        # Filter valid points
        z_far = self.args.get("z_far", 2.0)
        valid_mask = (depth > 0) & (depth <= z_far)

        logging.info(
            f"Depth range: {depth[depth > 0].min():.3f} to {depth[depth > 0].max():.3f}, z_far: {z_far}"
        )
        logging.info(
            f"Valid points before filtering: {np.sum(depth > 0)}, after z_far filtering: {np.sum(valid_mask)}"
        )

        points_3d = np.stack([x, y, z], axis=-1)[valid_mask]
        logging.info(f"Final point cloud size: {points_3d.shape[0]} points")

        # Create point cloud
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(points_3d)

        # Add colors if available
        if left_image is not None:
            colors = left_image[valid_mask] / 255.0
            pcd.colors = o3d.utility.Vector3dVector(colors)

        # Denoise if requested
        if self.args.get("denoise_cloud", 0):
            logging.info("Denoising point cloud...")
            pcd, ind = pcd.remove_radius_outlier(
                nb_points=self.args.get("denoise_nb_points", 30),
                radius=self.args.get("denoise_radius", 0.03),
            )
            if self.args.get("out_dir"):
                os.makedirs(self.args["out_dir"], exist_ok=True)
                o3d.io.write_point_cloud(
                    f"{self.args['out_dir']}/cloud_denoise.ply", pcd
                )

        return pcd

    def process_stereo_pair(self, left_img, right_img):
        """Process a stereo pair and return disparity and point cloud"""
        # Ensure images are numpy arrays
        if isinstance(left_img, Image.Image):
            left_img = np.array(left_img)
        if isinstance(right_img, Image.Image):
            right_img = np.array(right_img)

        # Rectify and undistort the stereo pair
        if self.need_rectification:
            left_rect, right_rect = self._rectify_stereo_pair(left_img, right_img)
        else:
            left_rect, right_rect = left_img, right_img

        # Convert rectified numpy arrays to PIL Images for the adapter
        left_pil = Image.fromarray(left_rect.astype(np.uint8))
        right_pil = Image.fromarray(right_rect.astype(np.uint8))

        # Use adapter to predict disparity
        disparity = self.adapter.predict_disparity(left_pil, right_pil)

        # Remove invisible points if requested
        if self.args.get("remove_invisible", 1):
            self._remove_invisible_points(disparity)

        # Create visualization
        disp_vis = self._create_disparity_visualization(disparity)

        left_rect_bgr = cv2.cvtColor(left_rect, cv2.COLOR_RGB2BGR)
        right_rect_bgr = cv2.cvtColor(right_rect, cv2.COLOR_RGB2BGR)
        # Use rectified left image for visualization
        vis = np.concatenate([left_rect_bgr, right_rect_bgr, disp_vis], axis=1)

        # Generate depth and point cloud if intrinsics available
        depth = None
        pcd = None
        if (
            self.args.get("get_pc", 0)
            and self.intrinsic_matrix is not None
            and self.baseline is not None
        ):
            # Convert disparity to depth
            depth = self.adapter.disparity_to_depth(
                disparity, self.intrinsic_matrix, self.baseline
            )

            # Create point cloud using rectified left image
            pcd = self._create_point_cloud_from_depth(depth, left_rect_bgr)

        return disparity, depth, vis, pcd


def main():
    """Main Dora node function"""
    # Set up logging
    logging.basicConfig(level=logging.INFO)
    torch.autograd.set_grad_enabled(False)

    # Initialize Dora node and stereo processor
    node = Node()
    processor = FoundationStereoProcessor()

    # Create output directory
    os.makedirs(processor.args["out_dir"], exist_ok=True)

    left = None
    right = None
    need_image = False

    # Main event loop
    for event in node:
        if event["type"] == "INPUT":
            if event["id"] == "left_image":
                img_array = event["value"].to_numpy(zero_copy_only=False)
                left = img_array.reshape(event["metadata"]["shape"])

            elif event["id"] == "right_image":
                img_array = event["value"].to_numpy(zero_copy_only=False)
                right = img_array.reshape(event["metadata"]["shape"])

            elif event["id"] == "intrinsics":
                intrinsics = event["value"].to_numpy(zero_copy_only=False)
                intrinsics_json = json.loads(intrinsics[0])
                fx = intrinsics_json["fx"]
                fy = intrinsics_json["fy"]
                ppx = intrinsics_json["ppx"]
                ppy = intrinsics_json["ppy"]
                processor.intrinsic_matrix = np.array(
                    [[fx, 0, ppx], [0, fy, ppy], [0, 0, 1]], dtype=np.float32
                )
                logging.info(f"intrinsics matrix: {processor.intrinsic_matrix}")

            elif event["id"] == "stop":
                logging.info("Received stop signal")
                break

            elif event["id"] == "need_image":
                logging.info("*** RECEIVED NEED_IMAGE SIGNAL - SHIFT+R PRESSED! ***")
                need_image = True

            elif event["id"] == "tick":
                # Process when have both images and need_image is True
                if need_image and left is not None and right is not None:
                    time_start = time.time()
                    logging.info("*** STARTING STEREO PROCESSING ***")
                    try:
                        processor.HEIGHT = left.shape[0]
                        processor.WIDTH = left.shape[1]
                        # Process stereo pair
                        time_start_stereo = time.time()
                        disp, depth, vis, pcd = processor.process_stereo_pair(
                            left, right
                        )
                        time_end_stereo = time.time()
                        logging.info(
                            f"Time cost for stereo processing: {time_end_stereo - time_start_stereo}"
                        )
                        # Send outputs
                        node.send_output("disparity", pa.array(disp.ravel().tolist()))
                        if depth is not None:
                            node.send_output("depth", pa.array(depth.ravel().tolist()))
                        node.send_output(
                            "visualization", pa.array(vis.ravel().tolist())
                        )

                        # Optional point cloud output
                        if pcd is not None:
                            points_array = np.asarray(pcd.points)
                            node.send_output(
                                "pointcloud", pa.array(points_array.ravel().tolist())
                            )
                            if pcd.colors:
                                colors_array = np.asarray(pcd.colors)
                                node.send_output(
                                    "pointcloud_colors",
                                    pa.array(colors_array.ravel().tolist()),
                                )

                        # Optional visualization
                        if VISUALIZE:
                            logging.info(
                                f"*** SAVING VISUALIZATION - VISUALIZE={VISUALIZE} ***"
                            )
                            preview = np.hstack([left, right])
                            preview_bgr = cv2.cvtColor(preview, cv2.COLOR_RGB2BGR)
                            success1 = cv2.imwrite("stereo_input.jpg", preview_bgr)
                            success2 = cv2.imwrite("disparity.jpg", vis)
                            logging.info(
                                f"Saved stereo input: {success1} to stereo_input.jpg"
                            )
                            logging.info(
                                f"Saved disparity: {success2} to disparity.jpg"
                            )
                            if pcd is not None:
                                success3 = o3d.io.write_point_cloud(
                                    "pointcloud.ply", pcd
                                )
                                logging.info(
                                    f"Saved pointcloud: {success3} to pointcloud.ply"
                                )
                            else:
                                logging.info("No point cloud to save (pcd is None)")

                        logging.info(
                            f"*** PROCESSED SUCCESSFULLY - disparity range: {disp.min():.2f} to {disp.max():.2f} ***"
                        )

                    except Exception as e:
                        logging.error(f"ERROR processing stereo pair: {e}")
                        logging.error(
                            f"Left shape: {left.shape if left is not None else None}, Right shape: {right.shape if right is not None else None}"
                        )
                        import traceback

                        traceback.print_exc()

                    # Reset flags after processing
                    logging.info("[DEBUG] Resetting flags after processing")
                    time_end = time.time()
                    logging.info(f"Time cost: {time_end - time_start}")
                    need_image = False
                    left = None
                    right = None

    logging.info("Foundation Stereo node stopped.")


if __name__ == "__main__":
    main()
