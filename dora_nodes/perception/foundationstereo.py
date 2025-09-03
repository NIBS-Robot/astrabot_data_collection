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

# Add the cloud_intelligence module to path
sys.path.append("/home/qtus/rndcode/projects/model_runtime/cloud_intelligence")

from cloud_intelligence.adapters.foundation_stereo_adapter import (  # noqa: E402
    FoundationStereoAdapter,
    load_intrinsics,
)


VISUALIZE = bool(int(os.getenv("VISUALIZE", "0")))


class FoundationStereoProcessor:
    def __init__(self, config=None):
        # Default configuration
        default_config = {
            "ckpt_dir": "/home/qtus/rndcode/projects/model_runtime/cloud_intelligence/cloud_intelligence/models/FoundationStereo/pretrained_models/23-51-11/model_best_bp2.pth",
            "intrinsic_file": "/home/qtus/rndcode/projects/model_runtime/cloud_intelligence/cloud_intelligence/models/FoundationStereo/assets/K.txt",
            "out_dir": "/tmp/foundationstereo_output/",
            "scale": 1.0,
            "hiera": 0,
            "z_far": 10.0,
            "valid_iters": 32,
            "get_pc": 1,
            "remove_invisible": 1,
            "denoise_cloud": 1,
            "denoise_nb_points": 30,
            "denoise_radius": 0.03,
        }

        # Override with environment variables if available
        env_config = {}
        if os.getenv("FOUNDATIONSTEREO_CKPT_DIR"):
            env_config["ckpt_dir"] = os.getenv("FOUNDATIONSTEREO_CKPT_DIR")
        if os.getenv("FOUNDATIONSTEREO_INTRINSIC_FILE"):
            env_config["intrinsic_file"] = os.getenv("FOUNDATIONSTEREO_INTRINSIC_FILE")
        if os.getenv("FOUNDATIONSTEREO_OUT_DIR"):
            env_config["out_dir"] = os.getenv("FOUNDATIONSTEREO_OUT_DIR")
        if os.getenv("FOUNDATIONSTEREO_SCALE"):
            env_config["scale"] = float(os.getenv("FOUNDATIONSTEREO_SCALE"))
        if os.getenv("FOUNDATIONSTEREO_VALID_ITERS"):
            env_config["valid_iters"] = int(os.getenv("FOUNDATIONSTEREO_VALID_ITERS"))
        if os.getenv("FOUNDATIONSTEREO_Z_FAR"):
            env_config["z_far"] = float(os.getenv("FOUNDATIONSTEREO_Z_FAR"))
        if os.getenv("FOUNDATIONSTEREO_HIERA"):
            env_config["hiera"] = int(os.getenv("FOUNDATIONSTEREO_HIERA"))
        if os.getenv("FOUNDATIONSTEREO_GET_PC"):
            env_config["get_pc"] = int(os.getenv("FOUNDATIONSTEREO_GET_PC"))
        if os.getenv("FOUNDATIONSTEREO_REMOVE_INVISIBLE"):
            env_config["remove_invisible"] = int(
                os.getenv("FOUNDATIONSTEREO_REMOVE_INVISIBLE")
            )
        if os.getenv("FOUNDATIONSTEREO_DENOISE_CLOUD"):
            env_config["denoise_cloud"] = int(
                os.getenv("FOUNDATIONSTEREO_DENOISE_CLOUD")
            )

        # Merge configurations: default < config parameter < environment variables
        self.args = default_config.copy()
        if config:
            self.args.update(config)
        self.args.update(env_config)
        self.HEIGHT = 480
        self.WIDTH = 640
        self.CHANNELS = 3

        # Initialize the FoundationStereo adapter
        adapter_config = {
            "ckpt_dir": config["ckpt_dir"],
            "scale": config.get("scale", 1.0),
            "valid_iters": config.get("valid_iters", 32),
            "hiera": config.get("hiera", 0),
            "z_far": config.get("z_far", 10.0),
            "device": "cuda" if torch.cuda.is_available() else "cpu",
        }
        self.adapter = FoundationStereoAdapter(adapter_config)

        # Load camera intrinsics if available
        self.intrinsic_matrix = None
        self.baseline = None
        if "intrinsic_file" in config and os.path.exists(config["intrinsic_file"]):
            try:
                self.intrinsic_matrix, self.baseline = load_intrinsics(
                    config["intrinsic_file"]
                )
                # Scale intrinsics if needed
                if config.get("scale", 1.0) != 1.0:
                    self.intrinsic_matrix = self.intrinsic_matrix.copy()
                    self.intrinsic_matrix[:2] *= config["scale"]
                logging.info(
                    f"Loaded intrinsics - focal length: {self.intrinsic_matrix[0, 0]:.1f}, baseline: {self.baseline:.3f}m"
                )
            except Exception as e:
                logging.warning(f"Failed to load intrinsics: {e}")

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
        valid_mask = (depth > 0) & (depth <= self.args.get("z_far", 10.0))

        points_3d = np.stack([x, y, z], axis=-1)[valid_mask]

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
        # Convert numpy arrays to PIL Images for the adapter
        if isinstance(left_img, np.ndarray):
            left_pil = Image.fromarray(left_img.astype(np.uint8))
        else:
            left_pil = left_img

        if isinstance(right_img, np.ndarray):
            right_pil = Image.fromarray(right_img.astype(np.uint8))
        else:
            right_pil = right_img

        # Use adapter to predict disparity
        disparity = self.adapter.predict_disparity(left_pil, right_pil)

        # Remove invisible points if requested
        if self.args.get("remove_invisible", 1):
            self._remove_invisible_points(disparity)

        # Create visualization
        disp_vis = self._create_disparity_visualization(disparity)

        # Ensure left_img is numpy array for concatenation
        if isinstance(left_img, Image.Image):
            left_img = np.array(left_img)

        vis = np.concatenate([left_img, disp_vis], axis=1)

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
                disparity, self.baseline, self.intrinsic_matrix[0, 0]
            )

            # Create point cloud
            pcd = self._create_point_cloud_from_depth(depth, left_img)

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

    print("Foundation Stereo Dora node starting...")
    print("Waiting for stereo image pairs...")
    print(f"Model: {processor.args['ckpt_dir']}")
    print(
        f"Configuration: scale={processor.args['scale']}, iters={processor.args['valid_iters']}"
    )

    left = None
    right = None
    need_image = False

    # Main event loop
    for event in node:
        if event["type"] == "INPUT":
            if event["id"] == "left_image":
                img_array = event["value"].to_numpy()
                left = img_array.reshape(processor.HEIGHT, processor.WIDTH)
                # Convert to 3 channel image by repeating the grayscale channel
                left = np.stack([left] * 3, axis=-1)

            elif event["id"] == "right_image":
                img_array = event["value"].to_numpy()
                right = img_array.reshape(processor.HEIGHT, processor.WIDTH)
                # Convert to 3 channel image by repeating the grayscale channel
                right = np.stack([right] * 3, axis=-1)

            elif event["id"] == "stop":
                print("Received stop signal")
                break

            elif event["id"] == "need_image":
                print("Received need_image signal")
                need_image = True

            elif event["id"] == "tick":
                # Process when have both images and need_image is True
                if need_image and left is not None and right is not None:
                    print("Processing stereo pair...")
                    try:
                        # Process stereo pair
                        disp, depth, vis, pcd = processor.process_stereo_pair(
                            left, right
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
                            preview = np.hstack([left, right])
                            cv2.imshow("Stereo Input", preview)
                            cv2.imshow("Disparity", vis)
                            cv2.waitKey(1)

                            if pcd is not None:
                                o3d.visualization.draw_geometries([pcd])

                        print(
                            f"Processed successfully - disparity range: {disp.min():.2f} to {disp.max():.2f}"
                        )

                    except Exception as e:
                        print(f"Error processing stereo pair: {e}")
                        print(
                            f"Left shape: {left.shape if left is not None else None}, Right shape: {right.shape if right is not None else None}"
                        )
                        import traceback

                        traceback.print_exc()

                    # Reset flags after processing
                    need_image = False
                    left = None
                    right = None

    print("Foundation Stereo node stopped.")


if __name__ == "__main__":
    main()
