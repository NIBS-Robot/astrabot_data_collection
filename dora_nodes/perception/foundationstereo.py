"""
Author: JihaiZhao jihai518@gmail.com
Date: 2025-03-14 12:15:21
LastEditors: JihaiZhao jihai518@gmail.com
LastEditTime: 2025-03-14 19:07:10
FilePath: /code/policy_learning_pipline/robot_learning/dora_node/sensors/foundationstereo.py
Description: Foundation Stereo processing class
"""

import os

# import sys
# import time
import logging
import argparse
import numpy as np
import torch
import cv2

# import imageio
from dora import Node
import pyarrow as pa
import open3d as o3d
from omegaconf import OmegaConf
from core.utils.utils import InputPadder
# import io
# from PIL import Image

# from Utils import *
import importlib.util

# Import Utils.py directly from its absolute path
utils_path = "/home/qtus/FoundationStereo/Utils.py"
spec = importlib.util.spec_from_file_location("Utils", utils_path)
Utils = importlib.util.module_from_spec(spec)
spec.loader.exec_module(Utils)
os.environ["PYTHONPATH"] = "/home/qtus/FoundationStereo"

from core.foundation_stereo import *  # noqa: F403, E402


VISUALIZE = bool(int(os.getenv("VISUALIZE")))


class FoundationStereoProcessor:
    def __init__(self, config):
        self.args = OmegaConf.create(config)
        self.setup_model()
        self.HEIGHT = 480
        self.WIDTH = 640
        self.CHANNELS = 3

    def setup_model(self):
        """Initialize and load the Foundation Stereo model"""
        cfg = OmegaConf.load(f"{os.path.dirname(self.args.ckpt_dir)}/cfg.yaml")
        self.model = FoundationStereo(cfg)  # noqa: F405

        ckpt = torch.load(self.args.ckpt_dir)
        logging.info(f"ckpt global_step:{ckpt['global_step']}, epoch:{ckpt['epoch']}")
        self.model.load_state_dict(ckpt["model"])

        self.model.cuda()
        self.model.eval()

    def process_images(self, img0, img1, scale=1.0):
        """Process stereo image pair"""
        assert scale <= 1, "scale must be <=1"
        img0 = cv2.resize(img0, fx=scale, fy=scale, dsize=None)
        img1 = cv2.resize(img1, fx=scale, fy=scale, dsize=None)
        self.H, self.W = img0.shape[:2]
        self.img0_ori = img0.copy()

        img0 = torch.as_tensor(img0).cuda().float()[None].permute(0, 3, 1, 2)
        img1 = torch.as_tensor(img1).cuda().float()[None].permute(0, 3, 1, 2)
        padder = InputPadder(img0.shape, divis_by=32, force_square=False)
        return padder.pad(img0, img1), padder

    def compute_disparity(self, img0, img1, padder):
        """Compute disparity map"""
        with torch.cuda.amp.autocast(True):
            if not self.args.hiera:
                disp = self.model.forward(
                    img0, img1, iters=self.args.valid_iters, test_mode=True
                )
            else:
                disp = self.model.run_hierachical(
                    img0,
                    img1,
                    iters=self.args.valid_iters,
                    test_mode=True,
                    small_ratio=0.5,
                )

        disp = padder.unpad(disp.float())
        disp = disp.data.cpu().numpy().reshape(self.H, self.W)

        if self.args.remove_invisible:
            self._remove_invisible_points(disp)

        return disp

    def _remove_invisible_points(self, disp):
        """Remove non-overlapping points"""
        yy, xx = np.meshgrid(
            np.arange(disp.shape[0]), np.arange(disp.shape[1]), indexing="ij"
        )
        us_right = xx - disp
        invalid = us_right < 0
        disp[invalid] = np.inf

    def process_point_cloud(self, depth, K):
        """Process and visualize point cloud"""
        xyz_map = depth2xyzmap(depth, K)  # noqa: F405
        pcd = toOpen3dCloud(xyz_map.reshape(-1, 3), self.img0_ori.reshape(-1, 3))  # noqa: F405

        # Filter points by z-range
        keep_mask = (np.asarray(pcd.points)[:, 2] > 0) & (
            np.asarray(pcd.points)[:, 2] <= self.args.z_far
        )
        keep_ids = np.arange(len(np.asarray(pcd.points)))[keep_mask]
        pcd = pcd.select_by_index(keep_ids)

        # Denoise if requested
        if self.args.denoise_cloud:
            logging.info("denoise point cloud...")
            cl, ind = pcd.remove_radius_outlier(
                nb_points=self.args.denoise_nb_points, radius=self.args.denoise_radius
            )
            pcd = pcd.select_by_index(ind)
            o3d.io.write_point_cloud(f"{self.args.out_dir}/cloud_denoise.ply", pcd)

        return pcd

    def process_stereo_pair(self, left_img, right_img):
        """Process a stereo pair and return disparity and point cloud"""
        # Process images
        (img0_pad, img1_pad), padder = self.process_images(
            left_img, right_img, self.args.scale
        )

        # Compute disparity
        disp = self.compute_disparity(img0_pad, img1_pad, padder)

        # Generate visualization
        vis = vis_disparity(disp)  # noqa: F405
        vis = np.concatenate([self.img0_ori, vis], axis=1)

        # Generate point cloud if requested
        pcd = None
        depth = None
        if self.args.get_pc:
            # Load camera parameters
            with open(self.args.intrinsic_file, "r") as f:
                lines = f.readlines()
                K = np.array(list(map(float, lines[0].rstrip().split()))).reshape(3, 3)
                baseline = float(lines[1])

            K[:2] *= self.args.scale
            depth = K[0, 0] * baseline / disp
            pcd = self.process_point_cloud(depth, K)

        return disp, depth, vis, pcd


def main():
    # Parse arguments
    code_dir = "/home/qtus/FoundationStereo"
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--ckpt_dir",
        default=f"{code_dir}/pretrained_models/model_best_bp2.pth",
        type=str,
        help="pretrained model path",
    )
    parser.add_argument(
        "--intrinsic_file",
        default=f"{code_dir}/assets/d455/K.txt",
        type=str,
        help="camera intrinsic matrix and baseline file",
    )
    parser.add_argument(
        "--out_dir",
        default=f"{code_dir}/output/",
        type=str,
        help="the directory to save results",
    )
    parser.add_argument(
        "--scale",
        default=1,
        type=float,
        help="downsize the image by scale, must be <=1",
    )
    parser.add_argument(
        "--hiera",
        default=0,
        type=int,
        help="hierarchical inference (only needed for high-resolution images (>1K))",
    )
    parser.add_argument(
        "--z_far", default=10, type=float, help="max depth to clip in point cloud"
    )
    parser.add_argument(
        "--valid_iters",
        type=int,
        default=32,
        help="number of flow-field updates during forward pass",
    )
    parser.add_argument("--get_pc", type=int, default=1, help="save point cloud output")
    parser.add_argument(
        "--remove_invisible",
        default=1,
        type=int,
        help="remove non-overlapping observations between left and right images from point cloud",
    )
    parser.add_argument(
        "--denoise_cloud",
        type=int,
        default=1,
        help="whether to denoise the point cloud",
    )
    parser.add_argument(
        "--denoise_nb_points",
        type=int,
        default=30,
        help="number of points to consider for radius outlier removal",
    )
    parser.add_argument(
        "--denoise_radius",
        type=float,
        default=0.03,
        help="radius to use for outlier removal",
    )
    args = parser.parse_args()

    set_logging_format()  # noqa: F405
    set_seed(0)  # noqa: F405
    torch.autograd.set_grad_enabled(False)
    os.makedirs(args.out_dir, exist_ok=True)

    # Initialize Dora node and stereo processor
    node = Node()
    processor = FoundationStereoProcessor(vars(args))

    print("Foundation Stereo node spinning...")
    print("Waiting for stereo image pairs...")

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

            if event["id"] == "right_image":
                img_array = event["value"].to_numpy()
                right = img_array.reshape(processor.HEIGHT, processor.WIDTH)
                # Convert to 3 channel image by repeating the grayscale channel
                right = np.stack([right] * 3, axis=-1)

            if event["id"] == "stop":
                print("Received stop signal")
                break

            if event["id"] == "need_image":
                print("Received need_image signal")
                need_image = True

            if event["id"] == "tick":
                # Process when have both images and need_image is True
                if need_image and left is not None and right is not None:
                    print("Processing stereo pair...")
                    try:
                        # Process stereo pair directly with numpy arrays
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

                        if VISUALIZE:
                            # Display the stereo pair
                            preview = np.hstack([left, right])
                            cv2.imshow("Stereo Preview", preview)
                            cv2.waitKey(1)

                            if pcd is not None:
                                o3d.visualization.draw_geometries([pcd])

                    except Exception as e:
                        print(f"Error processing stereo pair: {e}")
                        print(f"Left shape: {left.shape}, Right shape: {right.shape}")

                    # Reset flags after processing
                    need_image = False
                    left = None
                    right = None

    print("Foundation Stereo node stopped.")


if __name__ == "__main__":
    main()
