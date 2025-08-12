# from dora import Node
import pyarrow as pa
import rerun as rr
import numpy as np
import os

# from math import pi
from scipy.spatial.transform import Rotation
from rerun_base import RerunBaseNode

# from rerun.datatypes import Angle
from robot_common.utils.transform_util import rot_6d_to_mtx


class RerunTfVisNode(RerunBaseNode):
    def __init__(
        self,
        dashboard_name: str,
        recording_id: str,
        data_name: str,
        with_gripper: str,
        is_mm: str,
        is_base: str,
    ):
        super().__init__(dashboard_name, recording_id, data_name)
        self.is_mm = is_mm
        self.is_base = is_base
        self.with_gripper = with_gripper

        self.x_arrow = rr.Arrows3D(
            origins=[[0, 0, 0]], vectors=[[1, 0, 0]], colors=[[255, 0, 0]]
        )  # 红色 X 轴
        self.y_arrow = rr.Arrows3D(
            origins=[[0, 0, 0]], vectors=[[0, 1, 0]], colors=[[0, 255, 0]]
        )  # 绿色 Y 轴
        self.z_arrow = rr.Arrows3D(
            origins=[[0, 0, 0]], vectors=[[0, 0, 1]], colors=[[0, 0, 255]]
        )  # 蓝色 Z 轴

        rr.log("world/x", self.x_arrow)
        rr.log("world/y", self.y_arrow)
        rr.log("world/z", self.z_arrow)

    def run(self):
        # rr.init("visualization", spawn=True)
        for event in self.node:
            if event["type"] == "INPUT":
                if event["id"] == "data":
                    transform = event["value"]
                    shape = event["metadata"]
                    self.log_data(self.idx, transform, shape)
                    self.idx += 1
            elif event["id"] == "stop":
                print("[Server] Exit server dora node.")
                rr.shutdown()
                break

    def log_data(self, idx: int, data: pa.Array, metadata: pa.Array):
        """Log transform to rerun visualization.

        Args:
            frame_idx: Index of the frame in sequence
            transform: 4x4 homogeneous transformation matrix as numpy array
            name: Name of the transform

        Raises:
            ValueError: If transform is None or has invalid dimensions
        """
        # rr.set_time_sequence("frame_idx", idx)
        data = data.to_numpy()
        # print(f"data: {data.shape}")
        if self.with_gripper:
            data = data[:-1]

        # print(f"Data before logging: {data}")  # 添加调试信息

        if data is None:
            raise ValueError("Transform cannot be None")

        print(f"data: {len(data)}")
        if self.is_base:
            translation = np.array([0, 0, 0])
            rotation = np.array([0, 0, 0, 0, 1])
        elif data.shape == (4, 4):
            translation = data[:3, 3] / 1000.0 if self.is_mm else data[:3, 3]
            rotation = Rotation.from_matrix(data[:3, :3]).as_quat()
        elif data.shape == (7,):
            translation = data[:3] / 1000.0 if self.is_mm else data[:3]
            rotation = data[3:]
        elif data.shape == (6,):
            translation = data[:3] / 1000.0 if self.is_mm else data[:3]
            rotation = Rotation.from_euler(
                "ZYX", data[[5, 4, 3]], degrees=False
            ).as_quat()
        elif data.shape == (9,):
            print(f"data: {data}")
            translation = data[:3] / 1000.0 if self.is_mm else data[:3]
            rotation_mtx = rot_6d_to_mtx(data[3:9])
            rotation = Rotation.from_matrix(rotation_mtx).as_quat()
            print(f"translation: {translation}, rotation: {rotation}")
        else:
            raise ValueError(f"Invalid transform shape: {data.shape}")

        transform = rr.Transform3D(
            translation=translation,
            quaternion=rotation,
            # from_parent=True
        )
        # transform = rr.Transform3D(
        #     translation=translation,
        #     # rotation=rr.RotationAxisAngle(axis=[0, 0, 1], degrees=20+idx),
        #     quaternion=[0.27059805007309845, 0.27059805007309845, 0.0, 0.9238795325112867],
        #     # from_parent=True
        # )

        # Log the transform
        rr.log(f"{self.name}/x", transform)
        # print(f"transform: {transform}")
        rr.log(f"{self.name}/y", transform)
        rr.log(f"{self.name}/z", transform)
        # print(f"Logged transform: translation={translation}, rotation={rotation}")  # 添加调试信息
        rr.log(f"{self.name}/x", self.x_arrow)
        rr.log(f"{self.name}/y", self.y_arrow)
        rr.log(f"{self.name}/z", self.z_arrow)
        # print(f"Logged transform: translation={translation}, rotation={rotation}")  # 添加调试信息
        # print(f"Logged transform: translation={translation}, rotation={rotation}")  # 添加调试信息


if __name__ == "__main__":
    node = RerunTfVisNode(
        is_mm=os.getenv("IS_MM"),
        is_base=True if os.getenv("IS_BASE") == "1" else False,
        dashboard_name=os.getenv("DASHBOARD_NAME"),
        recording_id=os.getenv("RECORDING_ID"),
        data_name=os.getenv("TF_NAME"),
        with_gripper=True if os.getenv("WITH_GRIPPER") == "1" else False,
    )
    node.run()
