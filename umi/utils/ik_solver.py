"""
Author: junhao.tu junhao.tu@astrabot.com
Date: 2025-10-29 19:43:23
LastEditors: junhao.tu junhao.tu@astrabot.com
LastEditTime: 2025-10-29 20:48:03
FilePath: /rndcode/projects/robot_data_collection/umi/utils/ik_solver.py
Description: IK class for generic arm
"""

import numpy as np
import pinocchio as pin
from pathlib import Path
from loguru import logger
from dataclasses import dataclass, field


@dataclass
class IKSolverCfg:
    """Configuration for IK solver"""

    max_iterations: int = 20
    num_retries: int = 5
    lr: float = 0.1
    lambda2: float = 1e-3
    trans_tol: float = 0.0001
    rot_tol: float = np.deg2rad(0.01)

    urdf_path: Path = field(default_factory=Path(""))
    end_effector_link: str = field(default_factory="link7")


class IKSolver:
    """IK solver for generic arm"""

    def __init__(self, model: pin.Model, data: pin.Data, ee_frame_id: int):
        self.model = model
        self.data = data
        self.ee_frame_id = ee_frame_id

    @classmethod
    def from_config(cls, cfg: IKSolverCfg) -> "IKSolver":
        try:
            model = pin.buildModelFromUrdf(cfg.urdf_path)
            data = pin.Data(model)
            ee_frame_id = model.getFrameId(cfg.end_effector_link)
            return cls(model, data, ee_frame_id)
        except Exception as e:
            logger.error(f"Failed to build model from URDF: {e}")
            raise e

    def single_ik(self, target_pose: list[float]) -> np.ndarray:
        # ik from a neutral pose to a target pose
        # use multiple retrie   s and damping least squares to solve the ik
        q: np.ndarray = np.zeros(self.model.nq)
        converged: bool = False
        return q, converged

    def batch_ik(self, target_pose_list: list[list[float]]) -> np.ndarray:
        # if for a episode of target poses, use first pose as neutral pose
        # and solve the ik for each target pose
        q_list: list[np.ndarray] = []
        converged_list: list[bool] = []
        return q_list, converged_list


if __name__ == "__main__":
    cfg = IKSolverCfg(
        urdf_path=Path(
            "projects/robot_common/robot_setups/xarm/assets/urdf/xarm7.urdf"
        ),
        end_effector_link="link7",
    )
    solver = IKSolver.from_config(cfg)

    # test single ik
    q, converged = solver.single_ik([0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    print(q)
    print(converged)

    # test batch ik
    q_list, converged_list = solver.batch_ik(
        [[0.0, 0.0, 0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]]
    )
    print(q_list)
    print(converged_list)
