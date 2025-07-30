'''
Author: junhao.tu junhao.tu@astrabot.com
Date: 2025-07-23 16:55:02
LastEditors: junhao.tu junhao.tu@astrabot.com
LastEditTime: 2025-07-23 18:27:23
FilePath: /rndcode/projects/robot_data_collection/scripts/gripper_detector.py
Description: 
'''
import numpy as np
from robot_common.utils.transform_util import Transform, Rotation


def quest_action_to_umi_action(action: np.ndarray) -> np.ndarray:
    '''
    Convert the quest action (x, y, z, qx, qy, qz, qw, gripper_states) 
    to the umi action (x, y, z, roll, pitch, yaw, gripper_states).
    '''
    
    # change the quest action to the umi action
    tf_translation = action[:3] * 1000.  # xarm needs mm.
    tf_rotation = Rotation.from_quat(action[3:7])
    
    tf_umi = Transform(
        rotation=tf_rotation, translation=tf_translation
    )

    target_ee = tf_umi.to_rep(
        to_rep="euler", seq="ZYX", degrees=True, euler_in_rpy=True
    )
    
    # keep the gripper state
    action = np.concatenate([target_ee, action[7:]])

    return action