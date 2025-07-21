'''
Author: Si-Yuan Huang
Date: 2025-02-13 20:18:11
LastEditors: zhexin.shen jefferyshen1015@gmail.com
LastEditTime: 2025-07-21 10:44:57
FilePath: /rndcode/projects/common/data_types.py
Description:

'''
from enum import Enum


# ================================ Feature Related =================================
class FeatureType(str, Enum):
    """
    Feature type enum.
    """
    STATE = "state"  # Low dimensional state features of the robot.
    VISUAL = "visual"  # visual includes image and video.
    VIDEO = "video"
    IMAGE = "image"
    VISUAL_LANGUAGE = "visual_language"  # Reserved for large models.
    DEPTH = "depth"
    POINT_CLOUD = "point_cloud" 
    PROMPT = "prompt"  # Reserved for large models.
    AUDIO = "audio"
    ACTION = "action"  # TODO: duplicate with ActionType? Is there a better way to handle this?


class NormalizationMode(str, Enum):
    """
    Normalization mode enum.
    """

    MIN_MAX = "min_max"
    Q99 = "q99"  # q99 from pi0
    MEAN_STD = "mean_std"
    IDENTITY = "identity"
    IMAGE_NET = "imagenet"  # For image normalization.
    # ACTION = "ACTION"


# ================================ Task Related =================================
# class DatasetEpisodeQuality(str, Enum):
#     # TODO(code): correct this.
#     SUCCESS = "success"
#     RECOVERED = "recovered"
#     FAIL = "fail"
#     ABORT = "abort"
#     UNLABELLED = "N/A"


class DatasetEpisodeQuality(str, Enum):
    SMOOTH = "smooth"
    CORRECTED = "corrected"
    FAILED = "failed"
    UNLABELLED = "N/A"
    ABORT = "abort"


# ================================ Action Types =================================
# Rotation representation enum.
class RotationRepr(str, Enum):
    EULER = "euler"  # TODO(refactor): Now assuming seq=ZYX; ought to find a better way to handle this.
    QUAT = "quat"
    MATRIX = "matrix"
    ROTATION_6D = "rotation_6d"
    ROT_VEC = "rot_vec"


# Presumably, for arm EEF and head pose control.
class PoseControlRepr(str, Enum):
    EULER = "euler"
    QUAT = "quat"
    MATRIX = "matrix"
    ROTATION_6D = "rotation_6d"
    ROT_VEC = "rot_vec"
    THREE_POINTS = "3_pts"      # TODO: Experimental repr for two-finger gripper.
    FOUR_POINTS = "4_pts"       # TODO: Experimental repr for two-finger gripper.

# TODO: determine this action type enum.
class ActionType(str, Enum):
    POSE = "action_pose"
    POSE_GRIPPER = "action_pose_gripper"
    JOINT = "action_joint"
    COMPOSED = "action_composed"


# Action relative or absolute.
class ActionRelativity(str, Enum):
    RELATIVE = "rel"
    ABSOLUTE = "abs"



if __name__ == "__main__":
    a = FeatureType.VISUAL_LANGUAGE
    print(a in "visual_language")
    
