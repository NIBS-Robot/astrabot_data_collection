"""
Author: junhao.tu junhao.tu@astrabot.com
Date: 2025-07-24 15:52:39
LastEditors: junhao.tu junhao.tu@astrabot.com
LastEditTime: 2025-07-25 19:34:44
FilePath: /rndcode/projects/common/robot_setups/umi/umi_data_configs.py
Description:
"""

from robot_common.constants import (
    ACTION_PREFIX,
    OBS_IMAGE_PREFIX,
    RIGHT_SUFFIX,
)
from robot_common.data_transform_fn import (
    # Outer Wrappers
    DataTransform,
    DictMatchedTransform,
    ActionConversionTransform,
    DataTransformConfig,
    ImagePaddingResize,
)
from dataclasses import dataclass, field
from robot_common.data_types import PoseControlRepr


@DataTransformConfig.register_subclass("umi")
@dataclass
class UmiDataCfg(DataTransformConfig):
    sensor_preprocessor: DataTransform = field(
        default_factory=lambda: DictMatchedTransform(
            transform_fn={
                f"{ACTION_PREFIX}_{RIGHT_SUFFIX}": [
                    ActionConversionTransform(
                        from_repr=PoseControlRepr.EULER,
                        to_repr=PoseControlRepr.ROTATION_6D,
                        kwargs={"seq": "ZYX", "degrees": False, "euler_in_rpy": True},
                    )
                ],
            }
        )
    )

    dataset_postprocessor: DataTransform = field(
        default_factory=lambda: DictMatchedTransform(
            transform_fn={
                f"{OBS_IMAGE_PREFIX}_{RIGHT_SUFFIX}_wrist_camera": [
                    ImagePaddingResize(
                        target_shape=(224, 224), pad_value=0, pad_mode="bottom"
                    )
                ],
            }
        )
    )

    # model_preprocessor: DataTransform = field(
    #     default_factory=lambda: RepackDictTransform(
    #         pattern={
    #             OBS_STATE_PREFIX: (
    #                 OBS_STATE_POSE,
    #                 OBS_STATE_JOINT,
    #                 OBS_STATE_GRIPPER,
    #                 -1,
    #             ),
    #         }
    #     )
    # )
