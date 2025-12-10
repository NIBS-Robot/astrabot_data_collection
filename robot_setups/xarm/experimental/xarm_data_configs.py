"""
Author: Si-Yuan Huang siyuan.huang@quantgroup.com
Date: 2025-02-20 13:58:09
LastEditors: Si-Yuan Huang siyuan.huang@astrabot.com
LastEditTime: 2025-12-10 18:19:55
FilePath: /rndcode/projects/robot_common/robot_setups/xarm/experimental/xarm_data_configs.py
Description:

"""

import numpy as np
from robot_common.constants import (
    ACTION,
    OBS_STATE_PREFIX,
    OBS_IMAGE_PREFIX,
    OBS_STATE_POSE,
    OBS_STATE_JOINT,
    OBS_STATE_GRIPPER,
    LEFT_SUFFIX,
    RIGHT_SUFFIX,
    PROMPT_PREFIX,
)
from robot_common.data_transform import (
    # Outer Wrappers
    DataTransform,
    # DictMatchedTransform,
    DictSharedTransform,
    ActionConversionTransform,
    PoseConversionTransform,
    DataTransformConfig,
    RepackDictTransform,
    SplitDictTransform,
    ImagePaddingResize,
    ImageRandomRotation,
    ImageRandomCrop,
    CompositeDataTransform,
    MapDictTransform,
    AddFieldsTransform,
    EEFActionOutputTransform,
    ClipValueTransform,
    RandomMaskingTransform,
    ToRelativePoseTransform,
    
)
from dataclasses import dataclass, field
from robot_common.data_types import PoseControlRepr, RotationRepr


@DataTransformConfig.register_subclass("xarm_single_stereo")
@dataclass
class XarmSingleStereoDataCfg(DataTransformConfig):
    # Conversion of the two rotation repr from raw sensor data.
    sensor_preprocessor: DataTransform = field(
        default_factory=lambda: DictSharedTransform(
            transform_fn={
                (
                    f"{OBS_STATE_POSE}_{LEFT_SUFFIX}",
                    f"{OBS_STATE_POSE}_{RIGHT_SUFFIX}",
                ): [
                    PoseConversionTransform(
                        from_repr=RotationRepr.EULER,
                        to_repr=RotationRepr.ROTATION_6D,
                        from_kwargs={
                            "seq": "ZYX",
                            "degrees": False,
                            "euler_in_rpy": True,
                        },
                    )
                ],
                (
                    f"{ACTION}_{LEFT_SUFFIX}",
                    f"{ACTION}_{RIGHT_SUFFIX}"
                ): [
                    ActionConversionTransform(
                        from_repr=PoseControlRepr.EULER,
                        to_repr=PoseControlRepr.ROTATION_6D,
                        from_kwargs={
                            "seq": "ZYX",
                            "degrees": False,
                            "euler_in_rpy": True,
                        },
                    )
                ],
            }
        )
    )
    dataset_postprocessor: DataTransform = field(
        default_factory=lambda: DictSharedTransform(
            transform_fn={
                (
                    f"{OBS_IMAGE_PREFIX}_right_eye",
                    # f"{OBS_IMAGE_PREFIX}_left_eye",
                    # f"{OBS_IMAGE_PREFIX}_chest",
                ): [
                    ImagePaddingResize(
                        target_shape=(224, 224),
                        pad_value=0,
                        pad_mode="center",
                    ),
                    ImageRandomCrop(
                        output_shape=(224, 224),
                        crop_ratio=0.9,
                        crop_square=True,
                    ),
                    ImageRandomRotation(
                        degrees=(-5.0, 5.0),
                        interpolation="bilinear",
                        fill=0.0,
                    ),
                    # ClipValueTransform(
                    #     min_value=0.0,
                    #     max_value=1.0,
                    # ),
                ],
                (
                    f"{OBS_IMAGE_PREFIX}_right_bottom_wrist",
                    f"{OBS_IMAGE_PREFIX}_right_top_wrist",
                ): [
                    # ImageFixedCrop(height_range=(0, 400), width_range=(0, 640)),
                    ImagePaddingResize(
                        target_shape=(224, 224),
                        pad_value=0,
                        pad_mode="center"
                    ),
                    ImageRandomCrop(
                        output_shape=(224, 224),
                        crop_ratio=0.9,
                        crop_square=True
                    ),
                ],
            },
            tolerant_missing_keys=True,
        )
    )
    model_preprocessor: DataTransform = field(
        default_factory=lambda: RepackDictTransform(
            pattern={
                OBS_STATE_PREFIX: (
                    # f"{OBS_STATE_POSE}_{LEFT_SUFFIX}",
                    # f"{OBS_STATE_JOINT}_{LEFT_SUFFIX}",
                    # f"{OBS_STATE_GRIPPER}_{LEFT_SUFFIX}",
                    f"{OBS_STATE_POSE}_{RIGHT_SUFFIX}",
                    f"{OBS_STATE_JOINT}_{RIGHT_SUFFIX}",
                    f"observation_states_gripper_right",  # TODO: Fix this conflict
                    -1,
                ),
                ACTION: "action_right",
            }
        )
    )
    output_processor: DataTransform = field(
        default_factory=lambda: EEFActionOutputTransform(
            from_repr=PoseControlRepr.ROTATION_6D,
            to_repr=PoseControlRepr.EULER,
            to_kwargs={
                "seq": "ZYX",
                "degrees": False,
                "euler_in_rpy": True,
            },
            split_pattern={
                ACTION: {
                    f"{ACTION}_{RIGHT_SUFFIX}": (0, 10),
                }
            },
        )
    )
