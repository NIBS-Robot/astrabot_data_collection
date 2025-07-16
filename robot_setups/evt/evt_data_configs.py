'''
Author: Si-Yuan Huang
Date: 2025-04-11 06:05:49
LastEditors: Si-Yuan Huang
LastEditTime: 2025-04-15 02:11:59
FilePath: /code/policy_learning_pipline/robot_learning/robot/evt/evt_data_configs.py
Description: EVT data transform configs.

'''
from robot_learning.common.data_types import PoseControlRepr, RotationRepr
from dataclasses import dataclass, field
from robot_learning.common.data_transform_fn import (
    # Outer Wrappers
    DataTransform,
    # DictMatchedTransform,
    DictSharedTransform,
    ActionConversionTransform,
    PoseConversionTransform,
    DataTransformConfig,
    RepackDictTransform,
    # SplitDictTransform,
    # ImagePaddingResize,
    ImageRandomCrop,
    # CompositeDataTransform,
)
from robot_learning.common.constants import (
    ACTION,
    OBS_STATE_PREFIX,
    OBS_IMAGE_PREFIX,
    OBS_STATE_POSE,
    OBS_STATE_JOINT,
    # OBS_STATE_GRIPPER,
    LEFT_SUFFIX,
    RIGHT_SUFFIX,
)


@DataTransformConfig.register_subclass("evt1c_arm")
@dataclass(frozen=True)
class EVT1CArmDataCfg(DataTransformConfig):
    """
    Data transform config for EVT1C arms-only.
    """
    # TODO(Yanjun): Change to EVT1C situation.
    # This is for future data collection pipeline, not required for now.
    sensor_preprocessor: DataTransform = field(
        default_factory=lambda: DictSharedTransform(
            transform_fn={
                (
                    f"{OBS_STATE_POSE}_{LEFT_SUFFIX}",
                    f"{OBS_STATE_POSE}_{RIGHT_SUFFIX}",
                ): [
                    PoseConversionTransform(
                        # Conversion from repr to repr.
                        from_repr=RotationRepr.EULER,
                        to_repr=RotationRepr.ROTATION_6D,
                        # Conversion kwargs.
                        kwargs={"seq": "ZYX", "degrees": False, "euler_in_rpy": True},
                    )
                ],
                (f"{ACTION}_{LEFT_SUFFIX}", f"{ACTION}_{RIGHT_SUFFIX}"): [
                    ActionConversionTransform(
                        # Conversion from repr to repr.
                        from_repr=PoseControlRepr.EULER,
                        to_repr=PoseControlRepr.ROTATION_6D,
                        # Conversion kwargs.
                        kwargs={"seq": "ZYX", "degrees": False, "euler_in_rpy": True},
                    )
                ],
            }
        )
    )

    # This transform is called inside of __getitem__ of the dataset, as such it can take advantage of the
    # data loader worker pool to parallelize its processing.
    dataset_postprocessor: DataTransform = field(
        default_factory=lambda: DictSharedTransform(
            transform_fn={
                # Image resizing and random cropping.
                # Do not modify this transform.
                (
                    f"{OBS_IMAGE_PREFIX}_{LEFT_SUFFIX}_wrist",
                    f"{OBS_IMAGE_PREFIX}_{RIGHT_SUFFIX}_wrist",
                    f"{OBS_IMAGE_PREFIX}_head",
                    f"{OBS_IMAGE_PREFIX}_chest",
                ): [ImageRandomCrop(
                    output_shape=(224, 224),
                    crop_ratio=0.9,
                    crop_square=True
                )]
            }
        )
    )

    # Repack data for the model.
    model_preprocessor: DataTransform = field(
        default_factory=lambda: RepackDictTransform(
            pattern={
                # Concatenate all the states into a single observation_states
                OBS_STATE_PREFIX: (
                    f"{OBS_STATE_POSE}_left",
                    f"{OBS_STATE_JOINT}_left",
                    f"{OBS_STATE_PREFIX}_gripper_left",
                    f"{OBS_STATE_POSE}_right",
                    f"{OBS_STATE_JOINT}_right",
                    f"{OBS_STATE_PREFIX}_gripper_right",
                    -1,  # Concatenate along the last dimension.
                ),
                # Concatenate all the actions into a single action.
                ACTION: (
                    f"{ACTION}_{LEFT_SUFFIX}",
                    f"{ACTION}_{RIGHT_SUFFIX}",
                    -1,  # Concatenate along the last dimension.
                ),
            }
        )
    )

    # # Speccify how to split the composite action into
    # # actions for different parts of the robot.
    # # TODO: Deployment pipeline need this, but hasn't been implemented yet.
    # output_processor: DataTransform = field(
    #     default_factory=lambda: SplitDictTransform(
    #         pattern={
    #             ACTION: {
    #                 f"{ACTION}_{LEFT_SUFFIX}": "0:10",
    #                 f"{ACTION}_{RIGHT_SUFFIX}": "10:20",
    #             }
    #         }
    #     )
    # )