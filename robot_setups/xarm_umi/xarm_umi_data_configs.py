"""
Author: junhao.tu junhao.tu@astrabot.com
Date: 2025-07-24 15:52:39
LastEditors: junhao.tu junhao.tu@astrabot.com
LastEditTime: 2025-11-18 16:07:44
FilePath: /rndcode/projects/robot_data_collection/umi/dataset/configs/xarm_umi/xarm_umi_data_configs.py
Description:
"""

from robot_common.constants import (
    ACTION_PREFIX,
    OBS_IMAGE_PREFIX,
    RIGHT_SUFFIX,
    ACTION,
    OBS_STATE_PREFIX,
    LEFT_SUFFIX,
    # OBS_STATE_POSE,
    OBS_STATE_GRIPPER,
)
from robot_common.data_transform.data_transform_fn import (
    # Outer Wrappers
    DataTransform,
    DictMatchedTransform,
    ActionConversionTransform,
    DataTransformConfig,
    RepackDictTransform,
    ImageRandomCrop,
    ImagePaddingResize,
    # DictSharedTransform,
    PoseConversionTransform,
    EEFActionOutputTransform,
)
from dataclasses import dataclass, field
from robot_common.data_types import PoseControlRepr, RotationRepr


@DataTransformConfig.register_subclass("xarm_umi_calibration")
@dataclass
class XarmUmiCalibrationDataCfg(DataTransformConfig):
    sensor_preprocessor: DataTransform = field(
        default_factory=lambda: DictMatchedTransform(
            transform_fn={
                f"{ACTION_PREFIX}_{RIGHT_SUFFIX}_robot": [
                    ActionConversionTransform(
                        from_repr=PoseControlRepr.EULER,
                        from_kwargs={
                            "seq": "ZYX",
                            "degrees": True,
                            "euler_in_rpy": True,
                        },
                        to_repr=PoseControlRepr.ROTATION_6D,
                    )
                ],
                f"{ACTION_PREFIX}_{RIGHT_SUFFIX}_umi": [
                    ActionConversionTransform(
                        from_repr=PoseControlRepr.QUAT,
                        to_repr=PoseControlRepr.ROTATION_6D,
                    )
                ],
            }
        )
    )


@DataTransformConfig.register_subclass("xarm_umi")
@dataclass
class XarmUmiDataCfg(DataTransformConfig):
    sensor_preprocessor: DataTransform = field(
        default_factory=lambda: DictMatchedTransform(
            transform_fn={
                f"{ACTION_PREFIX}_{RIGHT_SUFFIX}": [
                    ActionConversionTransform(
                        from_repr=PoseControlRepr.QUAT,
                        to_repr=PoseControlRepr.ROTATION_6D,
                    )
                ],
            }
        )
    )


@DataTransformConfig.register_subclass("xarm_umi_visual_only")
@dataclass
class XarmUmiVisualOnlyDataCfg(DataTransformConfig):
    """
    Single UMI gripper with visual observation only.
    """

    sensor_preprocessor: DataTransform = field(
        default_factory=lambda: DictMatchedTransform(
            transform_fn={
                f"{ACTION_PREFIX}_{RIGHT_SUFFIX}": [
                    ActionConversionTransform(
                        from_repr=PoseControlRepr.EULER,
                        from_kwargs={
                            "seq": "ZYX",
                            "degrees": False,
                            "euler_in_rpy": True,
                        },
                        to_repr=PoseControlRepr.ROTATION_6D,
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
                    ),
                    # ImageFixedCrop(height_range=(0, 400), width_range=(0, 640)),
                    ImageRandomCrop(
                        output_shape=(224, 224), crop_ratio=0.9, crop_square=True
                    ),
                ],
            }
        )
    )

    model_preprocessor: DataTransform = field(
        default_factory=lambda: RepackDictTransform(
            pattern={
                ACTION: (
                    f"{ACTION_PREFIX}_{RIGHT_SUFFIX}",
                    -1,
                ),
            }
        )
    )


@DataTransformConfig.register_subclass("xarm_umi_visual_only_deploy")
@dataclass
class XarmUmiVisualOnlyDeployDataCfg(DataTransformConfig):
    """
    Single UMI gripper with visual observation only.
    """

    sensor_preprocessor: DataTransform = field(
        default_factory=lambda: DictMatchedTransform(
            transform_fn={
                f"{ACTION_PREFIX}_{RIGHT_SUFFIX}": [
                    ActionConversionTransform(
                        from_repr=PoseControlRepr.EULER,
                        from_kwargs={
                            "seq": "ZYX",
                            "degrees": False,
                            "euler_in_rpy": True,
                        },
                        to_repr=PoseControlRepr.ROTATION_6D,
                    )
                ],
                f"{OBS_STATE_PREFIX}_{RIGHT_SUFFIX}": [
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
            }
        )
    )

    dataset_postprocessor: DataTransform = field(
        default_factory=lambda: DictMatchedTransform(
            transform_fn={
                f"{OBS_IMAGE_PREFIX}_{RIGHT_SUFFIX}_wrist_camera": [
                    ImagePaddingResize(
                        target_shape=(224, 224), pad_value=0, pad_mode="bottom"
                    ),
                    # ImageFixedCrop(height_range=(0, 400), width_range=(0, 640)),
                    ImageRandomCrop(
                        output_shape=(224, 224), crop_ratio=0.9, crop_square=True
                    ),
                ],
            }
        )
    )

    model_preprocessor: DataTransform = field(
        default_factory=lambda: RepackDictTransform(
            pattern={
                ACTION: (
                    f"{ACTION_PREFIX}_{RIGHT_SUFFIX}",
                    -1,
                ),
            }
        )
    )

    output_processor: DataTransform = field(
        default_factory=lambda: EEFActionOutputTransform(
            from_repr=PoseControlRepr.ROTATION_6D,
            to_repr=PoseControlRepr.EULER,
            to_kwargs={"seq": "ZYX", "degrees": False, "euler_in_rpy": True},
            split_pattern={
                ACTION: {
                    f"{ACTION_PREFIX}_{RIGHT_SUFFIX}": (0, 10),
                }
            },
        )
    )


@DataTransformConfig.register_subclass("xarm_umi_visual_abs_state")
@dataclass
class XarmUmiVisualAbsStateDataCfg(DataTransformConfig):
    """
    Single UMI gripper with visual observation and state.
    """

    sensor_preprocessor: DataTransform = field(
        default_factory=lambda: DictMatchedTransform(
            transform_fn={
                f"{ACTION_PREFIX}_{RIGHT_SUFFIX}": [
                    ActionConversionTransform(
                        from_repr=PoseControlRepr.EULER,
                        from_kwargs={
                            "seq": "ZYX",
                            "degrees": False,
                            "euler_in_rpy": True,
                        },
                        to_repr=PoseControlRepr.ROTATION_6D,
                    )
                ],
                f"{OBS_STATE_PREFIX}_{RIGHT_SUFFIX}": [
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
            }
        )
    )

    dataset_postprocessor: DataTransform = field(
        default_factory=lambda: DictMatchedTransform(
            transform_fn={
                f"{OBS_IMAGE_PREFIX}_{RIGHT_SUFFIX}_wrist_camera": [
                    # ImageFixedCrop(height_range=(0, 400), width_range=(0, 640)),
                    ImagePaddingResize(
                        target_shape=(224, 224), pad_value=0, pad_mode="bottom"
                    ),
                    ImageRandomCrop(
                        output_shape=(224, 224), crop_ratio=0.9, crop_square=True
                    ),
                ],
            }
        )
    )

    model_preprocessor: DataTransform = field(
        default_factory=lambda: RepackDictTransform(
            pattern={
                ACTION: (
                    f"{ACTION_PREFIX}_{RIGHT_SUFFIX}",
                    -1,
                ),
                OBS_STATE_PREFIX: (
                    f"{OBS_STATE_PREFIX}_{RIGHT_SUFFIX}",
                    f"{OBS_STATE_GRIPPER}_{RIGHT_SUFFIX}",
                    -1,
                ),
            }
        )
    )


@DataTransformConfig.register_subclass("xarm_umi_visual_abs_state_deploy")
@dataclass
class XarmUmiVisualAbsStateDeployDataCfg(DataTransformConfig):
    """
    Single UMI gripper with visual observation and state.
    """

    sensor_preprocessor: DataTransform = field(
        default_factory=lambda: DictMatchedTransform(
            transform_fn={
                f"{ACTION_PREFIX}_{RIGHT_SUFFIX}": [
                    ActionConversionTransform(
                        from_repr=PoseControlRepr.EULER,
                        from_kwargs={
                            "seq": "ZYX",
                            "degrees": False,
                            "euler_in_rpy": True,
                        },
                        to_repr=PoseControlRepr.ROTATION_6D,
                    )
                ],
                f"{OBS_STATE_PREFIX}_{RIGHT_SUFFIX}": [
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
            }
        )
    )

    dataset_postprocessor: DataTransform = field(
        default_factory=lambda: DictMatchedTransform(
            transform_fn={
                f"{OBS_IMAGE_PREFIX}_{RIGHT_SUFFIX}_wrist_camera": [
                    # ImageFixedCrop(height_range=(0, 400), width_range=(0, 640)),
                    ImagePaddingResize(
                        target_shape=(224, 224), pad_value=0, pad_mode="bottom"
                    ),
                    ImageRandomCrop(
                        output_shape=(224, 224), crop_ratio=0.9, crop_square=True
                    ),
                ],
            }
        )
    )

    model_preprocessor: DataTransform = field(
        default_factory=lambda: RepackDictTransform(
            pattern={
                ACTION: (
                    f"{ACTION_PREFIX}_{RIGHT_SUFFIX}",
                    -1,
                ),
                OBS_STATE_PREFIX: (
                    f"{OBS_STATE_PREFIX}_{RIGHT_SUFFIX}",
                    f"{OBS_STATE_GRIPPER}_{RIGHT_SUFFIX}",
                    -1,
                ),
            }
        )
    )

    output_processor: DataTransform = field(
        default_factory=lambda: EEFActionOutputTransform(
            from_repr=PoseControlRepr.ROTATION_6D,
            to_repr=PoseControlRepr.EULER,
            to_kwargs={"seq": "ZYX", "degrees": False, "euler_in_rpy": True},
            split_pattern={
                ACTION: {
                    f"{ACTION_PREFIX}_{RIGHT_SUFFIX}": (0, 10),
                }
            },
        )
    )


@DataTransformConfig.register_subclass("xarm_umi_dual")
@dataclass
class XarmUmiDualDataCfg(DataTransformConfig):
    sensor_preprocessor: DataTransform = field(
        default_factory=lambda: DictMatchedTransform(
            transform_fn={
                f"{ACTION_PREFIX}_{RIGHT_SUFFIX}": [
                    ActionConversionTransform(
                        from_repr=PoseControlRepr.QUAT,
                        to_repr=PoseControlRepr.ROTATION_6D,
                    )
                ],
                f"{ACTION_PREFIX}_{LEFT_SUFFIX}": [
                    ActionConversionTransform(
                        from_repr=PoseControlRepr.QUAT,
                        to_repr=PoseControlRepr.ROTATION_6D,
                    )
                ],
            }
        )
    )


@DataTransformConfig.register_subclass("xarm_umi_dual_visual_only")
@dataclass
class XarmUmiDualVisualOnlyDataCfg(DataTransformConfig):
    """
    Single UMI gripper with visual observation only.
    """

    sensor_preprocessor: DataTransform = field(
        default_factory=lambda: DictMatchedTransform(
            transform_fn={
                f"{ACTION_PREFIX}_{RIGHT_SUFFIX}": [
                    ActionConversionTransform(
                        from_repr=PoseControlRepr.EULER,
                        from_kwargs={
                            "seq": "ZYX",
                            "degrees": False,
                            "euler_in_rpy": True,
                        },
                        to_repr=PoseControlRepr.ROTATION_6D,
                    )
                ],
                f"{ACTION_PREFIX}_{LEFT_SUFFIX}": [
                    ActionConversionTransform(
                        from_repr=PoseControlRepr.EULER,
                        from_kwargs={
                            "seq": "ZYX",
                            "degrees": False,
                            "euler_in_rpy": True,
                        },
                        to_repr=PoseControlRepr.ROTATION_6D,
                    )
                ],
            }
        )
    )

    dataset_postprocessor: DataTransform = field(
        default_factory=lambda: DictMatchedTransform(
            transform_fn={
                f"{OBS_IMAGE_PREFIX}_{RIGHT_SUFFIX}_wrist_camera": [
                    # ImageFixedCrop(height_range=(0, 400), width_range=(0, 640)),
                    ImagePaddingResize(
                        target_shape=(224, 224), pad_value=0, pad_mode="bottom"
                    ),
                    ImageRandomCrop(
                        output_shape=(224, 224), crop_ratio=0.9, crop_square=True
                    ),
                ],
                f"{OBS_IMAGE_PREFIX}_{LEFT_SUFFIX}_wrist_camera": [
                    ImagePaddingResize(
                        target_shape=(224, 224), pad_value=0, pad_mode="bottom"
                    ),
                    # ImageFixedCrop(height_range=(0, 400), width_range=(0, 640)),
                    ImageRandomCrop(
                        output_shape=(224, 224), crop_ratio=0.9, crop_square=True
                    ),
                ],
            }
        )
    )

    model_preprocessor: DataTransform = field(
        default_factory=lambda: RepackDictTransform(
            pattern={
                ACTION: (
                    f"{ACTION_PREFIX}_{RIGHT_SUFFIX}",
                    f"{ACTION_PREFIX}_{LEFT_SUFFIX}",
                    -1,
                ),
            }
        )
    )


@DataTransformConfig.register_subclass("xarm_umi_dual_visual_only_deploy")
@dataclass
class XarmUmiDualVisualOnlyDeployDataCfg(DataTransformConfig):
    """
    Single UMI gripper with visual observation only.
    """

    sensor_preprocessor: DataTransform = field(
        default_factory=lambda: DictMatchedTransform(
            transform_fn={
                f"{ACTION_PREFIX}_{RIGHT_SUFFIX}": [
                    ActionConversionTransform(
                        from_repr=PoseControlRepr.EULER,
                        from_kwargs={
                            "seq": "ZYX",
                            "degrees": False,
                            "euler_in_rpy": True,
                        },
                        to_repr=PoseControlRepr.ROTATION_6D,
                    )
                ],
                f"{OBS_STATE_PREFIX}_{RIGHT_SUFFIX}": [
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
                f"{ACTION_PREFIX}_{LEFT_SUFFIX}": [
                    ActionConversionTransform(
                        from_repr=PoseControlRepr.EULER,
                        from_kwargs={
                            "seq": "ZYX",
                            "degrees": False,
                            "euler_in_rpy": True,
                        },
                        to_repr=PoseControlRepr.ROTATION_6D,
                    )
                ],
                f"{OBS_STATE_PREFIX}_{LEFT_SUFFIX}": [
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
            }
        )
    )

    dataset_postprocessor: DataTransform = field(
        default_factory=lambda: DictMatchedTransform(
            transform_fn={
                f"{OBS_IMAGE_PREFIX}_{RIGHT_SUFFIX}_wrist_camera": [
                    ImagePaddingResize(
                        target_shape=(224, 224), pad_value=0, pad_mode="bottom"
                    ),
                    # ImageFixedCrop(height_range=(0, 400), width_range=(0, 640)),
                    ImageRandomCrop(
                        output_shape=(224, 224), crop_ratio=0.9, crop_square=True
                    ),
                ],
                f"{OBS_IMAGE_PREFIX}_{LEFT_SUFFIX}_wrist_camera": [
                    ImagePaddingResize(
                        target_shape=(224, 224), pad_value=0, pad_mode="bottom"
                    ),
                    # ImageFixedCrop(height_range=(0, 400), width_range=(0, 640)),
                    ImageRandomCrop(
                        output_shape=(224, 224), crop_ratio=0.9, crop_square=True
                    ),
                ],
            }
        )
    )

    model_preprocessor: DataTransform = field(
        default_factory=lambda: RepackDictTransform(
            pattern={
                ACTION: (
                    f"{ACTION_PREFIX}_{RIGHT_SUFFIX}",
                    f"{ACTION_PREFIX}_{LEFT_SUFFIX}",
                    -1,
                ),
            }
        )
    )

    output_processor: DataTransform = field(
        default_factory=lambda: EEFActionOutputTransform(
            from_repr=PoseControlRepr.ROTATION_6D,
            to_repr=PoseControlRepr.EULER,
            to_kwargs={"seq": "ZYX", "degrees": False, "euler_in_rpy": True},
            split_pattern={
                ACTION: {
                    f"{ACTION_PREFIX}_{RIGHT_SUFFIX}": (0, 10),
                    f"{ACTION_PREFIX}_{LEFT_SUFFIX}": (10, 20),
                }
            },
        )
    )
