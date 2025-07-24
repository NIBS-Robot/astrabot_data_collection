'''
Author: junhao.tu junhao.tu@astrabot.com
Date: 2025-07-24 15:52:39
LastEditors: junhao.tu junhao.tu@astrabot.com
LastEditTime: 2025-07-24 16:05:44
FilePath: /rndcode/projects/common/robot_setups/umi/umi_data_configs.py
Description:    
'''

import numpy as np
from common.constants import (
    ACTION,
    OBS_STATE_PREFIX,
    OBS_IMAGE_PREFIX,
    OBS_STATE_POSE,
    OBS_STATE_JOINT,
    OBS_STATE_GRIPPER,
    LEFT_SUFFIX,
    RIGHT_SUFFIX,
)
from common.data_transform_fn import (
    # Outer Wrappers
    DataTransform,
    DictMatchedTransform,
    DictSharedTransform,
    ActionConversionTransform,
    PoseConversionTransform,
    DataTransformConfig,
    RepackDictTransform,
    SplitDictTransform,
    ImagePaddingResize,
    ImageRandomCrop,
    CompositeDataTransform,
    MapDictTransform,
    AddFieldsTransform,
)
from dataclasses import dataclass, field
from common.data_types import PoseControlRepr, RotationRepr


@DataTransformConfig.register_subclass("umi")
@dataclass(frozen=True)
class UmiDataCfg(DataTransformConfig):
    # 1. Conversion of the two rotation repr from raw sensor data.
    sensor_preprocessor: DataTransform = field(
        default_factory=lambda: DictMatchedTransform(
            transform_fn={
                # TODO(Refactor): how to avoid hard-coding the keys? need a factory.
                # OBS_STATE_POSE: [
                #     PoseConversionTransform(
                #         from_repr=RotationRepr.EULER,
                #         to_repr=RotationRepr.ROTATION_6D,
                #         kwargs={"seq": "ZYX", "degrees": False, "euler_in_rpy": True},
                #     )
                # ],
                ACTION: [
                    ActionConversionTransform(
                        from_repr=PoseControlRepr.EULER,
                        to_repr=PoseControlRepr.ROTATION_6D,
                        kwargs={"seq": "ZYX", "degrees": False, "euler_in_rpy": True},
                    )
                ],
            }
        )
    )
    # 2. Post-dataset / -sensor data processing.
    # This transform will be called at the end of the __getitem__ of the dataset.
    # - May apply to data coming out of Lerobot dataset - dictionary of tensors
    #   - Image padding and resizing.
    #   - (Not using here but reserved api) Action relativity conversion can be done here.
    dataset_postprocessor: DataTransform = field(
        default_factory=lambda: DictSharedTransform(
            transform_fn={
                # Image padding and resizing.
                # Use Padding to resize the image to the target shape.
                (f"{OBS_IMAGE_PREFIX}_right_wrist_camera", f"{OBS_IMAGE_PREFIX}_right_wrist_camera"): [
                    ImagePaddingResize(
                        target_shape=(224, 224), pad_value=0, pad_mode="bottom"
                    )
                ],
            }
        )
    )
    # dataset_postprocessor: DataTransform = field(
    #     default_factory=lambda: DictSharedTransform(transform_fn={
    #         # Image padding and resizing.
    #         # Use Padding to resize the image to the target shape.
    #         (f"{OBS_IMAGE_PREFIX}_gopro",
    #         f"{OBS_IMAGE_PREFIX}_d455"): ImageRandomCrop(
    #             output_shape=(224, 224),
    #             crop_ratio=0.9
    #         )}
    #     )
    # )

    # # Repack data for the model.
    # This is for pi0, where the states are concatenated into one vector.
    model_preprocessor: DataTransform = field(
        default_factory=lambda: RepackDictTransform(
            pattern={
                OBS_STATE_PREFIX: (
                    OBS_STATE_POSE,
                    OBS_STATE_JOINT,
                    OBS_STATE_GRIPPER,
                    -1,
                ),
            }
        )
    )

    # Do nothing.
    # output_processor: DataTransformConfig = field(
    #     default_factory=DataTransformConfig
    # )