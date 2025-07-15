"""
Author: Si-Yuan Huang
Date: 2025-01-25 12:11:52
LastEditors: Si-Yuan Huang siyuan.huang@quantgroup.com
LastEditTime: 2025-03-18 09:56:19
FilePath: /code/policy_learning_pipline/robot_learning/policy/common/normalize_util.py
Description: TODO(Siyuan): This file is deprecated.
"""

from robot_learning.policy.common.normalizer import SingleFieldLinearNormalizer
from robot_learning.utils.pytorch_util import (
    dict_apply,
    dict_apply_reduce,
    dict_apply_split,
)
from typing import List
import numpy as np
from robot_learning.common.constants import (
    OBS_NORMALIZER_KEY_PREFIX,
    ACTION_NORMALIZER_KEY_PREFIX,
)


def array_to_stats(arr: np.ndarray):
    """
    For all get_*_from_stat(stat) functions,
    this function should be used to convert the array to stats.
    """
    stat = {
        "min": np.min(arr, axis=0),
        "max": np.max(arr, axis=0),
        "mean": np.mean(arr, axis=0),
        "std": np.std(arr, axis=0),
    }
    return stat


def get_range_normalizer_from_stat(
    stat, output_max=1, output_min=-1, range_eps=1e-7, **kwargs
):
    """Get range normalizer from stat for all dimensions.

    Args:
        stat (dict): stats for all dimensions.
        output_max (int, optional): max value for normalization. Defaults to 1.
        output_min (int, optional): min value for normalization. Defaults to -1.
        range_eps (float, optional): epsilon for range. Defaults to 1e-7.
    """
    input_max = stat["max"]
    input_min = stat["min"]
    input_range = input_max - input_min
    ignore_dim = input_range < range_eps
    input_range[ignore_dim] = output_max - output_min
    scale = (output_max - output_min) / input_range
    offset = output_min - scale * input_min
    offset[ignore_dim] = (output_max + output_min) / 2 - input_min[ignore_dim]

    return SingleFieldLinearNormalizer.create_manual(
        scale=scale, offset=offset, input_stats_dict=stat
    )


def get_image_range_normalizer(stats, **kwargs):
    """Normalizer for normalized image in range [0, 1]

    Returns:
        _type_: _description_
    """
    scale = np.array([2], dtype=np.float32)
    offset = np.array([-1], dtype=np.float32)
    stat = {
        "min": np.array([0], dtype=np.float32),
        "max": np.array([1], dtype=np.float32),
        "mean": np.array([0.5], dtype=np.float32),
        "std": np.array([np.sqrt(1 / 12)], dtype=np.float32),
    }
    return SingleFieldLinearNormalizer.create_manual(
        scale=scale, offset=offset, input_stats_dict=stat
    )


def get_identity_normalizer_from_stat(stat, **kwargs):
    scale = np.ones_like(stat["min"])
    offset = np.zeros_like(stat["min"])
    return SingleFieldLinearNormalizer.create_manual(
        scale=scale, offset=offset, input_stats_dict=stat
    )


# ============================ Pose Normalizer implementations ==================================
# def pose_normalizer_from_stat(stat):
#     """ TODO: Deprecated.
#         This is for 9D pose: 3D position + 6D rotation
#         only the position dimension is normalized to [-1, 1].
#         Rotation remains unchanged.

#     Args:
#         stat (_type_): _description_

#     Returns:
#         _type_: _description_
#     """
#     result = dict_apply_split(
#         stat, lambda x: {
#             'pos': x[...,:3],
#             'other': x[...,3:]
#     })
#     def get_pos_param_info(stat, output_max=1, output_min=-1, range_eps=1e-7):
#         # Normalize position dimension to [-1, 1]
#         input_max = stat['max']
#         input_min = stat['min']
#         input_range = input_max - input_min
#         ignore_dim = input_range < range_eps
#         input_range[ignore_dim] = output_max - output_min
#         scale = (output_max - output_min) / input_range
#         offset = output_min - scale * input_min
#         offset[ignore_dim] = (output_max + output_min) / 2 - input_min[ignore_dim]
#         return {'scale': scale, 'offset': offset}, stat
#     def get_other_param_info(stat):
#         example = stat['max']
#         scale = np.ones_like(example)
#         offset = np.zeros_like(example)
#         info = {
#             'max': np.ones_like(example),
#             'min': np.full_like(example, -1),
#             'mean': np.zeros_like(example),
#             'std': np.ones_like(example)
#         }
#         return {'scale': scale, 'offset': offset}, info
#     pos_param, pos_info = get_pos_param_info(result['pos'])
#     other_param, other_info = get_other_param_info(result['other'])
#     param = dict_apply_reduce(
#         [pos_param, other_param],
#         lambda x: np.concatenate(x,axis=-1, dtype=np.float32))
#     info = dict_apply_reduce(
#         [pos_info, other_info],
#         lambda x: np.concatenate(x,axis=-1, dtype=np.float32))
#     return SingleFieldLinearNormalizer.create_manual(
#         scale=param['scale'],
#         offset=param['offset'],
#         input_stats_dict=info
#     )


def pose9d_normalizer_from_stat(stat, **kwargs):
    """This is for 9D pose: 3D position + 6D rotation
        only the position dimension is normalized to [-1, 1].
        Rotation remains unchanged.

    Args:
        stat (Dict): stats for all dimensions.

    Returns:
        SingleFieldLinearNormalizer: Normalizer for 9D pose.
    """
    result = dict_apply_split(stat, lambda x: {"pos": x[..., :3], "rot": x[..., 3:]})

    def get_pos_param_info(stat, output_max=1, output_min=-1, range_eps=1e-7):
        # Normalize position dimension to [-1, 1]
        input_max = stat["max"]
        input_min = stat["min"]
        input_range = input_max - input_min
        ignore_dim = input_range < range_eps
        input_range[ignore_dim] = output_max - output_min
        scale = (output_max - output_min) / input_range
        offset = output_min - scale * input_min
        offset[ignore_dim] = (output_max + output_min) / 2 - input_min[ignore_dim]
        return {"scale": scale, "offset": offset}, stat

    def get_rot_param_info(stat):
        example = stat["max"]
        scale = np.ones_like(example)
        offset = np.zeros_like(example)
        info = {
            "max": np.ones_like(example),
            "min": np.full_like(example, -1),
            "mean": np.zeros_like(example),
            "std": np.ones_like(example),
        }
        return {"scale": scale, "offset": offset}, info

    pos_param, pos_info = get_pos_param_info(result["pos"])
    other_param, other_info = get_rot_param_info(result["rot"])
    param = dict_apply_reduce(
        [pos_param, other_param], lambda x: np.concatenate(x, axis=-1, dtype=np.float32)
    )
    info = dict_apply_reduce(
        [pos_info, other_info], lambda x: np.concatenate(x, axis=-1, dtype=np.float32)
    )
    return SingleFieldLinearNormalizer.create_manual(
        scale=param["scale"], offset=param["offset"], input_stats_dict=info
    )


# ============================ Action Normalizer implementations ==================================
# Add new action normalizer here. Need to have two inputs: stat and abs_action.
def action10d_normalizer_from_stat(stat, abs_action):
    """This is for 9D pose, 3D position and 6D rotation,
        only the position is normalized to [-1, 1].
        Rotation remains unchanged.

    Args:
        stat (_type_): _description_

    Returns:
        _type_: _description_
    """
    result = dict_apply_split(
        stat, lambda x: {"pos": x[..., :3], "rot": x[..., 3:9], "gripper": x[..., 9:]}
    )

    def get_pos_param_info(
        stat,
        abs_action,
        output_max=1.0,
        output_min=-1.0,
        range_eps=1e-7,
    ):
        if not abs_action:
            # Relative action, no normalization. testing.
            # Relative action, scaling only.
            stacked = np.vstack([np.abs(stat["max"]), np.abs(stat["min"])])
            scale = np.max(stacked, axis=0)
            print(f"[Action10dNormalizer] Relative action, Scale: {scale}")
            return {"scale": 1 / scale, "offset": np.zeros_like(stat["max"])}, stat
        # Normalize position dimension to [-1, 1]
        print("[Action10dNormalizer] Absolute action.")
        input_max = stat["max"]
        input_min = stat["min"]
        input_range = input_max - input_min
        ignore_dim = input_range < range_eps
        input_range[ignore_dim] = output_max - output_min
        scale = (output_max - output_min) / input_range
        offset = output_min - scale * input_min
        offset[ignore_dim] = (output_max + output_min) / 2 - input_min[ignore_dim]
        return {"scale": scale, "offset": offset}, stat

    def get_rot_param_info(stat):
        example = stat["max"]
        scale = np.ones_like(example)
        offset = np.zeros_like(example)
        info = {
            "max": np.ones_like(example),
            "min": np.full_like(example, -1),
            "mean": np.zeros_like(example),
            "std": np.ones_like(example),
        }
        return {"scale": scale, "offset": offset}, info

    def get_gripper_param_info(stat):
        example = stat["max"]
        scale = np.ones_like(example) * 2
        offset = np.ones_like(example) * -1
        info = {
            "max": np.ones_like(example),
            "min": np.zeros_like(example),
            "mean": np.ones_like(example) * 0.5,
            "std": np.ones_like(example) * 1 / 12,
        }
        return {"scale": scale, "offset": offset}, info

    pos_param, pos_info = get_pos_param_info(stat=result["pos"], abs_action=abs_action)
    rot_param, rot_info = get_rot_param_info(stat=result["rot"])
    gripper_param, gripper_info = get_gripper_param_info(stat=result["gripper"])
    param = dict_apply_reduce(
        [pos_param, rot_param, gripper_param],
        lambda x: np.concatenate(x, axis=-1, dtype=np.float32),
    )
    info = dict_apply_reduce(
        [pos_info, rot_info, gripper_info],
        lambda x: np.concatenate(x, axis=-1, dtype=np.float32),
    )
    # print(param)
    return SingleFieldLinearNormalizer.create_manual(
        scale=param["scale"], offset=param["offset"], input_stats_dict=info
    )


def action3pts_normalizer_from_stat(stat, abs_action=None):
    # TODO(Si-Yuan): Test this version from Haojie.
    result = dict_apply_split(
        stat, lambda x: {"pos1": x[..., :3], "pos2": x[..., 3:6], "pos3": x[..., 6:9]}
    )

    def get_pos_param_info(stat, output_max=1, output_min=-1, range_eps=1e-7):
        # -1, 1 normalization
        input_max = stat["max"]
        input_min = stat["min"]
        input_range = input_max - input_min
        ignore_dim = input_range < range_eps
        input_range[ignore_dim] = output_max - output_min
        scale = (output_max - output_min) / input_range
        offset = output_min - scale * input_min
        offset[ignore_dim] = (output_max + output_min) / 2 - input_min[ignore_dim]
        return {"scale": scale, "offset": offset}, stat

    pos_param1, pos_info1 = get_pos_param_info(result["pos1"])
    pos_param2, pos_info2 = get_pos_param_info(result["pos2"])
    pos_param3, pos_info3 = get_pos_param_info(result["pos3"])
    param = dict_apply_reduce(
        [pos_param1, pos_param2, pos_param3], lambda x: np.concatenate(x, axis=-1)
    )
    info = dict_apply_reduce(
        [pos_info1, pos_info2, pos_info3], lambda x: np.concatenate(x, axis=-1)
    )
    return SingleFieldLinearNormalizer.create_manual(
        scale=param["scale"], offset=param["offset"], input_stats_dict=info
    )


# ============================ Robomimic ==================================
def robomimic_abs_action_normalizer_from_stat(stat, rotation_transformer):
    result = dict_apply_split(
        stat, lambda x: {"pos": x[..., :3], "rot": x[..., 3:6], "gripper": x[..., 6:]}
    )

    def get_pos_param_info(stat, output_max=1, output_min=-1, range_eps=1e-7):
        # -1, 1 normalization
        input_max = stat["max"]
        input_min = stat["min"]
        input_range = input_max - input_min
        ignore_dim = input_range < range_eps
        input_range[ignore_dim] = output_max - output_min
        scale = (output_max - output_min) / input_range
        offset = output_min - scale * input_min
        offset[ignore_dim] = (output_max + output_min) / 2 - input_min[ignore_dim]

        return {"scale": scale, "offset": offset}, stat

    def get_rot_param_info(stat):
        example = rotation_transformer.forward(stat["mean"])
        scale = np.ones_like(example)
        offset = np.zeros_like(example)
        info = {
            "max": np.ones_like(example),
            "min": np.full_like(example, -1),
            "mean": np.zeros_like(example),
            "std": np.ones_like(example),
        }
        return {"scale": scale, "offset": offset}, info

    def get_gripper_param_info(stat):
        example = stat["max"]
        scale = np.ones_like(example)
        offset = np.zeros_like(example)
        info = {
            "max": np.ones_like(example),
            "min": np.full_like(example, -1),
            "mean": np.zeros_like(example),
            "std": np.ones_like(example),
        }
        return {"scale": scale, "offset": offset}, info

    pos_param, pos_info = get_pos_param_info(result["pos"])
    rot_param, rot_info = get_rot_param_info(result["rot"])
    gripper_param, gripper_info = get_gripper_param_info(result["gripper"])

    param = dict_apply_reduce(
        [pos_param, rot_param, gripper_param], lambda x: np.concatenate(x, axis=-1)
    )
    info = dict_apply_reduce(
        [pos_info, rot_info, gripper_info], lambda x: np.concatenate(x, axis=-1)
    )

    return SingleFieldLinearNormalizer.create_manual(
        scale=param["scale"], offset=param["offset"], input_stats_dict=info
    )


def robomimic_abs_action_only_normalizer_from_stat(stat):
    result = dict_apply_split(stat, lambda x: {"pos": x[..., :3], "other": x[..., 3:]})

    def get_pos_param_info(stat, output_max=1, output_min=-1, range_eps=1e-7):
        # -1, 1 normalization
        input_max = stat["max"]
        input_min = stat["min"]
        input_range = input_max - input_min
        ignore_dim = input_range < range_eps
        input_range[ignore_dim] = output_max - output_min
        scale = (output_max - output_min) / input_range
        offset = output_min - scale * input_min
        offset[ignore_dim] = (output_max + output_min) / 2 - input_min[ignore_dim]

        return {"scale": scale, "offset": offset}, stat

    def get_other_param_info(stat):
        example = stat["max"]
        scale = np.ones_like(example)
        offset = np.zeros_like(example)
        info = {
            "max": np.ones_like(example),
            "min": np.full_like(example, -1),
            "mean": np.zeros_like(example),
            "std": np.ones_like(example),
        }
        return {"scale": scale, "offset": offset}, info

    pos_param, pos_info = get_pos_param_info(result["pos"])
    other_param, other_info = get_other_param_info(result["other"])

    param = dict_apply_reduce(
        [pos_param, other_param], lambda x: np.concatenate(x, axis=-1)
    )
    info = dict_apply_reduce(
        [pos_info, other_info], lambda x: np.concatenate(x, axis=-1)
    )

    return SingleFieldLinearNormalizer.create_manual(
        scale=param["scale"], offset=param["offset"], input_stats_dict=info
    )


def robomimic_abs_action_only_dual_arm_normalizer_from_stat(stat):
    Da = stat["max"].shape[-1]
    Dah = Da // 2
    result = dict_apply_split(
        stat,
        lambda x: {
            "pos0": x[..., :3],
            "other0": x[..., 3:Dah],
            "pos1": x[..., Dah: Dah + 3],
            "other1": x[..., Dah + 3:],
        },
    )

    def get_pos_param_info(stat, output_max=1, output_min=-1, range_eps=1e-7):
        # -1, 1 normalization
        input_max = stat["max"]
        input_min = stat["min"]
        input_range = input_max - input_min
        ignore_dim = input_range < range_eps
        input_range[ignore_dim] = output_max - output_min
        scale = (output_max - output_min) / input_range
        offset = output_min - scale * input_min
        offset[ignore_dim] = (output_max + output_min) / 2 - input_min[ignore_dim]

        return {"scale": scale, "offset": offset}, stat

    def get_other_param_info(stat):
        example = stat["max"]
        scale = np.ones_like(example)
        offset = np.zeros_like(example)
        info = {
            "max": np.ones_like(example),
            "min": np.full_like(example, -1),
            "mean": np.zeros_like(example),
            "std": np.ones_like(example),
        }
        return {"scale": scale, "offset": offset}, info

    pos0_param, pos0_info = get_pos_param_info(result["pos0"])
    pos1_param, pos1_info = get_pos_param_info(result["pos1"])
    other0_param, other0_info = get_other_param_info(result["other0"])
    other1_param, other1_info = get_other_param_info(result["other1"])

    param = dict_apply_reduce(
        [pos0_param, other0_param, pos1_param, other1_param],
        lambda x: np.concatenate(x, axis=-1),
    )
    info = dict_apply_reduce(
        [pos0_info, other0_info, pos1_info, other1_info],
        lambda x: np.concatenate(x, axis=-1),
    )

    return SingleFieldLinearNormalizer.create_manual(
        scale=param["scale"], offset=param["offset"], input_stats_dict=info
    )


class NormalizerFactory:
    # Register the normalizers here.
    NORMALIZER_MAP = {
        OBS_NORMALIZER_KEY_PREFIX.format("image"): get_image_range_normalizer,
        OBS_NORMALIZER_KEY_PREFIX.format("video"): get_image_range_normalizer,
        OBS_NORMALIZER_KEY_PREFIX.format("rotation_6d"): pose9d_normalizer_from_stat,
        ACTION_NORMALIZER_KEY_PREFIX.format(
            "rotation_6d"
        ): action10d_normalizer_from_stat,
        ACTION_NORMALIZER_KEY_PREFIX.format("3_pts"): action3pts_normalizer_from_stat,
    }
    _DEFAULT_NORMALIZER = get_range_normalizer_from_stat

    @classmethod
    def get_normalizer(cls, key, stats, **kwargs):
        if key in cls.NORMALIZER_MAP:
            return cls.NORMALIZER_MAP[key](stats, **kwargs)
        else:
            print(f"[NormalizerFactory] Using default range normalizer for {key}.")
            return cls._DEFAULT_NORMALIZER(stats, **kwargs)

    @classmethod
    def compose_normalizers(cls, normalizer_list: List[SingleFieldLinearNormalizer]):
        params_list = []
        info_list = []
        for normalizer in normalizer_list:
            this_info_dict = dict(normalizer.params_dict.pop("input_stats"))
            this_info_dict = dict_apply(
                this_info_dict, lambda x: x.detach().cpu().numpy()
            )
            this_params = dict(normalizer.params_dict)
            this_params = dict_apply(this_params, lambda x: x.detach().cpu().numpy())
            params_list.append(this_params)
            info_list.append(this_info_dict)
        params_list = dict_apply_reduce(
            params_list, lambda x: np.concatenate(x, axis=-1)
        )
        info_list = dict_apply_reduce(info_list, lambda x: np.concatenate(x, axis=-1))
        return SingleFieldLinearNormalizer.create_manual(
            scale=params_list["scale"],
            offset=params_list["offset"],
            input_stats_dict=info_list,
        )


NORMALIZER_FACTORY = NormalizerFactory()


if __name__ == "__main__":
    # Test Compose Normalizer
    action_stat = {
        "mean": [
            301.84625244140625,
            -78.12165832519531,
            322.5489807128906,
            0.5212665796279907,
            0.35991406440734863,
            0.48581457138061523,
            0.3767370879650116,
            -0.7081397771835327,
            -0.1534603089094162,
            0.6437470316886902,
        ],
        "std": [
            69.41763305664062,
            127.9778823852539,
            63.951900482177734,
            0.30375897884368896,
            0.35075193643569946,
            0.383971244096756,
            0.358303040266037,
            0.36070317029953003,
            0.2730708718299866,
            0.4768902361392975,
        ],
        "max": [
            537.3690185546875,
            232.46136474609375,
            508.369873046875,
            0.9997422099113464,
            0.9978725910186768,
            0.9999997615814209,
            0.9999703168869019,
            0.7004953026771545,
            0.9001970291137695,
            1.0,
        ],
        "min": [
            82.08146667480469,
            -333.6237487792969,
            141.48826599121094,
            -0.4015257656574249,
            -0.8508183360099792,
            -0.7481541633605957,
            -0.5553286075592041,
            -0.999999463558197,
            -0.896293580532074,
            0.0,
        ],
    }
    action_stat = dict_apply(action_stat, lambda x: np.array(x))
    termination_stat = {"mean": [0.0], "std": [0.0], "max": [1.0], "min": [0.0]}
    termination_stat = dict_apply(termination_stat, lambda x: np.array(x))
    normalizer_list = [
        NormalizerFactory.get_normalizer(
            "action/rotation_6d", action_stat, abs_action=True
        ),
        NormalizerFactory.get_normalizer("termination", termination_stat),
    ]
    composed_normalizer = NormalizerFactory.compose_normalizers(normalizer_list)
    # print(composed_normalizer)
