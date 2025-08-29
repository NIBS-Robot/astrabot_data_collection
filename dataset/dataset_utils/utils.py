"""
Author: Adapted from LeRobot.
Date: 2025-05-09 02:22:06
LastEditors: junhao.tu
LastEditTime: 2025-06-23 01:58:55
FilePath: /code/projects/robot_learning/robot_learning/dataset/lerobot_utils/utils.py
Description:
- Define all the constants and utils for the LeRobotDataset.
- Added some customized metas, e.g. prompt augmentations, skill grounding, etc.
"""

import os
import re
import yaml
import json
import torch
import shutil
import hashlib
import logging
import textwrap
import datasets
import jsonlines
import numpy as np
from pathlib import Path
from pprint import pformat
import importlib.resources
from datetime import datetime
from itertools import accumulate
from types import SimpleNamespace
from PIL import Image as PILImage
from torchvision import transforms
from collections import OrderedDict
from collections.abc import Iterator
from typing import Any, Dict, List, Set, Tuple, Union
from datasets.table import embed_table_storage
from robot_common.constants import OBS_PREFIX, ACTION
from robot_common.data_structs import PolicyFeatureMeta
from robot_common.data_transform_fn import DataTransform
from robot_common.data_types import FeatureType, ActionType
from robot_common.skills.skill_metadata import SkillMetadata  # TODO(code): change where this is placed.
from huggingface_hub import DatasetCard, DatasetCardData, HfApi
from robot_common.utils.pytorch_util import dict_getattr_nested
import ray.data
import pyarrow.fs as pfs
import boto3
from fsspec.implementations.arrow import ArrowFSWrapper


DEFAULT_CHUNK_SIZE = 1000  # Max number of episodes per chunk

# Required by original LeRobotDataset.
INFO_PATH = "meta/info.json"
EPISODES_PATH = "meta/episodes.jsonl"
STATS_PATH = "meta/stats.json"
TASKS_PATH = "meta/tasks.jsonl"
# Customized Metas.
ACTION_STATS_PATH = "meta/action_stats.json"
ENV_METADATA_PATH = "meta/env_meta.jsonl"
SKILLS_PATH = "meta/skills"
PROMPT_AUGMENTATIONS_PATH = "meta/prompt_augmentations.json"
# Default paths for the dataset saving.
DEFAULT_VIDEO_PATH = (
    "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4"
)
DEFAULT_PARQUET_PATH = (
    "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet"
)
DEFAULT_IMAGE_PATH = (
    "images/{image_key}/episode_{episode_index:06d}/frame_{frame_index:06d}.jpg"
)
DEFAULT_DEPTH_PATH = "depth/chunk-{episode_chunk:03d}/{depth_key}/episode_{episode_index:06d}.svo2" # TODO: Determine this.

DATASET_CARD_TEMPLATE = """
---
# Metadata will go there
---
This dataset was created using [LeRobot](https://github.com/huggingface/lerobot).

## {}

"""

# Default features additional to the robot features.
DEFAULT_FEATURES = {
    "timestamp": {"dtype": "float32", "shape": (1,), "names": None},
    "frame_index": {"dtype": "int64", "shape": (1,), "names": None},
    "episode_index": {"dtype": "int64", "shape": (1,), "names": None},
    "index": {"dtype": "int64", "shape": (1,), "names": None},
    "task_index": {"dtype": "int64", "shape": (1,), "names": None},
    # Unique string identifier for tasks and skills.
    "task_id": {"dtype": "string", "shape": (1,), "names": None},
    "skill_id": {"dtype": "string", "shape": (1,), "names": None},
}

DATASET_TORCH_DTYPE_MAPPING = {
    "float32": torch.float32,
    "int64": torch.int64,
    "depth": torch.float32,
    "video": torch.uint8,
    "image": torch.uint8,
}


def prepare_timestamps(
    sample_rate: float, horizon: int, n_obs_steps: int
) -> Dict[str, List[float]]:
    """Prepare sampling timestamps for action and observation.

    Args:
        sample_rate (float): Sampling rate of the dataset.
        horizon (int): Horizon of the dataset.
        n_obs_steps (int): Number of observation steps.

    Returns:
        Dict[str, List[float]]: Delta timestamps for action and observation.
    """
    dt = 1 / sample_rate
    action_timestamps = [(i - n_obs_steps + 1) * dt for i in range(horizon)]
    observation_timestamps = action_timestamps[:n_obs_steps]
    delta_timestamps = {}
    delta_timestamps[OBS_PREFIX] = observation_timestamps
    delta_timestamps[ACTION] = action_timestamps
    return delta_timestamps


def flatten_dict(d: Dict, parent_key: str = "", sep: str = "/") -> Dict:
    """Flatten a nested dictionary structure by collapsing nested keys into one key with a separator.

    For example:
    ```
    >>> dct = {"a": {"b": 1, "c": {"d": 2}}, "e": 3}`
    >>> print(flatten_dict(dct))
    {"a/b": 1, "a/c/d": 2, "e": 3}
    """
    items = []
    for k, v in d.items():
        new_key = f"{parent_key}{sep}{k}" if parent_key else k
        if isinstance(v, Dict):
            items.extend(flatten_dict(v, new_key, sep=sep).items())
        else:
            items.append((new_key, v))
    return dict(items)


def unflatten_dict(d: Dict, sep: str = "/") -> Dict:
    outdict = {}
    for key, value in d.items():
        parts = key.split(sep)
        d = outdict
        for part in parts[:-1]:
            if part not in d:
                d[part] = {}
            d = d[part]
        d[parts[-1]] = value
    return outdict


def serialize_dict(stats: Dict[str, torch.Tensor | np.ndarray | Dict]) -> Dict:
    """`
    Convert the Dict to a Dict of lists.
    """
    serialized_dict = {}
    for key, value in flatten_dict(stats).items():
        if isinstance(value, torch.Tensor | np.ndarray):
            serialized_dict[key] = value.tolist()
        else:
            serialized_dict[key] = value

    # for key, value in serialized_dict.items():
    return unflatten_dict(serialized_dict)


def write_parquet(dataset: datasets.Dataset, fpath: Path) -> None:
    # Embed image bytes into the table before saving to parquet
    format = dataset.format
    dataset = dataset.with_format("arrow")
    dataset = dataset.map(embed_table_storage, batched=False)
    dataset = dataset.with_format(**format)
    dataset.to_parquet(fpath)


def load_json(fpath: Path) -> Any:
    with open(fpath) as f:
        return json.load(f)


def write_json(data: Dict, fpath: Path) -> None:
    fpath.parent.mkdir(exist_ok=True, parents=True)
    with open(fpath, "w") as f:
        json.dump(data, f, indent=4, ensure_ascii=False)


def load_jsonlines(fpath: Path) -> List[Dict]:
    with jsonlines.open(fpath, "r") as reader:
        return list(reader)


def write_jsonlines(data: Dict, fpath: Path) -> None:
    fpath.parent.mkdir(exist_ok=True, parents=True)
    with jsonlines.open(fpath, "w") as writer:
        writer.write_all(data)


def append_jsonlines(data: Dict, fpath: Path) -> None:
    fpath.parent.mkdir(exist_ok=True, parents=True)
    with jsonlines.open(fpath, "a") as writer:
        writer.write(data)


def load_info(local_dir: Path) -> Dict:
    info = load_json(local_dir / INFO_PATH)
    for ft in info["features"].values():
        ft["shape"] = tuple(ft["shape"])
    return info


def load_stats(local_dir: Path) -> Dict[str, torch.Tensor] | None:
    if not (local_dir / STATS_PATH).exists():
        logging.warning(f"Stats file not found: {local_dir / STATS_PATH}")
        return None
    stats = load_json(local_dir / STATS_PATH)
    stats = {key: torch.tensor(value) for key, value in flatten_dict(stats).items()}
    return unflatten_dict(stats)


def load_action_stats(local_dir: Path) -> Dict | None:
    """
    Load action stats from action_stats.json file, if any.
    """
    if not (local_dir / ACTION_STATS_PATH).exists():
        return None
    stats = load_json(local_dir / ACTION_STATS_PATH)
    # stats = {key: torch.tensor(value) for key, value in flatten_dict(stats).items()}
    return stats


def load_tasks(local_dir: Path) -> Dict[int, str]:
    """Load tasks from tasks.jsonl file.

    Returns:
        Dict: Dictionary mapping task_index to task string
    """
    tasks = load_jsonlines(local_dir / TASKS_PATH)
    # Return a dictionary with task_index as key and task string as value
    return {
        item["task_index"]: item["task"]
        for item in sorted(tasks, key=lambda x: x["task_index"])
    }


def load_env_meta(local_dir: Path) -> Dict[int, Dict] | None:
    """
    Load the simulation environment metadata, if any.

    Returns:
        Dict[int, Dict]: Dictionary mapping env_index to env_args.
    """
    if not (local_dir / ENV_METADATA_PATH).exists():
        return None
    env_meta = load_jsonlines(local_dir / ENV_METADATA_PATH)
    return {
        item["env_index"]: item["env_args"]
        for item in sorted(env_meta, key=lambda x: x["env_index"])
    }


def load_prompt_augmentations(local_dir: Path) -> Dict[str, str] | None:
    """
    Load the prompt augmentations, if any.
    TODO: This has not been decided yet.
    """
    if not (local_dir / PROMPT_AUGMENTATIONS_PATH).exists():
        return None
    return load_json(local_dir / PROMPT_AUGMENTATIONS_PATH)


def update_grounded_skills(
    root: Path,
    skills: Set[str],
    skill_sequence: List[str] | None = None,
    skill_library_path: Path | str | None = None,
) -> Set[str]:
    """
    Load grounded skills from the skill library and copy them to the dataset.

    Args:
        root (Path): Path to the dataset root.
        skills (Set[str]): Set of skill identifiers.
        skill_sequence (List[str], optional): Sequence of skills identifiers. Defaults to None.
        skill_library_path (Path | str, optional): Path to the grounded skill library. Defaults to None.

    Returns:
        Set[str]: Set of skill identifiers.
    """
    if skill_sequence is None or skill_library_path is None:
        return skills

    skills_dir = root / SKILLS_PATH
    if isinstance(skill_library_path, str):
        skill_library_path = Path(skill_library_path)
    # print(f"Grounded skill path: {skill_library_path}")
    for skill in skill_sequence:
        skills.add(skill)
        skill_file = f"{skill}.yaml"
        skill_file_path = skill_library_path / skill_file
        # Copy the grounded skill file to meta/skills/ of this dataset.
        assert skill_file_path.exists(), (
            f"Grounded skill file not found: {skill_file_path}"
        )
        dest_path = skills_dir / skill_file
        if dest_path.exists():
            logging.warning(f"Skill {skill_file} already exists in dataset {dest_path}")
            continue
        # print(f"Copying skill file {skill_file_path} to {dest_path}")
        shutil.copy2(skill_file_path, dest_path)
        logging.info(f"Copied grounded skill {skill_file} to {dest_path}")
    return skills


def load_skill_ids(local_dir: Path) -> Set[str]:
    """
    Load all the skill ids that a dataset has.

    Args:
        skill_path (Path): Path to the directory containing skill yaml files

    Returns:
        set[str]: Set of skill names (yaml filenames without extension)
    """
    skill_path = local_dir / SKILLS_PATH
    skill_ids = set()
    if not skill_path.exists():
        return skill_ids
    for yaml_file in skill_path.glob("*.yaml"):
        # Add the filename without extension to the skills set
        skill_ids.add(yaml_file.stem)
    return skill_ids


def load_skills_metadata(
    local_dir: Path,
    skill_ids: Set[str],
) -> Dict[str, SkillMetadata]:
    """
    Load the skill metadata from datasets' skill library.

    TODO(Siyuan): If skill cannot be found inside of a dataset, try to look for it in the skill lib.
    """
    skills = {}
    for skill_id in skill_ids:
        skill_file_path = local_dir / SKILLS_PATH / f"{skill_id}.yaml"
        if not skill_file_path.exists():
            raise FileNotFoundError(f"Skill file does not exist: {skill_file_path}")
        skill_meta = SkillMetadata.from_yaml(skill_file_path)
        skills[skill_id] = skill_meta
    return skills


def load_skill_descriptions(
    local_dir: Path, skill_ids: Set[str], clean_instruction: bool = True
) -> Dict[str, str] | None:
    """
    TODO(Siyuan): This doesn't handle the variable names in the instruction.
    Load skill descriptions from the skill library.
    """
    if len(skill_ids) == 0 or skill_ids is None:
        return None
    skill_descriptions = {}
    # Process each skill
    for skill in skill_ids:
        # Construct path to the skill YAML file
        skill_file_path = local_dir / SKILLS_PATH / f"{skill}.yaml"
        if not skill_file_path.exists():
            logging.warning(f"Skill file does not exist: {skill_file_path}")
            skill_descriptions[skill] = skill
            continue
        try:
            # Load the YAML file
            with open(skill_file_path, "r") as f:
                skill_data = yaml.safe_load(f)
            instruction = None
            # Extract instruction from YAML
            if "instruction" in skill_data:
                instruction = skill_data["instruction"]
            # If instruction is found, add to dictionary
            if instruction:
                skill_descriptions[skill] = (
                    clean_instruction_text(instruction)
                    if clean_instruction
                    else instruction
                )
            else:
                # Fall back to skill_id if no instruction found
                logging.warning(f"No instruction found in {skill_file_path}")
                skill_descriptions[skill] = skill

        except Exception as e:
            logging.error(f"Error reading skill file {skill_file_path}: {e}")
            skill_descriptions[skill] = skill
    return skill_descriptions


def load_episodes(local_dir: Path) -> List[Dict]:
    return load_jsonlines(local_dir / EPISODES_PATH)


def load_image_as_numpy(
    fpath: str | Path, dtype="float32", channel_first: bool = True
) -> np.ndarray:
    img = PILImage.open(fpath).convert("RGB")
    img_array = np.array(img, dtype=dtype)
    if channel_first:  # (H, W, C) -> (C, H, W)
        img_array = np.transpose(img_array, (2, 0, 1))
    if "float" in dtype:
        img_array /= 255.0
    return img_array


def hf_transform_to_torch(items_dict: Dict[str, torch.Tensor | None]):
    """Get a transform function that convert items from Hugging Face dataset (pyarrow)
    to torch tensors. Importantly, images are converted from PIL, which corresponds to
    a channel last representation (h w c) of uint8 type, to a torch image representation
    with channel first (c h w) of float32 type in range [0,1].
    """
    for key in items_dict:
        first_item = items_dict[key][0]
        if isinstance(first_item, PILImage.Image):
            to_tensor = transforms.ToTensor()
            items_dict[key] = [to_tensor(img) for img in items_dict[key]]
        elif isinstance(first_item, str):  # Add handling for string data
            continue  # Keep strings as they are
        elif first_item is None:
            pass
        else:
            items_dict[key] = [torch.tensor(x) for x in items_dict[key]]
    return items_dict


def _get_major_minor(version: str) -> tuple[int]:
    split = version.strip("v").split(".")
    return int(split[0]), int(split[1])


class BackwardCompatibilityError(Exception):
    def __init__(self, repo_id, version):
        message = textwrap.dedent(f"""
            BackwardCompatibilityError: The dataset you requested ({repo_id}) is in {version} format.

            We introduced a new format since v2.0 which is not backward compatible with v1.x.
            Please, use our conversion script. Modify the following command with your own task description:
            ```
            python lerobot/common/datasets/v2/convert_dataset_v1_to_v2.py \\
                --repo-id {repo_id} \\
                --single-task "TASK DESCRIPTION."  # <---- /!\\ Replace TASK DESCRIPTION /!\\
            ```

            A few examples to replace TASK DESCRIPTION: "Pick up the blue cube and place it into the bin.",
            "Insert the peg into the socket.", "Slide open the ziploc bag.", "Take the elevator to the 1st floor.",
            "Open the top cabinet, store the pot inside it then close the cabinet.", "Push the T-shaped block onto the T-shaped target.",
            "Grab the spray paint on the shelf and place it in the bin on top of the robot dog.", "Fold the sweatshirt.", ...

            If you encounter a problem, contact LeRobot maintainers on [Discord](https://discord.com/invite/s3KuuzsPFb)
            or open an [issue on GitHub](https://github.com/huggingface/lerobot/issues/new/choose).
        """)
        super().__init__(message)


def check_version_compatibility(
    repo_id: str,
    version_to_check: str,
    current_version: str,
    enforce_breaking_major: bool = True,
) -> None:
    current_major, _ = _get_major_minor(current_version)
    major_to_check, _ = _get_major_minor(version_to_check)
    if major_to_check < current_major and enforce_breaking_major:
        raise BackwardCompatibilityError(repo_id, version_to_check)
    elif float(version_to_check.strip("v")) < float(current_version.strip("v")):
        logging.warning(
            f"""The dataset you requested ({repo_id}) was created with a previous version ({version_to_check}) of the
            codebase. The current codebase version is {current_version}. You should be fine since
            backward compatibility is maintained. If you encounter a problem, contact LeRobot maintainers on
            Discord ('https://discord.com/invite/s3KuuzsPFb') or open an issue on github.""",
        )


def check_stats_compatibility(meta) -> bool:
    """
    check if the stats contain q99 and q01 keys, following the latest stats format.
    """
    if meta.stats is not None:
        for _, stat in meta.stats.items():
            if "q99" in stat and "q01" in stat:
                return True
    return False


def get_hub_safe_version(repo_id: str, version: str) -> str:
    api = HfApi()
    dataset_info = api.list_repo_refs(repo_id, repo_type="dataset")
    branches = [b.name for b in dataset_info.branches]
    if version not in branches:
        num_version = float(version.strip("v"))
        hub_num_versions = [float(v.strip("v")) for v in branches if v.startswith("v")]
        if num_version >= 2.0 and all(v < 2.0 for v in hub_num_versions):
            raise BackwardCompatibilityError(repo_id, version)

        logging.warning(
            f"""You are trying to load a dataset from {repo_id} created with a previous version of the
            codebase. The following versions are available: {branches}.
            The requested version ('{version}') is not found. You should be fine since
            backward compatibility is maintained. If you encounter a problem, contact LeRobot maintainers on
            Discord ('https://discord.com/invite/s3KuuzsPFb') or open an issue on github.""",
        )
        if "main" not in branches:
            raise ValueError(f"Version 'main' not found on {repo_id}")
        return "main"
    else:
        return version


def get_hf_features_from_features(features: Dict) -> datasets.Features:
    hf_features = {}
    for key, ft in features.items():
        if ft["dtype"] == "video":
            continue
        elif ft["dtype"] == "pointcloud":
            # TODO(pointcloud): add pointcloud support.
            continue
        elif ft["dtype"] == "depth":
            # Will not store in the parquet file at frame level.
            continue
        elif ft["dtype"] == "string":
            hf_features[key] = datasets.Value(dtype=ft["dtype"])
        elif ft["dtype"] == "image":
            hf_features[key] = datasets.Image()
        elif ft["shape"] == (1,):
            if "observation" in key or "action" in key:
                hf_features[key] = datasets.Sequence(
                    length=ft["shape"][0], feature=datasets.Value(dtype=ft["dtype"])
                )
            else:
                # timestamps, task_index, etc.
                hf_features[key] = datasets.Value(dtype=ft["dtype"])
        elif len(ft["shape"]) == 1:
            hf_features[key] = datasets.Sequence(
                length=ft["shape"][0], feature=datasets.Value(dtype=ft["dtype"])
            )
        elif len(ft["shape"]) == 2:  # Handle 2D arrays like camera matrices
            hf_features[key] = datasets.Sequence(
                length=ft["shape"][0],
                feature=datasets.Sequence(
                    length=ft["shape"][1], feature=datasets.Value(dtype=ft["dtype"])
                ),
            )
        elif "_camera_matrix" in key:
            # TODO: No need to store camera matrix in the parquet file.
            # Handle camera matrix data as 2D arrays
            hf_features[key] = datasets.Sequence(
                length=ft["shape"][0],
                feature=datasets.Sequence(
                    length=ft["shape"][1], feature=datasets.Value(dtype=ft["dtype"])
                ),
            )
        else:  # Handle higher dimensional arrays
            raise NotImplementedError(
                f"Feature shape with more than 2 dimensions not yet supported: {key} with shape {ft['shape']}"
            )

    return datasets.Features(hf_features)


def safe_hash(input_tuple):
    # keep 128 bits of the hash
    tuple_string = repr(input_tuple).encode("utf-8")
    sha256 = hashlib.sha256()
    sha256.update(tuple_string)

    seed = int(sha256.hexdigest(), 16)

    return seed & 0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFF


def init_dummy_features(
    features: Dict[str, PolicyFeatureMeta | Dict],
    is_tensor: bool = False,
    batch_size: int | None = None,
    steps: int | None = None,
):
    dummy_obs_dict = {}
    for key, feature_meta in features.items():
        if key in DEFAULT_FEATURES:
            continue
        shape = feature_meta["shape"]

        if steps is not None:
            shape = (steps, *shape)
        if batch_size is not None:
            shape = (batch_size, *shape)

        if (
            feature_meta["dtype"] == "video"
            or feature_meta["dtype"] == "image"
            or feature_meta["dtype"] == "visual"
        ):
            if is_tensor:
                if len(shape) == 3 and (shape[-1] == 3 or shape[-1] == 1):
                    shape = (shape[-1], shape[0], shape[1])
                elif len(shape) == 4 and (shape[-1] == 3 or shape[-1] == 1):
                    shape = (shape[0], shape[-1], shape[1], shape[2])
                elif len(shape) not in [3, 4]:
                    raise NotImplementedError(f"Unsupported video shape: {shape}")
                # else:
                #     raise NotImplementedError(f"Unsupported video shape: {shape}")
            elif not is_tensor and feature_meta.get("names", None):
                if len(shape) == 3 and (shape[0] == 3 or shape[0] == 1):
                    shape = (shape[1], shape[2], shape[0])
                elif len(shape) == 4 and (shape[0] == 3 or shape[0] == 1):
                    shape = (shape[1], shape[2], shape[0], shape[3])
                elif len(shape) not in [3, 4]:
                    raise NotImplementedError(f"Unsupported video shape: {shape}")
                # else:
                #     raise NotImplementedError(f"Unsupported video shape: {shape}")
        if is_tensor:
            dummy_obs_dict[key] = torch.zeros(shape) + 1
        else:
            dummy_obs_dict[key] = np.zeros(shape) + 1
    return dummy_obs_dict


def update_feature_meta_after_transform(
    features: Dict[str, PolicyFeatureMeta | Dict],
    data_transform: DataTransform | List[DataTransform],
    is_tensor: bool = False,
    batch_size: int | None = None,
    steps: int | None = None,
) -> Dict[str, PolicyFeatureMeta]:
    """
    Update the feature meta after the data transform.
    """
    # logging.info(f"Dataset postprocessor: {features}")
    dummy_obs_dict = init_dummy_features(features, is_tensor, batch_size, steps)
    if isinstance(data_transform, list):
        for transform in data_transform:
            dummy_obs_dict = transform(dummy_obs_dict)
        processed_obs_dict = dummy_obs_dict
    else:
        processed_obs_dict = data_transform(dummy_obs_dict)

    shape_start_index = 0
    if steps is not None:
        shape_start_index += 1
    if batch_size is not None:
        shape_start_index += 1

    def _get_dict_of_shape(
        data: Dict[str, Any],
        keys: List[str] = [],
        feature_meta: Dict[str, PolicyFeatureMeta] = {},
    ) -> Dict[str, tuple]:
        if isinstance(data, np.ndarray | torch.Tensor):
            # HACK(refact): This is a temporary solution.
            try:
                this_original_meta = dict_getattr_nested(feature_meta, keys)
                if this_original_meta is None:
                    this_original_meta = {}

                return PolicyFeatureMeta(
                    dtype=this_original_meta.get("dtype", None),
                    shape=tuple(data.shape[shape_start_index:]),
                    rep=this_original_meta.get("rep", None),
                    compose=this_original_meta.get("compose", None),
                )
            except Exception:
                # logging.warning(f"The sha {keys}: {str(e)}")
                return PolicyFeatureMeta(
                    shape=tuple(data.shape[shape_start_index:]),
                )
        elif isinstance(data, Dict):
            return {
                k: _get_dict_of_shape(v, keys + [k], feature_meta)
                for k, v in data.items()
            }
        else:
            logging.warning(f"Unsupported data type: {type(data)}")
            return PolicyFeatureMeta(shape=())

    shape_meta = _get_dict_of_shape(processed_obs_dict, keys=[], feature_meta=features)
    # # TODO: This is a temp solution to handle repacked features.
    # repack_tf = None
    # if isinstance(data_transform, RepackDictTransform):
    #     repack_tf = data_transform
    # elif isinstance(data_transform, list) and isinstance(data_transform[-1], RepackDictTransform):
    #     repack_tf = data_transform[-1]
    # if repack_tf:
    #     pattern = repack_tf.pattern
    #     for key, repack_pattern in pattern.items():
    #         shape_meta[key] = ()
    return shape_meta


def sensor_to_dataset_features(
    cfg_features: Dict[str, PolicyFeatureMeta],
    sensor_preprocessor: DataTransform | List[DataTransform],
    convert_to_dataset_meta: bool = True,
):
    """
    Added: convert our config features to lerobot feature meta.

    Note: What we get from task_config.feature is the raw feature from the robot and task env,
    which might be different from the feature we want to save in the dataset because of the
    pre-dataset data transform.

    Hence, we will need to figure out the feature meta after the data transform.
    """
    features = {}
    action_keys = []
    pose_keys = []

    # This is the raw feature meta.
    # logging.info(f"cfg features: {cfg_features}")
    for key, feature_meta in cfg_features.items():
        match feature_meta.dtype:
            # TODO(refactor): Can use PolicyFeatureMeta to replace this.
            case FeatureType.VISUAL:
                if convert_to_dataset_meta:
                    features[key] = {
                        "dtype": "video",  # We don't use image dtype.
                        "shape": feature_meta.shape,
                        "names": ["height", "width", "channel"],
                    }
                else:
                    features[key] = PolicyFeatureMeta(
                        dtype=feature_meta.dtype,
                        shape=feature_meta.shape,
                        rep=None,
                        compose=None,
                    )
            case FeatureType.STATE:
                if feature_meta.rep is None:
                    if "pose" in key:
                        raise ValueError(
                            f"Pose feature {key} has no representation specified."
                        )
                    if convert_to_dataset_meta:
                        features[key] = {
                            "dtype": "float32",
                            "shape": feature_meta.shape,
                            "names": None,  # TODO: add default naming.
                        }
                    else:
                        features[key] = PolicyFeatureMeta(
                            dtype=feature_meta.dtype,
                            shape=feature_meta.shape,
                        )

                else:
                    if convert_to_dataset_meta:
                        features[key] = {
                            "dtype": "float32",
                            "rep": feature_meta.rep.value,
                            "shape": feature_meta.shape,
                            "names": None,
                        }
                    else:
                        features[key] = PolicyFeatureMeta(
                            dtype=feature_meta.dtype,
                            shape=feature_meta.shape,
                            rep=feature_meta.rep,
                        )
                    pose_keys.append(key)
            case ActionType.POSE_GRIPPER | ActionType.POSE:
                if convert_to_dataset_meta:
                    features[key] = {
                        "dtype": "float32",
                        "shape": feature_meta.shape,
                        "rep": feature_meta.rep.value,
                        "names": None,
                    }
                else:
                    features[key] = PolicyFeatureMeta(
                        dtype=feature_meta.dtype,
                        shape=feature_meta.shape,
                        rep=feature_meta.rep,
                    )
                action_keys.append(key)
            # TODO: add more action / observation types.
            case _:
                if convert_to_dataset_meta:
                    features[key] = {
                        "dtype": "float32",
                        "shape": feature_meta.shape,
                        "names": None,
                    }
                else:
                    features[key] = PolicyFeatureMeta(
                        dtype=feature_meta.dtype,
                        shape=feature_meta.shape,
                    )
    # logging.info(f"pose_keys: {pose_keys}, action_keys: {action_keys}")
    # logging.info(f"Raw features: {features}")
    # Update the shapes using the data transform.
    # sensor_preprocessor = cfg.data_transform.sensor_preprocessor
    processed_obs_dict = update_feature_meta_after_transform(
        features, sensor_preprocessor, is_tensor=False
    )
    # logging.info(f"Processed features: {processed_obs_dict}")
    for key, meta in processed_obs_dict.items():
        if tuple(features[key]["shape"]) != meta.shape:
            features[key]["shape"] = meta.shape
    from robot_common.data_transform_fn import resolve_output_repr

    last_pose_repr, last_action_repr = resolve_output_repr(
        sensor_preprocessor, features
    )
    # Here we have an assumption that the all poses or all action share the same repr.
    if last_pose_repr is not None:
        for key in pose_keys:
            features[key]["rep"] = last_pose_repr.value
    if last_action_repr is not None:
        for key in action_keys:
            features[key]["rep"] = last_action_repr.value
    # logging.info(f"Resolved dataset features: {features}")
    return features


def dataset_to_policy_features(
    ds_features: Dict[str, Dict],
    dataset_postprocessor: DataTransform | List[DataTransform],
    model_preprocessor: DataTransform | List[DataTransform],
):
    """
    convert dataset features to policy inputs and outputs.

    Returns:
        input_features: Dict[str, PolicyFeatureMeta]
        output_features: Dict[str, PolicyFeatureMeta]
    """
    # logging.info(f"Dataset features: {ds_features}")
    feature_shapes = update_feature_meta_after_transform(
        ds_features,
        [dataset_postprocessor, model_preprocessor],
        is_tensor=True,
        steps=1,
    )

    from robot_common.data_transform_fn import resolve_output_repr
    from robot_common.data_transform_fn import resolve_composed_keys

    # Update the repr:
    pose_repr, action_repr = resolve_output_repr(
        [dataset_postprocessor, model_preprocessor], ds_features
    )
    # Update the composed keys:
    composed_keys = resolve_composed_keys(model_preprocessor)

    for composed_key, component_keys in composed_keys.items():
        component_meta = OrderedDict()
        if isinstance(component_keys, str):
            dtype = ds_features[component_keys]["dtype"]
        else:
            for i in range(len(component_keys) - 1):
                component_meta[component_keys[i]] = ds_features[component_keys[i]]
            feature_shapes[composed_key].compose = component_meta
            # HACK: We need more careful handling of the dtype, but it's not a big deal for now.
            dtype = next(iter(component_meta.values()))["dtype"]
        feature_shapes[composed_key].dtype = dtype
    action_meta = feature_shapes.pop(ACTION)
    action_meta["rep"] = action_repr
    # logging.info(f"Resolved dataset features: {feature_shapes}")
    # logging.info(f"Resolved action features: {action_meta}")
    return feature_shapes, {ACTION: action_meta}


def create_empty_dataset_info(
    codebase_version: str,
    fps: int,
    robot_type: str,
    features: Dict,
    use_videos: bool,
    use_depth: bool,
) -> Dict:
    return {
        "codebase_version": codebase_version,
        "robot_type": robot_type,
        "total_episodes": 0,
        "total_frames": 0,
        "total_tasks": 0,
        "total_videos": 0,
        "total_chunks": 0,
        "chunks_size": DEFAULT_CHUNK_SIZE,
        "fps": fps,
        "splits": {},
        "data_path": DEFAULT_PARQUET_PATH,
        "video_path": DEFAULT_VIDEO_PATH if use_videos else None,
        "depth_path": DEFAULT_DEPTH_PATH if use_depth else None,
        "features": features,
    }


def get_episode_global_index(
    episode_dicts: List[Dict], episodes: List[int] | None = None
) -> Dict[str, torch.Tensor]:
    """
    Args:
        episode_dicts: List of episode dictionaries from meta/episodes.jsonl
            that contains the meta from all the episodes.
        episodes: List of episode indices to load.

    Returns:
        Dictionary contains the start and end index of each loaded episode.
    """
    episode_lengths = {
        ep_dict["episode_index"]: ep_dict["length"] for ep_dict in episode_dicts
    }
    if episodes is not None:
        episode_lengths = {ep_idx: episode_lengths[ep_idx] for ep_idx in episodes}

    cumulative_lenghts = list(accumulate(episode_lengths.values()))
    return {
        "from": torch.LongTensor([0] + cumulative_lenghts[:-1]),
        "to": torch.LongTensor(cumulative_lenghts),
    }


def filter_frame_indices(
    episode_global_index: Dict[str, torch.Tensor],
    episodes: List[int],
    episode_dicts: List[Dict],
    select_skill_ids: List[str] | None = None,
    select_skill_quality: List[str] = ["smooth", "corrected"],
) -> List[int]:
    """
    Filter the frame indices based on the select_episodes, select_skill_ids, and select_skill_quality.
    """
    frame_indices = []
    for ep_idx_loaded, ep_idx in enumerate(episodes):
        # logging.info(f"ep_idx_loaded: {ep_idx_loaded}, ep_idx: {ep_idx}")
        from_idx = episode_global_index["from"][ep_idx_loaded]
        to_idx = episode_global_index["to"][ep_idx_loaded]

        skill_breakpoints = episode_dicts[ep_idx]["frame_labels"]["skill"][
            "breakpoints"
        ]
        skill_qualities = episode_dicts[ep_idx]["frame_labels"]["skill"]["skill_quality"]
        skill_ids = episode_dicts[ep_idx]["frame_labels"]["skill"]["skill_sequence"]

        assert len(skill_qualities) == len(skill_ids) == len(skill_breakpoints) + 1, \
            f"Skill qualities, ids, and breakpoints must have the same length. " \
            f"Got {len(skill_qualities)}, {len(skill_ids)}, and {len(skill_breakpoints)} for episode {ep_idx}."

        skill_breakpoints = [from_idx] + [segment+from_idx for segment in skill_breakpoints] + [to_idx]
        # logging.info(f"skill_breakpoints: {skill_breakpoints}")
        for i, (skill_id, skill_quality) in enumerate(zip(skill_ids, skill_qualities)):
            is_selected_quality = (select_skill_quality is None) or (skill_quality in select_skill_quality)
            is_selected_skill_id = (select_skill_ids is None) or (skill_id in select_skill_ids)
            if is_selected_quality and is_selected_skill_id:
                frame_indices.extend(list(range(skill_breakpoints[i], skill_breakpoints[i + 1])))
                # logging.info(f"Adding range from {skill_breakpoints[i]} to {skill_breakpoints[i + 1]}")

    return frame_indices


def get_episode_global_index_long_horizon(
    episode_dicts: List[Dict], episodes: List[int] | None = None
) -> Dict[str, torch.Tensor]:
    """
    Calculates global start and end frame indices for specified episodes.
    This function behaves identically to get_episode_global_index.

    Args:
        episode_dicts: A list of dictionaries, where each dictionary contains metadata
                       for an episode (e.g., "episode_index", "length").
        episodes: An optional list of specific episode_indices to process.
                  If None, all episodes in episode_dicts are processed in their
                  original order.

    Returns:
        A dictionary containing:
        - "from": torch.LongTensor of global start frame indices for each processed episode.
        - "to": torch.LongTensor of global end frame indices (inclusive) for each processed episode.
    """
    # This implementation will be identical to get_episode_global_index
    episode_lengths = {
        ep_dict["episode_index"]: ep_dict["length"] for ep_dict in episode_dicts
    }

    if episodes is not None:
        actual_episode_lengths_to_process = []
        for ep_idx in episodes:
            breakpoints = episode_dicts[ep_idx]["breakpoints"]
            for breakpoint in breakpoints:
                actual_episode_lengths_to_process.append(breakpoint)
            episode_lengths[ep_idx] = actual_episode_lengths_to_process.max()

    cumulative_lengths = list(accumulate(episode_lengths.values()))
    return {
        "from": torch.LongTensor([0] + cumulative_lengths[:-1]),
        "to": torch.LongTensor(cumulative_lengths),
    }


def calculate_total_episode(
    hf_dataset: datasets.Dataset, raise_if_not_contiguous: bool = True
) -> Dict[str, torch.Tensor]:
    episode_indices = sorted(hf_dataset.unique("episode_index"))
    total_episodes = len(episode_indices)
    if raise_if_not_contiguous and episode_indices != list(range(total_episodes)):
        raise ValueError("episode_index values are not sorted and contiguous.")
    return total_episodes


# def calculate_episode_data_index(hf_dataset: datasets.Dataset) -> Dict[str, torch.Tensor]:
#     episode_lengths = []
#     table = hf_dataset.data.table
#     total_episodes = calculate_total_episode(hf_dataset)
#     for ep_idx in range(total_episodes):
#         ep_table = table.filter(pc.equal(table["episode_index"], ep_idx))
#         episode_lengths.insert(ep_idx, len(ep_table))

#     cumulative_lenghts = list(accumulate(episode_lengths))
#     return {
#         "from": torch.LongTensor([0] + cumulative_lenghts[:-1]),
#         "to": torch.LongTensor(cumulative_lenghts),
#     }


def check_timestamps_sync(
    hf_dataset: datasets.Dataset,
    episode_data_index: Dict[str, torch.Tensor],
    fps: int,
    tolerance_s: float,
    raise_value_error: bool = True,
) -> bool:
    """
    This check is to make sure that each timestamps is separated to the next by 1/fps +/- tolerance to
    account for possible numerical error.
    """
    # Convert HuggingFace Column to list of tensors before stacking
    timestamps = torch.stack(hf_dataset["timestamp"])
    diffs = torch.diff(timestamps)
    within_tolerance = torch.abs(diffs - 1 / fps) <= tolerance_s

    # We mask differences between the timestamp at the end of an episode
    # and the one at the start of the next episode since these are expected
    # to be outside tolerance.
    mask = torch.ones(len(diffs), dtype=torch.bool)
    ignored_diffs = episode_data_index["to"][:-1] - 1
    mask[ignored_diffs] = False
    filtered_within_tolerance = within_tolerance[mask]

    if not torch.all(filtered_within_tolerance):
        # Track original indices before masking
        original_indices = torch.arange(len(diffs))
        filtered_indices = original_indices[mask]
        outside_tolerance_filtered_indices = torch.nonzero(
            ~filtered_within_tolerance
        )  # .squeeze()
        outside_tolerance_indices = filtered_indices[outside_tolerance_filtered_indices]
        episode_indices = torch.stack(hf_dataset["episode_index"])

        outside_tolerances = []
        for idx in outside_tolerance_indices:
            entry = {
                "timestamps": [timestamps[idx], timestamps[idx + 1]],
                "diff": diffs[idx],
                "episode_index": episode_indices[idx].item(),
            }
            outside_tolerances.append(entry)

        if raise_value_error:
            raise ValueError(
                f"""One or several timestamps unexpectedly violate the tolerance inside episode range.
                This might be due to synchronization issues with timestamps during data collection.
                \n{pformat(outside_tolerances)}"""
            )
        return False

    return True


def check_delta_timestamps(
    delta_timestamps: Dict[str, List[float]],
    fps: int,
    tolerance_s: float,
    raise_value_error: bool = True,
) -> bool:
    """This will check if all the values in delta_timestamps are multiples of 1/fps +/- tolerance.
    This is to ensure that these delta_timestamps added to any timestamp from a dataset will themselves be
    actual timestamps from the dataset.
    """
    outside_tolerance = {}
    for key, delta_ts in delta_timestamps.items():
        within_tolerance = [
            abs(ts * fps - round(ts * fps)) / fps <= tolerance_s for ts in delta_ts
        ]
        if not all(within_tolerance):
            outside_tolerance[key] = [
                ts
                for ts, is_within in zip(delta_ts, within_tolerance, strict=True)
                if not is_within
            ]

    if len(outside_tolerance) > 0:
        if raise_value_error:
            raise ValueError(
                f"""
                The following delta_timestamps are found outside of tolerance range.
                Please make sure they are multiples of 1/{fps} +/- tolerance and adjust
                their values accordingly.
                \n{pformat(outside_tolerance)}
                """
            )
        return False

    return True


def get_delta_indices(
    delta_timestamps: Dict[str, List[float]], fps: int
) -> Dict[str, List[int]]:
    delta_indices = {}
    for key, delta_ts in delta_timestamps.items():
        delta_indices[key] = [round(d * fps) for d in delta_ts]
    return delta_indices


def cycle(iterable):
    """The equivalent of itertools.cycle, but safe for Pytorch dataloaders.

    See https://github.com/pytorch/pytorch/issues/23900 for information on why itertools.cycle is not safe.
    """
    iterator = iter(iterable)
    while True:
        try:
            yield next(iterator)
        except StopIteration:
            iterator = iter(iterable)


def create_branch(repo_id, *, branch: str, repo_type: str | None = None) -> None:
    """Create a branch on a existing Hugging Face repo. Delete the branch if it already
    exists before creating it.
    """
    api = HfApi()

    branches = api.list_repo_refs(repo_id, repo_type=repo_type).branches
    refs = [branch.ref for branch in branches]
    ref = f"refs/heads/{branch}"
    if ref in refs:
        api.delete_branch(repo_id, repo_type=repo_type, branch=branch)

    api.create_branch(repo_id, repo_type=repo_type, branch=branch)


def create_lerobot_dataset_card(
    tags: list | None = None,
    dataset_info: Dict | None = None,
    **kwargs,
) -> DatasetCard:
    """
    Keyword arguments will be used to replace values in ./lerobot/common/datasets/card_template.md.
    Note: If specified, license must be one of https://huggingface.co/docs/hub/repositories-licenses.
    """
    card_tags = ["LeRobot"]

    if tags:
        card_tags += tags
    if dataset_info:
        dataset_structure = "[meta/info.json](meta/info.json):\n"
        dataset_structure += f"```json\n{json.dumps(dataset_info, indent=4)}\n```\n"
        kwargs = {**kwargs, "dataset_structure": dataset_structure}
    card_data = DatasetCardData(
        license=kwargs.get("license"),
        tags=card_tags,
        task_categories=["robotics"],
        configs=[
            {
                "config_name": "default",
                "data_files": "data/*/*.parquet",
            }
        ],
    )

    card_template = (
        importlib.resources.files("lerobot.common.datasets") / "card_template.md"
    ).read_text()

    return DatasetCard.from_template(
        card_data=card_data,
        template_str=card_template,
        **kwargs,
    )


def clean_instruction_text(instruction: str) -> str:
    if not isinstance(instruction, str):
        instruction = str(instruction)
    return re.sub(r"<([^>]+)>", r"\1", instruction)


class IterableNamespace(SimpleNamespace):
    """
    A namespace object that supports both dictionary-like iteration and dot notation access.
    Automatically converts nested dictionaries into IterableNamespaces.

    This class extends SimpleNamespace to provide:
    - Dictionary-style iteration over keys
    - Access to items via both dot notation (obj.key) and brackets (obj["key"])
    - Dictionary-like methods: items(), keys(), values()
    - Recursive conversion of nested dictionaries

    Args:
        dictionary: Optional dictionary to initialize the namespace
        **kwargs: Additional keyword arguments passed to SimpleNamespace

    Examples:
        >>> data = {"name": "Alice", "details": {"age": 25}}
        >>> ns = IterableNamespace(data)
        >>> ns.name
        'Alice'
        >>> ns.details.age
        25
        >>> list(ns.keys())
        ['name', 'details']
        >>> for key, value in ns.items():
        ...     print(f"{key}: {value}")
        name: Alice
        details: IterableNamespace(age=25)
    """

    def __init__(self, dictionary: Dict[str, Any] = None, **kwargs):
        super().__init__(**kwargs)
        if dictionary is not None:
            for key, value in dictionary.items():
                if isinstance(value, Dict):
                    setattr(self, key, IterableNamespace(value))
                else:
                    setattr(self, key, value)

    def __iter__(self) -> Iterator[str]:
        return iter(vars(self))

    def __getitem__(self, key: str) -> Any:
        return vars(self)[key]

    def items(self):
        return vars(self).items()

    def values(self):
        return vars(self).values()

    def keys(self):
        return vars(self).keys()

def init_logging(
    log_file: Path | None = None,
    display_pid: bool = False,
    console_level: str = "INFO",
    file_level: str = "DEBUG",
):
    def custom_format(record: logging.LogRecord) -> str:
        dt = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        fnameline = f"{record.pathname}:{record.lineno}"

        # NOTE: Display PID is useful for multi-process logging.
        if display_pid:
            pid_str = f"[PID: {os.getpid()}]"
            message = f"{record.levelname} {pid_str} {dt} {fnameline[-15:]:>15} {record.getMessage()}"
        else:
            message = f"{record.levelname} {dt} {fnameline[-15:]:>15} {record.getMessage()}"
        return message

    formatter = logging.Formatter()
    formatter.format = custom_format

    logger = logging.getLogger()
    logger.setLevel(logging.NOTSET)  # Set the logger to the lowest level to capture all messages

    # Remove unused default handlers
    for handler in logger.handlers[:]:
        logger.removeHandler(handler)

    # Write logs to console
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    console_handler.setLevel(console_level.upper())
    logger.addHandler(console_handler)

    # Additionally write logs to file
    if log_file is not None:
        file_handler = logging.FileHandler(log_file)
        file_handler.setFormatter(formatter)
        file_handler.setLevel(file_level.upper())
        logger.addHandler(file_handler)

def get_s3_filesystem(profile_name: str | None = None):
    """Get a PyArrow S3 filesystem for DigitalOcean Spaces"""
    if profile_name is None:
        # Use default profile
        session = boto3.session.Session()
    else:
        session = boto3.session.Session(profile_name=profile_name)
    
    credentials = session.get_credentials()
    endpoint_url = f"{session.region_name}.digitaloceanspaces.com"
    fs = pfs.S3FileSystem(
        access_key=credentials.access_key,
        secret_key=credentials.secret_key,
        region=session.region_name,
        endpoint_override=endpoint_url
    )

    # Wrap S3 filesystem with Fsspec
    s3_fsspec = ArrowFSWrapper(fs, 
        storage_options={
            "key": credentials.access_key,
            "secret": credentials.secret_key,
            "endpoint_url": f"https://{endpoint_url}"
        }
    )
    return fs, s3_fsspec

def read_metadata_from_s3fs(path: str, fs: pfs.S3FileSystem,) -> Union[Dict[str, Any], List[Dict[str, Any]]]:
    """Read a metadata files from S3 (json, jsonl, yaml)"""
    if path.endswith(".json"):
        file_type = "json"
    elif path.endswith(".jsonl"):
        file_type = "jsonl"
    elif path.endswith(".yaml"):
        file_type = "yaml"
    else:
        raise ValueError(f"Unsupported metadata file type: {path}")

    try:
        print(f"Reading file: {path}")
        with fs.open_input_stream(path) as f:
            content = f.read().decode("utf-8")
            if file_type == "json":
                return json.loads(content)
            elif file_type == "jsonl":
                lines = content.splitlines()
                return [json.loads(line) for line in lines if line.strip()]
            elif file_type == "yaml":
                return yaml.safe_load(content)
    except FileNotFoundError:
        print(f"File not found: {path}")
        return None
    except Exception as e:
        print(f"Error reading file: {path}: {e}")
        return None


def load_ray_data_from_s3(
    root: str,
    bucket_name: str,
    nfs_dir: str,
    profile_name: str | None = None,
    filesystem: pfs.S3FileSystem | None = None
) -> Tuple[Dict[str,ray.data.Dataset], Dict[str, Union[Dict, List]]]:
    """Load data from DigitalOcean to Ray dataset"""
    print(f"Creating Ray dataset from cloud storage: {bucket_name}/{root}")

    # Connect to DigitalOcean Spaces using credentials saved on Ray Cluster
    if filesystem is None and profile_name is not None:
        fs, _ = get_s3_filesystem(profile_name)
    else:
        fs = filesystem

    s3_root = f"{bucket_name}/{root}"
    episodes = ray.data.read_json(f"{s3_root}/{EPISODES_PATH}", filesystem=fs)
    meta = {
        "episodes": episodes.take_all(),
        "info": read_metadata_from_s3fs(f"{s3_root}/{INFO_PATH}", fs),
        "stats": read_metadata_from_s3fs(f"{s3_root}/{STATS_PATH}", fs),
        "tasks": read_metadata_from_s3fs(f"{s3_root}/{TASKS_PATH}", fs),
        "action_stats": read_metadata_from_s3fs(f"{s3_root}/{ACTION_STATS_PATH}", fs),
        "env_meta": read_metadata_from_s3fs(f"{s3_root}/{ENV_METADATA_PATH}", fs),
        "prompt_augmentations": read_metadata_from_s3fs(f"{s3_root}/{PROMPT_AUGMENTATIONS_PATH}", fs),
    }

    # Ensure that the stats are in the correct format
    if meta["stats"] is not None:
        meta["stats"] = unflatten_dict({key: torch.tensor(value) for key, value in flatten_dict(meta["stats"]).items()})

    if meta["info"] is not None:
        for ft in meta["info"]["features"].values():
            ft["shape"] = tuple(ft["shape"])

    if meta["tasks"] is not None:
        meta["tasks"] = {
            item["task_index"]: item["task"]
            for item in sorted(meta["tasks"], key=lambda x: x["task_index"])
        }

    if meta["env_meta"] is not None:
        meta["env_meta"] = {
            item["env_index"]: item["env_args"]
            for item in sorted(meta["env_meta"], key=lambda x: x["env_index"])
        }

    # Get feature names to load skill json files
    skill_selector = pfs.FileSelector(f"{s3_root}/{SKILLS_PATH}", allow_not_found=True)
    filepaths = [file_info.path for file_info in fs.get_file_info(skill_selector)]
    print(f"Found {len(filepaths)} skill files: {filepaths}")
    meta["skills"] = [read_metadata_from_s3fs(filepath, fs) for filepath in filepaths]

    # Copy videos to NFS directory and validate
    dest_root = Path(f"{nfs_dir}/{root}/videos")

    dest_root.mkdir(parents=True, exist_ok=True)

    
    print(f"Copying videos to NFS directory: {dest_root}")
    pfs.copy_files(
        f"{s3_root}/videos",
        f"file://{dest_root}",
        source_filesystem=fs,
    )

    # Validate all MP4s with ffprobe via helper util
    # from robot_common.dataset.dataset_utils.video_utils import get_video_info

    # bad_files: list[str] = []
    # for mp4_path in dest_root.rglob("*.mp4"):
    #     try:
    #         _ = get_video_info(mp4_path)
    #     except Exception as e:
    #         print(f"ffprobe validation failed for {mp4_path}: {e}")
    #         bad_files.append(str(mp4_path))

    # if bad_files:
    #     raise RuntimeError(
    #         f"Video validation failed for {len(bad_files)} files. Example: {bad_files[:3]}"
    #     )


    return episodes, meta