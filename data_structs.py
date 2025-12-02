"""
Author: Si-Yuan Huang siyuan.huang@quantgroup.com
Date: 2025-02-11 11:23:08
LastEditors: Si-Yuan Huang siyuan.huang@quantgroup.com
LastEditTime: 2025-03-11 17:43:30
FilePath: /code/policy_learning_pipline/robot_learning/common/data_structs.py
Description:
1. This file includes all the data structures for the policy, including:
    - Observation
    - Action, with multiple representations and action processing methods.
    - PolicyFeatureMeta
"""

from robot_common.data_types import (
    FeatureType,
    PoseControlRepr,
    RotationRepr,
    ActionType,
)
from dataclasses import dataclass, asdict
from typing import Any, Dict, List, Tuple


@dataclass
class DictStruct:
    """
    Enables key indexing to the dataclass.
    """
    def __getitem__(self, key: str) -> Any:
        return getattr(self, key)

    def __setitem__(self, key: str, value: Any) -> None:
        setattr(self, key, value)

    def get(self, key: str, default: Any = None) -> Any:
        return getattr(self, key, default)

    def as_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def to_dict(self) -> Dict[str, Any]:
        return self.as_dict()

    def keys(self) -> List[str]:
        return list(self.__dict__.keys())

    def values(self) -> List[Any]:
        return list(self.__dict__.values())

    def items(self) -> List[Tuple[str, Any]]:
        return list(self.__dict__.items())


# ================================ Feature Structs =================================
@dataclass
class PolicyFeatureMeta(DictStruct):
    """
    Feature meta struct for the policy.
    """
    shape: tuple[int, ...] = None
    dtype: FeatureType | ActionType | str = None
    fps: int | None = None
    rep: RotationRepr | PoseControlRepr | None = None  # TODO: Deprecate this.
    rep_kwargs: Dict[str, Any] | None = None
    # This means that the feature is a composite of other features, usually for action/state.
    # This is also used by normalizer to create a composite normalizer.
    compose: Dict[str, "PolicyFeatureMeta"] | None = None
