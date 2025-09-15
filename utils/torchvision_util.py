"""
Author: Adapted from lerobot
Date: 2025-02-21 12:42:31
LastEditors: Si-Yuan Huang
LastEditTime: 2025-03-25 09:21:07
FilePath: /code/policy_learning_pipline/robot_learning/utils/torchvision_util.py
Description:
torchvision based image transforms. These are used for image augmentation, which is done inside of
`LeRobotDataset` when calling `__getitem__` during training.

Changelogs:
- Add random crop transform to the image augmentations.
"""

import collections
from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

import torch
from torchvision.transforms import v2
from torchvision.transforms.v2 import Transform
from torchvision.transforms.v2 import functional as F  # noqa: N812
from robot_common.constants import IMAGE_DEFAULT_RAW_SHAPE


class RandomSubsetApply(Transform):
    """Apply a random subset of N transformations from a list of transformations.

    Args:
        transforms: list of transformations.
        p: represents the multinomial probabilities (with no replacement) used for sampling the transform.
            If the sum of the weights is not 1, they will be normalized. If ``None`` (default), all transforms
            have the same probability.
        n_subset: number of transformations to apply. If ``None``, all transforms are applied.
            Must be in [1, len(transforms)].
        random_order: apply transformations in a random order.
    """

    def __init__(
        self,
        transforms: Sequence[Callable],
        p: list[float] | None = None,
        n_subset: int | None = None,
        random_order: bool = False,
    ) -> None:
        super().__init__()
        if not isinstance(transforms, Sequence):
            raise TypeError("Argument transforms should be a sequence of callables")
        if p is None:
            p = [1] * len(transforms)
        elif len(p) != len(transforms):
            raise ValueError(
                f"Length of p doesn't match the number of transforms: {len(p)} != {len(transforms)}"
            )

        if n_subset is None:
            n_subset = len(transforms)
        elif not isinstance(n_subset, int):
            raise TypeError("n_subset should be an int or None")
        elif not (1 <= n_subset <= len(transforms)):
            raise ValueError(
                f"n_subset should be in the interval [1, {len(transforms)}]"
            )

        self.transforms = transforms
        total = sum(p)
        self.p = [prob / total for prob in p]
        self.n_subset = n_subset
        self.random_order = random_order

        self.selected_transforms = None

    def forward(self, *inputs: Any) -> Any:
        needs_unpacking = len(inputs) > 1

        selected_indices = torch.multinomial(torch.tensor(self.p), self.n_subset)
        if not self.random_order:
            selected_indices = selected_indices.sort().values

        self.selected_transforms = [self.transforms[i] for i in selected_indices]

        for transform in self.selected_transforms:
            outputs = transform(*inputs)
            inputs = outputs if needs_unpacking else (outputs,)

        return outputs

    def extra_repr(self) -> str:
        return (
            f"transforms={self.transforms}, "
            f"p={self.p}, "
            f"n_subset={self.n_subset}, "
            f"random_order={self.random_order}"
        )


class SharpnessJitter(Transform):
    """Randomly change the sharpness of an image or video.

    Similar to a v2.RandomAdjustSharpness with p=1 and a sharpness_factor sampled randomly.
    While v2.RandomAdjustSharpness applies — with a given probability — a fixed sharpness_factor to an image,
    SharpnessJitter applies a random sharpness_factor each time. This is to have a more diverse set of
    augmentations as a result.

    A sharpness_factor of 0 gives a blurred image, 1 gives the original image while 2 increases the sharpness
    by a factor of 2.

    If the input is a :class:`torch.Tensor`,
    it is expected to have [..., 1 or 3, H, W] shape, where ... means an arbitrary number of leading dimensions.

    Args:
        sharpness: How much to jitter sharpness. sharpness_factor is chosen uniformly from
            [max(0, 1 - sharpness), 1 + sharpness] or the given
            [min, max]. Should be non negative numbers.
    """

    def __init__(self, sharpness: float | Sequence[float]) -> None:
        super().__init__()
        self.sharpness = self._check_input(sharpness)

    def _check_input(self, sharpness):
        if isinstance(sharpness, (int, float)):
            if sharpness < 0:
                raise ValueError(
                    "If sharpness is a single number, it must be non negative."
                )
            sharpness = [1.0 - sharpness, 1.0 + sharpness]
            sharpness[0] = max(sharpness[0], 0.0)
        elif isinstance(sharpness, collections.abc.Sequence) and len(sharpness) == 2:
            sharpness = [float(v) for v in sharpness]
        else:
            raise TypeError(
                f"{sharpness=} should be a single number or a sequence with length 2."
            )

        if not 0.0 <= sharpness[0] <= sharpness[1]:
            raise ValueError(
                f"sharpnesss values should be between (0., inf), but got {sharpness}."
            )

        return float(sharpness[0]), float(sharpness[1])

    def make_params(self, flat_inputs: list[Any]) -> dict[str, Any]:
        sharpness_factor = (
            torch.empty(1).uniform_(self.sharpness[0], self.sharpness[1]).item()
        )
        return {"sharpness_factor": sharpness_factor}

    def transform(self, inpt: Any, params: dict[str, Any]) -> Any:
        sharpness_factor = params["sharpness_factor"]
        return self._call_kernel(
            F.adjust_sharpness, inpt, sharpness_factor=sharpness_factor
        )


class ScaledRandomCrop:
    def __init__(self, input_shape: tuple[int, int], scale: float = 0.9) -> None:
        super().__init__()
        self.input_shape = input_shape
        self.scale = scale
        self.tf = v2.RandomCrop(size=(input_shape[0] * scale, input_shape[1] * scale))

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        return self.tf(input)


class SharedRandomResizedCrop:
    """
    Random crop that applies the same cropping parameters to all images in the input.
    This is particularly useful for image-mask pairs where both need to undergo identical
    transformations to maintain alignment.
    TODO: Test this.

    Args:
        size: Output size of the crop (height, width)
        scale: Range of size of the origin size cropped. Default: (0.08, 1.0)
        ratio: Range of aspect ratio of the origin aspect ratio cropped. Default: (3/4, 4/3)

    Input: list[torch.Tensor] - List of image tensors to be cropped
    Output: list[torch.Tensor] - List of cropped image tensors
    """

    def __init__(
        self,
        size: tuple[int, int],
        scale: tuple[float, float] = (0.08, 1.0),
        ratio: tuple[float, float] = (3 / 4, 4 / 3),
    ) -> None:
        super().__init__()
        self.size = size
        self.scale = scale
        self.ratio = ratio
        self.transform = v2.RandomResizedCrop(size=size, scale=scale, ratio=ratio)

    def forward(self, inputs: list[torch.Tensor]) -> list[torch.Tensor]:
        # Get random parameters for this batch
        params = self.transform.get_params(
            inputs[0], scale=self.scale, ratio=self.ratio
        )

        # Apply the same crop parameters to all inputs
        outputs = []
        for x in inputs:
            cropped = F.resized_crop(
                x,
                top=params["top"],
                left=params["left"],
                height=params["height"],
                width=params["width"],
                size=self.size,
            )
            outputs.append(cropped)

        return outputs

    def __call__(self, inputs: list[torch.Tensor]) -> list[torch.Tensor]:
        return self.forward(inputs)


@dataclass
class ImageAugmentationConfig:
    """
    For each transform, the following parameters are available:
      weight: This represents the multinomial probability (with no replacement)
            used for sampling the transform. If the sum of the weights is not 1,
            they will be normalized.
      type: The name of the class used. This is either a class available under torchvision.transforms.v2 or a
            custom transform defined here.
      kwargs: Lower & upper bound respectively used for sampling the transform's parameter
            (following uniform distribution) when it's applied.
    """

    weight: float = 1.0
    always_apply: bool = False
    type: str = "Identity"
    kwargs: dict[str, Any] = field(default_factory=dict)


@dataclass
class ImageAugmentationsConfig:
    """
    Call ImageTransforms() to instantiate the image augmentation transforms from the config.
    """

    # Set this flag to `true` to enable transforms during training
    enable: bool = True
    # This should be set for different image sizes.
    # Note that if the video caching is enabled and the cached images are resized,
    # This image shape should match the cached images in dataset's video cache,
    # which might be different from the original shape.
    image_shape: tuple[int, int] = IMAGE_DEFAULT_RAW_SHAPE
    # This is the maximum number of transforms (sampled from these below) that will be applied to each frame.
    # It's an integer in the interval [1, number_of_available_transforms].
    max_num_transforms: int | None = 3
    # By default, transforms are applied in Torchvision's suggested order (shown below).
    # Set this to True to apply them in a random order.
    random_order: bool = False
    tfs: dict[str, ImageAugmentationConfig] = field(
        default_factory=lambda: {
            # A shape and aspect ratio preserving random cropping transform.
            # Crop is done inside of the data transform pipeline.
            # "crop": ImageAugmentationConfig(
            #     always_apply=True,
            #     type="RandomResizedCrop",
            #     kwargs={"scale": (0.9, 0.9)}
            # ),
            # Other image augmentations.
            # "rotation": ImageAugmentationConfig(
            #     always_apply=True,
            #     weight=1.0,
            #     type="RandomRotation",
            #     kwargs={"degrees": (-2.0, 2.0), "interpolation": "bilinear"},
            # ),
            "brightness": ImageAugmentationConfig(
                weight=1.0,
                type="ColorJitter",
                kwargs={"brightness": (0.7, 1.3)},
            ),
            "contrast": ImageAugmentationConfig(
                weight=1.0,
                type="ColorJitter",
                kwargs={"contrast": (0.6, 1.4)},
            ),
            "saturation": ImageAugmentationConfig(
                weight=1.0,
                type="ColorJitter",
                kwargs={"saturation": (0.5, 1.5)},
            ),
            # "hue": ImageAugmentationConfig(
            #     weight=1.0,
            #     type="ColorJitter",
            #     kwargs={"hue": (-0.03, 0.03)},
            # ),
            # "sharpness": ImageAugmentationConfig(
            #     weight=1.0,
            #     type="SharpnessJitter",
            #     kwargs={"sharpness": (0.9, 1.1)},
            # ),
        }
    )


def make_augmentation_from_config(cfg: ImageAugmentationConfig, **kwargs):
    if cfg.type == "Identity":
        return v2.Identity(**cfg.kwargs)
    elif cfg.type == "ColorJitter":
        return v2.ColorJitter(**cfg.kwargs)
    elif cfg.type == "SharpnessJitter":
        return SharpnessJitter(**cfg.kwargs)
    # elif cfg.type == "RandomCrop":
    #     return v2.RandomCrop()
    elif cfg.type == "RandomResizedCrop":
        # We keep the aspect ratio of the original image.
        ratio = cfg.kwargs.get("ratio", None)
        if ratio is None:
            ratio = kwargs["input_shape"][1] / kwargs["input_shape"][0]
            # print(f"[torchvision_util] Using ratio {ratio} for RandomResizedCrop.")
            ratio = (ratio, ratio)
        return v2.RandomResizedCrop(
            size=kwargs["input_shape"],
            scale=cfg.kwargs["scale"],
            ratio=ratio,
        )
    elif cfg.type == "RandomRotation":
        return v2.RandomRotation(
            degrees=cfg.kwargs["degrees"],
            interpolation=v2.InterpolationMode(cfg.kwargs["interpolation"]),
        )
    else:
        raise ValueError(f"Transform '{cfg.type}' is not valid.")


class ImageTransforms(Transform):
    """
    Instantiate the image transforms from the config.
    """

    def __init__(
        self,
        cfg: ImageAugmentationsConfig,
        additional_transforms: list[Callable] | None = None,
    ):
        super().__init__()
        self._cfg = cfg
        self.weights = []

        # Initialize the transforms from cfg.
        always_transforms = []  # List of transforms that will always be applied.
        random_sample_transforms = []  # List of transforms that will be sampled from.
        for _, tf_cfg in cfg.tfs.items():
            if tf_cfg.weight <= 0.0:
                # Not using this transform.
                continue
            this_transform = make_augmentation_from_config(
                tf_cfg, input_shape=cfg.image_shape
            )
            if tf_cfg.always_apply:
                always_transforms.append(this_transform)
            else:
                random_sample_transforms.append(this_transform)
                self.weights.append(tf_cfg.weight)
        tf = always_transforms
        n_subset = min(len(random_sample_transforms), cfg.max_num_transforms)
        if n_subset > 0 and cfg.enable:
            tf.append(
                RandomSubsetApply(
                    transforms=random_sample_transforms,
                    p=self.weights,
                    n_subset=n_subset,
                    random_order=cfg.random_order,
                )
            )
        assert len(tf) > 0, "No transforms to apply."
        self.tf = v2.Compose(tf)
        # print(f"[torchvision_util] Using transforms: {tf}")

    def forward(self, *inputs: torch.Tensor) -> torch.Tensor:
        return self.tf(*inputs)
