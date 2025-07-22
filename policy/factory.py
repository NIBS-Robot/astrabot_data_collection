"""
Author: Si-Yuan Huang siyuan.huang@quantgroup.com
Date: 2025-03-06 13:55:50
LastEditors: Si-Yuan Huang siyuan.huang@quantgroup.com
LastEditTime: 2025-03-18 12:03:18
FilePath: /code/policy_learning_pipline/robot_learning/policy/factory.py
Description:
1. Initialize the policy class given training or inference config.
2. Register the policy class here.
"""

from typing import Optional, Type
import torch
from torch import nn

from common.dataset.lerobot_dataset_meta import LeRobotDatasetMetadata
# from robot_learning.simulation import EnvRunnerConfig

import logging
from policy_learning.policy.common.pretrained_policy import PreTrainedPolicy
from policy_learning.policy.common.policy_configs import PreTrainedConfig
# from common.data_types import FeatureType
from common.robot_setups import RobotSetupConfig
from termcolor import colored


def get_policy_class(name: str) -> PreTrainedPolicy:
    """
    Register the policy class here.
    Get the policy's class and config class given a name (matching the policy class' `name` attribute).
    """
    if name == "diffpo_unet":
        from policy_learning.policy.diffpo.diffpo_unet_policy import DiffPoUnetPolicy

        return DiffPoUnetPolicy
    # elif name == "pi0":
    #     from policy_learning.pi0.pi0_flow_policy import PI0Policy
    #     return PI0Policy
    # elif name == "pi0_lora":
    #     from policy_learning.pi0.pi0_flow_policy import PI0PolicyLoRA
    #     return PI0PolicyLoRA
    # elif name == "pi0_fast":
    #     raise NotImplementedError(f"Policy with name {name} is not implemented.")
    # elif name == "diffpo_gemma":
    #     from policy_learning.policy.diffpo.diffpo_gemma_policy import DiffPoGemmaPolicy
    #     return DiffPoGemmaPolicy
    # elif name == "diffpo_gemma_expert":
    #     from policy_learning.policy.diffpo.diffpo_gemma_expert_policy import DiffPoGemmaExpertPolicy
    #     return DiffPoGemmaExpertPolicy
    elif name == "diffpo_dit":
        from policy_learning.policy.diffpo.vit_dit_policy import DiffPoDiTPolicy
        return DiffPoDiTPolicy
    elif name == "vit_lang_dit":
        from policy_learning.policy.diffpo.vit_lang_dit_policy import ViTLanguageDiTPolicy
        return ViTLanguageDiTPolicy
    elif name == "diffpo_dit_mask":
        from policy_learning.policy.diffpo.vit_mask_dit_policy import DiffPoDiTMaskPolicy
        return DiffPoDiTMaskPolicy
    # elif name == "gr00t_n1":
    #     from policy_learning.gr00t.gr00t_policy import GR00TN1Policy
    #     return GR00TN1Policy
    # elif name == "gemma_dit":
    #     from policy_learning.policy.gemma_dit.gemma_dit_policy import GemmaDiTPolicy
    #     return GemmaDiTPolicy
    elif name == "paligemma_dit":
        from policy_learning.policy.vla_encdec.vla_encdec_policy import VLAEncoderDecoderPolicy
        return VLAEncoderDecoderPolicy
    elif name == "pi0_jax":
        from policy_learning.policy.pi0_jax.pi0_base_policy import Pi0JaxPolicy
        return Pi0JaxPolicy
    else:
        raise NotImplementedError(
            f"Policy with name {name} is not registered. Register in policy.factory."
        )


def make_policy_config(policy_type: str, **kwargs) -> PreTrainedConfig:
    if policy_type == "diffpo_unet":
        from policy_learning import DiffPoUnetConfig
        return DiffPoUnetConfig(**kwargs)
    elif policy_type == "pi0":
        # TODO: Untested.
        from policy_learning.pi0.pi0_config import PI0FlowConfig
        return PI0FlowConfig(**kwargs)
    # elif policy_type == "pi0_lora":
    #     from policy_learning.pi0.pi0_config import PI0FlowLoRAConfig
    #     return PI0FlowLoRAConfig(**kwargs)
    # elif policy_type == "pi0_fast":
    #     raise NotImplementedError(f"Policy with name {policy_type} is not implemented.")
    # elif policy_type == "diffpo_gemma":
    #     from policy_learning.policy.diffpo.diffpo_gemma_config import DiffPoGemmaConfig
    #     return DiffPoGemmaConfig(**kwargs)
    # elif policy_type == "diffpo_gemma_expert":
    #     from policy_learning.policy.diffpo.diffpo_gemma_expert_policy import DiffPoGemmaExpertConfig
    #     return DiffPoGemmaExpertConfig(**kwargs)
    elif policy_type == "diffpo_dit":
        from policy_learning.policy.diffpo.dit_policy_config import DiffPoDiTConfig
        return DiffPoDiTConfig(**kwargs)
    elif policy_type == "vit_lang_dit":
        from policy_learning.policy.diffpo.dit_policy_config import VitLanguageDiTConfig
        return VitLanguageDiTConfig(**kwargs)
    elif policy_type == "diffpo_dit_mask":
        from policy_learning.policy.diffpo.dit_policy_config import DiffPoDiTMaskConfig
        return DiffPoDiTMaskConfig(**kwargs)
    elif policy_type == "gr00t_n1":
        from policy_learning.gr00t.gr00t_config import GR00TN1Config
        return GR00TN1Config(**kwargs)
    elif policy_type == "paligemma_dit":
        from policy_learning.policy.vla_encdec.vla_encdec_configs import PaliGemmaDiTConfig
        return PaliGemmaDiTConfig(**kwargs)
    elif policy_type == "pi0_jax":
        from policy_learning.policy.pi0_jax.pi0_jax_config import Pi0JaxConfig
        return Pi0JaxConfig(**kwargs)   
    else:
        raise NotImplementedError(
            f"Policy type '{policy_type}' is not available. Register in policy.factory."
        )


def make_policy(
    cfg: PreTrainedConfig,
    device: str | torch.device,
    ds_meta: Optional[LeRobotDatasetMetadata] = None,
    task_cfg: Optional[RobotSetupConfig] = None,
    # env_cfg: Optional[EnvRunnerConfig] = None,
    use_compile: bool = False,
) -> PreTrainedPolicy:
    """
    Create the policy instance, given the dataset metadata and the task config
    which contains the data transform fn which may change the shape of the data.

    Args:
        cfg (PreTrainedConfig): The config of the policy to make. If `pretrained_path` is set, the policy will
            be loaded with the weights from that path.
        device (str): the device to load the policy onto.
        ds_meta (LeRobotDatasetMetadata | None, optional): Dataset metadata to take input/output shapes and
            statistics to use for (un)normalization of inputs/outputs in the policy. Only required for training.
            Defaults to None.
        task_cfg (RobotSetupConfig | None, optional): The config of the task to make the policy for.
            Only required for training.

    Raises:
        ValueError: Either ds_meta or env_cfg must be provided.

    Returns:
        PreTrainedPolicy: The policy instance.
    """
    # if bool(ds_meta) == bool(env_cfg):
    #     raise ValueError("Either one of a dataset metadata or a sim env must be provided.")

    policy_cls: Type[PreTrainedPolicy] = get_policy_class(cfg.type)

    kwargs = {}  # Store kwargs for policy initialization.
    if ds_meta is not None:
        # Get the features to be used for training.
        # This might differ from the dataset features as we have data transformations.
        # If used for inference, this need not be provided.
        input_features, output_features = task_cfg.policy_features
        # logging.info(colored(f"Policy input features: {input_features}", "blue"))
        # logging.info(colored(f"Policy output features: {output_features}", "blue"))
        kwargs["dataset_stats"] = ds_meta.stats  # TODO: This is not used.
        cfg.output_features = output_features
        cfg.input_features = input_features
    # else:
    #     # TODO: Reserved for simulation.
    #     if not cfg.pretrained_path:
    #         logging.warning(
    #             "You are instantiating a policy from scratch and its features are parsed from an environment "
    #             "rather than a dataset. Normalization modules inside the policy will have infinite values "
    #             "by default without stats from a dataset."
    #         )
    #     features = env_to_policy_features(env_cfg)

    kwargs["config"] = cfg
    if cfg.pretrained_path:
        # Load a pretrained policy and override the config if needed (for example, if there are inference-time
        # hyperparameters that we want to vary).
        logging.info(
            colored(
                f"[Policy] Loading pretrained policy from {cfg.pretrained_path}",
                "green",
            )
        )
        kwargs["pretrained_name_or_path"] = cfg.pretrained_path
        policy = policy_cls.from_pretrained(**kwargs)
        if not policy.normalizer or not policy.normalizer.params_dict:
            # If there is no parameter in the normalizer or the normalizer is None
            # This is for the case that the policy is loaded from a pretrained model from other sources,
            # and the normalizer is not included in the pretrained model.
            logging.warning("Re-initializing missing linear normalizer.")
            # Important to use set_normalizer instead of normalizer = policy.get_normalizer(ds_meta.stats)
            # As the latter might lead to normalizer.requires_grad = True,
            policy.set_normalizer(policy.get_normalizer(ds_meta.stats))
    else:
        # Make a fresh policy.
        policy = policy_cls(**kwargs)
        # Init specific weights, if defined. Usually this load weights to the part of the model
        # that uses some pretrained weights, for example, the pretrained VLM in VLA models.
        policy.init_weights()  # A base method of the pretrained policy class.
        policy.set_normalizer(policy.get_normalizer(ds_meta.stats))
    # print(f"Number of parameters in the policy: {sum(p.numel() for p in policy.parameters())}")
    policy.to(device)
    # print the number of parameters in the policy
    assert isinstance(policy, nn.Module)

    if use_compile:  # Add this flag to your config
        try:
            logging.info("Use torch.compile to speed up the policy.")
            policy = torch.compile(
                policy,
                mode="reduce-overhead",  # Other options: "default", "max-autotune"
                fullgraph=True,  # Enables more optimizations but requires static shapes
                dynamic=True,  # Set to True if input shapes might change
            )
        except Exception as e:
            print(f"Warning: Failed to compile policy: {e}")
            print("Falling back to uncompiled version")

    return policy
