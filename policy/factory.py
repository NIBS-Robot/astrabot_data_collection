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


import torch
import logging
from torch import nn
from termcolor import colored
from importlib import import_module
from typing import Optional, Type, Dict, Any
from robot_common.robot_setups import RobotSetupConfig
from policy_learning.policy.common.policy_configs import PreTrainedConfig
from policy_learning.policy.common.pretrained_policy import PreTrainedPolicy


POLICY_CLASS_PATHS = {
    "diffpo_unet": "policy_learning.policy.diffpo.diffpo_unet_policy:DiffPoUnetPolicy",
    "diffpo_dit": "policy_learning.policy.diffpo.vit_dit_policy:DiffPoDiTPolicy",
    "vit_lang_dit": "policy_learning.policy.diffpo.vit_lang_dit_policy:ViTLanguageDiTPolicy",
    "diffpo_dit_mask": "policy_learning.policy.diffpo.vit_mask_dit_policy:DiffPoDiTMaskPolicy",
    "paligemma_dit": "policy_learning.policy.vla_encdec.vla_encdec_policy:VLAEncoderDecoderPolicy",
    "pi0_jax": "policy_learning.policy.pi0_jax.pi0_base_policy:Pi0JaxPolicy",
    "smolvla": "policy_learning.policy.smolvla.smolvla_policy:SmolVLAPolicy",
}


def _load_obj(dotted: str):
    mod_path, _, cls_name = dotted.partition(":")
    if not mod_path or not cls_name:
        raise ValueError(f"Invalid dotted path {dotted!r}; expected 'pkg.module:ClassName'.")
    module = import_module(mod_path)
    return getattr(module, cls_name)


def get_policy_class(name: str) -> Type[PreTrainedPolicy]:
    try:
        dotted = POLICY_CLASS_PATHS[name]
    except KeyError:
        available = ", ".join(sorted(POLICY_CLASS_PATHS))
        raise NotImplementedError(f"Policy '{name}' is not registered. Available: {available}")
    cls = _load_obj(dotted)
    if not issubclass(cls, PreTrainedPolicy):
        raise TypeError(f"{cls} is not a PreTrainedPolicy.")
    return cls


# def make_policy_config(policy_type: str, **kwargs) -> PreTrainedConfig:
#     if policy_type == "diffpo_unet":
#         from policy_learning import DiffPoUnetConfig
#         return DiffPoUnetConfig(**kwargs)
#     elif policy_type == "pi0":
#         # TODO: Untested.
#         from policy_learning.pi0.pi0_config import PI0FlowConfig
#         return PI0FlowConfig(**kwargs)
#     # elif policy_type == "pi0_lora":
#     #     from policy_learning.pi0.pi0_config import PI0FlowLoRAConfig
#     #     return PI0FlowLoRAConfig(**kwargs)
#     # elif policy_type == "pi0_fast":
#     #     raise NotImplementedError(f"Policy with name {policy_type} is not implemented.")
#     # elif policy_type == "diffpo_gemma":
#     #     from policy_learning.policy.diffpo.diffpo_gemma_config import DiffPoGemmaConfig
#     #     return DiffPoGemmaConfig(**kwargs)
#     # elif policy_type == "diffpo_gemma_expert":
#     #     from policy_learning.policy.diffpo.diffpo_gemma_expert_policy import DiffPoGemmaExpertConfig
#     #     return DiffPoGemmaExpertConfig(**kwargs)
#     elif policy_type == "diffpo_dit":
#         from policy_learning.policy.diffpo.dit_policy_config import DiffPoDiTConfig
#         return DiffPoDiTConfig(**kwargs)
#     elif policy_type == "vit_lang_dit":
#         from policy_learning.policy.diffpo.dit_policy_config import VitLanguageDiTConfig
#         return VitLanguageDiTConfig(**kwargs)
#     elif policy_type == "diffpo_dit_mask":
#         from policy_learning.policy.diffpo.dit_policy_config import DiffPoDiTMaskConfig
#         return DiffPoDiTMaskConfig(**kwargs)
#     elif policy_type == "gr00t_n1":
#         from policy_learning.gr00t.gr00t_config import GR00TN1Config
#         return GR00TN1Config(**kwargs)
#     elif policy_type == "paligemma_dit":
#         from policy_learning.policy.vla_encdec.vla_encdec_configs import PaliGemmaDiTConfig
#         return PaliGemmaDiTConfig(**kwargs)
#     elif policy_type == "pi0_jax":
#         from policy_learning.policy.pi0_jax.pi0_jax_config import Pi0JaxConfig
#         return Pi0JaxConfig(**kwargs)   
#     else:
#         raise NotImplementedError(
#             f"Policy type '{policy_type}' is not available. Register in policy.factory."
#         )


def make_policy(
    cfg: PreTrainedConfig,
    device: str | torch.device,
    dataset_stats: Optional[Dict[str, Dict[str, Any]]] = None,
    robot_setup: Optional[RobotSetupConfig] = None,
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
        dataset_stats (Dict[str, Dict[str, Any]] | None, optional): Dataset metadata to take input/output shapes and
            statistics to use for (un)normalization of inputs/outputs in the policy. Only required for training.
            Defaults to None.
        robot_setup (RobotSetupConfig | None, optional): The config of the task to make the policy for.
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
    if dataset_stats is not None:
        # Get the features to be used for training.
        # This might differ from the dataset features as we have data transformations.
        # If used for inference, this need not be provided.
        input_features, output_features = robot_setup.policy_features
        # logging.info(colored(f"Policy input features: {input_features}", "blue"))
        # logging.info(colored(f"Policy output features: {output_features}", "blue"))
        kwargs["dataset_stats"] = dataset_stats  # TODO: This is not used.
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
        kwargs["pretrained_name_or_path"] = cfg.pretrained_path
        policy = policy_cls.from_pretrained(**kwargs)
        logging.info(
            colored(
                f"[make_policy] Loaded pretrained policy from {cfg.pretrained_path}.",
                "green",
            )
        )
        if not policy.normalizer or not policy.normalizer.params_dict:
            # If there is no parameter in the normalizer or the normalizer is None
            # This is for the case that the policy is loaded from a pretrained model from other sources,
            # and the normalizer is not included in the pretrained model.
            logging.warning(colored("[make_policy] Re-initializing missing linear normalizer.", "red"))
            # Important to use set_normalizer instead of normalizer = policy.get_normalizer(ds_meta.stats)
            # As the latter might lead to normalizer.requires_grad = True,
            policy.set_normalizer(policy.get_normalizer(dataset_stats))
    else:
        # Make a fresh policy.
        policy = policy_cls(**kwargs)
        # Init specific weights, if defined. Usually this load weights to the part of the model
        # that uses some pretrained weights, for example, the pretrained VLM in VLA models.
        policy.init_weights()  # A base method of the pretrained policy class.
        policy.set_normalizer(policy.get_normalizer(dataset_stats))
        logging.info(colored(f"[make_policy] Initialized a fresh policy.", "green"))
    # print(f"Number of parameters in the policy: {sum(p.numel() for p in policy.parameters())}")
    policy.to(device)
    # logging.info(f"Policy placed on device: {policy.device}")
    # print the number of parameters in the policy
    assert isinstance(policy, nn.Module)

    if use_compile:  # Add this flag to your config
        try:
            # policy.model = torch.compile(
            #     policy.model,
            #     mode="reduce-overhead",  # Other options: "default", "max-autotune"
            #     # fullgraph=True,  # Enables more optimizations but requires static shapes
            #     # dynamic=True,  # Set to True if input shapes might change
            # )
            policy.model.compile(mode="reduce-overhead")  # Avoid adding _orig_mod. prefix.
            logging.info(colored("[make_policy] Used `torch.compile` to speed up `policy.model`.", "cyan"))
        except Exception as e:
            logging.warning(colored(f"[make_policy] Failed to compile policy: {e}", "red"))
            logging.warning(colored("[make_policy] Falling back to uncompiled version", "red"))

    return policy


if __name__ == "__main__":
    policy_cls = get_policy_class("smolvla")
    print(policy_cls)