'''
Author: Si-Yuan Huang siyuan.huang@quantgroup.com
Date: 2025-02-18 12:18:49
LastEditors: Si-Yuan Huang
LastEditTime: 2025-05-02 03:15:13
FilePath: /robot_learning/robot_learning/policy/__init__.py
Description: 

All the config should be imported here in order to register the config classes correctly.
'''
from robot_learning.policy.common.policy_configs import PreTrainedConfig
from robot_learning.policy.diffpo.diffpo_config import (
    DiffPoUnetConfig,
    # DiffPoTransformerConfig,
    # DiffPoGemmaExpertConfig,
)
from robot_learning.policy.pi0.pi0_config import (
    PI0FlowConfig,
    # PI0FastConfig,
)
from robot_learning.policy.gr00t.gr00t_config import (
    GR00TN1Config,
)
# from robot_learning.policy.gemma_dit.gemma_dit_config import (
#     GemmaDiTConfig,
# )
from robot_learning.policy.diffpo.dit_policy_config import (
    DiffPoDiTConfig,
    VitLanguageDiTConfig,
)
from robot_learning.policy.vla_encdec.vla_encdec_configs import (
    PaliGemmaDiTConfig,
)
# from robot_learning.policy.pi0_jax.pi0_jax_config import (
#     Pi0JaxConfig
# )

__all__ = [
    "PreTrainedConfig",
    "DiffPoUnetConfig",
    # "DiffPoTransformerConfig",
    # "DiffPoGemmaExpertConfig",
    "PI0FlowConfig",
    "DiffPoDiTConfig",
    "VitLanguageDiTConfig",
    "GR00TN1Config",
    # "GemmaDiTConfig",
    "PaliGemmaDiTConfig",
    # "Pi0JaxConfig",
]
