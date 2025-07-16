'''
Author: Si-Yuan Huang siyuan.huang@quantgroup.com
Date: 2025-02-18 12:18:49
LastEditors: Si-Yuan Huang
LastEditTime: 2025-05-02 03:15:13
FilePath: /robot_learning/robot_learning/policy/__init__.py
Description: 

All the config should be imported here in order to register the config classes correctly.
'''
from policy_learning.common.policy_configs import PreTrainedConfig
from policy_learning.diffpo.diffpo_config import (
    DiffPoUnetConfig,
    # DiffPoTransformerConfig,
    # DiffPoGemmaExpertConfig,
)
from policy_learning.pi0.pi0_config import (
    PI0FlowConfig,
    # PI0FastConfig,
)
from policy_learning.gr00t.gr00t_config import (
    GR00TN1Config,
)
# from policy_learning.gemma_dit.gemma_dit_config import (
#     GemmaDiTConfig,
# )
from policy_learning.diffpo.dit_policy_config import (
    DiffPoDiTConfig,
    VitLanguageDiTConfig,
)
from policy_learning.vla_encdec.vla_encdec_configs import (
    PaliGemmaDiTConfig,
)
# from policy_learning.pi0_jax.pi0_jax_config import (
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
