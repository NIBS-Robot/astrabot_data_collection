
import torch
import threading
from common.utils.logging_utils import 
from typing import Dict
from policy_learning.policy.factory import make_policy
from policy_learning.policy.common.policy_configs import PreTrainedConfig
from policy_learning.policy.common.pretrained_policy import PreTrainedPolicy
import time


class SequentialSkillPolicyManager:
    """
    Wrapper class for a policy to be used in deployment.
    Should include sensor preprocessor and dataset postprocessor.

    Currently we assume a sequential skill execution.
    """
    def __init__(
        self,
        skill_policy_config_mapping: Dict[str, PreTrainedConfig],
        max_model_parallel_size: int | None = 2,
        gpu_device: str = "cuda",
        buffer_device: str = "cpu",
    ):
        self.skill_policy_config_mapping = skill_policy_config_mapping
        self.gpu_device = gpu_device
        self.buffer_device = buffer_device
        self.skill_model_mapping: Dict[str, PreTrainedPolicy] = {}
        self.skill_sequence = list(self.skill_policy_config_mapping.keys())
        

        self.current_skill_id: str | None = None
        self.current_skill_index: int | None = None

        self.max_model_parallel_size = (
            max_model_parallel_size
            if max_model_parallel_size is not None
            else len(self.skill_sequence)
        )

        # initialize the policies.
        for i in range(self.max_model_parallel_size):
            skill_id = self.skill_sequence[i]
            self._load_policy(skill_id)
        self.current_skill_id = self.skill_sequence[0]
        self.current_skill_index = 0
        self._promote_policy_to_gpu(self.current_skill_id)
    
        self._load_next_policy_event = threading.Event()  # Event to inform that the policy to load is ready.
        self._load_next_policy_event.set()
        self._policy_dict_lock = threading.Lock()

    @property
    def policy(self):
        return self.skill_model_mapping[self.current_skill_id]

    def _promote_policy_to_gpu(self, skill_id: str):
        """
        Promote the policy from CPU to GPU.
        """
        self.skill_model_mapping[skill_id].to(self.gpu_device)

    def _release_policy(self, skill_id: str, kill_policy: bool = False):
        """_summary_

        Args:
            skill_id (str): _description_
            kill_policy (bool, optional): _description_. Defaults to False.
        """
        if kill_policy:
            del self.skill_model_mapping[skill_id]
        else:
            self.skill_model_mapping[skill_id].to(self.buffer_device, non_blocking=True)
        torch.cuda.empty_cache()

    def _load_policy(self, skill_id: str):
        """
        Load the policy.
        """
        load_thread = threading.Thread(
            target=self._load_policy_fn,
            args=(skill_id,),
            daemon=True,
        )
        load_thread.start()

    def _load_policy_fn(self, skill_id: str):
        """
        Blocking policy loading.
        """
        self._load_next_policy_event.clear()

        policy = make_policy(
            self.skill_policy_config_mapping[skill_id],
            device="cpu",
            ds_meta=None,
            task_cfg=None,
            use_compile=False
        )
        with self._policy_dict_lock:
            self.skill_model_mapping[skill_id] = policy
        self._load_next_policy_event.set()
        

    def _async_load_policy(self, skill_id: str):
        """
        Open a background thread to load the policy.
        """
        # Inform the main thread that the policy is being loaded.
        self._load_next_policy_event.set()
        self._load_next_policy_event.clear()
        self._load_policy(skill_id)

    # def switch_skill(self, skill_id: str, non_blocking: bool = False):
    #     """
    #     Switch to a new skill.
    #     """
    #     if skill_id not in self.skill_model_mapping:
    #         if non_blocking:
    #             self._async_load_policy(skill_id)
    #         else:
    #             # Normally we need the policy ready asap.
    #             self._load_policy(skill_id)
    #     if self.current_skill_id is not None:
    #         self._release_policy(self.current_skill_id)
    #     self._promote_policy_to_gpu(skill_id)
    #     self.current_skill_id = skill_id

    def next_skill(self):
        if self.current_skill_index == len(self.skill_sequence) - 1:
            print(f"[DeployMultiPolicyWrapper] Reached the end of the skill sequence.")
            return
        self._release_policy(self.current_skill_id)
        while not self._load_next_policy_event.is_set():
            # Block this thread if next policy is not loaded.
            time.sleep(0.01)
        self.current_skill_id = self.skill_sequence[self.current_skill_index + 1]
        self.current_skill_index += 1
        self._promote_policy_to_gpu(self.current_skill_id)
        

