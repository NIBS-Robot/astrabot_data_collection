'''
Example showing how to refactor the single_policy_node_v3.py using the BaseDoraNode
with the @register_fn decorator approach
'''

import os
import json
import pyarrow as pa
from robot_policy_deploy.deploy_configs_v3 import SinglePolicyDeployConfig
from robot_policy_deploy.common.policy.deploy_policy_wrapper_v3 import SinglePolicyDeployWrapper
from robot_common.dora_nodes.base_node import DoraNode, register_callback


class PolicyNode(DoraNode):
    def __init__(self, name: str = "PolicyNode", config: dict = None):
        super().__init__(name, config)
        self.deploy_policy = self._initialize_policy()
    
    def _initialize_policy(self):
        """Initialize the policy deployment wrapper from environment variables"""
        # Prepare the deployment config from environment variables
        pretrained_policy_path = str(os.getenv("CKPT_PATH"))
        control_fps = float(os.getenv("CONTROL_FPS"))
        device = str(os.getenv("DEVICE", "cuda"))
        n_action_steps = os.getenv("N_ACTION_STEPS", None)
        if n_action_steps is not None:
            n_action_steps = int(n_action_steps)
        interpolation_redundancy = int(os.getenv("INTERPOLATION_REDUNDANCY", 0))
        use_rtc = bool(int(os.getenv("USE_RTC", 0)))
        prompt = os.getenv("DEFAULT_PROMPT", "Perform the default action.")
        norm_images = bool(int(os.getenv("NORM_IMAGES", 1)))
        torch_compile = bool(int(os.getenv("TORCH_COMPILE", 1)))
        action_relative_to_pose = os.getenv("ACTION_RELATIVE_TO_POSE", None)
        if action_relative_to_pose is not None:
            action_relative_to_pose = json.loads(action_relative_to_pose)
            print(f"[{self.name}] Action relativity override: {action_relative_to_pose}")

        cfg = SinglePolicyDeployConfig(
            pretrained_policy_path=pretrained_policy_path,
            control_fps=control_fps,
            device=device,
            n_action_steps=n_action_steps,
            interpolation_redundancy=interpolation_redundancy,
            use_rtc=use_rtc,
            prompt=prompt,
            norm_images=norm_images,
            torch_compile=torch_compile,
            action_relative_to_pose=action_relative_to_pose,
        )

        return SinglePolicyDeployWrapper(cfg)

    @register_callback("obs_dict")
    def handle_obs_dict(self, event):
        """Handle observation dictionary input and predict actions"""
        # This is the way of getting the dictionary from pa,
        # but cannot take advantage of zero copy.
        obs_dict = event["value"].to_numpy(zero_copy_only=False)[0]
        print(f"[{self.name}] Triggered by obs_dict.")
        
        action_pred = self.deploy_policy.predict_action(obs_dict)
        
        print("--------------------------------")
        for key in action_pred.keys():
            print(f"[{self.name}] {key} action pred with shape {action_pred[key].shape}.")
        print("--------------------------------")
        
        # {"action_left": [1, T, D], "action_right": [1, T, D], ...}
        self.send_output(
            "action_pred",
            pa.array([action_pred]),
            metadata=event["metadata"],
        )

    @register_callback("deploy_stats")
    def handle_deploy_stats(self, event):
        """Handle deployment statistics updates"""
        print(f"[{self.name}] Deploy stats received.")
        deploy_stats = event["value"].to_numpy(zero_copy_only=False)[0]
        print(f"[{self.name}] Deploy stats {deploy_stats}, {type(deploy_stats)}")
        self.deploy_policy.update_deployment_latency_stats(deploy_stats)

    @register_callback("update_prompt")
    def handle_update_prompt(self, event):
        """Handle prompt updates"""
        prompt = event["value"].to_numpy(zero_copy_only=False)[0]
        print(f"[{self.name}] Updating prompt to: {prompt}")
        self.deploy_policy.update_prompt(prompt)

    @register_callback("stop")
    def handle_stop(self, event):
        """Handle stop signal"""
        print(f"[{self.name}] Received stop signal, exiting.")
        return


def main():
    """Main function to run the policy node"""
    policy_node = PolicyNode("PolicyNode", {})
    policy_node.run()


if __name__ == "__main__":
    main()
