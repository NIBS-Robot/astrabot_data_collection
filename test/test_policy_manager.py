from robot_policy_deploy.common.multi_policy_manager import SequentialSkillPolicyManager
from robot_policy_deploy.deploy_configs import DeployMultiPolicyPipelineConfig
import logging

logging.basicConfig(level=logging.INFO)

if __name__ == "__main__":
    # Define the skill-policy path mapping.
    skill_policy_path_mapping = {
        "skill_1": "/home/hsy/rndcode/data/diff_scoop",
        "skill_2": "/home/hsy/rndcode/data/diff_scoop",
        "skill_3": "/home/hsy/rndcode/data/diff_scoop",
        "skill_4": "/home/hsy/rndcode/data/diff_scoop",
        "skill_5": "/home/hsy/rndcode/data/diff_scoop",
    }
    # Create the policy manager.
    deploy_config = DeployMultiPolicyPipelineConfig(
        skill_policy_path_mapping=skill_policy_path_mapping,
        max_model_parallel_size=2,
        device="cuda",
        action_interpolation=100,
        data_retrieval_latency=0,
    )


    policy_coordinator = SequentialSkillPolicyManager(
        skill_policy_config_mapping=deploy_config.skill_policy_config_mapping,
        max_model_parallel_size=deploy_config.max_model_parallel_size,
        gpu_device=deploy_config.device,
    )
    


