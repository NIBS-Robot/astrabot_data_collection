"""
Author: Si-Yuan Huang siyuan.huang@quantgroup.com
Date: 2025-03-06 17:02:47
LastEditors: Si-Yuan Huang siyuan.huang@quantgroup.com
LastEditTime: 2025-03-12 00:57:49
FilePath: /code/policy_learning_pipline/robot_learning/script/eval.py
Description:

"""
import torch
from robot_learning.policy.common.pretrained_policy import PreTrainedPolicy
from pathlib import Path
from matplotlib import pyplot as plt
from robot_learning.utils.wandb_utils import WandBLogger
from robot_learning.utils.pytorch_util import dict_apply
from robot_learning.common.constants import ACTION
from robot_learning.utils.plot_utils import plot_2d_translation


def rollout():
    """
    Reserved for simulators.
    """
    return


@torch.no_grad
def eval_policy_trajectory_plot(
    step: int,
    policy: PreTrainedPolicy,
    sampled_batch: dict[str, torch.Tensor],
    device: torch.device,
    output_dir: Path | str,
    wandb_logger: WandBLogger | None = None,
    plot_trajectory: bool = True,
):
    """
    Rollout with sampled batch and plot the translation of the action.
    TODO: This is a very naive implementation.
    """
    batch = dict_apply(
        sampled_batch,
        lambda x: x.to(device, non_blocking=True) if isinstance(x, torch.Tensor) else x,
    )
    gt_action = batch.pop(ACTION)

    result = policy.predict_action(batch)
    pred_action = result.action

    # Log the error of the rollout.
    # TODO: This is based on the assumption
    # that the first 3 dimensions are the translation.
    pos_err = (
        torch.sqrt(
            torch.sum(
                torch.nn.functional.mse_loss(
                    gt_action[..., :3], pred_action[..., :3], reduction="none"
                ),
                dim=-1,
            )
        )
        .mean()
        .item()
    )
    mse_err = torch.nn.functional.mse_loss(gt_action, pred_action).item()
    eval_result_dict = {
        "mse_err": mse_err,
        "position_err": pos_err,
    }
    if wandb_logger is not None:
        wandb_logger.log_dict(eval_result_dict, step, mode="eval")

    # Plot the action translation dimension scatter plot.
    if plot_trajectory:
        fig, _ = plot_2d_translation(
            pred_action, gt_action, output_dir=output_dir, step=step
        )
        if wandb_logger is not None:
            wandb_logger.log_image(fig, step, mode="eval", tag="rollout")
        plt.close(fig)
