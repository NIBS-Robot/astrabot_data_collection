'''
Author: Si-Yuan Huang
Date: 2025-04-18 03:54:34
LastEditors: Si-Yuan Huang siyuan.huang@astrabot.com
LastEditTime: 2025-08-25 22:06:57
FilePath: /rndcode/projects/robot_common/utils/train_utils.py
Description: A checkpoint manager that wraps the checkpoint saving logic.

'''
import logging
from pathlib import Path
import os
import shutil
from termcolor import colored
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LRScheduler

from robot_common.constants import (
    CHECKPOINTS_DIR,
    LAST_CHECKPOINT_LINK,
    PRETRAINED_MODEL_DIR,
    # PRETRAINED_MODEL_EMA_DIR,
    TRAINING_STATE_DIR,
    TRAINING_STEP,
)
from robot_common.dataset.dataset_utils.utils import load_json, write_json
from policy_learning.training.optim.optim_configs import (
    load_optimizer_state,
    save_optimizer_state,
)
from policy_learning.training.optim.schedulers import (
    load_scheduler_state,
    save_scheduler_state,
)
from policy_learning.policy.common.pretrained_policy import PreTrainedPolicy
from robot_common.utils.random_utils import load_rng_state, save_rng_state
from policy_learning.training.train_configs import TrainPipelineConfig


class CheckpointManager:
    def __init__(
        self,
        total_steps: int,
        output_dir: str | None = None,
        max_saved_checkpoints: int | None = None,
        use_ema: bool = True,
        
    ):
        self.max_saved_checkpoints = max_saved_checkpoints
        self.output_dir = Path(output_dir) if isinstance(output_dir, str) else output_dir
        self.use_ema = use_ema
        self.saved_checkpoints = []
        self.total_steps = total_steps
        self._init_manager_status()

    def _init_manager_status(self):
        checkpoint_dir = os.path.join(self.output_dir, CHECKPOINTS_DIR)
        if os.path.exists(checkpoint_dir) and os.path.isdir(checkpoint_dir):
            # If resuming training, we need to load the saved checkpoints
            self.saved_checkpoints = [
                os.path.join(checkpoint_dir, folder) for folder in os.listdir(checkpoint_dir)
                if folder != LAST_CHECKPOINT_LINK
            ]
            self.saved_checkpoints.sort(key=lambda x: int(x.split("/")[-1]))
            logging.info(
                colored(
                    f"[CheckpointManager] {len(self.saved_checkpoints)} checkpoints exist in {checkpoint_dir}.",
                    "green",
                    attrs=["bold"],
                )
            )

    def save_checkpoint(
        self,
        step: int,
        cfg: TrainPipelineConfig,
        policy: PreTrainedPolicy,
        optimizer: Optimizer,
        scheduler: LRScheduler | None = None,
        ema_model: PreTrainedPolicy | None = None,
    ) -> None:
        if self.use_ema:
            assert ema_model is not None, "EMA model is required when use_ema is True."
        checkpoint_dir = get_step_checkpoint_dir(self.output_dir, self.total_steps, step)
        save_checkpoint(
            checkpoint_dir,
            step,
            cfg,
            policy,
            optimizer,
            scheduler,
            ema_model,
        )
        self.saved_checkpoints.append(checkpoint_dir)
        if self.max_saved_checkpoints is not None and len(self.saved_checkpoints) > self.max_saved_checkpoints:
            # delete the oldest checkpoint
            logging.info(colored(f"Deleting oldest checkpoint {self.saved_checkpoints[0]}", "red", attrs=["bold"]))
            shutil.rmtree(self.saved_checkpoints[0])
            self.saved_checkpoints.pop(0)
        update_last_checkpoint(checkpoint_dir)


class TopKCheckpointManager(CheckpointManager):
    """
    TODO: Implement a checkpoint manager that only keeps the top K checkpoints.
    """


def log_output_dir(out_dir):
    logging.info(colored("Output dir:", "yellow", attrs=["bold"]) + f" {out_dir}")


def get_step_identifier(step: int, total_steps: int) -> str:
    num_digits = max(6, len(str(total_steps)))
    return f"{step:0{num_digits}d}"


def get_step_checkpoint_dir(
    output_dir: Path, total_steps: int, step: int
) -> Path:
    """Returns the checkpoint sub-directory corresponding to the step number."""
    step_identifier = get_step_identifier(step, total_steps)
    return output_dir / CHECKPOINTS_DIR / step_identifier


def save_training_step(step: int, save_dir: Path) -> None:
    write_json({"step": step}, save_dir / TRAINING_STEP)


def load_training_step(save_dir: Path) -> int:
    training_step = load_json(save_dir / TRAINING_STEP)
    return training_step["step"]


def update_last_checkpoint(checkpoint_dir: Path) -> Path:
    last_checkpoint_dir = checkpoint_dir.parent / LAST_CHECKPOINT_LINK
    if last_checkpoint_dir.is_symlink():
        last_checkpoint_dir.unlink()
    relative_target = checkpoint_dir.relative_to(checkpoint_dir.parent)
    last_checkpoint_dir.symlink_to(relative_target)


def save_checkpoint(
    checkpoint_dir: Path,
    step: int,
    cfg: TrainPipelineConfig,
    policy: PreTrainedPolicy,
    optimizer: Optimizer,
    scheduler: LRScheduler | None = None,
    ema_model: PreTrainedPolicy | None = None,
    save_skill_folder: bool = False,
    save_skill_folder_path: Path | None = None
) -> None:
    """This function creates the following directory structure:

    005000/  #  training step at checkpoint
    ├── pretrained_model/
    │   ├── skill_folder/       # (optional) copied skill folder
    │   ├── config.json         # policy config
    │   ├── model.safetensors   # policy weights, if using EMA, this is the EMA model weights
    │   └── train_config.json   # train config
    └── training_state/
        ├── model.safetensors               # Non-EMA policy weights
        ├── config.json                     # Non-EMA policy config
        ├── optimizer_param_groups.json     # optimizer param groups
        ├── optimizer_state.safetensors     # optimizer state
        ├── rng_state.safetensors           # rng states
        ├── scheduler_state.json            # scheduler state
        └── training_step.json              # training step

    Args:
        cfg (TrainPipelineConfig): The training config used for this run.
        step (int): The training step at that checkpoint.
        policy (PreTrainedPolicy): The policy to save.
        optimizer (Optimizer | None, optional): The optimizer to save the state from. Defaults to None.
        scheduler (LRScheduler | None, optional): The scheduler to save the state from. Defaults to None.
        save_skill_folder (bool, optional): Whether to copy the skill folder. Defaults to False.
        save_skill_folder_path (Path | None, optional): Path to the skill folder to copy. Required if save_skill_folder is True.
    """
    pretrained_dir = checkpoint_dir / PRETRAINED_MODEL_DIR
    if ema_model is None:
        # pretrained_dir = checkpoint_dir / PRETRAINED_MODEL_DIR
        policy.save_pretrained(pretrained_dir)
        cfg.save_pretrained(pretrained_dir)
        save_training_state(checkpoint_dir, step, optimizer, scheduler)
    else:
        # pretrained_ema_dir = checkpoint_dir / PRETRAINED_MODEL_EMA_DIR
        ema_model.save_pretrained(pretrained_dir)
        cfg.save_pretrained(pretrained_dir)
        save_training_state(checkpoint_dir, step, optimizer, scheduler, non_ema_model=policy)
    if save_skill_folder:  # TODO: Check what this is for.
        assert save_skill_folder_path is not None, "save_skill_folder_path is required when save_skill_folder is True"
        assert save_skill_folder_path.exists(), f"Skill folder path {save_skill_folder_path} does not exist"
        skill_folder_dest = checkpoint_dir / "skill_folder"
        if skill_folder_dest.exists():
            shutil.rmtree(skill_folder_dest)
        shutil.copytree(save_skill_folder_path, skill_folder_dest)


def save_training_state(
    checkpoint_dir: Path,
    train_step: int,
    optimizer: Optimizer | None = None,
    scheduler: LRScheduler | None = None,
    non_ema_model: PreTrainedPolicy | None = None,
) -> None:
    """
    Saves the training step, optimizer state, scheduler state, and rng state.

    Args:
        save_dir (Path): The directory to save artifacts to.
        train_step (int): Current training step.
        optimizer (Optimizer | None, optional): The optimizer from which to save the state_dict.
            Defaults to None.
        scheduler (LRScheduler | None, optional): The scheduler from which to save the state_dict.
            Defaults to None.
    """
    save_dir = checkpoint_dir / TRAINING_STATE_DIR
    save_dir.mkdir(parents=True, exist_ok=True)
    save_training_step(train_step, save_dir)
    save_rng_state(save_dir)
    if optimizer is not None:
        save_optimizer_state(optimizer, save_dir)
    if scheduler is not None:
        save_scheduler_state(scheduler, save_dir)
    if non_ema_model is not None:
        non_ema_model.save_pretrained(save_dir)


def load_training_state(
    checkpoint_dir: Path, optimizer: Optimizer, scheduler: LRScheduler | None
) -> tuple[int, Optimizer, LRScheduler | None]:
    """
    Loads the training step, optimizer state, scheduler state, and rng state.
    This is used to resume a training run.

    Args:
        checkpoint_dir (Path): The checkpoint directory. Should contain a 'training_state' dir.
        optimizer (Optimizer): The optimizer to load the state_dict to.
        scheduler (LRScheduler | None): The scheduler to load the state_dict to (can be None).

    Raises:
        NotADirectoryError: If 'checkpoint_dir' doesn't contain a 'training_state' dir

    Returns:
        tuple[int, Optimizer, LRScheduler | None]: training step, optimizer and scheduler with their
            state_dict loaded.
    """
    training_state_dir = checkpoint_dir / TRAINING_STATE_DIR
    if not training_state_dir.is_dir():
        raise NotADirectoryError(training_state_dir)

    load_rng_state(training_state_dir)
    step = load_training_step(training_state_dir)
    optimizer = load_optimizer_state(optimizer, training_state_dir)
    if scheduler is not None:
        scheduler = load_scheduler_state(scheduler, training_state_dir)

    return step, optimizer, scheduler
