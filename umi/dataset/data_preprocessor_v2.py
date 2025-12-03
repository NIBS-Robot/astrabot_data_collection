"""
Author: junhao.tu junhao.tu@astrabot.com
Date: 2025-12-01 17:03:38
LastEditors: junhao.tu junhao.tu@astrabot.com
LastEditTime: 2025-12-02 15:11:57
FilePath: /rndcode/projects/robot_data_collection/umi/dataset/data_preprocessor_v2.py
Description: Data preprocessor for UMI dataset

"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd
from loguru import logger
from tqdm import tqdm

from robot_common.dataset.lerobot_dataset_meta import LeRobotDatasetMetadata
from robot_data_collection.umi.dataset.configs.data_preprocessor_cfg import (
    DataPreProcessorCfg,
)
from robot_data_collection.umi.dataset.data_preprocessor_copy import (
    ActionFormatter,
    FrameAligner,
    GripperDetection,
)


@dataclass
class EpisodeContext:
    episode_index: int
    parquet_path: Path
    task_id: str
    task_index: int
    skill_id: str
    frame_labels: Dict[str, Any]
    raw_meta: Dict[str, Any]
    start_timestamp: str | None
    stop_timestamp: str | None
    chunk_index: int


class LeRobotDatasetView:
    """Thin wrapper over LeRobot metadata to build episode contexts."""

    def __init__(self, meta: LeRobotDatasetMetadata):
        self.meta = meta

    def build_episode_contexts(self) -> List[EpisodeContext]:
        contexts: List[EpisodeContext] = []
        for episode in self.meta.episodes:
            ep_idx = episode["episode_index"]
            parquet_rel = self.meta.get_data_file_path(ep_idx)
            parquet_path = self.meta.root / parquet_rel

            tasks = episode.get("tasks", [])
            task_id = tasks[0] if tasks else episode.get("task", "")
            task_index = episode.get("task_index", self._lookup_task_index(task_id))

            frame_labels = episode.get("frame_labels", {})
            skill_sequence = episode.get("skill", {}).get("skill_sequence", [])
            skill_id = skill_sequence[0] if skill_sequence else ""

            contexts.append(
                EpisodeContext(
                    episode_index=ep_idx,
                    parquet_path=parquet_path,
                    task_id=task_id,
                    task_index=task_index,
                    skill_id=skill_id,
                    frame_labels=frame_labels,
                    raw_meta=episode,
                    start_timestamp=episode.get("start_timestamp"),
                    stop_timestamp=episode.get("stop_timestamp"),
                    chunk_index=self.meta.get_episode_chunk(ep_idx),
                )
            )
        contexts.sort(key=lambda ctx: ctx.episode_index)
        return contexts

    def _lookup_task_index(self, task_id: str) -> int:
        for idx, name in self.meta.tasks.items():
            if name == task_id:
                return int(idx)
        return 0


class EpisodeProcessor:
    """Episode-level processor using shared utilities."""

    def __init__(
        self,
        cfg: DataPreProcessorCfg,
        frame_aligner: FrameAligner | None,
        gripper_detection: GripperDetection | None,
        action_formatter: ActionFormatter,
    ):
        self.cfg = cfg
        self.frame_aligner = frame_aligner
        self.gripper_detection = gripper_detection
        self.action_formatter = action_formatter

    def process_episode(
        self, df: pd.DataFrame, episode: EpisodeContext, start_global_index: int
    ) -> pd.DataFrame:
        df = self.action_formatter.normalize_raw(df)
        df = self._add_metadata_columns(df, episode, start_global_index)

        if self.gripper_detection and self.cfg.gripper_detection.enabled:
            df = self.gripper_detection.attach(df, episode)

        original_frame_count = len(df)
        if self.frame_aligner and self.cfg.frame_alignment.enabled:
            df = self.frame_aligner.align(df, episode)

        df = self._rebuild_indices(df, start_global_index, original_frame_count)
        df = self.action_formatter.convert_actions(df)
        return df

    def _add_metadata_columns(
        self, df: pd.DataFrame, episode: EpisodeContext, start_global_index: int
    ) -> pd.DataFrame:
        df["episode_index"] = episode.episode_index
        num_frames = len(df)

        if "frame_index" not in df.columns:
            df["frame_index"] = pd.Series(range(num_frames), dtype="int64")

        df["index"] = pd.Series(
            range(start_global_index, start_global_index + num_frames), dtype="int64"
        )
        df["task_id"] = episode.task_id
        df["task_index"] = episode.task_index
        df["skill_id"] = episode.skill_id
        return df

    def _rebuild_indices(
        self, df: pd.DataFrame, start_global_index: int, original_frame_count: int
    ) -> pd.DataFrame:
        if len(df) != original_frame_count:
            df["index"] = pd.Series(
                range(start_global_index, start_global_index + len(df)), dtype="int64"
            )
            df["frame_index"] = pd.Series(range(len(df)), dtype="int64")
            logger.info(
                f"Frame count changed from {original_frame_count} to {len(df)}, recalculated indices"
            )
        elif "index" not in df.columns:
            df["index"] = pd.Series(
                range(start_global_index, start_global_index + len(df)), dtype="int64"
            )
        return df


class DataPreProcessor:
    """Data preprocessor that reuses LeRobot metadata instead of bespoke bookkeeping."""

    def __init__(self, cfg: DataPreProcessorCfg):
        self.cfg = cfg

    def process(self, data_path: str, repo_id: str | None = None) -> None:
        data_root = Path(data_path)
        repo = repo_id or data_root.name

        meta = LeRobotDatasetMetadata(
            repo_id=repo,
            root=data_root,
            local_files_only=True,
            force_cache_sync=False,
        )
        dataset_view = LeRobotDatasetView(meta)
        episodes = dataset_view.build_episode_contexts()
        if not episodes:
            logger.warning(f"No episodes found under {data_root}")
            return

        chunk_size = meta.chunks_size or max(
            1, getattr(self.cfg.metadata_generation, "chunk_size", 1000)
        )
        video_root = meta.root / "videos"

        gripper_detection = (
            GripperDetection(self.cfg, video_root, chunk_size)
            if self.cfg.gripper_detection.enabled
            else None
        )
        frame_aligner = (
            FrameAligner(self.cfg) if self.cfg.frame_alignment.enabled else None
        )
        action_formatter = ActionFormatter(self.cfg)
        episode_processor = EpisodeProcessor(
            cfg=self.cfg,
            frame_aligner=frame_aligner,
            gripper_detection=gripper_detection,
            action_formatter=action_formatter,
        )

        next_global_index = 0
        for episode in tqdm(episodes, desc="Processing episodes"):
            if not episode.parquet_path.exists():
                logger.warning(
                    f"Missing parquet for episode {episode.episode_index}: {episode.parquet_path}"
                )
                continue

            df = pd.read_parquet(episode.parquet_path)
            df_processed = episode_processor.process_episode(
                df, episode, start_global_index=next_global_index
            )
            next_global_index += len(df_processed)

            df_processed.to_parquet(episode.parquet_path, index=False)
            self._update_episode_meta(meta, episode, len(df_processed))
            logger.info(
                f"Saved processed episode {episode.episode_index} to {episode.parquet_path}"
            )

        self._refresh_meta_info(meta)
        meta.save_episodes()
        meta.save_info()
        logger.info("Data preprocessing completed using LeRobot metadata")

    def _update_episode_meta(
        self, meta: LeRobotDatasetMetadata, episode: EpisodeContext, length: int
    ) -> None:
        updated = dict(episode.raw_meta) if episode.raw_meta else {}
        updated["episode_index"] = episode.episode_index
        updated["length"] = length
        if episode.task_id:
            updated.setdefault("tasks", [episode.task_id])
        updated.setdefault("task_index", episode.task_index)
        if episode.frame_labels and "frame_labels" not in updated:
            updated["frame_labels"] = episode.frame_labels

        for idx, existing in enumerate(meta.episodes):
            if existing.get("episode_index") == episode.episode_index:
                meta.episodes[idx] = updated
                return
        meta.episodes.append(updated)

    def _refresh_meta_info(self, meta: LeRobotDatasetMetadata) -> None:
        total_frames = sum(ep.get("length", 0) for ep in meta.episodes)
        total_episodes = len(meta.episodes)
        meta.info["total_frames"] = total_frames
        meta.info["total_episodes"] = total_episodes
        meta.info["total_tasks"] = len(meta.tasks)

        chunk_size = meta.chunks_size or 1
        meta.info["total_chunks"] = (total_episodes + chunk_size - 1) // chunk_size
        meta.info["total_videos"] = total_episodes * len(meta.video_keys)
        meta.info["splits"] = {"train": f"0:{total_episodes}"}
