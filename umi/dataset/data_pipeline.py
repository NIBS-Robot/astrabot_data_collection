"""
Author: junhao.tu junhao.tu@astrabot.com
Date: 2025-11-25 17:22:12
LastEditors: junhao.tu junhao.tu@astrabot.com
LastEditTime: 2025-11-26 01:29:31
FilePath: /rndcode/projects/robot_data_collection/umi/dataset/data_pipeline.py
Description: Data pipeline for UMI dataset

"""
from __future__ import annotations

from loguru import logger
from typing import Literal
from dataclasses import dataclass, field
from robot_data_collection.umi.dataset.configs.data_cfg import BaseDataCfg
from robot_data_collection.umi.common.lakefs_utils import (
    DatasetManager,
    DatasetManagerCfg,
)
from robot_data_collection.umi.dataset.data_preprocessor import (
    DataPreProcessor, 
    DataPreProcessorCfg,
)
from robot_data_collection.umi.dataset.data_postprocessor import (
    DataPostProcessor, 
    DataPostProcessorCfg,
)


@dataclass
class DataPipelineCfg(BaseDataCfg):
    mode: Literal["online", "offline"] = "offline"
    relative_data_dir: str | None = None
    upload_ret_path: str | None = None
    dataset_manager_cfg: DatasetManagerCfg = field(
        default_factory=lambda: DatasetManagerCfg(dataset_root="lakefs://us-dataset/xarm_umi/")
    )
    data_preprocessor_cfg: DataPreProcessorCfg = field(default_factory=DataPreProcessorCfg)
    data_postprocessor_cfg: DataPostProcessorCfg = field(default_factory=DataPostProcessorCfg)
    enable_postprocessor: bool = True

    def validate(self):
        """Validate configuration consistency"""
        if self.mode not in ["online", "offline"]:
            raise ValueError(f"Invalid mode: {self.mode}")
        if not self.relative_data_dir:
            raise ValueError("relative_data_dir is required")

def main(cfg: DataPipelineCfg):
    """
    Main function to run the data pipeline.

    Args:
        cfg: DataPipelineCfg
        relative_data_dir: Relative data directory to the dataset root.
    """
    logger.info(f"Running data pipeline in {cfg.mode} mode")
    
    # Get the full data directory
    dataset_manager = DatasetManager(cfg=cfg.dataset_manager_cfg)
    full_data_dir = dataset_manager.get_dataset(cfg.relative_data_dir)
    logger.info(f"Full data directory: {full_data_dir}")

    # Only run preprocessor in offline mode
    if cfg.mode == "offline":
        data_preprocessor = DataPreProcessor(cfg.data_preprocessor_cfg)
        logger.info(f"Data preprocessor: {data_preprocessor}")
        data_preprocessor.process(full_data_dir)
        logger.info("Data preprocessing complete")
    else:
        logger.info("Skipping data preprocessing (online mode)")

    # Run postprocessor if enabled
    if cfg.enable_postprocessor:
        data_postprocessor = DataPostProcessor(cfg.data_postprocessor_cfg)
        logger.info(f"Data postprocessor: {data_postprocessor}")
        data_postprocessor.process(full_data_dir)
        logger.info("Data postprocessing complete")
    else:
        logger.info("Skipping data postprocessing (disabled)")
    
    # Upload the processed data to lakefs
    if cfg.upload_ret_path:
        dataset_manager.upload_dataset(full_data_dir, cfg.upload_ret_path)
        logger.info(f"Data uploaded to {cfg.upload_ret_path}")
    else:
        logger.info("Skipping data upload (no upload_ret_path provided)")
    
    logger.info("Data pipeline complete")

if __name__ == "__main__":
    cfg = DataPipelineCfg(
        mode="offline",
        relative_data_dir="dataset_2025-11-24 18-27-24 higherBiterate",
        upload_ret_path="dataset_2025-11-24 18-27-24 higherBiterate processed",
        dataset_manager_cfg=DatasetManagerCfg(dataset_root="lakefs://us-dataset/xarm_umi/"),
        data_preprocessor_cfg=DataPreProcessorCfg(),
        data_postprocessor_cfg=DataPostProcessorCfg(),
        enable_postprocessor=True,
    ) 
    main(cfg)