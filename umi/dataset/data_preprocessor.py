

from __future__ import annotations

from robot_data_collection.umi.dataset.configs.data_preprocessor_cfg import DataPreProcessorCfg


class DataPreProcessor:
    """Data preprocessor for UMI dataset"""

    def __init__(self, cfg: DataPreProcessorCfg):
        self.cfg = cfg

    def process(self, data_path: str):
