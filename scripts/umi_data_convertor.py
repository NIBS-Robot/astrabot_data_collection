"""
Author: junhao.tu junhao.tu@astrabot.com
Date: 2025-08-06 16:54:55
LastEditors: junhao.tu junhao.tu@astrabot.com
LastEditTime: 2025-08-06 18:27:46
FilePath: /rndcode/projects/robot_data_collection/scripts/umi_data_convertor.py
Description:
"""

from pathlib import Path
import logging
from tqdm import tqdm
import pandas as pd
import numpy as np
from robot_data_collection.scripts.umi_data_utils import umi_action_to_robot_action


class UmiDataConvertor:
    def __init__(self):
        self.parquet_files = []

    def load_data(self, data_path: str):
        """
        Load all parquet files from the given path.

        Args:
            data_path (str): Path to the directory containing parquet files
        """
        data_path = Path(data_path)
        self.parquet_files = sorted(list(data_path.rglob("*.parquet")))
        logging.info(f"Found {len(self.parquet_files)} parquet files")

        # Log all file names for verification
        file_names = [f.name for f in self.parquet_files]
        logging.info(f"File names: {file_names}")

        return self.parquet_files

    def convert_data(self, data_type: str = "rotation_6d"):
        """
        Convert action_right data in all parquet files using umi_action_to_robot_action.

        Args:
            data_type (str): Type of rotation data, default is "rotation_6d"
        """
        if not self.parquet_files:
            logging.error("No parquet files loaded. Please call load_data first.")
            return

        logging.info(f"Starting conversion of {len(self.parquet_files)} files...")

        for parquet_file in tqdm(self.parquet_files, desc="Converting files"):
            try:
                # Log the current file being processed
                logging.info(f"Processing file: {parquet_file.name}")
                logging.info(f"Full path: {parquet_file}")

                # Load the parquet file
                logging.info(f"Reading from: {parquet_file}")
                df = pd.read_parquet(parquet_file)

                # Check if action_right column exists
                if "action_right" not in df.columns:
                    logging.warning(f"No action_right column found in {parquet_file}")
                    continue

                # Convert each action_right
                converted_actions = []
                for idx, action in enumerate(df["action_right"]):
                    try:
                        if isinstance(action, (list, np.ndarray)) and len(action) > 0:
                            # Convert to numpy array if it's a list
                            action_array = np.array(action, dtype=float)

                            # Convert using umi_action_to_robot_action
                            converted_action = umi_action_to_robot_action(
                                umi_action=action_array, data_type=data_type
                            )

                            # Debug: Log the first few conversions to verify x,y,z consistency
                            if idx < 3:  # Only log first 3 actions for debugging
                                logging.info(
                                    f"Action {idx}: Original xyz={action_array[:3]}, Converted xyz={converted_action[:3]}"
                                )

                            converted_actions.append(converted_action.tolist())
                        else:
                            # Keep original action if it's not valid
                            converted_actions.append(action)
                            logging.warning(
                                f"Invalid action at index {idx} in {parquet_file}"
                            )

                    except Exception as e:
                        logging.error(
                            f"Error converting action at index {idx} in {parquet_file}: {e}"
                        )
                        converted_actions.append(
                            action
                        )  # Keep original action on error

                # Replace the action_right column with converted actions
                df["action_right"] = converted_actions

                # Save the converted data back to the same file
                logging.info(f"Saving to: {parquet_file}")
                df.to_parquet(parquet_file, index=False)
                logging.info(f"Successfully converted and saved {parquet_file.name}")

            except Exception as e:
                logging.error(f"Error processing {parquet_file.name}: {e}")

        logging.info("Conversion completed!")


if __name__ == "__main__":
    # Set up logging
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
    )

    # Example usage
    convertor = UmiDataConvertor()

    # Load data from a path
    convertor.load_data("/home/house3/nas/datasets/xarm_umi/UMI_100_2025-07-30")

    # Convert the data
    convertor.convert_data()
