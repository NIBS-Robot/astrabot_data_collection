import logging
import time
from typing import Dict, Any, List, Optional, Tuple
import io
import json

import numpy as np
import pyarrow.parquet as pq
import rerun as rr

logger = logging.getLogger(__name__)


class EEFProcessor:
    """
    Processes End-Effector (EEF) pose data from dataset parquet files
    and creates Rerun visualizations.
    """

    def __init__(self, storage, computation_manager=None):
        """
        Initialize the EEF processor.

        Args:
            storage: Storage backend instance
            computation_manager: Optional computation manager for progress updates
        """
        self.storage = storage
        self.computation_manager = computation_manager

    def process(
        self, dataset_path: str, computation_id: str, parameters: Dict[str, Any] = None
    ) -> Tuple[bytes, float]:
        """
        Process EEF data from dataset and create Rerun visualization.

        Args:
            dataset_path: Path to the dataset
            computation_id: ID of the computation for progress updates
            parameters: Optional parameters (e.g., episodes to process, sampling rate)

        Returns:
            Tuple of (rrd_data_bytes, computation_time_seconds)
        """
        start_time = time.time()
        parameters = parameters or {}

        try:
            # Update status to running
            self._update_progress(computation_id, 0.0, "Starting EEF processing")

            # Get dataset info
            info_meta = self._get_dataset_info(dataset_path)
            if not info_meta:
                raise ValueError(f"Could not read dataset info for {dataset_path}")

            # Extract parquet paths
            parquet_paths = self._get_parquet_paths(dataset_path, info_meta, parameters)

            if not parquet_paths:
                raise ValueError("No parquet files found in dataset")

            # Initialize Rerun
            rr.init("eef_trajectory", spawn=False)

            # Process each parquet file
            all_eef_data = self._process_parquet_files(
                parquet_paths, computation_id, parameters.get("sampling_rate", 1)
            )

            if not all_eef_data:
                raise ValueError("No EEF data found in parquet files")

            # Create Rerun visualization
            self._create_rerun_visualization(all_eef_data, dataset_path)

            # Save to memory buffer
            self._update_progress(computation_id, 0.9, "Saving visualization")

            # Get the recording as bytes
            # Save to a temporary file first, then read it
            import tempfile

            with tempfile.NamedTemporaryFile(suffix=".rrd", delete=False) as tmp_file:
                rr.save(tmp_file.name)
                tmp_file.seek(0)
                with open(tmp_file.name, "rb") as f:
                    rrd_data = f.read()
                import os

                os.unlink(tmp_file.name)

            computation_time = time.time() - start_time

            # Update status to completed
            self._update_progress(computation_id, 1.0, "EEF processing completed")

            logger.info(f"EEF processing completed in {computation_time:.2f} seconds")
            return rrd_data, computation_time

        except Exception as e:
            logger.error(f"Error processing EEF data: {str(e)}")
            if self.computation_manager:
                self.computation_manager.update_status(
                    computation_id, status="failed", error=str(e)
                )
            raise

    def _get_dataset_info(self, dataset_path: str) -> Optional[Dict[str, Any]]:
        """Get dataset info metadata."""
        try:
            info_content = self.storage.read_file_content(
                f"{dataset_path}/meta/info.json"
            )
            if isinstance(info_content, bytes):
                info_content = info_content.decode("utf-8")
            return json.loads(info_content)
        except Exception as e:
            logger.error(f"Error reading dataset info: {str(e)}")
            return None

    def _get_parquet_paths(
        self, dataset_path: str, info_meta: Dict[str, Any], parameters: Dict[str, Any]
    ) -> List[str]:
        """
        Get list of parquet file paths to process.

        Args:
            dataset_path: Path to dataset
            info_meta: Dataset info metadata
            parameters: Processing parameters (may contain episode list)

        Returns:
            List of parquet file paths
        """
        parquet_paths = []
        data_path_fmt = info_meta.get("data_path", "")

        if not data_path_fmt:
            logger.warning("No data_path format found in info.json")
            return parquet_paths

        # Get episodes to process
        episodes = parameters.get("episodes")
        if episodes is None:
            # Process all episodes
            total_episodes = info_meta.get("total_episodes", 0)
            episodes = list(range(total_episodes))

        # Generate parquet paths
        for episode_idx in episodes:
            # Assuming chunk is always 0 for now
            episode_chunk = 0
            parquet_path = data_path_fmt.format(
                episode_chunk=episode_chunk, episode_index=episode_idx
            )
            full_path = f"{dataset_path}/{parquet_path}"

            # Check if file exists
            if self.storage.object_exists(full_path):
                parquet_paths.append(full_path)
            else:
                logger.warning(f"Parquet file not found: {full_path}")

        return parquet_paths

    def _process_parquet_files(
        self, parquet_paths: List[str], computation_id: str, sampling_rate: int = 1
    ) -> List[Dict[str, Any]]:
        """
        Process parquet files to extract EEF data.

        Args:
            parquet_paths: List of parquet file paths
            computation_id: Computation ID for progress updates
            sampling_rate: Sample every nth frame (1 = all frames)

        Returns:
            List of EEF data dictionaries
        """
        all_eef_data = []
        total_files = len(parquet_paths)

        for idx, parquet_path in enumerate(parquet_paths):
            progress = (idx / total_files) * 0.8  # 0 to 0.8 progress
            self._update_progress(
                computation_id, progress, f"Processing episode {idx + 1}/{total_files}"
            )

            try:
                # Read parquet file from S3 (binary content)
                parquet_content = self.storage.read_file_content(
                    parquet_path, encoding=None
                )
                if not isinstance(parquet_content, bytes):
                    raise ValueError(
                        f"Expected bytes for parquet file, got {type(parquet_content)}"
                    )
                parquet_buffer = io.BytesIO(parquet_content)

                # Read parquet table
                table = pq.read_table(parquet_buffer)
                df = table.to_pandas()

                # Extract episode number from path
                episode_idx = idx  # Could parse from path if needed

                # Process action_left (first 3 dimensions for xyz)
                if "action_left" in df.columns:
                    eef_data = self._extract_eef_from_column(
                        df["action_left"], episode_idx, "left", sampling_rate
                    )
                    if eef_data:
                        all_eef_data.append(eef_data)

                # Process action_right if exists
                if "action_right" in df.columns:
                    eef_data = self._extract_eef_from_column(
                        df["action_right"], episode_idx, "right", sampling_rate
                    )
                    if eef_data:
                        all_eef_data.append(eef_data)

            except Exception as e:
                logger.warning(
                    f"Error processing parquet file {parquet_path}: {str(e)}"
                )
                continue

        return all_eef_data

    def _extract_eef_from_column(
        self, action_column, episode_idx: int, arm: str, sampling_rate: int = 1
    ) -> Optional[Dict[str, Any]]:
        """
        Extract EEF xyz positions from action column.

        Args:
            action_column: Pandas series containing action data
            episode_idx: Episode index
            arm: 'left' or 'right'
            sampling_rate: Sample every nth frame

        Returns:
            Dictionary with EEF data or None if extraction fails
        """
        try:
            # Convert to numpy array if needed
            if hasattr(action_column, "values"):
                action_data = action_column.values
            else:
                action_data = np.array(action_column.tolist())

            # Handle nested arrays
            if action_data.dtype == object:
                action_data = np.array([np.array(x) for x in action_data])

            # Extract first 3 dimensions (xyz)
            if action_data.shape[1] >= 3:
                xyz_positions = action_data[::sampling_rate, :3]

                return {
                    "episode": episode_idx,
                    "arm": arm,
                    "positions": xyz_positions,
                    "timestamps": np.arange(len(xyz_positions))
                    * sampling_rate
                    / 30.0,  # Assuming 30Hz
                }
            else:
                logger.warning(
                    f"Action column has insufficient dimensions: {action_data.shape}"
                )
                return None

        except Exception as e:
            logger.warning(f"Error extracting EEF data: {str(e)}")
            return None

    def _create_rerun_visualization(
        self, all_eef_data: List[Dict[str, Any]], dataset_path: str
    ):
        """
        Create Rerun visualization from EEF data.

        Args:
            all_eef_data: List of EEF data dictionaries
            dataset_path: Path to dataset for logging context
        """
        # Set up the coordinate system
        rr.log("world", rr.ViewCoordinates.RIGHT_HAND_Y_UP, static=True)

        # Log dataset info
        rr.log("info/dataset", rr.TextDocument(f"Dataset: {dataset_path}"), static=True)

        # Process each arm's data
        for eef_data in all_eef_data:
            episode = eef_data["episode"]
            arm = eef_data["arm"]
            positions = eef_data["positions"]
            timestamps = eef_data["timestamps"]

            # Create entity path
            entity_path = f"episode_{episode}/{arm}_arm/eef"

            # Log the trajectory as points over time
            for idx, (t, pos) in enumerate(zip(timestamps, positions)):
                rr.set_time("time", timestamp=t)
                rr.set_time("episode", sequence=episode)
                rr.set_time("frame", sequence=idx)

                # Log position as point
                rr.log(
                    entity_path,
                    rr.Points3D(
                        positions=[pos.tolist()],
                        colors=[[255, 0, 0] if arm == "left" else [0, 0, 255]],
                        radii=[0.01],
                    ),
                )

                # Log trajectory line (accumulating points)
                rr.log(
                    f"{entity_path}_trajectory",
                    rr.LineStrips3D(
                        [positions[: len(timestamps[timestamps <= t])]],
                        colors=[[255, 100, 100] if arm == "left" else [100, 100, 255]],
                    ),
                )

            # Log time series for x, y, z separately
            for i, axis in enumerate(["x", "y", "z"]):
                axis_data = positions[:, i]

                # Create time series entity
                series_path = f"timeseries/{arm}_arm/{axis}"

                for idx, (t, value) in enumerate(zip(timestamps, axis_data)):
                    rr.set_time("time", timestamp=t)
                    rr.set_time("frame", sequence=idx)
                    rr.log(series_path, rr.Scalar(value))

        # Log summary statistics
        all_positions = np.vstack([d["positions"] for d in all_eef_data])
        bbox_min = all_positions.min(axis=0)
        bbox_max = all_positions.max(axis=0)

        rr.log(
            "info/statistics",
            rr.TextDocument(
                f"Total episodes: {len(set(d['episode'] for d in all_eef_data))}\n"
                f"Bounding box:\n"
                f"  Min: [{bbox_min[0]:.3f}, {bbox_min[1]:.3f}, {bbox_min[2]:.3f}]\n"
                f"  Max: [{bbox_max[0]:.3f}, {bbox_max[1]:.3f}, {bbox_max[2]:.3f}]"
            ),
            static=True,
        )

    def _update_progress(self, computation_id: str, progress: float, message: str):
        """Update computation progress if manager is available."""
        if self.computation_manager:
            self.computation_manager.update_status(
                computation_id, progress=progress, message=message
            )
