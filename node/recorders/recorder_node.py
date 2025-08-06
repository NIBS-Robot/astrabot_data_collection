"""
Author: zhexin.shen jefferyshen1015@gmail.com
Date: 2025-07-16 15:00:28
LastEditors: zhexin.shen jefferyshen1015@gmail.com
LastEditTime: 2025-07-16 18:51:55
FilePath: /robot_learning/robot_learning/data_collection_dora/node/recorders/recorder_node.py
Description:

DEPRECATED: Use `dataset_recorder_node.py` instead.
"""

import os
import dora
import pyarrow as pa
from robot_data_collection.recorders import LeRobotDatasetRecorder
from robot_common.dataset.dataset_utils.image_writer import safe_stop_image_writer


@safe_stop_image_writer  # Wait for the image writer to finish before terminating.
def main():
    # Initialize recorder with environment variables
    recorder = LeRobotDatasetRecorder(
        robot_name=os.getenv("ROBOT_NAME", "xarm_wsg"),
        image_writer_threads=int(os.getenv("IMAGE_WRITER_THREADS", 16)),
        video_encode_method=os.getenv("VIDEO_ENCODE_METHOD", "ffmpeg"),
        dataset_config=os.getenv("DATASET_CONFIG"),
        grounded_skill_path=os.getenv("GROUNDED_SKILL_PATH"),
        resume_path=os.getenv("RESUME_PATH"),
        collector_name=os.getenv("COLLECTOR_NAME", "N/A"),
        use_audio=bool(int(os.getenv("USE_AUDIO", 0))),
        use_logging_say=bool(int(os.getenv("USE_SAY", 0))),
        send_instruction=bool(int(os.getenv("SEND_INSTRUCTION", 0))),
        enable_svo2=bool(int(os.getenv("ENABLE_RECORDING_SVO2", 0))),
    )

    # Initialize Dora node
    node = dora.Node()
    print(f"[{recorder.robot_name}_recorder] Spinning...")

    # Main event loop
    for event in node:
        if event["type"] == "INPUT":
            dora_id = event["id"]

            # Handle observation data
            if dora_id == "obs_dict":
                if not recorder.episode_start:
                    continue
                obs_dict = event["value"].to_numpy(zero_copy_only=False)[
                    0
                ]  # Flattened data.
                recorder.add_frame(obs_dict)

            # Handle recording toggle
            elif dora_id == "record_toggle":
                pressed = event["value"][0].as_py()
                if pressed:
                    episode_start = recorder.toggle_recording()
                    node.send_output("episode_status", pa.array([episode_start]))
                    print(
                        f"[{recorder.robot_name}_recorder] Episode status: {episode_start}"
                    )
                    if recorder.send_instruction:
                        node.send_output(
                            "instruction", pa.array([recorder.instruction])
                        )

            # Handle set current skill
            elif dora_id == "set_current_skill":
                skill_id = event["value"][0].as_py()
                recorder.set_current_skill(skill_id)
                if recorder.send_instruction:
                    node.send_output("instruction", pa.array([recorder.instruction]))

            # Handle episode status
            elif dora_id.startswith("status_"):
                episode_status = dora_id.split("_")[-1]
                recorder.save_episode(episode_status)
                if recorder.send_instruction:
                    node.send_output("instruction", pa.array([recorder.instruction]))

            # Handle termination
            elif dora_id == "terminate":
                recorder.cleanup()
                if recorder.send_instruction:
                    node.send_output("instruction", pa.array([recorder.instruction]))
                break


if __name__ == "__main__":
    main()
