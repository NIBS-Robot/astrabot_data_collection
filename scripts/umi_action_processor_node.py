'''
Author: junhao.tu junhao.tu@astrabot.com
Date: 2025-07-23 16:36:35
LastEditors: junhao.tu junhao.tu@astrabot.com
LastEditTime: 2025-07-24 14:56:30
FilePath: /rndcode/projects/robot_data_collection/scripts/umi_action_processor_node.py
Description: 这是默认设置,请设置`customMade`, 打开koroFileHeader查看配置 进行设置: https://github.com/OBKoro1/koro1FileHeader/wiki/%E9%85%8D%E7%BD%AE
'''
"""
Author: junhao.tu junhao.tu@astrabot.com
Date: 2025-07-23 16:36:35
LastEditors: junhao.tu junhao.tu@astrabot.com
LastEditTime: 2025-07-23 16:37:00
FilePath: /rndcode/projects/robot_data_collection/scripts/umi_action_processor_node.py
Description: 
"""

import os
import time
import dora
import pyarrow as pa
import numpy as np
from robot_data_collection.scripts.umi_cv_utils import (
    detect_gripper_from_image,
)
from robot_data_collection.scripts.umi_data_utils import (
    quest_action_to_umi_action,
)
import yaml

def main():
    # ================Initialize dora.===============
    node = dora.Node()

    # ================Initialize gripper detector.===============
    if_detect_gripper = int(os.getenv("IF_DETECT_GRIPPER", 0))
    print(f"[umi_action_processor_node] IF_DETECT_GRIPPER: {if_detect_gripper}")
    camera_info = yaml.load(open(os.getenv("CAMERA_INFO_PATH", "../config/umi/camera_info.yaml")))
    cached_image = None
    cached_action = None
    for event in node:
        if event["type"] == "INPUT":
            dora_id = event["id"]
            dora_data = event["value"]
            # get the cached action and image
            if dora_id == "observation_images_right_quest":
                cached_image = dora_data
            elif dora_id == "action":
                cached_action = dora_data.to_numpy()
            
            # ========== quest action to umi action ==========
            elif dora_id == "tick":
                if cached_action is not None:
                    action = quest_action_to_umi_action(cached_action)
                    # ========== gripper processing ==========
                    if if_detect_gripper == 0:
                        # if not detect gripper, set gripper to 0
                        action[-1] = 0.0
                        node.send_output("action", pa.array(action))
                    elif if_detect_gripper == 1:
                        # if detect gripper, set gripper to the value detected from the image
                        if cached_image is not None:
                            gripper_value = detect_gripper_from_image(cached_image, camera_info)
                            action[-1] = float(gripper_value)
                            node.send_output("action", pa.array(action))
                        else:
                            # if detect gripper but no image, set gripper to 0
                            action[-1] = 0.0
                            node.send_output("action", pa.array(action))
                    else:
                        # fallback
                        node.send_output("action", pa.array(action))
            elif dora_id == "stop":
                break

if __name__ == "__main__":
    main()
