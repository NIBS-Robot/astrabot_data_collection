'''
Author: Si-Yuan Huang siyuan.huang@quantgroup.com
Date: 2025-01-19 14:28:11
LastEditors: Si-Yuan Huang siyuan.huang@quantgroup.com
LastEditTime: 2025-01-19 16:15:14
FilePath: /policy_learning_pipline/robot_learning/dora_node/test/test_dict_send_node.py
Description: 

'''
import dora
import pyarrow as pa
import numpy as np
import time


# node = dora.Node()
data = [{"observation_images_d455": np.ones((480, 640, 3), dtype=np.uint8).ravel(), 
        "observation_images_gopro": np.ones((480, 640, 3), dtype=np.uint8).ravel(),
        "observation_states_ee_pose": np.ones((9), dtype=np.float32).ravel(),
        "observation_states_joint_angle": np.ones((7), dtype=np.float32).ravel(),
        "timestamp": np.array([0], dtype=np.float32)}]
# aa = pa.array(["a", "b", "a"], type=pa.dictionary(pa.int8(), pa.string()))


node = dora.Node()
for event in node:
    if event["id"] == "tick":
        current_time = time.time()
        data[0]["timestamp"][0] = current_time
        start = time.time()
        pa_dict = pa.array(data)    
        end = time.time()
        print(f"Time taken: {end - start}")
        node.send_output("frame", pa_dict)