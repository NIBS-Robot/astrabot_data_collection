'''
Author: Si-Yuan Huang siyuan.huang@quantgroup.com
Date: 2025-02-21 13:47:51
LastEditors: Si-Yuan Huang siyuan.huang@quantgroup.com
LastEditTime: 2025-02-21 13:58:20
FilePath: /code/policy_learning_pipline/robot_learning/script/data_collection.py
Description: 

'''
import subprocess

# Example running a long-running command
process = subprocess.Popen(
    'ping google.com',  # Your command here
    shell=True,
    stdout=None,
    stderr=None,
    text=True,
    bufsize=1,
    # universal_newlines=True
)

# Wait for the command to complete
process.wait()