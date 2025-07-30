#!/bin/bash
###
 # @Author: Si-Yuan Huang siyuan.huang@astrabot.com
 # @Date: 2025-07-25 11:38:11
 # @LastEditors: Si-Yuan Huang siyuan.huang@astrabot.com
 # @LastEditTime: 2025-07-30 16:05:30
 # @FilePath: /robot_packages/scripts/release/push_robot_data_collection.sh
 # @Description: 
 # 
### 


# Assert you are on the main branch
if [ "$(git rev-parse --abbrev-ref HEAD)" != "main" ]; then
    echo "You are not on the main branch, please switch to the main branch first."
    exit 1
fi


# # Check if robot_common remote already exists
# if ! git remote get-url robot_common >/dev/null 2>&1; then
#     echo "Adding robot_common remote..."
#     git remote add robot_common git@gitlab.astrabot.com:rnd/robot_common.git
#     echo "robot_common remote added successfully."
# else
#     echo "robot_common remote already exists, skipping..."
# fi

# Check if robot_data_collection remote already exists
if ! git remote get-url robot_data_collection >/dev/null 2>&1; then
    echo "Adding robot_data_collection remote..."
    git remote add robot_data_collection git@gitlab.astrabot.com:rnd/robot_data_collection.git
    echo "robot_data_collection remote added successfully."
else
    echo "robot_data_collection remote already exists, skipping..."
fi


git subtree push --prefix=projects/robot_data_collection robot_data_collection main
# git subtree push --prefix=projects/robot_common robot_common main

