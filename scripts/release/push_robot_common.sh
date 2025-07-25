#!/bin/bash
###
 # @Author: Si-Yuan Huang siyuan.huang@astrabot.com
 # @Date: 2025-07-25 10:32:04
 # @LastEditors: Si-Yuan Huang siyuan.huang@astrabot.com
 # @LastEditTime: 2025-07-25 11:45:30
 # @FilePath: /robot_packages/scripts/release/push_robot_common.sh
 # @Description: 
 # 
### 

# Assert you are on the main branch
if [ "$(git rev-parse --abbrev-ref HEAD)" != "main" ]; then
    echo "You are not on the main branch, please switch to the main branch first."
    exit 1
fi

# Check if robot_common remote already exists
if ! git remote get-url robot_common >/dev/null 2>&1; then
    echo "Adding robot_common remote..."
    git remote add robot_common git@gitlab.astrabot.com:rnd/robot_common.git
    echo "robot_common remote added successfully."
else
    echo "robot_common remote already exists, skipping..."
fi

# git fetch robot_common main

git subtree push --prefix=projects/common robot_common main
