'''
Author: Si-Yuan siyuan.huang@quantgroup.com
Date: 2025-03-25 16:24:34
LastEditors: Si-Yuan siyuan.huang@quantgroup.com
LastEditTime: 2025-03-25 17:07:06
FilePath: /code/policy_learning_pipline/robot_learning/deployment/test/plot_action_pred.py
Description: 
'''
# import torch
import numpy as np
import matplotlib.pyplot as plt

action_pred = np.load("/home/hsy/workspace/code/policy_learning_pipline/robot_learning/deployment/graph/action_pred.npy")
print(f"action_pred: {action_pred.shape}")

# # Plot the 3d trajectory.
# plt.plot(action_pred)
# plt.show()
fig = plt.figure()
ax = fig.add_subplot(111, projection='3d')
ax.plot(action_pred[:, 0], action_pred[:, 1], action_pred[:, 2])
# Let the scale be the same for all axes
# ax.set_xlim(0.0, 500.0)
# ax.set_ylim(-300.0, 300.0)
# ax.set_zlim(0.0, 500.0)
ax.set_xlabel("X")
ax.set_ylabel("Y")
ax.set_zlabel("Z")  
plt.show()

# plot the two images:
image_left = np.load("/home/hsy/workspace/code/policy_learning_pipline/robot_learning/deployment/graph/image_left.npy")
image_right = np.load("/home/hsy/workspace/code/policy_learning_pipline/robot_learning/deployment/graph/image_right.npy")
print(f"image_right: {image_left.shape}")
print(f": {image_right.min()}, {image_left.max()}")
plt.imshow((image_right * 255).astype(np.uint8))
plt.show()


