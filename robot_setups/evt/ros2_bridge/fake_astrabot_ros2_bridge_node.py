'''
Author: zhexin.shen jefferyshen1015@gmail.com
Date: 2025-02-05
LastEditors: connor.jiang
Description: Fake bridge node for testing without real robot hardware
'''
import os
import time
import numpy as np
import dora
import pyarrow as pa
# import logging
# from numpy import array

class FakeBridgeNode:
    def __init__(self, node_name):
        self.node_name = node_name
        # Initialize random state values
        self.joint_angles_l = np.zeros(7)
        self.joint_angles_r = np.zeros(7)
        self.ee_pose_l = np.zeros(6)  # pos + euler = 3 + 3
        self.ee_pose_r = np.zeros(6)  # pos + euler = 3 + 3
        self.gripper_l = np.array([0.0])
        self.gripper_r = np.array([0.0])

    def activation(self):
        print(f"[Fake {self.node_name}] Activated")
        return True

    def get_state(self):
        # Add small random variations to make it look more realistic
        self.joint_angles_l += np.random.normal(0, 0.01, 7)
        self.joint_angles_r += np.random.normal(0, 0.01, 7)
        self.ee_pose_l += np.random.normal(0, 0.001, 6)
        self.ee_pose_r += np.random.normal(0, 0.001, 6)

        return {
            "joint_angle_l": self.joint_angles_l,
            "joint_angle_r": self.joint_angles_r,
            "ee_pose_l": self.ee_pose_l,
            "ee_pose_r": self.ee_pose_r,
            "gripper_l": self.gripper_l,
            "gripper_r": self.gripper_r
        }

    def step_l(self, action, robot_state):
        # Simulate left arm movement
        self.ee_pose_l[:3] = action[:3]  # Update position
        if len(action) > 7:  # If action includes gripper
            self.gripper_l = np.array([action[7]])

    def step_r(self, action, robot_state):
        # Simulate right arm movement
        self.ee_pose_r[:3] = action[:3]  # Update position
        if len(action) > 7:  # If action includes gripper
            self.gripper_r = np.array([action[7]])

    def step(self):
        # Simulate execution step
        time.sleep(0.01)  # Add small delay to simulate movement

    def reset(self):
        # Reset to initial position
        self.ee_pose_l = np.zeros(6)
        self.ee_pose_r = np.zeros(6)
        self.gripper_l = np.array([0.0])
        self.gripper_r = np.array([0.0])
        print("[Fake Bridge] Reset complete")

    def close(self):
        print("[Fake Bridge] Shutdown complete")

    def set_new_origin_l(self):
        pass

    def set_new_origin_r(self):
        pass

    def renew_ee_pose(self):
        pass

    def teleop_convert_l(self, action):
        # Convert quest action to robot action format
        # Input: pose+quat+gripper (3+4+1)
        # Output: pos+euler+gripper (3+3+1)
        pos = action[:3]
        # Convert quaternion to euler (simplified)
        euler = np.random.normal(0, 0.1, 3)  # Fake euler angles
        gripper = action[7:]
        return np.concatenate([pos, euler, gripper])

    def teleop_convert_r(self, action):
        # Same conversion for right arm
        return self.teleop_convert_l(action)

def main():
    # Set up logging
    teleop_mode = bool(int(os.getenv("TELEOP_MODE", 1)))
    print("[Fake Bridge] Teleop mode: ", teleop_mode)
    
    qg_bot = FakeBridgeNode("fake_qg_bot_node")
    qg_bot.activation()
    print("[Fake Bridge] Spinning...")

    robot_state = None
    node = dora.Node()
    
    for event in node:
        if event["type"] == "INPUT":
            dora_id = event["id"]
            dora_data = event["value"]
            
            if dora_id == "action_l":
                metadata = event["metadata"]
                is_action_valid = metadata["is_valid"]
                action = dora_data.to_numpy()
                qg_bot.step_l(action, robot_state)
                if is_action_valid and teleop_mode:
                    action = qg_bot.teleop_convert_l(action)
                    node.send_output("action_l", pa.array(action))

            elif dora_id == "action_r":
                metadata = event["metadata"]
                is_action_valid = metadata["is_valid"]
                action = dora_data.to_numpy()
                qg_bot.step_r(action, robot_state)
                if is_action_valid and teleop_mode:
                    action = qg_bot.teleop_convert_r(action)
                    node.send_output("action_r", pa.array(action))

            elif dora_id == "state_tick":
                states = qg_bot.get_state()
                robot_state = states
                for key, value in states.items():
                    node.send_output(key, pa.array(value))

            elif dora_id == "pub_tick":
                qg_bot.step()

            elif dora_id == "stop":
                print("Stop detected")
                break

            elif dora_id == "reset":
                pressed = dora_data[0].as_py()
                if pressed:
                    print("[Fake Bridge] Resetting robot.")
                    qg_bot.reset()

    print("Shutting down...")
    qg_bot.close()

if __name__ == "__main__":
    main()
