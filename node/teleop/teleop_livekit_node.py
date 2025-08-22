"""
Author: jinhong.yu
Date: 2025-01-09 16:42:51
LastEditors: jinhong.yu yjh849625800@gmail.com
LastEditTime: 2025-08-06 12:03:02
FilePath: /rndcode/projects/robot_data_collection/node/teleop/teleop_livekit_node.py
Description:

"""

from dora import Node
from robot_data_collection.node.teleop.streaming.livekit_streaming.livekit_teleop_handler import (
    TeleopFrame,
)
import pyarrow as pa
from collections import deque
import os
# from robot_runtime.dora import (
#     DoraNodeChild,
#     TimerOutput,
#     NodeOutput,
#     NodeInput,
#     PythonSource,
# )

GRIPPER_MODE = int(os.getenv("GRIPPER_MODE", "0"))
# PUBLISH_NULL_ACTION = os.getenv("PUBLISH_NULL_ACTION", "0") == "1"


# class TeleopLivekitNodeConfig(DoraNodeChild):
#     def _source(self):
#         return PythonSource(module="robot_data_collection.node.teleop.teleop_livekit_node")

#     def _inputs(self):
#         return [
#             NodeInput(name="tick", data_type="timer").with_source(
#                 TimerOutput(interval="millis/5")
#             ),
#             NodeInput(name="stop"),
#             NodeInput(name="teleop_raw_data"),
#         ]

#     def _outputs(self):
#         return [
#             # Actions: pose + quat + gripper =  3 + 4 + 1
#             NodeOutput(name="Action_R"),
#             NodeOutput(name="Action_L"),
#             NodeOutput(name="Action_Head"),
#             # Buttons: Boolean
#             NodeOutput(name="Button_A"),
#             NodeOutput(name="Button_B"),
#             NodeOutput(name="Button_X"),
#             NodeOutput(name="Button_Y"),
#             NodeOutput(name="Button_RJS"),
#             NodeOutput(name="Button_LJS"),
#             # Pressed to switch the gripper pose (true, false)
#             NodeOutput(name="Button_Trigger_R"),
#             NodeOutput(name="Button_Trigger_L"),
#             # Touch Buttons: Boolean
#             NodeOutput(name="Button_Touch_A"),
#             NodeOutput(name="Button_Touch_B"),
#             NodeOutput(name="Button_Touch_X"),
#             NodeOutput(name="Button_Touch_Y"),
#             NodeOutput(name="Button_Touch_RJS"),
#             NodeOutput(name="Button_Touch_LJS"),
#             NodeOutput(name="Button_Touch_IndexTrigger_R"),
#             NodeOutput(name="Button_Touch_IndexTrigger_L"),
#             # Axes: Float
#             NodeOutput(name="Axis_IndexTrigger_R"),
#             NodeOutput(name="Axis_IndexTrigger_L"),
#             NodeOutput(name="Axis_HandTrigger_R"),
#             NodeOutput(name="Axis_HandTrigger_L"),
#             NodeOutput(name="Axis_RJS"),
#             NodeOutput(name="Axis_LJS"),
#             # Safety and Status
#             NodeOutput(name="isSafe_R"),
#             NodeOutput(name="isSafe_L"),
#             # Pose to Calibration Base
#             NodeOutput(name="Pose_to_CalibrationBase_R"),
#             NodeOutput(name="Pose_to_CalibrationBase_L"),
#             NodeOutput(name="Pose_to_CalibrationBase_Head"),
#             # Function States
#             NodeOutput(name="Function_Calibrate"),
#             NodeOutput(name="Function_CurrentMode"),
#             NodeOutput(name="Fun_status_corrected"),
#             NodeOutput(name="Fun_status_abort"),
#             NodeOutput(name="Fun_status_smooth"),
#             NodeOutput(name="Fun_status_fail"),
#             NodeOutput(name="Fun_exit"),
#         ]

#     # TODO: add config


class TeleopAllInOneNode:
    def __init__(self) -> None:
        self.node = Node()
        self.frame_queue = deque(maxlen=2)
        self.last_frame_data = TeleopFrame.default_data().data
        self.previous_status = {
            "Button_RJS": False,
            "Button_LJS": False,
            "right_gripper_pause_state": False,
            "left_gripper_pause_state": False,
            "Axis_IndexTrigger_R": 0.0,
            "Axis_IndexTrigger_L": 0.0,
            "Button_Touch_IndexTrigger_R": False,
            "Button_Touch_IndexTrigger_L": False,
            "trigger_toggle_state_R": False,
            "trigger_toggle_state_L": False,
        }
        self.data_name_list = {
            "Action_R",
            "Action_L",
            "Action_Head",
            "Button_A",
            "Button_B",
            "Button_X",
            "Button_Y",
            "Button_RJS",
            "Button_LJS",
            "Button_Touch_A",
            "Button_Touch_B",
            "Button_Touch_X",
            "Button_Touch_Y",
            "Button_Touch_RJS",
            "Button_Touch_LJS",
            "Button_Touch_IndexTrigger_R",
            "Button_Touch_IndexTrigger_L",
            "Axis_IndexTrigger_R",
            "Axis_IndexTrigger_L",
            "Axis_HandTrigger_R",
            "Axis_HandTrigger_L",
            "Axis_RJS",
            "Axis_LJS",
            "isSafe_R",
            "isSafe_L",
            "isActive_Head",  # send from VR, when safe and data["isActive_Head"] is true
            "Pose_to_CalibrationBase_R",
            "Pose_to_CalibrationBase_L",
            "Pose_to_CalibrationBase_Head",
            "Function_JS_DPad_left",
            "Function_JS_DPad_right",
            "Signal_Mode",
        }

        self.prev_button_state = {
            "Button_A": None,
            "Button_B": None,
            "Button_X": None,
            "Button_Y": None,
            "Button_RJS": None,
            "Button_LJS": None,
            "Button_Touch_A": None,
            "Button_Touch_B": None,
            "Button_Touch_X": None,
            "Button_Touch_Y": None,
            "Button_Touch_RJS": None,
            "Button_Touch_LJS": None,
            "Button_Touch_IndexTrigger_R": None,
            "Button_Touch_IndexTrigger_L": None,
            "Function_Calibrate": None,
        }

        self.prev_key_state = {
            "Function_JS_DPad_right": "0",
            "Function_JS_DPad_left": "0",
            # "Function_Exit": False,
        }

        self.is_valid = {
            "Action_R": False,
            "Action_L": False,
            "Action_Head": False,
        }

        self.signal_mode = 0

    def run(self):
        print("[Teleop] Teleop node spinning.")
        for event in self.node:
            if event["type"] == "INPUT":
                if event["id"] == "tick":
                    data = self.read_data()
                    # print(f"[Teleop] Data: {data}")
                    if data is None:
                        continue
                    for data_name in self.data_name_list:
                        if data_name in data and data[data_name] is not None:
                            if data_name.startswith("Signal_Mode"):
                                self.signal_mode = data[data_name]
                                # print(f"[Teleop] Signal mode: {self.signal_mode}")
                            elif data_name.startswith("Button"):
                                if (
                                    data[data_name]
                                    is not self.prev_button_state[data_name]
                                ):
                                    print(
                                        f"[Teleop] {self.parse_topic(data_name)} changed to {data[data_name]}"
                                    )
                                    self.node.send_output(
                                        self.parse_topic(data_name),
                                        pa.array([data[data_name]]),
                                    )
                                    self.prev_button_state[data_name] = data[data_name]
                            elif data_name.startswith("Action_R"):
                                new_is_valid = (
                                    data["Axis_HandTrigger_R"] >= 0.5
                                    and data["isSafe_R"]
                                )
                                # print(f"[Teleop] Action_R: {data[data_name]}")
                                self.is_valid["Action_R"] = new_is_valid
                                # if (
                                #     not PUBLISH_NULL_ACTION
                                #     and not self.is_valid["Action_R"]
                                # ):
                                #     continue
                                # else:
                                self.node.send_output(
                                    self.parse_topic(data_name),
                                    pa.array(data[data_name]),
                                    metadata={
                                        "is_valid": self.is_valid["Action_R"],
                                        "is_relative": True,
                                    },
                                )
                            elif data_name.startswith("Action_L"):
                                self.is_valid["Action_L"] = (
                                    data["Axis_HandTrigger_L"] >= 0.5
                                    and data["isSafe_L"]
                                )
                                # if (
                                #     not PUBLISH_NULL_ACTION
                                #     and not self.is_valid["Action_L"]
                                # ):
                                #     continue
                                # else:
                                self.node.send_output(
                                    self.parse_topic(data_name),
                                    pa.array(data[data_name]),
                                    metadata={
                                        "is_valid": self.is_valid["Action_L"],
                                        "is_relative": True,
                                    },
                                )
                            elif data_name.startswith("isActive_Head"):
                                self.is_valid["Action_Head"] = data["isActive_Head"]
                            elif data_name.startswith("Action_Head"):
                                self.node.send_output(
                                    self.parse_topic(data_name),
                                    pa.array(data[data_name]),
                                    metadata={"is_valid": self.is_valid["Action_Head"]},
                                )
                            elif data_name.startswith("Pose_to_CalibrationBase"):
                                self.node.send_output(
                                    self.parse_topic(data_name),
                                    pa.array(data[data_name]),
                                )
                            elif data_name.startswith("Function_JS_DPad"):
                                self.send_js_dpad(data, data_name)
                            # elif data_name.startswith("Function_Exit"):
                            #     current_data = data[data_name]
                            #     if current_data and (
                            #         current_data != self.prev_key_state[data_name]
                            #     ):
                            #         print("fun_exit")
                            #         self.node.send_output("Fun_exit", pa.array([0]))

                            #     self.prev_key_state[data_name] = current_data
                            else:
                                self.node.send_output(
                                    self.parse_topic(data_name),
                                    pa.array([data[data_name]]),
                                )
                elif event["id"] == "teleop_raw_data":
                    raw_data = str(event["value"][0].as_py())
                    self.process_raw_data(raw_data)
                # elif event["id"] == "canvas_pointing":
                #     print("canvas_pointing received")
                #     pointing_data = event["value"][0].as_py()
                #     print(f"[Teleop] Pointing data: {pointing_data}")
                # self.process_pointing_data(pointing_data)
                # elif event["id"] == "send_text":
                #     text_received = str(event["value"][0].as_py())
                #     if text_received != self.prev_text:
                #         self.prev_text = text_received
                #         print(f"Sending text: {text_received}")
                #         self.send_boardcast_info(text_received, "teleop-boardcast")
                elif event["id"] == "keyboard_event":
                    keyboard_event = event["value"][0].as_py()
                    print(f"[Teleop] Trigger: kb_{keyboard_event}")
                    self.node.send_output(f"kb_{keyboard_event}", pa.array([0]))

                if event["id"] == "stop":
                    self.stop()
                    break

    def parse_topic(self, topic: str):
        if self.signal_mode == 0:
            return topic
        else:
            return f"Fun_{topic}"

    def stop(self):
        print("[Teleop] Teleop node stopped.")

    def read_data(self):
        if len(self.frame_queue) > 0:
            frame_data = self.frame_queue.popleft()
            self.last_frame_data = frame_data
            return frame_data
        else:
            return self.last_frame_data

    def send_js_dpad(self, data, data_name):
        current_data = data[data_name]
        side = data_name.split("_")[-1]
        # TODO: check if this is correct
        # TODO: check we should use raw data name or processed data name
        if self.prev_key_state[data_name] != current_data:
            if current_data == 1:  # RJS push left
                self.node.send_output(
                    self.parse_topic(f"JS_{side}_push_up"), pa.array([0])
                )
                print(self.parse_topic(f"JS_{side}_push_up"))
            elif current_data == 2:  # RJS push up
                self.node.send_output(
                    self.parse_topic(f"JS_{side}_push_down"), pa.array([0])
                )
                print(self.parse_topic(f"JS_{side}_push_down"))
            elif current_data == 3:  # RJS push right
                self.node.send_output(
                    self.parse_topic(f"JS_{side}_push_right"), pa.array([0])
                )
                print(self.parse_topic(f"JS_{side}_push_right"))
            elif current_data == 4:  # RJS push down
                self.node.send_output(
                    self.parse_topic(f"JS_{side}_push_left"), pa.array([0])
                )
                print(self.parse_topic(f"JS_{side}_push_left"))
        self.prev_key_state[data_name] = current_data

    # def send_boardcast_info(self, data: str, topic: str):
    #     data = f"BOARDCAST|{data}|END"
    #     self.teleop_receiver.send_datapacket(data, topic)

    def process_raw_data(self, raw_data: str):
        frame = TeleopFrame.from_vr_data(raw_data, GRIPPER_MODE, self.previous_status)
        self.frame_queue.append(frame.data.copy())
        # print("raw data: ", raw_data)
        # print("Signal mode: ", frame.data_dict["Signal_Mode"])


if __name__ == "__main__":
    node = TeleopAllInOneNode()
    node.run()
