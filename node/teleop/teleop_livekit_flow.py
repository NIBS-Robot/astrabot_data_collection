"""
Author: jinhong.yu
Date: 2025-01-09 16:42:51
LastEditors: jinhong.yu yjh849625800@gmail.com
LastEditTime: 2025-09-02 12:00:00
FilePath: /home/cc/codes/code/projects/robot_data_collection/node/teleop/teleop_livekit_flow.py
Description: Teleop LiveKit node converted to use retriever flow framework
"""

from retriever.integrations.dora_astra import ExecutableFlow, ExecutableGraph
from robot_data_collection.node.teleop.streaming.livekit_streaming.livekit_teleop_handler import (
    TeleopFrame,
)
from pydantic import BaseModel, ConfigDict, Field
from typing import Dict, List, Optional, Any
from collections import deque
import os
import numpy as np


class TeleopInput(BaseModel):
    """Input type for the teleop flow - receives tick events and raw teleop data"""

    tick: Optional[int] = None
    teleop_raw_data: Optional[str] = None
    keyboard_event: Optional[str] = None


class TeleopOutput(BaseModel):
    """Output type for the teleop flow - all the teleop outputs"""

    # Actions: pose + quat + gripper = 3 + 4 + 1
    model_config = ConfigDict(arbitrary_types_allowed=True)
    Action_R: np.ndarray = Field(description="Action_R")
    Action_L: np.ndarray = Field(description="Action_L")
    Action_Head: np.ndarray = Field(description="Action_Head")

    # Buttons: Boolean
    Button_A: Optional[bool] = None
    Button_B: Optional[bool] = None
    Button_X: Optional[bool] = None
    Button_Y: Optional[bool] = None
    Button_RJS: Optional[bool] = None
    Button_LJS: Optional[bool] = None

    # Pressed to switch the gripper pose (true, false)
    Button_Trigger_R: Optional[bool] = None
    Button_Trigger_L: Optional[bool] = None

    # Touch Buttons: Boolean
    Button_Touch_A: Optional[bool] = None
    Button_Touch_B: Optional[bool] = None
    Button_Touch_X: Optional[bool] = None
    Button_Touch_Y: Optional[bool] = None
    Button_Touch_RJS: Optional[bool] = None
    Button_Touch_LJS: Optional[bool] = None
    Button_Touch_IndexTrigger_R: Optional[bool] = None
    Button_Touch_IndexTrigger_L: Optional[bool] = None

    # Axes: Float
    Axis_IndexTrigger_R: Optional[float] = None
    Axis_IndexTrigger_L: Optional[float] = None
    Axis_HandTrigger_R: Optional[float] = None
    Axis_HandTrigger_L: Optional[float] = None
    Axis_RJS: Optional[float] = None
    Axis_LJS: Optional[float] = None

    # Safety and Status
    isSafe_R: Optional[bool] = None
    isSafe_L: Optional[bool] = None

    # Pose to Calibration Base
    Pose_to_CalibrationBase_R: Optional[np.ndarray] = Field(
        description="Pose_to_CalibrationBase_R"
    )
    Pose_to_CalibrationBase_L: Optional[np.ndarray] = Field(
        description="Pose_to_CalibrationBase_L"
    )
    Pose_to_CalibrationBase_Head: Optional[np.ndarray] = Field(
        description="Pose_to_CalibrationBase_Head"
    )

    # Function States
    Function_Calibrate: Optional[bool] = None
    Function_CurrentMode: Optional[int] = None
    Fun_status_corrected: Optional[bool] = Field(description="Fun_status_corrected")
    Fun_status_abort: Optional[bool] = Field(description="Fun_status_abort")
    Fun_status_smooth: Optional[bool] = Field(description="Fun_status_smooth")
    Fun_status_fail: Optional[bool] = Field(description="Fun_status_fail")
    Fun_exit: Optional[bool] = Field(description="Fun_exit")

    # JS DPad Functions
    JS_left_push_left: Optional[int] = Field(description="JS_left_push_left")
    JS_left_push_up: Optional[int] = Field(description="JS_left_push_up")
    JS_left_push_right: Optional[int] = Field(description="JS_left_push_right")
    JS_left_push_down: Optional[int] = Field(description="JS_left_push_down")
    JS_right_push_left: Optional[int] = Field(description="JS_right_push_left")
    JS_right_push_up: Optional[int] = Field(description="JS_right_push_up")
    JS_right_push_right: Optional[int] = Field(description="JS_right_push_right")
    JS_right_push_down: Optional[int] = Field(description="JS_right_push_down")
    JS_right_push_down: Optional[List[int]] = None

    # Keyboard events
    kb_events: Optional[str] = None


class TeleopLivekitFlow(ExecutableFlow[TeleopInput, TeleopOutput]):
    """Teleop LiveKit flow implementation using retriever framework"""

    def __init__(self, rate: float = 200.0):  # 200 Hz as per original millis/5
        super().__init__(rate)

        # Initialize state variables from original implementation
        self.frame_queue = deque(maxlen=2)
        self.output_list = None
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
            "isActive_Head",
            "Pose_to_CalibrationBase_R",
            "Pose_to_CalibrationBase_L",
            "Pose_to_CalibrationBase_Head",
            "Function_JS_DPad_left",
            "Function_JS_DPad_right",
            "Signal_Mode",
        }

        self.prev_button_state = {}
        self.prev_key_state = {
            "Function_JS_DPad_right": "0",
            "Function_JS_DPad_left": "0",
        }

        self.is_valid = {
            "Action_R": False,
            "Action_L": False,
            "Action_Head": False,
        }

        self.signal_mode = 0
        self.gripper_mode = int(os.getenv("GRIPPER_MODE", "0"))

    def init(self):
        """Initialize the flow during runtime"""
        print("[Teleop] Teleop flow initialized.")

    def __call__(self, input_data: TeleopInput) -> TeleopOutput:
        """Process teleop input and return structured output"""
        output = TeleopOutput()

        # Process raw teleop data if available
        if input_data.teleop_raw_data:
            self.process_raw_data(input_data.teleop_raw_data)

        # Process keyboard events if available
        if input_data.keyboard_event:
            kb_events = output.kb_events or []
            kb_events.append(input_data.keyboard_event)
            output.kb_events = kb_events

        # Process tick event (main processing logic)
        if input_data.tick is not None:
            data = self.read_data()
            if data is None:
                return output

            # Process each data field similar to original implementation
            for data_name in self.data_name_list:
                if data_name in data and data[data_name] is not None:
                    processed_output = self._process_data_field(data_name, data)
                    if processed_output:
                        # Set the output field
                        setattr(
                            output, processed_output["field"], processed_output["data"]
                        )

        return output

    def _process_data_field(
        self, data_name: str, data: Dict[str, Any]
    ) -> Optional[Dict[str, Any]]:
        """Process individual data fields and return output data"""

        if data_name.startswith("Signal_Mode"):
            self.signal_mode = data[data_name]
            return None

        elif data_name.startswith("Button"):
            parsed_topic = self.parse_topic(data_name)
            if data[data_name] is not self.prev_button_state.get(parsed_topic, False):
                self.prev_button_state[parsed_topic] = data[data_name]
                return {"field": parsed_topic, "data": [data[data_name]]}

        elif data_name.startswith("Action_R"):
            new_is_valid = data.get("Axis_HandTrigger_R", 0.0) >= 0.5 and data.get(
                "isSafe_R", False
            )
            self.is_valid["Action_R"] = new_is_valid
            # Return action data (metadata handled separately in original)
            return {"field": "Action_R", "data": data[data_name]}

        elif data_name.startswith("Action_L"):
            self.is_valid["Action_L"] = data.get(
                "Axis_HandTrigger_L", 0.0
            ) >= 0.5 and data.get("isSafe_L", False)
            return {"field": "Action_L", "data": data[data_name]}

        elif data_name.startswith("isActive_Head"):
            self.is_valid["Action_Head"] = data.get("isActive_Head", False)
            return None

        elif data_name.startswith("Action_Head"):
            return {"field": "Action_Head", "data": data[data_name]}

        elif data_name.startswith("Pose_to_CalibrationBase"):
            return {"field": data_name, "data": [data[data_name]]}

        elif data_name.startswith("Function_JS_DPad"):
            js_output = self.send_js_dpad(data, data_name)
            if js_output:
                return js_output

        else:
            return {"field": data_name, "data": [data[data_name]]}

        return None

    def parse_topic(self, topic: str) -> str:
        """Parse topic name based on signal mode"""
        if self.signal_mode == 0:
            return topic
        else:
            return f"Fun_{topic}"

    def read_data(self) -> Optional[Dict[str, Any]]:
        """Read data from frame queue or return last frame data"""
        if len(self.frame_queue) > 0:
            frame_data = self.frame_queue.popleft()
            self.last_frame_data = frame_data
            return frame_data
        else:
            return self.last_frame_data

    def send_js_dpad(
        self, data: Dict[str, Any], data_name: str
    ) -> Optional[Dict[str, Any]]:
        """Process joystick DPad events"""
        current_data = data.get(data_name, 0)
        side = data_name.split("_")[-1]

        if self.prev_key_state.get(data_name, "0") != current_data:
            if current_data == 1:  # JS push left
                field_name = f"JS_{side}_push_left"
                print(self.parse_topic(field_name))
                return {"field": field_name, "data": [0]}
            elif current_data == 2:  # JS push up
                field_name = f"JS_{side}_push_up"
                print(self.parse_topic(field_name))
                return {"field": field_name, "data": [0]}
            elif current_data == 3:  # JS push right
                field_name = f"JS_{side}_push_right"
                print(self.parse_topic(field_name))
                return {"field": field_name, "data": [0]}
            elif current_data == 4:  # JS push down
                field_name = f"JS_{side}_push_down"
                print(self.parse_topic(field_name))
                return {"field": field_name, "data": [0]}

        self.prev_key_state[data_name] = current_data
        return None

    def process_raw_data(self, raw_data: str):
        """Process raw VR data string into frame data"""
        frame = TeleopFrame.from_vr_data(
            raw_data, self.gripper_mode, self.previous_status
        )
        self.frame_queue.append(frame.data.copy())


def create_teleop_flow(rate: float = 200.0) -> TeleopLivekitFlow:
    """Factory function to create a teleop flow instance"""
    return TeleopLivekitFlow(rate=rate)


def create_teleop_graph(rate: float = 200.0) -> ExecutableGraph:
    """Create an executable graph with a single teleop flow"""
    teleop_flow = create_teleop_flow(rate)
    return ExecutableGraph([teleop_flow])


if __name__ == "__main__":
    from retriever.integrations.dora_astra import GraphExecutor

    # Create and execute the teleop flow
    teleop_graph = create_teleop_graph()

    with GraphExecutor(teleop_graph) as executor:
        try:
            executor.execute()
        except KeyboardInterrupt:
            print("[Teleop] Teleop flow stopped by user.")
