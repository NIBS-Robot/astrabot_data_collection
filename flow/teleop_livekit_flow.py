"""
Author: jinhong.yu
Date: 2025-01-09 16:42:51
LastEditors: jinhong.yu yjh849625800@gmail.com
LastEditTime: 2025-09-24
FilePath: /rndcode/projects/robot_data_collection/node/teleop/teleop_livekit_flow.py
Description: Migrated from teleop_livekit_node.py to use retriever flow framework
"""

import os
import pyarrow as pa
import numpy as np
from collections import deque
from dataclasses import dataclass
from retriever.integrations.dora_astra import Flow, Field, create_field, trigger, Rate
from robot_data_collection.node.teleop.streaming.livekit_streaming.livekit_teleop_handler import (
    TeleopFrame,
)

GRIPPER_MODE = int(os.getenv("GRIPPER_MODE", "0"))


@dataclass
class TeleopLivekitInput:
    """Input fields for the teleop livekit flow."""

    teleop_raw_data: Field = create_field(
        type_=str, description="Raw teleop data from VR", required=True
    )
    keyboard_event: Field = create_field(
        type_=str, description="Keyboard event", required=False
    )
    stop: Field = create_field(type_=bool, description="Stop signal", required=False)


@dataclass
class TeleopLivekitOutput:
    """Output fields for the teleop livekit flow."""

    # Actions: pose + quat + gripper = 3 + 4 + 1
    Action_R: Field = create_field(type_=np.ndarray, description="Right arm action")
    Action_L: Field = create_field(type_=np.ndarray, description="Left arm action")
    Action_Head: Field = create_field(type_=np.ndarray, description="Head action")

    # Buttons: Boolean
    Button_A: Field = create_field(type_=bool, description="Button A")
    Button_B: Field = create_field(type_=bool, description="Button B")
    Button_X: Field = create_field(type_=bool, description="Button X")
    Button_Y: Field = create_field(type_=bool, description="Button Y")
    Button_RJS: Field = create_field(type_=bool, description="Right joystick button")
    Button_LJS: Field = create_field(type_=bool, description="Left joystick button")

    # Pressed to switch the gripper pose (true, false)
    Button_Trigger_R: Field = create_field(
        type_=bool, description="Right trigger button"
    )
    Button_Trigger_L: Field = create_field(
        type_=bool, description="Left trigger button"
    )

    # Touch Buttons: Boolean
    Button_Touch_A: Field = create_field(type_=bool, description="Touch button A")
    Button_Touch_B: Field = create_field(type_=bool, description="Touch button B")
    Button_Touch_X: Field = create_field(type_=bool, description="Touch button X")
    Button_Touch_Y: Field = create_field(type_=bool, description="Touch button Y")
    Button_Touch_RJS: Field = create_field(
        type_=bool, description="Touch right joystick"
    )
    Button_Touch_LJS: Field = create_field(
        type_=bool, description="Touch left joystick"
    )
    Button_Touch_IndexTrigger_R: Field = create_field(
        type_=bool, description="Touch right index trigger"
    )
    Button_Touch_IndexTrigger_L: Field = create_field(
        type_=bool, description="Touch left index trigger"
    )

    # Axes: Float
    Axis_IndexTrigger_R: Field = create_field(
        type_=float, description="Right index trigger axis"
    )
    Axis_IndexTrigger_L: Field = create_field(
        type_=float, description="Left index trigger axis"
    )
    Axis_HandTrigger_R: Field = create_field(
        type_=float, description="Right hand trigger axis"
    )
    Axis_HandTrigger_L: Field = create_field(
        type_=float, description="Left hand trigger axis"
    )
    Axis_RJS: Field = create_field(type_=np.ndarray, description="Right joystick axis")
    Axis_LJS: Field = create_field(type_=np.ndarray, description="Left joystick axis")

    # Safety and Status
    isSafe_R: Field = create_field(type_=bool, description="Right arm safety status")
    isSafe_L: Field = create_field(type_=bool, description="Left arm safety status")

    # Pose to Calibration Base
    Pose_to_CalibrationBase_R: Field = create_field(
        type_=np.ndarray, description="Right pose to calibration base"
    )
    Pose_to_CalibrationBase_L: Field = create_field(
        type_=np.ndarray, description="Left pose to calibration base"
    )
    Pose_to_CalibrationBase_Head: Field = create_field(
        type_=np.ndarray, description="Head pose to calibration base"
    )

    # Dynamic outputs for joystick dpad and keyboard events
    # These will be created dynamically as needed

    JS_right_push_up: Field = create_field(
        type_=bool, description="Right joystick push up"
    )
    JS_right_push_down: Field = create_field(
        type_=bool, description="Right joystick push down"
    )
    JS_right_push_right: Field = create_field(
        type_=bool, description="Right joystick push right"
    )
    JS_right_push_left: Field = create_field(
        type_=bool, description="Right joystick push left"
    )
    JS_left_push_up: Field = create_field(
        type_=bool, description="Left joystick push up"
    )
    JS_left_push_down: Field = create_field(
        type_=bool, description="Left joystick push down"
    )
    JS_left_push_right: Field = create_field(
        type_=bool, description="Left joystick push right"
    )
    JS_left_push_left: Field = create_field(
        type_=bool, description="Left joystick push left"
    )

    Fun_Action_R: Field = create_field(type_=np.ndarray, description="Right arm action")
    Fun_Action_L: Field = create_field(type_=np.ndarray, description="Left arm action")
    Fun_Action_Head: Field = create_field(type_=np.ndarray, description="Head action")

    Fun_Button_A: Field = create_field(type_=bool, description="Function button A")
    Fun_Button_B: Field = create_field(type_=bool, description="Function button B")
    Fun_Button_X: Field = create_field(type_=bool, description="Function button X")
    Fun_Button_Y: Field = create_field(type_=bool, description="Function button Y")
    Fun_Button_RJS: Field = create_field(
        type_=bool, description="Function right joystick button"
    )
    Fun_Button_LJS: Field = create_field(
        type_=bool, description="Function left joystick button"
    )

    Fun_Button_Trigger_R: Field = create_field(
        type_=bool, description="Function right trigger button"
    )
    Fun_Button_Trigger_L: Field = create_field(
        type_=bool, description="Function left trigger button"
    )

    Fun_Button_Touch_A: Field = create_field(
        type_=bool, description="Function touch button A"
    )
    Fun_Button_Touch_B: Field = create_field(
        type_=bool, description="Function touch button B"
    )
    Fun_Button_Touch_X: Field = create_field(
        type_=bool, description="Function touch button X"
    )
    Fun_Button_Touch_Y: Field = create_field(
        type_=bool, description="Function touch button Y"
    )
    Fun_Button_Touch_RJS: Field = create_field(
        type_=bool, description="Function touch right joystick button"
    )
    Fun_Button_Touch_LJS: Field = create_field(
        type_=bool, description="Function touch left joystick button"
    )
    Fun_Button_Touch_IndexTrigger_R: Field = create_field(
        type_=bool, description="Function touch right index trigger button"
    )
    Fun_Button_Touch_IndexTrigger_L: Field = create_field(
        type_=bool, description="Function touch left index trigger button"
    )

    Fun_Axis_IndexTrigger_R: Field = create_field(
        type_=float, description="Function right index trigger axis"
    )
    Fun_Axis_IndexTrigger_L: Field = create_field(
        type_=float, description="Function left index trigger axis"
    )

    Fun_Axis_HandTrigger_R: Field = create_field(
        type_=float, description="Function right hand trigger axis"
    )
    Fun_Axis_HandTrigger_L: Field = create_field(
        type_=float, description="Function left hand trigger axis"
    )
    Fun_Axis_RJS: Field = create_field(
        type_=np.ndarray, description="Function right joystick axis"
    )
    Fun_Axis_LJS: Field = create_field(
        type_=np.ndarray, description="Function left joystick axis"
    )

    Fun_JS_right_push_up: Field = create_field(
        type_=bool, description="Function right joystick push up"
    )
    Fun_JS_right_push_down: Field = create_field(
        type_=bool, description="Function right joystick push down"
    )
    Fun_JS_right_push_right: Field = create_field(
        type_=bool, description="Function right joystick push right"
    )
    Fun_JS_right_push_left: Field = create_field(
        type_=bool, description="Function right joystick push left"
    )
    Fun_JS_left_push_up: Field = create_field(
        type_=bool, description="Function left joystick push up"
    )
    Fun_JS_left_push_down: Field = create_field(
        type_=bool, description="Function left joystick push down"
    )
    Fun_JS_left_push_right: Field = create_field(
        type_=bool, description="Function left joystick push right"
    )
    Fun_JS_left_push_left: Field = create_field(
        type_=bool, description="Function left joystick push left"
    )


@trigger(Rate(200))  # 200Hz tick rate (5ms interval)
class TeleopLivekitFlow(Flow[TeleopLivekitInput, TeleopLivekitOutput]):
    """Teleop livekit flow for processing VR teleop data."""

    def __init__(self):
        super().__init__()
        self.frame_queue = deque(maxlen=2)
        self.output_list = None
        self.last_frame_data = None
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

    def _runtime_init(self):
        """Runtime initialization of the flow."""
        self.logger.info("[Teleop] Teleop flow spinning.")
        self.parse_output_list()

    async def __call__(self, triggered_by: Field | None = None):
        """Main execution function of the flow."""
        if triggered_by is None:
            # Rate trigger - process tick
            await self._handle_tick()
        elif triggered_by == self.inputs.teleop_raw_data:
            await self._handle_teleop_raw_data()
        elif triggered_by == self.inputs.keyboard_event:
            await self._handle_keyboard_event()
        elif triggered_by == self.inputs.stop:
            await self._handle_stop()

    async def _handle_tick(self):
        """Handle tick event to process queued data."""
        data = self.read_data()
        if data is None:
            return

        for data_name in self.data_name_list:
            if data_name in data and data[data_name] is not None:
                if data_name.startswith("Signal_Mode"):
                    self.signal_mode = data[data_name]
                elif data_name.startswith("Button"):
                    await self._handle_button(data_name, data)
                elif data_name.startswith("Action_R"):
                    await self._handle_action_r(data_name, data)
                elif data_name.startswith("Action_L"):
                    await self._handle_action_l(data_name, data)
                elif data_name.startswith("isActive_Head"):
                    self.is_valid["Action_Head"] = data.get("isActive_Head", False)
                elif data_name.startswith("Action_Head"):
                    await self._handle_action_head(data_name, data)
                elif data_name.startswith("Pose_to_CalibrationBase"):
                    self.send_output(data_name, pa.array([data[data_name]]))
                elif data_name.startswith("Function_JS_DPad"):
                    await self._handle_js_dpad(data, data_name)
                else:
                    self.send_output(data_name, pa.array([data[data_name]]))

    async def _handle_button(self, data_name: str, data: dict):
        """Handle button events."""
        parsed_topic = self.parse_topic(data_name)
        if self.signal_mode == 0:
            if data[data_name] is not self.prev_button_state.get(parsed_topic, False):
                self.send_output(data_name, pa.array([data[data_name]]))
                self.prev_button_state[parsed_topic] = data[data_name]
        elif self.signal_mode == 1:
            if data[data_name] and (
                data[data_name] is not self.prev_button_state.get(parsed_topic, False)
            ):
                self.send_output(data_name, pa.array([data[data_name]]))
            self.prev_button_state[parsed_topic] = data[data_name]

    async def _handle_action_r(self, data_name: str, data: dict):
        """Handle right arm action."""
        self.is_valid["Action_R"] = data.get(
            "Axis_HandTrigger_R", 0.0
        ) >= 0.5 and data.get("isSafe_R", False)
        if self.is_valid["Action_R"]:
            self.set_output(self.outputs.Action_R, np.array(data[data_name]))
        else:
            self.set_output(self.outputs.Action_R, np.array([0.0]))

    async def _handle_action_l(self, data_name: str, data: dict):
        """Handle left arm action."""
        self.is_valid["Action_L"] = data.get(
            "Axis_HandTrigger_L", 0.0
        ) >= 0.5 and data.get("isSafe_L", False)
        if self.is_valid["Action_L"]:
            self.set_output(self.outputs.Action_L, np.array(data[data_name]))
        else:
            self.set_output(self.outputs.Action_L, np.array([0.0]))

    async def _handle_action_head(self, data_name: str, data: dict):
        """Handle head action."""
        if self.is_valid["Action_Head"]:
            self.set_output(self.outputs.Action_Head, np.array(data[data_name]))
        else:
            self.set_output(self.outputs.Action_Head, np.array([0.0]))

    async def _handle_js_dpad(self, data: dict, data_name: str):
        """Handle joystick dpad events."""
        current_data = data.get(data_name, 0)
        side = data_name.split("_")[-1]
        if self.prev_key_state.get(data_name, "0") != current_data:
            if current_data == 1:  # JS push left
                self.send_output(f"JS_{side}_push_left", pa.array([0]))
                self.logger.info(self.parse_topic(f"JS_{side}_push_left"))
            elif current_data == 2:  # JS push up
                self.send_output(f"JS_{side}_push_up", pa.array([0]))
                self.logger.info(self.parse_topic(f"JS_{side}_push_up"))
            elif current_data == 3:  # JS push right
                self.send_output(f"JS_{side}_push_right", pa.array([0]))
                self.logger.info(self.parse_topic(f"JS_{side}_push_right"))
            elif current_data == 4:  # JS push down
                self.send_output(f"JS_{side}_push_down", pa.array([0]))
                self.logger.info(self.parse_topic(f"JS_{side}_push_down"))
        self.prev_key_state[data_name] = current_data

    async def _handle_teleop_raw_data(self):
        """Handle raw teleop data input."""
        raw_data = str(self.get_input(self.inputs.teleop_raw_data))
        self.process_raw_data(raw_data)

    async def _handle_keyboard_event(self):
        """Handle keyboard event input."""
        keyboard_event = self.get_input(self.inputs.keyboard_event)
        # self.send_output(f"kb_{keyboard_event}", pa.array([0]))
        # Quest keyboard string relay. process by some other flow (e.g. keyboard_flow.py).
        self.send_output(f"kb_string", pa.array([keyboard_event]))

    async def _handle_stop(self):
        """Handle stop signal."""
        self.logger.info("[Teleop] Teleop flow stopped.")

    def parse_topic(self, topic: str):
        """Parse topic name based on signal mode."""
        if self.signal_mode == 0:
            return topic
        else:
            return f"Fun_{topic}"

    def read_data(self):
        """Read data from the frame queue."""
        if len(self.frame_queue) > 0:
            frame_data = self.frame_queue.popleft()
            self.last_frame_data = frame_data
            return frame_data
        else:
            return self.last_frame_data

    def send_output(self, topic: str, data: pa.Array, metadata: dict = None):
        """Send output with optional metadata."""
        parsed_topic = self.parse_topic(topic)

        # Check if output is allowed based on output_list
        if self.output_list is not None:
            if parsed_topic not in self.output_list and topic not in self.output_list:
                return

        # Handle dynamic field creation for outputs not in the dataclass
        # if topic.startswith("kb_") or topic.startswith("JS_"):
        if topic.startswith("kb_"):
            # For dynamic outputs, we need to handle them differently
            # The Flow framework doesn't support dynamic fields, so we'll use
            # the existing output fields or log a warning
            self.logger.debug(f"Dynamic output: {parsed_topic}")
            return

        # Map topic to output field
        try:
            field = getattr(self.outputs, parsed_topic, None) or getattr(
                self.outputs, topic, None
            )
            if field:
                # Convert data to match field's expected type
                converted_data = self._convert_data_to_field_type(data, field.type)
                self.set_output(field, converted_data)
        except AttributeError:
            self.logger.warning(f"Output field not found: {parsed_topic}")

    def _convert_data_to_field_type(self, data, expected_type):
        """Convert data to match the expected field type."""
        # Handle PyArrow arrays first
        if hasattr(data, "to_numpy"):
            data = data.to_numpy(zero_copy_only=False)
        elif hasattr(data, "as_py"):
            data = data.as_py()

        # Convert based on expected type
        if expected_type == np.ndarray:
            if isinstance(data, (list, tuple)):
                return np.array(data)
            elif isinstance(data, np.ndarray):
                return data
            else:
                # Single value to array
                return np.array([data])
        elif expected_type == bool:
            if isinstance(data, (list, tuple)) and len(data) == 1:
                return bool(data[0])
            else:
                return bool(data)
        elif expected_type == float:
            if isinstance(data, (list, tuple)) and len(data) == 1:
                return float(data[0])
            else:
                return float(data)
        elif expected_type == int:
            if isinstance(data, (list, tuple)) and len(data) == 1:
                return int(data[0])
            else:
                return int(data)
        else:
            # For other types, try to extract single values from lists
            if isinstance(data, (list, tuple)) and len(data) == 1:
                return data[0]
            else:
                return data

    def process_raw_data(self, raw_data: str):
        """Process raw VR data and add to frame queue."""
        frame = TeleopFrame.from_vr_data(raw_data, GRIPPER_MODE, self.previous_status)
        self.frame_queue.append(frame.data.copy())

    def parse_output_list(self):
        """Parse the output list from dataflow descriptor."""
        # In Flow framework, we don't have access to dataflow descriptor
        # This functionality would need to be configured differently
        self.logger.info(
            "[Teleop] Flow framework doesn't support dynamic output list parsing. "
            "All defined outputs will be available."
        )
