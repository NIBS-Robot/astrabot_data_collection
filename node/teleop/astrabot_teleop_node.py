
from dora import Node
from robot_data_collection.node.teleop.teleop_new import TeleopProcessor
from robot_data_collection.node.teleop.zmq_server import OculusTeleopServer
from robot_data_collection.node.teleop.udp_server_new import OculusTeleopUDPServer
from robot_common.dora_nodes.node_struct.dora_node import DoraNode
import pyarrow as pa
import yaml
import time
import os



class AstrabotTeleopNode(DoraNode):
    def __init__(self, connection_type, server_config, teleop_config):
        self.connection_type = connection_type
        self.server_config = server_config
        self.teleop_config = teleop_config
        self.server = None
        self.teleop_reader = None
        self.node = None
        self._init_tracking_data()
        self._init_data_processors()
        self.setup()


    def _init_tracking_data(self):
        self.prev_read_time = {"right": -1, "left": -1, "head": -1}
        self.prev_frame_time = {"right": -1, "left": -1, "head": -1}
        self.prev_is_safe_r = None
        self.prev_is_valid_action_r = None

        self.is_valid = {
            "Action_R": False,
            "Action_L": False,
            "Action_Head": False,
        }

        self.prev_button_state = {
            "Button_A": None, "Button_B": None, "Button_X": None, "Button_Y": None,
            "Button_RJS": None, "Button_LJS": None,
            "Button_Touch_A": None, "Button_Touch_B": None, "Button_Touch_X": None, 
            "Button_Touch_Y": None, "Button_Touch_RJS": None, "Button_Touch_LJS": None,
            "Button_Touch_Trigger_R": None, "Button_Touch_Trigger_L": None,
        }


    def _init_data_processors(self):
        self.data_name_list = {
            "Action_R", "Action_L", "Action_Head",

            "Button_A", "Button_B", "Button_X", "Button_Y", "Button_RJS", "Button_LJS",

            "Button_Touch_A", "Button_Touch_B", "Button_Touch_X", "Button_Touch_Y",
            "Button_Touch_RJS", "Button_Touch_LJS",
            "Button_Touch_Trigger_R", "Button_Touch_Trigger_L",

            "Axis_Trigger_R", "Axis_Trigger_L", "Axis_Gripper_R", "Axis_Gripper_L", 
            "Axis_RJS", "Axis_LJS",

            "isSafe_R", "isSafe_L", 
            "isActive_Head"
        }


    def setup(self):
        try:
            self.node = Node()
            if self.connection_type == "udp":
                self.server = OculusTeleopUDPServer(self.server_config)
            else:
                self.server = OculusTeleopServer(self.server_config)
                
            self.teleop_reader = TeleopProcessor(self.teleop_config)
        except Exception as e:
            print(f"Error when setting up teleop control node: {e}")
            raise


    def run(self):
        try:
            self.server.start()
            print("[Teleop] Teleop node spinning.")
            
            for event in self.node:
                if event["type"] == "INPUT":
                    if event["id"] == "tick":
                        self._process_data_tick()
                    elif event["id"] == "stop":
                        self._handle_stop_event()
                        break
        except Exception as e:
            print(f"Teleop control node running error: {e}")
            self.stop()
            raise


    def _process_data_tick(self):
        data = self.read_data()

        for data_name in self.data_name_list:
            if data_name in data and data[data_name] is not None:
                self._process_data_item(data_name, data)


    def _process_data_item(self, data_name, data):
        if data_name.startswith("Button"):
            self._process_button_data(data_name, data)
        elif data_name.startswith("Action_R"):
            self._process_right_action(data_name, data)
        elif data_name.startswith("Action_L"):
            self._process_left_action(data_name, data)
        elif data_name.startswith("isActive_Head"):
            self.is_valid["Action_Head"] = data["isActive_Head"]
        elif data_name.startswith("Action_Head"):
            self._process_head_action(data_name, data)
        else:
            self.node.send_output(data_name, pa.array([data[data_name]]))


    def _process_button_data(self, data_name, data):
        if data[data_name] is not self.prev_button_state[data_name]:
            self.node.send_output(data_name, pa.array([data[data_name]]))
            self.prev_button_state[data_name] = data[data_name]


    def _process_right_action(self, data_name, data):
        new_is_valid = data["Axis_Gripper_R"] >= 0.5 and data["isSafe_R"]
        self.is_valid["Action_R"] = new_is_valid
        self.node.send_output(data_name, pa.array(data[data_name]), 
                             metadata={"is_valid": self.is_valid["Action_R"]})


    def _process_left_action(self, data_name, data):
        self.is_valid["Action_L"] = data["Axis_Gripper_L"] >= 0.5 and data["isSafe_L"]
        self.node.send_output(data_name, pa.array(data[data_name]), 
                             metadata={"is_valid": self.is_valid["Action_L"]})


    def _process_head_action(self, data_name, data):
        self.node.send_output(data_name, pa.array(data[data_name]), 
                             metadata={"is_valid": self.is_valid["Action_Head"]})


    def _handle_stop_event(self):
        self.stop()
        while self.server.is_running:
            time.sleep(0.1)


    def stop(self):
        if self.server:
            self.server.stop()


    def read_data(self):
        for part, mydeque in self.server.buffer.items():
            if len(mydeque) > 0:
                current_time = time.time() * 1000
                next_frame = mydeque.popleft()
                self.teleop_reader.process_message(next_frame, part)
                self.prev_read_time[part] = current_time
                self.prev_frame_time[part] = next_frame.timestamp
                    
        return self.teleop_reader.dora_data


    @classmethod
    def get_yaml(cls):
        return {
            "id": "teleop",
            "custom": {
                "source": "./node/astrabot_teleop_node.py",
                "inputs": {
                    "tick": "dora/timer/millis/5",
                    "stop": "keyboard/esc"
                },
                "outputs": [
                    "Action_R", "Action_L", "Action_Head",
                    "Button_A", "Button_B", "Button_X", "Button_Y", "Button_RJS", "Button_LJS",
                    "Axis_Trigger_R", "Axis_Trigger_L", "Axis_Gripper_R", "Axis_Gripper_L", 
                    "Axis_RJS", "Axis_LJS"
                ],
                "envs": {
                    "SERVER_CONFIG": f"./config/teleop/server_config_new.yaml",
                    "TELEOP_CONFIG": f"./config/teleop/teleop_config.yaml",
                }
            }
        }


def main():
    try:
        server_config = yaml.safe_load(open(os.getenv("SERVER_CONFIG"), 'r'))
        teleop_config = yaml.safe_load(open(os.getenv("TELEOP_CONFIG"), 'r'))
        node = AstrabotTeleopNode(connection_type="udp", server_config=server_config, teleop_config=teleop_config)
        node.run()
    except Exception as e:
        print(f"Error when running teleop control node: {e}")
        raise


if __name__ == "__main__":
    main()