'''
Author: Si-Yuan Huang siyuan.huang@quantgroup.com
Date: 2024-12-31 16:23:27
LastEditors: zhexin.shen jefferyshen1015@gmail.com
LastEditTime: 2025-04-15 11:30:39
FilePath: /code/projects/robot_learning/robot_learning/dora_node/keyboard/keyboard_node.py
Description: 

'''
from pynput import keyboard
from pynput.keyboard import Key, Events
from robot_learning.dora_node.node_struct.dora_node import DoraNode
from robot_learning.common.constants import LIB_DIR
import pyarrow as pa
from dora import Node
import os

class KeyboardNode(DoraNode):

    def __init__(self):
        self.node = Node()

    def run(self):
        null_msg = pa.array([0])
        print("[Keyboard] Keyboard node spinning...")
        print("My FDs:", len(os.listdir(f'/proc/{os.getpid()}/fd')))
        with keyboard.Events() as events:
            while True:
                event = events.get(0.1)
                # if event is not None and isinstance(event, Events.Press):
                #     if event.key == keyboard.KeyCode.from_char('l') or event.key == keyboard.KeyCode.from_char('L'):
                #         # print("L pressed")
                #         node.send_output("l_pressed", null_msg)
                # if event.key == Key.space and space == False:
                #     cursor += 1
                #     node.send_output("space", pa.array([cursor]))
                #     space = True
                if event is not None and isinstance(event, Events.Release):
                    if event.key == Key.space:
                        self.node.send_output("space", null_msg)
                        print("space")
                    elif event.key == Key.backspace:
                        self.node.send_output("backspace", null_msg)
                    elif event.key == Key.ctrl_l:
                        print("ctrl_l")
                        self.node.send_output("ctrl_l", null_msg)
                    elif event.key == Key.esc:
                        print("[Keyboard] Sending STOP signal to all nodes.")
                        self.node.send_output("esc", null_msg)
                        break
                    elif event.key == Key.shift_l:
                        print("shift_l")
                        self.node.send_output("shift_l", null_msg)
                    elif event.key == keyboard.KeyCode.from_char('l') or event.key == keyboard.KeyCode.from_char('L'):
                        print("letter_l")
                        self.node.send_output("letter_l", null_msg)
                    # elif event.key == Key.enter:
                    #     print("enter")
                    #     node.send_output("enter", pa.array([0]))
                if self.node.next(0.001) is None:
                    break

    @classmethod
    def get_yaml(cls):
        return {
            "id": "keyboard",
            "custom": {
                "source": f"{LIB_DIR}/dora_node/keyboard/keyboard_node.py",
                "inputs": {
                    "tick": "dora/timer/millis/33"
                },
                "outputs": [
                    "backspace",
                    "space",
                    "ctrl_l",
                    "esc",
                    "shift_l",
                    "letter_l"
                ]
            }
        }
    
if __name__ == "__main__":
    node = KeyboardNode()
    node.run()

# node = Node()
# null_msg = pa.array([0])
# print("[Keyboard] Keyboard node spinning...")
# print("My FDs:", len(os.listdir(f'/proc/{os.getpid()}/fd')))
# with keyboard.Events() as events:
#     while True:
#         event = events.get(0.1)
#         # if event is not None and isinstance(event, Events.Press):
#         #     if event.key == keyboard.KeyCode.from_char('l') or event.key == keyboard.KeyCode.from_char('L'):
#         #         # print("L pressed")
#         #         node.send_output("l_pressed", null_msg)
#         # if event.key == Key.space and space == False:
#         #     cursor += 1
#         #     node.send_output("space", pa.array([cursor]))
#         #     space = True
#         if event is not None and isinstance(event, Events.Release):
#             if event.key == Key.space:
#                 node.send_output("space", null_msg)
#                 print("space")
#             elif event.key == Key.backspace:
#                 node.send_output("backspace", null_msg)
#             elif event.key == Key.ctrl_l:
#                 print("ctrl_l")
#                 node.send_output("ctrl_l", null_msg)
#             elif event.key == Key.esc:
#                 print("[Keyboard] Sending STOP signal to all nodes.")
#                 node.send_output("esc", null_msg)
#                 break
#             elif event.key == Key.shift_l:
#                 print("shift_l")
#                 node.send_output("shift_l", null_msg)
#             elif event.key == keyboard.KeyCode.from_char('l') or event.key == keyboard.KeyCode.from_char('L'):
#                 print("letter_l")
#                 node.send_output("letter_l", null_msg)
#             # elif event.key == Key.enter:
#             #     print("enter")
#             #     node.send_output("enter", pa.array([0]))
#         if node.next(0.001) is None:
#             break
