
from pynput import keyboard
from pynput.keyboard import Key, Events
import pyarrow as pa
from dora import Node
import os

node = Node()
null_msg = pa.array([0])
print("[Keyboard] Keyboard node spinning...")
with keyboard.Events() as events:
    while True:
        event = events.get(0.1)
        if event is not None and isinstance(event, Events.Release):
            if event.key == Key.space:
                node.send_output("space", null_msg)
                print("space")
            elif event.key == Key.backspace:
                node.send_output("backspace", null_msg)
            elif event.key == Key.ctrl_l:
                print("ctrl_l")
                node.send_output("ctrl_l", null_msg)
            elif event.key == Key.esc:
                print("[Keyboard] Sending STOP signal to all nodes.")
                node.send_output("esc", null_msg)
                break
            elif event.key == Key.shift_l:
                print("shift_l")
                node.send_output("shift_l", null_msg)
            elif event.key == keyboard.KeyCode.from_char('l') or event.key == keyboard.KeyCode.from_char('L'):
                print("letter_l")
                node.send_output("letter_l", null_msg)
        if node.next(0.001) is None:
            break
