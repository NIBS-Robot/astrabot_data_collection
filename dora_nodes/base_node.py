'''
Author: Si-Yuan Huang siyuan.huang@astrabot.com
Date: 2025-08-08 10:01:23
LastEditors: Si-Yuan Huang siyuan.huang@astrabot.com
LastEditTime: 2025-08-08 10:01:23
FilePath: /rndcode/projects/robot_common/dora_nodes/common/base_dora_node.py
Description: Base class for all Dora nodes with decorator-based input callback registration.
'''

import dora
from typing import Dict, Callable, Any


def register_callback(input_id: str):
    """
    Decorator to register a method as an input handler for a specific input ID.
    
    Args:
        input_id: The input ID that this handler should respond to
    """
    def decorator(func: Callable) -> Callable:
        func._dora_input_id = input_id
        return func
    return decorator


class DoraNode:
    def __init__(self, name: str = None, config: dict = None):
        self.node = dora.Node()
        self.name = name or "BaseDoraNode"
        self.config = config or {}
        self._input_callbacks: Dict[str, Callable] = {}
        self._register_all_callbacks()

    def _register_all_callbacks(self):
        """
        Automatically discover and register all methods decorated with @register_fn
        """
        for attr_name in dir(self):
            attr = getattr(self, attr_name)
            if callable(attr) and hasattr(attr, '_dora_input_id'):
                input_id = attr._dora_input_id
                self._input_callbacks[input_id] = attr
                print(f"[{self.name}] Registered handler '{attr_name}' for input '{input_id}'")

    def run(self):
        """
        Main event loop that processes Dora events and dispatches to registered handlers
        """
        print(f"[{self.name}] Starting node with {len(self._input_handlers)} registered handlers")
        
        for event in self.node:
            if event['type'] != 'INPUT':
                continue
            event_id = event['id']
            if event_id in self._input_callbacks:
                try:
                    callback_fn = self._input_callbacks[event_id]
                    callback_fn(event)
                except Exception as e:
                    print(f"[{self.name}] Error handling event '{event_id}': {e}")
            else:
                print(f"[{self.name}] No handler registered for input '{event_id}'")

    def send_output(self, output_id: str, data: Any, metadata: dict = None):
        """
        Convenience method to send output data
        """
        self.node.send_output(output_id, data, metadata=metadata)


# # Example custom node implementation
# class ExampleCustomDoraNode(DoraNode):
#     def __init__(self, name: str = "ExampleNode", config: dict = None):
#         super().__init__(name, config)


#     @register_callback("obs_dict")
#     def handle_obs_dict(self, event):
#         """Handle observation dictionary input"""
#         print(f"[{self.name}] Received obs_dict")
#         obs_data = event["value"].to_numpy(zero_copy_only=False)[0]
#         # Process observation data here
#         # Example: send processed output
#         # self.send_output("processed_obs", processed_data, metadata=event["metadata"])

#     @register_callback("action_pred")
#     def handle_action_pred(self, event):
#         """Handle action prediction input"""
#         print(f"[{self.name}] Received action prediction")
#         action_data = event["value"].to_numpy(zero_copy_only=False)[0]
#         # Process action data here

#     @register_callback("stop")
#     def handle_stop(self, event):
#         """Handle stop signal"""
#         print(f"[{self.name}] Received stop signal, exiting...")
#         return  # This will exit the event loop


# if __name__ == "__main__":
#     # Example usage
#     node = ExampleCustomDoraNode("example_node", {})
#     print(node._input_handlers)
#     # node.run()