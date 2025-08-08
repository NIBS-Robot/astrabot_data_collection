'''
Author: Si-Yuan Huang siyuan.huang@astrabot.com
Date: 2025-08-08 10:01:23
LastEditors: Si-Yuan Huang siyuan.huang@astrabot.com
LastEditTime: 2025-08-08 12:38:52
FilePath: /rndcode/projects/robot_common/dora_nodes/base_node.py
Description: Base class for all Dora nodes with decorator-based input callback registration.
'''

import os
import dora
from functools import cached_property
from typing import Dict, Callable, Any, Union, List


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
    def __init__(self, name: str = "BaseDoraNode"):
        """_summary_

        Args:
            name (str, optional): _description_. Defaults to "BaseDoraNode".

        Methods:
            run: Main event loop that processes Dora events and dispatches to registered handlers.
            send_output: Convenience method to send output data.
            get_env: Retrieve an environment variable with optional casting and defaults.
            _cast_env_value: Cast an env string using a provided caster or smart auto-casting.
            _parse_bool: Parse a string to a boolean value.
        """
        self.node = dora.Node()
        self.name = name

        self._input_callbacks: Dict[str, Callable] = {}
        self._terminate_main_loop: bool = False
        self._register_all_callbacks()

    @property
    def dataflow_descriptor(self) -> List[Dict[str, Any]]:
        """
        Get the graph where the node is part of.
        """
        return self.node.dataflow_descriptor()["nodes"]

    @cached_property
    def global_envs(self) -> Dict[str, Any]:
        """
        Get the global envs of the node.
        TODO: This is a hack to get the global envs of the node.
        """
        global_envs = {}
        for node_descriptor_dict in self.dataflow_descriptor:
            if node_descriptor_dict["id"] == "global_envs":
                global_envs = node_descriptor_dict["envs"]
                break
        return global_envs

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
        for event in self.node:
            if event['type'] != 'INPUT':
                continue
            event_id = event['id']
            if event_id in self._input_callbacks:
                # try:
                callback_fn = self._input_callbacks[event_id]
                callback_fn(event)
                # except Exception as e:
                #     print(f"[{self.name}] Error handling event '{event_id}': {e}")
            else:
                raise NotImplementedError(f"[{self.name}] No handler registered for input '{event_id}'")
            if self._terminate_main_loop:
                break
        self.cleanup()

    def send_output(
        self,
        output_id: str,
        data: Any,
        metadata: dict = None,
    ):
        """
        Convenience method to send output data
        """
        self.node.send_output(output_id, data, metadata=metadata)

    def get_env(
        self,
        key: str,
        cast: type = None,
        default: Any = None,
        required: bool = False,
    ) -> Any:
        """
        Retrieve an environment variable with optional casting and defaults.

        Args:
            key: Env var name.
            default: Fallback value if the env var is not set.
            cast: Type or callable to cast the string value (e.g., int, float, bool, str, or custom).
                  If not provided, type is inferred from `default` when available; otherwise auto-cast.
            required: If True and the env var is missing, raises a ValueError (unless `default` provided).

        Returns:
            The typed value. Also cached in `self.env[key]`.
        """
        present = key in os.environ
        if not present and required and default is None:
            raise ValueError(f"[{self.name}] Required env '{key}' is not set")

        raw_value = os.environ.get(key)
        if raw_value is None:
            value = default
        else:
            value = self._cast_env_value(
                raw_value,
                cast or (type(default) if default is not None else None)
            )
        return value

    def _cast_env_value(
        self,
        raw: str,
        caster: Union[int, float, str, bool, Callable],
    ) -> Any:
        """
        Cast an env string using a provided caster or smart auto-casting.
        """
        if caster is bool:
            return self._parse_bool(raw)
        if caster in (int, float, str):
            return caster(raw)
        if callable(caster):
            return caster(raw)
        # Auto-cast: bool -> int -> float -> str
        lowered = raw.strip().lower()
        if lowered in {"true", "false", "1", "0", "yes", "no", "on", "off"}:
            return self._parse_bool(raw)
        try:
            return int(raw)
        except ValueError:
            pass
        try:
            return float(raw)
        except ValueError:
            pass
        return raw

    @staticmethod
    def _parse_bool(raw: str) -> bool:
        return str(raw).strip().lower() in {"1", "true", "yes", "on"}

    @register_callback("stop")
    def on_stop(self, event) -> None:
        print(f"[{self.name}] Received stop signal, exiting main loop soon...")
        self.request_stop()

    def request_stop(self) -> None:
        """Cooperatively request the main loop to stop.

        Safe to call from any input callback. The loop will exit after the
        current event is processed, then `cleanup()` will be invoked.
        """
        self._terminate_main_loop = True

    def cleanup(self) -> None:
        # Define how should we cleanup the process
        pass

    # def parse_event_value(self, event: Dict[str, Any], cast: Any = None) -> Any:
    #     metadata = event.get("metadata", {})
        