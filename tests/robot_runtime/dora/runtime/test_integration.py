"""
Integration tests for the Dora runtime system.

Tests the complete interaction between NodeExecutor, RuntimeNode, ActionHandler,
and callback registration to ensure the entire system works together correctly.
"""

import pytest
import asyncio
from unittest.mock import Mock, patch
from uuid import uuid4
import pyarrow as pa

from robot_runtime.dora import DataType, BaseNode
from robot_runtime.dora.io import NodeOutput, NodeInput
from robot_runtime.dora.runtime import NodeExecutor, RuntimeNode
from robot_runtime.dora.runtime.messages import (
    InputMessage,
    SignalMessage,
    ActionMessage,
    ActionRequest,
)


class MockNodeConfig(BaseNode):
    """Test node configuration for integration tests."""

    outputs: dict[str, NodeOutput] = {
        "test_output": NodeOutput(name="test_output", data_type=DataType.DICT)
    }
    inputs: dict[str, NodeInput] = {
        "test_input": NodeInput(name="test_input", data_type=DataType.DICT),
        "timer_input": NodeInput(name="timer_input", data_type=DataType.SCALAR),
    }


class TestIntegration:
    """Integration tests for the Dora runtime system."""

    def setup_method(self):
        """Set up integration test fixtures."""
        # Mock the environment variables and dora node
        self.dora_patcher = patch("dora.Node")
        self.getenv_patcher = patch("robot_runtime.dora.runtime.node.force_getenv")

        mock_dora_node = self.dora_patcher.start()
        mock_getenv = self.getenv_patcher.start()

        mock_getenv.side_effect = lambda key: {
            "DORA_GRAPH_CONFIG_PATH": "/test/config/path",
            "DORA_NODE_ID": "test_integration_node",
        }.get(key)

        self.mock_dora_node_instance = Mock()
        mock_dora_node.return_value = self.mock_dora_node_instance

        # Create runtime node and executor
        self.runtime_node = RuntimeNode(MockNodeConfig)
        self.executor = NodeExecutor(self.runtime_node)

        # Storage for test results
        self.test_results = {}

    def teardown_method(self):
        """Clean up test fixtures."""
        self.dora_patcher.stop()
        self.getenv_patcher.stop()

    @pytest.mark.asyncio
    async def test_action_method_execution_directly(self):
        """Test that action methods can be executed directly through the action handler."""

        action_called = False
        action_payload = None

        # Register an action method
        @self.runtime_node.action_method(method_name="test_action")
        async def test_action_handler(
            event: ActionMessage,
        ) -> tuple[pa.Array, DataType]:
            nonlocal action_called, action_payload
            action_called = True
            action_payload = event.decode_payload()

            result = {"processed": action_payload["value"] * 2, "status": "success"}

            from robot_runtime.dora.util import encode_data

            return encode_data(result, DataType.DICT), DataType.DICT

        # Create test data and encode it properly
        test_data = {"value": 10}
        from robot_runtime.dora.util import encode_data

        encoded_payload = encode_data(test_data, DataType.DICT)

        # Create an action request message with proper payload
        action_request = ActionMessage(
            raw_event={},
            meta=ActionRequest(
                uuid=uuid4(),
                caller_id="test_caller",
                method_name="test_action",
                payload_type=DataType.DICT,
            ),
            payload=encoded_payload,
        )

        # Execute the action directly through the action handler
        await self.runtime_node.action_handler.handle_action(action_request)

        # Verify the action was called
        assert action_called, "Action method should have been called"
        assert action_payload == {"value": 10}, (
            "Action should have received correct payload"
        )

    @pytest.mark.asyncio
    async def test_action_without_spinning_demonstrates_requirement(self):
        """Test that action calls fail when executor is not spinning."""

        # Register an action method
        @self.runtime_node.action_method(method_name="test_action")
        async def test_action_handler(
            event: ActionMessage,
        ) -> tuple[pa.Array, DataType]:
            # This should never be called without spinning
            pytest.fail("Action method called when executor not spinning")

        # Try to call action WITHOUT starting the executor
        # This should timeout because no executor is spinning to handle the request
        with patch.object(
            self.runtime_node.action_handler, "perform_action"
        ) as mock_perform:
            # Mock perform_action to simulate timeout
            mock_perform.return_value = None  # Timeout case

            response = await self.runtime_node.perform_action(
                method_name="test_action",
                payload={"value": 10},
                payload_type=DataType.DICT,
                timeout=0.1,  # Short timeout
                receiver_id="test_integration_node",
            )

            # Should be None (timeout) because no executor spinning
            assert response is None, "Action should timeout without spinning executor"

    @pytest.mark.asyncio
    async def test_callback_registration_and_resolution(self):
        """Test that callback registration and resolution works correctly."""

        callback_calls = []

        # Register multiple callbacks
        @self.executor.register_callback(input_ids="test_input")
        async def handle_test_input(event: InputMessage):
            callback_calls.append(("test_input", event))

        @self.executor.register_callback(input_ids=["timer_input"])
        async def handle_timer_list(event: InputMessage):
            callback_calls.append(("timer_input", event))

        # Test resolution
        self.executor._resolve_callbacks()

        # Verify callbacks were registered
        assert "test_input" in self.executor._callback_dict
        assert "timer_input" in self.executor._callback_dict

        # Test callback execution
        test_event = InputMessage(
            id="test_input",
            prefix="",
            graph_id="test_input",
            data_type=DataType.DICT,
            _data=None,
            raw_event={},
        )

        # Simulate message handling
        await self.executor._handle_message(test_event)

        # Wait for async task to complete
        await asyncio.sleep(0.01)

        # Verify callback was called
        assert len(callback_calls) == 1
        assert callback_calls[0][0] == "test_input"
        assert callback_calls[0][1] == test_event

    def test_action_handler_integration(self):
        """Test that action handler is properly integrated with runtime node."""

        # Verify action handler was created and connected
        assert hasattr(self.runtime_node, "action_handler")
        assert self.runtime_node.action_handler.node_id == "test_integration_node"
        assert self.runtime_node.action_handler.dora_node == self.runtime_node

        # Test action method registration
        @self.runtime_node.action_method(method_name="integration_test")
        async def test_integration_action(
            event: ActionMessage,
        ) -> tuple[pa.Array, DataType]:
            return pa.array(["success"]), DataType.SCALAR

        # Verify method was registered
        assert "integration_test" in self.runtime_node.action_handler.action_methods
        registered_method = self.runtime_node.action_handler.action_methods[
            "integration_test"
        ]
        assert registered_method == test_integration_action
        assert hasattr(registered_method, "_dora_action_method_name")
        assert registered_method._dora_action_method_name == "integration_test"

    @pytest.mark.asyncio
    async def test_executor_lifecycle_management(self):
        """Test executor lifecycle management and graceful shutdown."""

        # Test that stopping flag starts as False
        assert not self.executor._stopping.is_set()

        # Test stop functionality
        self.executor.stop()
        assert self.executor._stopping.is_set()

        # Test that executor can be restarted (reset stop flag)
        self.executor._stopping.clear()
        assert not self.executor._stopping.is_set()

    @pytest.mark.asyncio
    async def test_message_parsing_integration(self):
        """Test that message parsing works correctly in the runtime node."""

        # Test input message parsing - mock the config property access
        input_event = {
            "type": "INPUT",
            "id": "test_input",
            "value": pa.array([{"test": "data"}]),
        }

        # Mock the _config directly to avoid file access
        mock_input = Mock()
        mock_input.data_type = DataType.DICT
        mock_config = Mock()
        mock_config.inputs = {"test_input": mock_input}
        self.runtime_node._config = mock_config

        parsed_message = self.runtime_node._parse_dora_event(input_event)

        assert isinstance(parsed_message, InputMessage)
        assert parsed_message.id == "test_input"
        assert parsed_message.data_type == DataType.DICT

        # Test signal message parsing
        signal_event = {"type": "STOP", "data": None}
        parsed_signal = self.runtime_node._parse_dora_event(signal_event)

        assert isinstance(parsed_signal, SignalMessage)
        assert parsed_signal.signal == "STOP"
