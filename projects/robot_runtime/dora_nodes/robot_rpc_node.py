"""
LiveKit RPC Dora Node for Robot Skills

This node connects to a LiveKit room and automatically registers RPC methods
for all skills defined in the skill_rpc.py module. It handles automatic
type conversion from JSON payloads to request types.

Environment Variables:
    LIVEKIT_SERVER_URL - LiveKit server URL (e.g., ws://localhost:7880)
    LIVEKIT_API_KEY - LiveKit API key
    LIVEKIT_API_SECRET - LiveKit API secret
    LIVEKIT_ROOM_NAME - Name of the LiveKit room
    LIVEKIT_IDENTITY - Identity for this node (default: robot-rpc-node)

Dora YAML Configuration:
    - id: robot_rpc_node
      custom:
        source: /path/to/robot_rpc_node.py
        inputs:
          stop: keyboard/esc
        outputs:
          - skill_results
        envs:
          LIVEKIT_SERVER_URL: ws://localhost:7880
          LIVEKIT_API_KEY: your_api_key
          LIVEKIT_API_SECRET: your_api_secret
          LIVEKIT_ROOM_NAME: robot-room
          LIVEKIT_IDENTITY: robot-rpc-node
"""

import asyncio
import json
import os
import inspect
from typing import Type
import dora
import pyarrow as pa
from livekit import rtc, api
from loguru import logger

# Import skill definitions
from robot_planning.skill.skill_rpc import _SkillBase, DoraOutput


class RobotRPCNode:
    def __init__(self):
        """Initialize the Robot RPC node."""
        # Environment configuration
        self.server_url = os.environ.get("LIVEKIT_SERVER_URL", "ws://localhost:7880")
        self.api_key = os.environ.get("LIVEKIT_API_KEY")
        self.api_secret = os.environ.get("LIVEKIT_API_SECRET")
        self.room_name = os.environ.get("LIVEKIT_ROOM_NAME", "robot-room")
        self.identity = os.environ.get("LIVEKIT_IDENTITY", "robot-rpc-node")

        if not self.api_key or not self.api_secret:
            raise ValueError("LIVEKIT_API_KEY and LIVEKIT_API_SECRET must be set")

        # Initialize Dora node
        self.dora_node = dora.Node()

        # LiveKit components
        self.room: rtc.Room = None
        self.running = True

        # Skill registry
        self.skill_classes = self._discover_skill_classes()

        logger.info(
            f"Discovered {len(self.skill_classes)} skill classes: {list(self.skill_classes.keys())}"
        )

    def _discover_skill_classes(self) -> dict[str, Type[_SkillBase]]:
        """Discover all skill classes that inherit from _SkillBase."""
        skill_classes = {}

        # Get all classes from the skill_rpc module
        import robot_planning.skill.skill_rpc as skill_module

        for name, obj in inspect.getmembers(skill_module, inspect.isclass):
            # Check if it's a skill class (inherits from _SkillBase but is not the base class itself)
            if (
                issubclass(obj, _SkillBase)
                and obj is not _SkillBase
                and getattr(obj, "is_final", False)
            ):
                # Convert class name to snake_case for RPC method name
                rpc_method_name = self._class_name_to_snake_case(name)
                skill_classes[rpc_method_name] = obj

        logger.info(f"Discovered skills: {skill_classes}")

        return skill_classes

    def _class_name_to_snake_case(self, name: str) -> str:
        """Convert CamelCase to snake_case."""
        import re

        s1 = re.sub("(.)([A-Z][a-z]+)", r"\1_\2", name)
        return re.sub("([a-z0-9])([A-Z])", r"\1_\2", s1).lower()

    async def _create_room_token(self) -> str:
        """Create a LiveKit room token."""
        token = (
            api.AccessToken(self.api_key, self.api_secret)
            .with_identity(self.identity)
            .with_name(self.identity)
            .with_grants(
                api.VideoGrants(
                    room_join=True,
                    room=self.room_name,
                )
            )
        )
        return token.to_jwt()

    async def _skill_rpc_handler(self, skill_class: Type[_SkillBase], method_name: str):
        """Create an RPC handler for a specific skill."""

        async def handler(data: rtc.RpcInvocationData) -> str:
            try:
                logger.info(f"Received RPC call for {method_name}")

                # Parse JSON payload
                if data.payload:
                    payload_dict = json.loads(data.payload)
                else:
                    payload_dict = {}

                # Create request object with type validation
                request = skill_class.Request(**payload_dict)

                result = await self._execute_skill(skill_class, request, method_name)

                # Send result to Dora output
                self.dora_node.send_output(
                    "skill_results",
                    pa.array(
                        [
                            {
                                "skill": method_name,
                                "caller": data.caller_identity,
                                "success": result.success,
                                "result": result.model_dump(),
                            }
                        ]
                    ),
                )

                # Return serialized response
                return result.model_dump_json()

            except Exception as e:
                logger.error(f"Failed to process {method_name} RPC: {e}")
                # Create error response
                return json.dumps({"error": str(e)})

        return handler

    async def _execute_skill(
        self,
        skill_class: Type[_SkillBase],
        request: _SkillBase.Request,
        method_name: str,
    ) -> _SkillBase.Response:
        """
        Execute a skill.
        """
        logger.info(f"Executing skill {method_name} with request: {request}")

        response: skill_class.Response

        dora_outputs: list[DoraOutput]
        response, dora_outputs = skill_class.execute(request)
        logger.info(f"Response: {response}")
        logger.info(f"Dora outputs: {dora_outputs}")
        for dora_output in dora_outputs:
            self.dora_node.send_output(dora_output.output_name, dora_output.data)
            logger.info(f"Dora output 1: {dora_output.output_name}")
            logger.info(f"Dora output 2: {dora_output.data}")
            await asyncio.sleep(0.1)

        # Return success response
        return response

    async def connect_to_room(self):
        """Connect to the LiveKit room and register RPC methods."""
        try:
            # Create room token
            token = await self._create_room_token()

            # Create room instance
            self.room = rtc.Room()

            # Connect to room
            await self.room.connect(self.server_url, token)
            logger.info(f"Connected to LiveKit room: {self.room_name}")

            # Register RPC methods for all discovered skills
            for method_name, skill_class in self.skill_classes.items():
                handler = await self._skill_rpc_handler(skill_class, method_name)
                self.room.local_participant.register_rpc_method(method_name, handler)
                logger.info(f"Registered RPC method: {method_name}")

            logger.info(
                f"Successfully registered {len(self.skill_classes)} RPC methods"
            )

        except Exception as e:
            logger.error(f"Failed to connect to LiveKit room: {e}")
            raise

    async def run(self):
        """Main run loop for the Dora node."""
        try:
            # Connect to LiveKit room
            await self.connect_to_room()

            logger.info("Robot RPC Node started successfully")

            # Main loop - process Dora events
            while self.running:
                try:
                    # Check for Dora events
                    event = self.dora_node.next(timeout=0.1)

                    if event is None:
                        continue

                    if event["type"] == "INPUT":
                        input_id = event["id"]

                        if input_id == "stop":
                            logger.info("Received stop signal")
                            self.running = False
                            break

                    elif event["type"] == "STOP":
                        logger.info("Received STOP event")
                        self.running = False
                        break

                except Exception as e:
                    if "timeout" not in str(e).lower():
                        logger.error(f"Error in main loop: {e}")

                # Small delay to prevent busy waiting
                await asyncio.sleep(0.01)

        except Exception as e:
            logger.error(f"Error in run loop: {e}")
        finally:
            await self.cleanup()

    async def cleanup(self):
        """Clean up resources."""
        try:
            if self.room:
                await self.room.disconnect()
                logger.info("Disconnected from LiveKit room")
        except Exception as e:
            logger.error(f"Error during cleanup: {e}")


def main():
    """Main entry point for the Dora node."""

    async def async_main():
        node = RobotRPCNode()
        await node.run()

    # Run the async main function
    asyncio.run(async_main())


if __name__ == "__main__":
    main()
