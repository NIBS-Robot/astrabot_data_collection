"""Chess-related skill definitions"""

from pydantic import Field
from overrides import override
import pyarrow as pa

from .skill_rpc import _SkillBase, DoraOutput, final_skill, SkillType
from abc import abstractmethod


class _RobotSkillBase(_SkillBase):
    """Base class for robot skills"""

    skill_type: SkillType = "robot"

    @classmethod
    @abstractmethod
    def execute(
        cls, request: "_RobotSkillBase.Request"
    ) -> tuple["_RobotSkillBase.Response", list[DoraOutput]]:
        """Execute the skill"""
        raise NotImplementedError


class _VLASkillBase(_RobotSkillBase):
    """Base class for VLA skills"""

    class Request(_RobotSkillBase.Request):
        """Request for the skill"""

        pass

    class Response(_RobotSkillBase.Response):
        """Response from the skill"""

        success: bool = Field(description="Whether the execution was successful")

    @classmethod
    @abstractmethod
    def generate_prompt(cls, request: Request) -> str:
        """Generate a prompt for the skill"""
        raise NotImplementedError

    @classmethod
    @override(check_signature=False)
    def execute(cls, request: Request) -> tuple[Response, list[DoraOutput]]:
        """Execute the skill"""
        prompt = cls.generate_prompt(request)
        return cls.Response(success=True), [
            DoraOutput(output_name="vla_prompt", data=pa.array([prompt])),
            DoraOutput(output_name="rollout_ctrl", data=pa.array([True])),
        ]


@final_skill
class PickupChess(_VLASkillBase):
    """Pickup a chess piece from the board"""

    class Request(_VLASkillBase.Request):
        """Request for the skill

        Args:
            x: The x pixel coordinate of the chess piece to pickup
            y: The y pixel coordinate of the chess piece to pickup
        """

        x: float = Field(
            description="The x pixel coordinate of the chess piece to pickup"
        )
        y: float = Field(
            description="The y pixel coordinate of the chess piece to pickup"
        )

    class Response(_VLASkillBase.Response):
        """Response from the skill"""

    @override(check_signature=False)
    @classmethod
    def generate_prompt(cls, request: Request) -> str:
        """Generate a prompt for the skill"""
        return f"""
        {{
            "intersectionPoint": {{
                "x": {request.x},
                "y": {request.y}
            }},
            "action_type": "pick"
        }}
        """


@final_skill
class PlaceChess(_VLASkillBase):
    """Place a chess piece on the board"""

    class Request(_VLASkillBase.Request):
        """Request for the skill

        Args:
            x: The x pixel coordinate of the chess piece to place
            y: The y pixel coordinate of the chess piece to place
        """

        x: float = Field(
            description="The x pixel coordinate of the chess piece to place"
        )
        y: float = Field(
            description="The y pixel coordinate of the chess piece to place"
        )

    class Response(_VLASkillBase.Response):
        """Response from the skill"""

    @override(check_signature=False)
    @classmethod
    def generate_prompt(cls, request: Request) -> str:
        """Generate a prompt for the skill"""
        return f"""
        {{
            "intersectionPoint": {{
                "x": {request.x},
                "y": {request.y}
            }},
            "action_type": "place"
        }}
        """


@final_skill
class StopRollout(_RobotSkillBase):
    """Stop the rollout"""

    class Response(_RobotSkillBase.Response):
        """Response from the skill"""

        success: bool = Field(description="Whether the execution was successful")

    @override(check_signature=False)
    @classmethod
    def execute(
        cls, request: _RobotSkillBase.Request
    ) -> tuple[Response, list[DoraOutput]]:  # noqa: ARG003
        """Execute the skill"""
        return cls.Response(success=True), [
            DoraOutput(output_name="rollout_ctrl", data=pa.array([False]))
        ]
