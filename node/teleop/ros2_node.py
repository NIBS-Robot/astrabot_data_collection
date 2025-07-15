import os
import pyarrow as pa
import rclpy.time
import rclpy.node
import json
import threading
import time
import queue
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from enum import Enum, IntEnum
from dora import Node
from geometry_msgs.msg import PoseStamped
from sensor_msgs.msg import JointState
from std_msgs.msg import String, Float64
from dataclasses import dataclass
from tf2_ros import TransformException
from tf2_ros.buffer import Buffer
from tf2_ros.transform_listener import TransformListener
from utils.transform import Transform, Rotation
from loguru import logger

class EventId(Enum):
    ACTION_L = "action_l"
    ACTION_R = "action_r"
    ACTION_HEAD = "action_head"
    CONTROL_SWITCH = "control_switch"
    RESET = "reset"
    STOP = "stop"
    TICK = "tick"


class EventType(Enum):
    INPUT = "INPUT"


class Mode(IntEnum):
    ARM_AND_CHASSIS = 0x00
    TRUNK = 0x01


@dataclass()
class Action:
    position: list[float]
    orientation: list[float]


@dataclass
class ArmAction(Action):
    gripper: float


@dataclass
class HeadAction(Action):
    pass


class SyncState:
    LEFT_ARM = 0x01
    RIGHT_ARM = 0x02
    HEAD = 0x04

    def __init__(self):
        self._value = 0xFF

    def sync(self, value):
        self._value = (self._value | value) & 0xFF

    def unsync(self, value):
        self._value = (self._value & ~value) & 0xFF

    @property
    def value(self):
        return self._value


class Ros2Node:
    def __init__(self, name: str, namespace: str = None) -> None:
        # Constants
        self._NUM_THREADS = 2
        self._TIMER_DURATION = 5 # 5 seconds
        self._BASE_LINK = "base_link"
        self._LEFT_TCP_LINK = "left_tcp_link"
        self._RIGHT_TCP_LINK = "right_tcp_link"

        # Arguments
        self._debug = os.getenv("DEBUG", "False").lower() == "true"
        self._reset_timeout = os.getenv("RESET_TIMEOUT", self._TIMER_DURATION)

        # Dora node
        self._dora_node = Node()
        self._feedback_queue = queue.Queue(maxsize=100)

        # ROS2 node
        self._ros2_node = rclpy.node.Node(node_name=name, namespace=namespace)
        self._executor = MultiThreadedExecutor(self._NUM_THREADS)
        self._executor.add_node(self._ros2_node)
        self._executor_thread = threading.Thread(target=self._executor.spin)
        self._executor_thread.daemon = True
        self._executor_thread.start()

        self._tf_buffer = Buffer()
        self._tf_listener = TransformListener(self._tf_buffer, self._ros2_node)

        callback_group = ReentrantCallbackGroup()
        # Subscriber
        self._ros2_node.create_subscription(
            JointState,
            'joint_states',
            self._handle_joint_states,
            10,
            callback_group=callback_group,
        )
        self._ros2_node.create_subscription(
            PoseStamped,
            "qgrobot/pose_w2b",
            self._hanlde_pose_callback,
            10,
            callback_group=callback_group,
        )
        # Publisher
        self._reference_pose_pub = self._ros2_node.create_publisher(
            String,
            'reference/pose',
            10,
            callback_group=callback_group,
        )
        self.l_gripper_pub_ = self._ros2_node.create_publisher(
            Float64,
            "rm_left/rm_driver/teleop_gripper_float",
            10,
            callback_group=callback_group,
        )
        self.r_gripper_pub_ = self._ros2_node.create_publisher(
            Float64,
            "rm_right/rm_driver/teleop_gripper_float",
            10,
            callback_group=callback_group,
        )

        # Global variables
        self._resetting = True
        self._reset_timer = None
        self._switch_mode = Mode.ARM_AND_CHASSIS
        self._l_arm = ArmAction(
            position=[0.0, 0.0, 0.0],
            orientation=[0.0, 0.0, 0.0, 0.0],
            gripper=0.0,
        )
        self._r_arm = ArmAction(
            position=[0.0, 0.0, 0.0],
            orientation=[0.0, 0.0, 0.0, 0.0],
            gripper=0.0,
        )
        self._head = HeadAction(
            position=[0.0, 0.0, 0.0], 
            orientation=[0.0, 0.0, 0.0, 0.0]
        )
        self._head_tf = None
        self._l_arm_tf = None
        self._r_arm_tf = None
        self._tick = 0
        self._sync_state = SyncState()

    def _reset_callback(self):
        self._resetting = False
        self._reset_timer = None
        if self._debug:
            logger.debug(f"Reset finished, left_arm: {self._l_arm}, right_arm: {self._r_arm}")

    def _reset(self):
        message = String()
        message.data = json.dumps({
            "left_arm": {
                "position": [0.24341074480861002, 0.20270172465862218, 0.8721903150254733],
                "orientation": [-0.21443294997036247, 0.7123547815535977, -0.6193269491170522, 0.2510045921135677],
            },
            "right_arm": {
                "position": [0.2505307284496184, -0.358979302181211, 0.8904049646744537],
                "orientation": [-0.7401755608491304, 0.1724379910420439, -0.17812864687293192, 0.6250403695204636],
            }
        })

        # Reset robot pose
        self._reference_pose_pub.publish(message)
        self._resetting = True
        self._reset_timer = threading.Timer(self._TIMER_DURATION, self._reset_callback)
        self._reset_timer.daemon = True
        self._reset_timer.start()
        self._sync_state.sync(SyncState.LEFT_ARM | SyncState.RIGHT_ARM | SyncState.HEAD)

    def _handle_joint_states(self, msg: JointState):
        joint_states = {
            "header": {
                "sec": msg.header.stamp.sec,
                "nanosec": msg.header.stamp.nanosec,
            },
            "name": msg.name,
            "position": [float(p) for p in msg.position],
            "velocity": [float(v) for v in msg.velocity],
            "effort": [float(e) for e in msg.effort],
        }
        self._feedback_queue.put(joint_states)

    def _hanlde_pose_callback(self, msg: PoseStamped):
        if self._sync_state.value & SyncState.HEAD:
            self._head_tf = Transform(
                rotation=Rotation.from_quat([msg.pose.orientation.x,
                                            msg.pose.orientation.y,
                                            msg.pose.orientation.z,
                                            msg.pose.orientation.w]),
                translation=[msg.pose.position.x,
                            msg.pose.position.y,
                            msg.pose.position.z])

    def step(self, id, action):
        message = String()
        head = {}

        if id == EventId.ACTION_L.value:
            self._sync_state.unsync(SyncState.LEFT_ARM)

            tmp = Transform(
                rotation=Rotation.from_quat(action[3:7]),
                translation=action[:3]
            )
            ee_pose = self._l_arm_tf * tmp

            self._l_arm.position = ee_pose.translation.tolist()
            self._l_arm.orientation = ee_pose.rotation.as_quat().tolist()
            self._l_arm.gripper = float(0 if action[7] == 0 else action[7] * 1000)

            msg = Float64()
            msg.data = self._l_arm.gripper
            self.l_gripper_pub_.publish(msg)
        elif id == EventId.ACTION_R.value:
            self._sync_state.unsync(SyncState.RIGHT_ARM)

            tmp = Transform(
                rotation=Rotation.from_quat(action[3:7]),
                translation=action[:3]
            )
            ee_pose = self._r_arm_tf * tmp

            self._r_arm.position = ee_pose.translation.tolist()
            self._r_arm.orientation = ee_pose.rotation.as_quat().tolist()
            self._r_arm.gripper = float(0 if action[7] == 0 else action[7] * 1000)

            msg = Float64()
            msg.data = self._r_arm.gripper
            self.r_gripper_pub_.publish(msg)
        elif id == EventId.ACTION_HEAD.value:
            self._sync_state.unsync(SyncState.HEAD)

            tmp = Transform(
                rotation=Rotation.from_quat(action[3:7]),
                translation=action[:3]
            )
            ee_pose = self._head_tf * tmp

            self._head.position = ee_pose.translation.tolist()
            self._head.orientation = ee_pose.rotation.as_quat().tolist()

            if self._switch_mode == Mode.ARM_AND_CHASSIS:
                head = {
                    "base_chassis": {
                        "position": self._head.position,
                        "orientation": self._head.orientation
                    }
                }
            elif self._switch_mode == Mode.TRUNK:
                head = {
                    "trunk": {
                        "position": self._head.position,
                        "orientation": self._head.orientation
                    },
                }

        left_arm = {
            "left_arm": {
                "position": self._l_arm.position,
                "orientation": self._l_arm.orientation
            },
        }

        right_arm = {
            "right_arm": {
                "position": self._r_arm.position,
                "orientation": self._r_arm.orientation
            },
        }

        message.data = json.dumps(head | left_arm | right_arm)
        self._reference_pose_pub.publish(message)

    def _get_tf(self) -> bool:
        current_time = rclpy.time.Time()
        try:
            t = self._tf_buffer.lookup_transform(
                self._BASE_LINK,
                self._LEFT_TCP_LINK,
                current_time
            )
            if self._debug:
                logger.debug(f"Query TF: l_arm_tf: {t}")
            l_arm_tf = Transform(
                rotation=Rotation.from_quat([t.transform.rotation.x,
                                             t.transform.rotation.y,
                                             t.transform.rotation.z,
                                             t.transform.rotation.w]),
                translation=[t.transform.translation.x,
                             t.transform.translation.y,
                             t.transform.translation.z]
            )
        except TransformException as _:
            if self._debug:
                logger.debug(f"Transform not available, from {self._LEFT_TCP_LINK} to {self._BASE_LINK}")
            return False

        try:
            t = self._tf_buffer.lookup_transform(
                self._BASE_LINK,
                self._RIGHT_TCP_LINK,
                current_time
            )
            if self._debug:
                logger.debug(f"Query TF: right_arm_tf: {t}")
            r_arm_tf = Transform(
                rotation=Rotation.from_quat([t.transform.rotation.x,
                                             t.transform.rotation.y,
                                             t.transform.rotation.z,
                                             t.transform.rotation.w]),
                translation=[t.transform.translation.x,
                             t.transform.translation.y,
                             t.transform.translation.z]
            )
        except TransformException as _:
            if self._debug:
                logger.debug(f"Transform not available, from {self._RIGHT_TCP_LINK} to {self._BASE_LINK}")
            return False

        if self._sync_state.value & SyncState.LEFT_ARM:
            if self._resetting:
                self._l_arm_tf = l_arm_tf
                self._l_arm.position = self._l_arm_tf.translation.tolist()
                self._l_arm.orientation = self._l_arm_tf.rotation.as_quat().tolist()
            else:
                self._l_arm_tf = Transform(
                    translation=self._l_arm.position,
                    rotation=Rotation.from_quat(self._l_arm.orientation)
                )

        if self._sync_state.value & SyncState.RIGHT_ARM:
            if self._resetting:
                self._r_arm_tf = r_arm_tf
                self._r_arm.position = self._r_arm_tf.translation.tolist()
                self._r_arm.orientation = self._r_arm_tf.rotation.as_quat().tolist()
            else:
                self._r_arm_tf = Transform(
                    translation=self._r_arm.position,
                    rotation=Rotation.from_quat(self._r_arm.orientation)
                )
        return True

    def _handle_input_event(self, id, metadata, value):
        if self._resetting and id != EventId.TICK.value:
            return

        if (id == EventId.ACTION_L.value or 
            id == EventId.ACTION_R.value or
                id == EventId.ACTION_HEAD.value):
            is_valid = metadata["is_valid"]
            if not is_valid:
                if id == EventId.ACTION_L.value:
                    self._sync_state.sync(SyncState.LEFT_ARM)
                if id == EventId.ACTION_R.value:
                    self._sync_state.sync(SyncState.RIGHT_ARM)
                if id == EventId.ACTION_HEAD.value:
                    self._sync_state.sync(SyncState.HEAD)
                return
            action = value.to_numpy()
            self.step(id, action)
        elif id == EventId.CONTROL_SWITCH.value:
            if not value[0].as_py():
                return
            last_mode = self._switch_mode
            self._switch_mode = Mode.ARM_AND_CHASSIS if self._switch_mode == Mode.TRUNK else Mode.TRUNK
            logger.info(f"Switch mode from {last_mode} to {self._switch_mode}")
        elif id == EventId.RESET.value:
            if value[0].as_py():
                self._reset()
        elif id == EventId.STOP.value:
            logger.info(f"stop: {value}")
        elif id == EventId.TICK.value:
            try:
                joint_states = self._feedback_queue.get(block=False)
                self._dora_node.send_output(
                    "joint_states",
                    pa.array([joint_states]),
                )
            except queue.Empty:
                pass

            self._tick = self._tick + 1
            if self._tick % 50 == 0:
                self._tick = 0
                self._get_tf()

    def _initialize(self):
        while not self._head_tf:
            time.sleep(0.1)
        logger.info(f"Head TF available")

        while not self._get_tf():
            time.sleep(0.1)
        logger.info("Dual arm TF available, initialize finished.")
        self._resetting = False
        logger.info(f"Robot state: {self._sync_state.value}")
        if self._debug:
            logger.debug(f"Intialization pose, left_arm: {self._l_arm}, right_arm: {self._r_arm}")

    def run(self):
        logger.info('Ros2Node run started.')
        self._initialize()

        for event in self._dora_node:
            if event is None:
                logger.error('Event is None, break current loop.')
                break

            event_type = event["type"]
            if event_type == EventType.INPUT.value:
                event_id = event["id"]
                metadata = event["metadata"]
                event_value = event["value"]
                self._handle_input_event(event_id, metadata, event_value)

        # Shutdown
        self._executor.shutdown()
        self._ros2_node.destroy_node()
        logger.info('Ros2Node run finished.')


def main():
    rclpy.init()

    ros2_node = Ros2Node(name='dora_teleop_node')
    ros2_node.run()


if __name__ == "__main__":
    main()