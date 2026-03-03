import rclpy
from rclpy.node import Node
import dora
from std_msgs.msg import Bool, Float64MultiArray


class DoraToROS2Response:
    """接收 Dora 输入事件并发布 ROS2 topic"""

    def __init__(self):
        rclpy.init()
        self.ros2_node = Node("dora_to_ros2_response")
        self.dora_node = dora.Node()

        # 发布 /task_finished
        self.task_finished_publisher = self.ros2_node.create_publisher(
            Bool, "/task_finished", 10
        )
        # 发布 /astrabot_neck_forward_controller/commands
        self.neck_cmd_publisher = self.ros2_node.create_publisher(
            Float64MultiArray, "/astrabot_neck_forward_controller/commands", 10
        )

        self._running = True

        self.ros2_node.get_logger().info(
            "Dora to ROS2 response 已启动\n  ROS2 Topic (发布): /task_finished"
        )

    def _handle_event(self, event):
        if event.get("type") != "INPUT":
            return True

        event_id = event.get("id")
        if event_id == "done":
            try:
                msg = Bool()
                msg.data = True
                self.task_finished_publisher.publish(msg)
                self.ros2_node.get_logger().info("已发布 task_finished: True")
            except Exception as e:
                self.ros2_node.get_logger().error(f"发布 task_finished 消息时出错: {e}")
        elif event_id == "head_up":
            try:
                msg = Float64MultiArray()
                msg.data = [0.4, 0.0]
                self.neck_cmd_publisher.publish(msg)
                self.ros2_node.get_logger().info("已发布 head_up 指令: [0.4, 0.0]")
            except Exception as e:
                self.ros2_node.get_logger().error(f"发布 head_up 指令时出错: {e}")
        elif event_id == "head_down":
            try:
                msg = Float64MultiArray()
                msg.data = [0.6, 0.0]
                self.neck_cmd_publisher.publish(msg)
                self.ros2_node.get_logger().info("已发布 head_down 指令: [0.6, 0.0]")
            except Exception as e:
                self.ros2_node.get_logger().error(f"发布 head_down 指令时出错: {e}")
        elif event_id == "stop":
            self._running = False
            return False
        return True

    def run(self):
        try:
            for event in self.dora_node:
                if not self._handle_event(event):
                    break
        except KeyboardInterrupt:
            pass
        finally:
            self._running = False
            self.ros2_node.destroy_node()
            rclpy.shutdown()


def main():
    node = DoraToROS2Response()
    node.run()


if __name__ == "__main__":
    main()

