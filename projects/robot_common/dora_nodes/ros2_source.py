import rclpy
from rclpy.node import Node
import dora
from std_msgs.msg import String
import json
import os
from typing import Dict, Any

class ROS2ToDoraBridge:
    """将指定的 ROS2 topic 桥接到 Dora 数据流的桥接器"""
    
    def __init__(self):
        # 初始化 ROS2 节点
        rclpy.init()
        self.ros2_node = Node("ros2_to_dora_bridge")
        
        # 初始化 Dora 节点
        self.dora_node = dora.Node()
        
        # 从环境变量获取配置
        self._load_config()
        
        # 设置 ROS2 订阅
        self._setup_subscriptions()
        
        self.ros2_node.get_logger().info(
            f'ROS2 to Dora bridge 已启动\n'
            f'  ROS2 Topic: {self.ros2_topic}\n'
            f'  Dora Output ID: {self.dora_output_id}'
        )

    def _load_config(self):
        """从环境变量加载配置参数"""
        # 默认值
        self.ros2_topic = 'task_instruction/skill_instruction'
        self.dora_output_id = 'task_instruction/skill_instruction'
        self.msg_type = 'std_msgs/String'
        
        # 尝试从环境变量获取配置
        if 'ROS2_TOPIC' in os.environ:
            self.ros2_topic = os.environ['ROS2_TOPIC']
        if 'DORA_OUTPUT_ID' in os.environ:
            self.dora_output_id = os.environ['DORA_OUTPUT_ID']
        if 'MSG_TYPE' in os.environ:
            self.msg_type = os.environ['MSG_TYPE']

    def _setup_subscriptions(self):
        """根据消息类型设置 ROS2 订阅"""
        # 当前仅处理 String 消息类型，实际应用中可根据 MSG_TYPE 扩展
        self.subscription = self.ros2_node.create_subscription(
            String,
            self.ros2_topic,
            self._ros2_callback,
            10
        )

    def _ros2_callback(self, msg: String):
        """ROS2 消息回调函数，将消息转发到 Dora"""
        try:
            # 将 ROS2 消息转换为适合 Dora 的格式
            if hasattr(msg, 'data'):
                # 对于 String 消息，直接使用 data 字段
                dora_data = msg.data.encode('utf-8')
            else:
                # 对于复杂消息类型，序列化为 JSON
                dora_data = json.dumps(self._msg_to_dict(msg)).encode('utf-8')
            
            # 通过 Dora 发送数据
            print(f'Sending data to Dora: {dora_data}')
            self.dora_node.send_output(self.dora_output_id, dora_data)
            
        except Exception as e:
            self.ros2_node.get_logger().error(f'转发消息时出错: {str(e)}')

    def _msg_to_dict(self, msg: Any) -> Dict[str, Any]:
        """将 ROS2 消息对象转换为字典"""
        if hasattr(msg, '__slots__'):
            result = {}
            for slot in msg.__slots__:
                value = getattr(msg, slot)
                if hasattr(value, '__slots__') or isinstance(value, list):
                    result[slot] = self._msg_to_dict(value)
                else:
                    result[slot] = value
            return result
        elif isinstance(msg, list):
            return [self._msg_to_dict(item) for item in msg]
        else:
            return msg

    def run(self):
        """运行桥接器主循环"""
        try:
            while rclpy.ok():
                rclpy.spin_once(self.ros2_node, timeout_sec=0.1)
        except KeyboardInterrupt:
            pass
        finally:
            self.ros2_node.destroy_node()
            rclpy.shutdown()

def main():
    bridge = ROS2ToDoraBridge()
    bridge.run()

if __name__ == '__main__':
    main()