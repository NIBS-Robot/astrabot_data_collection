# dora_action

Dora's version of ROS2 action. The node here is responsible for routing and forwarding the request. Please look at /home/cc/codes/code/projects/robot_runtime/src/robot_runtime/dora/runtime.py for the python side implementation. The task of this rust node is to receive event from dora, process and forward as needed, and does proper error handling. Please look at /home/cc/codes/code/projects/robot_runtime/src/robotd/src/robotd.rs to see how the dora rust api can be used.

Node definition:
+ inputs: "_action.<node_id>" - action message input port connected from <node_id>/_aciton_out
+ outputs: "_aciton.<node_id>" - action output port that should be connected to <node_id>/_action_in

Feel free to ask any question during your implementation.
