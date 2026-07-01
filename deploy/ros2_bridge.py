"""
ROS2 deployment bridge.

Wraps a trained/configured policy into a ROS2 node so the same policy
code that runs in simulation can drive a real robot.

Subscribes:
  /camera/image_raw        (sensor_msgs/Image)
  /nav_goal                (std_msgs/String)  — e.g. "find the chair"

Publishes:
  /cmd_vel                 (geometry_msgs/Twist)
  /vla/action              (std_msgs/String)  — debug: last VLM action

Run:
  ros2 run vla_nav ros2_bridge
  OR:
  python deploy/ros2_bridge.py --model /path/to/Qwen2.5-VL-7B-Instruct --goal "find the chair"

Safety:
  - Hard velocity limits (0.25 m/s forward, 0.5 rad/s turn)
  - Watchdog: if VLM doesn't respond within 3s, stop robot
  - Emergency stop on Ctrl-C

NOTE: Install ROS2 Humble/Iron before using this module.
  sudo apt install ros-humble-desktop
  pip install rclpy (or use the ROS2 Python bindings)
"""

from __future__ import annotations
import argparse
import logging
import threading
import time
import numpy as np
from typing import Optional

logger = logging.getLogger(__name__)

# These imports are only available when ROS2 is installed.
try:
    import rclpy
    from rclpy.node import Node
    from sensor_msgs.msg import Image
    from geometry_msgs.msg import Twist
    from std_msgs.msg import String
    from cv_bridge import CvBridge
    _ROS2_AVAILABLE = True
except ImportError:
    _ROS2_AVAILABLE = False
    logger.warning("rclpy not found — ROS2 bridge unavailable. Install ROS2 first.")


# Velocity limits (real robot safety)
_MAX_LINEAR = 0.25   # m/s
_MAX_ANGULAR = 0.5   # rad/s
_WATCHDOG_TIMEOUT = 3.0  # seconds before emergency stop

# NavAction → Twist mapping
def _action_to_twist(action_name: str) -> "Twist":
    twist = Twist()
    if action_name == "FORWARD":
        twist.linear.x = _MAX_LINEAR
    elif action_name == "TURN_LEFT":
        twist.angular.z = _MAX_ANGULAR
    elif action_name == "TURN_RIGHT":
        twist.angular.z = -_MAX_ANGULAR
    # STOP: all zeros (default)
    return twist


class VLANavigationNode(Node):
    """
    ROS2 node that runs the VLM navigation policy on real robot camera input.

    Design:
      - ROS2 callback thread receives camera images, stores latest frame.
      - Policy thread runs VLM inference at ~1Hz, writes latest action.
      - Control loop thread publishes cmd_vel at 10Hz based on latest action.
      - Watchdog detects VLM stall and issues emergency stop.
    """

    def __init__(self, model_path: str, goal_text: str, prompt_style: str = "cot"):
        if not _ROS2_AVAILABLE:
            raise RuntimeError("ROS2 not installed. See deploy/ros2_bridge.py for instructions.")

        super().__init__("vla_navigation")
        self._bridge = CvBridge()
        self._goal_text = goal_text
        self._latest_rgb: Optional[np.ndarray] = None
        self._latest_action: str = "STOP"
        self._last_vlm_time: float = time.time()
        self._lock = threading.Lock()

        # Subscribers
        self.create_subscription(Image, "/camera/image_raw", self._image_cb, 10)
        self.create_subscription(String, "/nav_goal", self._goal_cb, 1)

        # Publishers
        self._cmd_pub = self.create_publisher(Twist, "/cmd_vel", 10)
        self._action_pub = self.create_publisher(String, "/vla/action", 10)

        # Control loop at 10Hz
        self.create_timer(0.1, self._control_loop)

        # Watchdog at 1Hz
        self.create_timer(1.0, self._watchdog)

        # Load policy in a background thread to avoid blocking ROS2 spin
        self._policy = None
        self._policy_ready = False
        threading.Thread(target=self._load_policy, args=(model_path, prompt_style), daemon=True).start()

        self.get_logger().info("VLA navigation node started. Goal: %s", goal_text)
        self.get_logger().info("Waiting for policy to load ...")

    # ------------------------------------------------------------------
    def _load_policy(self, model_path: str, prompt_style: str):
        import sys, os
        sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        from vla_nav.policies.vlm_policy import VLMPolicy
        self._policy = VLMPolicy(
            model_path=model_path,
            prompt_style=prompt_style,
            device="cuda:0",
        )
        self._policy_ready = True
        self.get_logger().info("Policy loaded. Navigation active.")

        # Start VLM inference thread
        threading.Thread(target=self._inference_loop, daemon=True).start()

    def _image_cb(self, msg: "Image"):
        rgb = self._bridge.imgmsg_to_cv2(msg, desired_encoding="rgb8")
        with self._lock:
            self._latest_rgb = rgb

    def _goal_cb(self, msg: "String"):
        self._goal_text = msg.data
        self.get_logger().info("New goal: %s", msg.data)
        if self._policy:
            self._policy.reset()

    # ------------------------------------------------------------------
    def _inference_loop(self):
        """VLM runs at ~1Hz. Writes latest action to shared state."""
        from vla_nav.envs.base_env import Observation, NavAction
        step = 0
        while True:
            time.sleep(0.8)  # ~1 Hz
            with self._lock:
                rgb = self._latest_rgb
            if rgb is None or not self._policy_ready:
                continue
            obs = Observation(rgb=rgb, goal_text=self._goal_text, step=step)
            try:
                action = self._policy.act(obs)
                with self._lock:
                    self._latest_action = action.to_text()
                    self._last_vlm_time = time.time()
                step += 1
            except Exception as e:
                self.get_logger().error("VLM inference error: %s", e)

    def _control_loop(self):
        """Publishes cmd_vel at 10Hz from the latest VLM action."""
        with self._lock:
            action_name = self._latest_action
        twist = _action_to_twist(action_name)
        self._cmd_pub.publish(twist)
        msg = String()
        msg.data = action_name
        self._action_pub.publish(msg)

    def _watchdog(self):
        """Emergency stop if VLM hasn't responded in WATCHDOG_TIMEOUT seconds."""
        elapsed = time.time() - self._last_vlm_time
        if elapsed > _WATCHDOG_TIMEOUT and self._policy_ready:
            self.get_logger().warn("VLM watchdog: no response for %.1fs — stopping robot", elapsed)
            with self._lock:
                self._latest_action = "STOP"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="/home/liuzonghao/pretrained_models/Qwen2.5-VL-7B-Instruct")
    parser.add_argument("--goal", default="find the chair")
    parser.add_argument("--prompt_style", default="cot", choices=["cot", "concise", "visual"])
    args = parser.parse_args()

    if not _ROS2_AVAILABLE:
        print("ERROR: ROS2 not installed. See deploy/ros2_bridge.py for instructions.")
        return

    rclpy.init()
    node = VLANavigationNode(
        model_path=args.model,
        goal_text=args.goal,
        prompt_style=args.prompt_style,
    )
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        # Emergency stop before shutdown
        node._cmd_pub.publish(Twist())
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
