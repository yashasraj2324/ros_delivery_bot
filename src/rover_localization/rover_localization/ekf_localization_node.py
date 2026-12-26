"""ROS 2 Jazzy 50 Hz Fault-Tolerant EKF Localization Node."""
from __future__ import annotations

import json
import math
from pathlib import Path

import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from geometry_msgs.msg import PoseWithCovarianceStamped, Twist
from nav_msgs.msg import Odometry
from sensor_msgs.msg import Imu
from std_msgs.msg import Int16MultiArray, Int32MultiArray, String

from rover_interfaces.msg import ArucoPoseArray
from rover_localization.ekf_core import FaultTolerantEKF


class EkfLocalizationNode(Node):
    def __init__(self) -> None:
        super().__init__('ekf_localization_node')
        self.declare_parameter('meters_per_tick', 0.005105)
        self.declare_parameter('dropout_streak_cycles', 8)
        self.declare_parameter('markers_json', '')
        self.declare_parameter('odom_mode', 'encoders')  # 'encoders' | 'hybrid' (cmd_vel + IMU + PWM gate)
        self.declare_parameter('cmd_vel_linear_scale', 1.0)

        mpt = self.get_parameter('meters_per_tick').get_parameter_value().double_value
        streak = self.get_parameter('dropout_streak_cycles').get_parameter_value().integer_value
        self.markers_json_path = self.get_parameter('markers_json').get_parameter_value().string_value
        self.odom_mode = self.get_parameter('odom_mode').get_parameter_value().string_value
        self.cmd_vel_scale = self.get_parameter('cmd_vel_linear_scale').get_parameter_value().double_value
        self.mpt = mpt

        self.ekf = FaultTolerantEKF(meters_per_tick=mpt, dropout_streak_cycles=streak)
        self.markers: dict[int, tuple[float, float, float]] = {}
        self._load_markers()

        self.latest_ticks = [0, 0, 0, 0]
        self.latest_pwm = [0.0, 0.0]
        self.latest_cmd_v = 0.0
        self.latest_cmd_t = 0.0
        self.hybrid_tick_acc = 0.0
        self.last_imu_t: float | None = None

        self.pub_odom = self.create_publisher(Odometry, '/odom/fused', 10)
        self.create_subscription(Imu, '/imu/data_raw', self._on_imu, qos_profile_sensor_data)
        self.create_subscription(Int32MultiArray, '/wheel_ticks', self._on_ticks, qos_profile_sensor_data)
        self.create_subscription(Int16MultiArray, '/motors/pwm_feedback', self._on_pwm, qos_profile_sensor_data)
        self.create_subscription(Twist, '/cmd_vel', self._on_cmd_vel, 10)
        self.create_subscription(String, '/tinyml/state', self._on_tinyml, 10)
        self.create_subscription(ArucoPoseArray, '/aruco/detections', self._on_aruco, 10)
        self.create_subscription(PoseWithCovarianceStamped, '/initialpose', self._on_reset_pose, 10)
        self.get_logger().info(f'ekf_localization_node ready (/odom/fused, odom_mode={self.odom_mode})')

    def _load_markers(self) -> None:
        if not self.markers_json_path:
            return
        p = Path(self.markers_json_path).expanduser()
        if p.exists():
            raw = json.loads(p.read_text(encoding='utf-8'))
            self.markers = {
                int(k): (float(v['x']), float(v['y']), float(v['yaw']))
                for k, v in raw.items()
            }

    def _on_ticks(self, msg: Int32MultiArray) -> None:
        if len(msg.data) >= 4:
            self.latest_ticks = [int(msg.data[i]) for i in range(4)]

    def _on_pwm(self, msg: Int16MultiArray) -> None:
        if len(msg.data) >= 2:
            self.latest_pwm = [float(msg.data[0]) / 1000.0, float(msg.data[1]) / 1000.0]

    def _on_cmd_vel(self, msg: Twist) -> None:
        self.latest_cmd_v = float(msg.linear.x)
        self.latest_cmd_t = self.get_clock().now().nanoseconds * 1e-9

    def _on_tinyml(self, msg: String) -> None:
        try:
            self.ekf.update_tinyml_health(json.loads(msg.data))
        except (json.JSONDecodeError, TypeError, ValueError):
            pass

    def _on_reset_pose(self, msg: PoseWithCovarianceStamped) -> None:
        q = msg.pose.pose.orientation
        yaw = math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))
        self.ekf.set_pose(msg.pose.pose.position.x, msg.pose.pose.position.y, yaw)

    def _on_aruco(self, msg: ArucoPoseArray) -> None:
        self._load_markers()
        for det in msg.detections:
            if det.id in self.markers:
                self.ekf.update_aruco(
                    marker_id=det.id,
                    marker_map_pose=self.markers[det.id],
                    rel_x_base=det.x,
                    rel_y_base=det.y,
                    rel_yaw_base=det.yaw_rad,
                    confidence=det.confidence,
                )

    def _on_imu(self, msg: Imu) -> None:
        now = self.get_clock().now().nanoseconds * 1e-9
        if self.last_imu_t is None:
            self.last_imu_t = now
            return
        dt = max(1e-4, min(0.2, now - self.last_imu_t))
        self.last_imu_t = now

        ticks_for_ekf = self.latest_ticks
        if self.odom_mode == 'hybrid':
            motors_active = abs(self.latest_pwm[0]) > 0.05 or abs(self.latest_pwm[1]) > 0.05
            same_dir = (self.latest_pwm[0] * self.latest_pwm[1]) > 0.0
            cmd_fresh = (now - self.latest_cmd_t) <= 0.6
            if motors_active and same_dir and cmd_fresh and abs(self.latest_cmd_v) >= 0.10 and self.mpt > 0.0:
                self.hybrid_tick_acc += (self.latest_cmd_v * self.cmd_vel_scale * dt) / self.mpt
            t_int = int(round(self.hybrid_tick_acc))
            ticks_for_ekf = [t_int, t_int, t_int, t_int]

        x, y, th = self.ekf.predict(
            ticks=ticks_for_ekf,
            gz_rad_s=float(msg.angular_velocity.z),
            dt_s=dt,
            pwm_l=self.latest_pwm[0],
            pwm_r=self.latest_pwm[1],
        )
        odom = Odometry()
        odom.header.stamp = msg.header.stamp
        odom.header.frame_id = 'map'
        odom.child_frame_id = 'base_link'
        odom.pose.pose.position.x = x
        odom.pose.pose.position.y = y
        odom.pose.pose.orientation.z = math.sin(th / 2.0)
        odom.pose.pose.orientation.w = math.cos(th / 2.0)
        odom.twist.twist.linear.x = self.ekf.vx
        odom.twist.twist.angular.z = self.ekf.omega
        self.pub_odom.publish(odom)


def main(args=None) -> None:
    rclpy.init(args=args)
    node = EkfLocalizationNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
