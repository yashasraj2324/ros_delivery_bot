"""ROS 2 Jazzy Mode 2 Autonomous Delivery & 2-Tier Avoidance Node."""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from sensor_msgs.msg import Range
from std_msgs.msg import String

from rover_interfaces.msg import ArucoPoseArray
from rover_interfaces.srv import StartDelivery
from rover_navigation.planner_core import DeliveryNavigator


class PlannerNavNode(Node):
    def __init__(self) -> None:
        super().__init__('planner_nav_node')
        self.declare_parameter('maps_root', '~/robot_data/maps')
        self.declare_parameter('map_name', 'office_corridor')
        self.declare_parameter('cruise_speed_mps', 0.45)

        self.maps_root = Path(self.get_parameter('maps_root').get_parameter_value().string_value).expanduser()
        self.map_name = self.get_parameter('map_name').get_parameter_value().string_value
        cruise = self.get_parameter('cruise_speed_mps').get_parameter_value().double_value

        self.nav = DeliveryNavigator(cruise_speed_mps=cruise)
        self._load_map_graph(self.map_name)

        self.pose = (0.0, 0.0, 0.0)
        self.dist_travelled_m = 0.0
        self.last_xy: tuple[float, float] | None = None
        self.us = [3.5, 1.0, 1.0]
        self.last_aruco_id = -1
        self.markers: dict[int, dict] = {}
        self.tinyml_v_scale = 1.0
        self.last_filtered_us_t = [0.0, 0.0, 0.0]

        self.pub_cmd = self.create_publisher(Twist, '/cmd_vel', 10)
        self.pub_status = self.create_publisher(String, '/delivery/status', 10)

        self.create_subscription(Odometry, '/odom/fused', self._on_odom, 10)
        self.create_subscription(Range, '/range/front/filtered', lambda m: self._on_us_filtered(0, m), qos_profile_sensor_data)
        self.create_subscription(Range, '/range/left/filtered', lambda m: self._on_us_filtered(1, m), qos_profile_sensor_data)
        self.create_subscription(Range, '/range/right/filtered', lambda m: self._on_us_filtered(2, m), qos_profile_sensor_data)
        self.create_subscription(Range, '/range/front', lambda m: self._on_us_raw(0, m), qos_profile_sensor_data)
        self.create_subscription(Range, '/range/left', lambda m: self._on_us_raw(1, m), qos_profile_sensor_data)
        self.create_subscription(Range, '/range/right', lambda m: self._on_us_raw(2, m), qos_profile_sensor_data)
        self.create_subscription(ArucoPoseArray, '/aruco/detections', self._on_aruco, 10)
        self.create_subscription(String, '/tinyml/state', self._on_tinyml, 10)

        self.create_service(StartDelivery, '/navigation/start_delivery', self._srv_start)
        self.create_timer(0.05, self._tick)  # 20 Hz /cmd_vel loop
        self.get_logger().info('planner_nav_node ready')

    def _load_map_graph(self, map_name: str) -> bool:
        mdir = self.maps_root / map_name
        gfile = mdir / 'graph.json'
        if not gfile.exists():
            return False
        g = json.loads(gfile.read_text(encoding='utf-8'))
        self.nav.load_graph(g.get('nodes', []), g.get('edges', []))
        mfile = mdir / 'markers.json'
        if mfile.exists():
            self.markers = {int(k): v for k, v in json.loads(mfile.read_text(encoding='utf-8')).items()}
        return True

    def _on_us(self, idx: int, msg: Range) -> None:
        r = float(msg.range)
        self.us[idx] = 3.5 if not math.isfinite(r) or r < 0 else r

    def _on_us_filtered(self, idx: int, msg: Range) -> None:
        self.last_filtered_us_t[idx] = time.monotonic()
        self._on_us(idx, msg)

    def _on_us_raw(self, idx: int, msg: Range) -> None:
        if (time.monotonic() - self.last_filtered_us_t[idx]) > 0.5:
            self._on_us(idx, msg)

    def _on_tinyml(self, msg: String) -> None:
        try:
            self.tinyml_v_scale = float(json.loads(msg.data).get('ekf_v_scale', 1.0))
        except (json.JSONDecodeError, TypeError, ValueError):
            pass

    def _on_aruco(self, msg: ArucoPoseArray) -> None:
        if msg.detections:
            self.last_aruco_id = int(msg.detections[0].id)

    def _on_odom(self, msg: Odometry) -> None:
        q = msg.pose.pose.orientation
        yaw = math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))
        x, y = msg.pose.pose.position.x, msg.pose.pose.position.y
        self.pose = (x, y, yaw)
        if self.last_xy is not None and self.tinyml_v_scale > 0.0:
            self.dist_travelled_m += math.hypot(x - self.last_xy[0], y - self.last_xy[1])
        self.last_xy = (x, y)

    def _srv_start(self, req: StartDelivery.Request, resp: StartDelivery.Response) -> StartDelivery.Response:
        if req.map_name:
            self.map_name = req.map_name
            self._load_map_graph(self.map_name)
        ok = self.nav.start_goal(self.pose[0], self.pose[1], req.destination_id, req.delivery_id)
        resp.accepted = ok
        resp.route_summary = ' -> '.join(self.nav.node_path)
        resp.estimated_distance_m = self.nav.dist_remaining_m
        resp.estimated_eta_s = self.nav.eta_s
        resp.message = 'Started delivery' if ok else 'Destination unreachable or unknown'
        return resp

    def _tick(self) -> None:
        v, w = self.nav.step(
            pose=self.pose,
            us_front=self.us[0],
            us_left=self.us[1],
            us_right=self.us[2],
            dt_s=0.05,
        )
        tw = Twist()
        tw.linear.x = float(v)
        tw.angular.z = float(w)
        self.pub_cmd.publish(tw)

        status = {
            'mode': self.nav.mode,
            'phase': self.nav.phase,
            'goal_id': self.nav.goal_id,
            'command_id': self.nav.active_command_id,
            'dist_travelled_m': round(self.dist_travelled_m, 3),
            'dist_remaining_m': round(self.nav.dist_remaining_m, 3),
            'eta_s': round(self.nav.eta_s, 1),
            'rerouted': self.nav.rerouted,
            'bypass_count': self.nav.bypass_count,
            'aruco_id': self.last_aruco_id,
            'marker_check': self.nav.marker_check,
        }
        st_msg = String()
        st_msg.data = json.dumps(status, separators=(',', ':'))
        self.pub_status.publish(st_msg)


def main(args=None) -> None:
    rclpy.init(args=args)
    node = PlannerNavNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
