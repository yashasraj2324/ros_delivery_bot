"""ROS 2 Jazzy <-> FastAPI /ws/robot v1 WebSocket Bridge Node."""
from __future__ import annotations

import asyncio
import json
import math
import os
import threading

import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from sensor_msgs.msg import Range
from std_msgs.msg import Bool, String
from rover_interfaces.srv import RecordDestination, SetMode, StartDelivery
import websockets

from rover_gateway_bridge.gateway_protocol import (
    build_command_report,
    build_heartbeat_envelope,
    build_hello_envelope,
    build_telemetry_envelope,
    validate_inbound_command,
)


class WsGatewayBridgeNode(Node):
    def __init__(self) -> None:
        super().__init__('ws_gateway_bridge_node')
        self.declare_parameter('backend_ws_url', 'ws://127.0.0.1:8000/ws/robot')
        self.declare_parameter('robot_id', os.environ.get('ROVER_ROBOT_ID', 'rover-01'))
        self.declare_parameter('robot_api_key', os.environ.get('ROVER_API_KEY', ''))

        env_ws = os.environ.get('ROVER_BACKEND_WS_URL', '').strip()
        self.ws_url = env_ws or self.get_parameter('backend_ws_url').get_parameter_value().string_value
        self.robot_id = self.get_parameter('robot_id').get_parameter_value().string_value
        self.api_key = self.get_parameter('robot_api_key').get_parameter_value().string_value

        self.pose = (0.0, 0.0, 0.0)
        self.us = [3.5, 1.0, 1.0]
        self.tinyml_diag: dict = {}
        self.nav_diag: dict = {}
        self.estop_active = False
        self.mode = 'STOPPED'

        self.pub_estop = self.create_publisher(Bool, '/robot/estop', 10)
        self.pub_cmd_vel = self.create_publisher(Twist, '/cmd_vel', 10)
        self.cli_set_mode = self.create_client(SetMode, '/rover/set_mode')
        self.cli_record_dest = self.create_client(RecordDestination, '/rover/record_destination')
        self.cli_start_deliv = self.create_client(StartDelivery, '/rover/start_delivery')

        self.create_subscription(Odometry, '/odom/fused', self._on_odom, 10)
        self.create_subscription(Range, '/range/front/filtered', lambda m: self._on_us(0, m), qos_profile_sensor_data)
        self.create_subscription(Range, '/range/left/filtered', lambda m: self._on_us(1, m), qos_profile_sensor_data)
        self.create_subscription(Range, '/range/right/filtered', lambda m: self._on_us(2, m), qos_profile_sensor_data)
        self.create_subscription(String, '/tinyml/diagnostics', self._on_tinyml, 10)
        self.create_subscription(String, '/delivery/status', self._on_nav, 10)

        self._stop = threading.Event()
        self._ws_thread = threading.Thread(target=self._run_loop, daemon=True)
        self._ws_thread.start()
        self.get_logger().info(f'ws_gateway_bridge_node targeting {self.ws_url} as {self.robot_id}')

    def _on_odom(self, msg: Odometry) -> None:
        q = msg.pose.pose.orientation
        yaw = math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))
        self.pose = (msg.pose.pose.position.x, msg.pose.pose.position.y, yaw)

    def _on_us(self, idx: int, msg: Range) -> None:
        r = float(msg.range)
        self.us[idx] = 3.5 if not math.isfinite(r) or r < 0 else r

    def _on_tinyml(self, msg: String) -> None:
        try:
            self.tinyml_diag = json.loads(msg.data)
        except json.JSONDecodeError:
            pass

    def _on_nav(self, msg: String) -> None:
        try:
            self.nav_diag = json.loads(msg.data)
            self.mode = self.nav_diag.get('mode', self.mode)
        except json.JSONDecodeError:
            pass

    def _run_loop(self) -> None:
        asyncio.run(self._ws_main())

    async def _ws_main(self) -> None:
        headers = {'X-Robot-ID': self.robot_id, 'X-Robot-API-Key': self.api_key}
        while not self._stop.is_set():
            if not self.api_key:
                await asyncio.sleep(2.0)
                continue
            try:
                async with websockets.connect(self.ws_url, additional_headers=headers, ping_interval=None) as ws:
                    await ws.send(json.dumps(build_hello_envelope(self.robot_id)))
                    _ = await ws.recv()  # hello_ack
                    tx_task = asyncio.create_task(self._tx_loop(ws))
                    rx_task = asyncio.create_task(self._rx_loop(ws))
                    await asyncio.gather(tx_task, rx_task)
            except Exception as exc:
                self.get_logger().warning(f'WS reconnect in 2s: {exc}')
                await asyncio.sleep(2.0)

    async def _tx_loop(self, ws) -> None:
        tick = 0
        while not self._stop.is_set():
            safe_state = 'EMERGENCY_STOP' if self.estop_active else ('REPLAN' if self.nav_diag.get('rerouted') else 'SAFE')
            env = build_telemetry_envelope(
                robot_id=self.robot_id,
                mode=self.mode,
                controller_connected=True,
                safety_state=safe_state,
                localization_status='TRACKING',
                pose=self.pose,
                ultrasonic_m=self.us,
                tinyml_diag=self.tinyml_diag,
                nav_diag=self.nav_diag,
            )
            await ws.send(json.dumps(env, separators=(',', ':')))
            if tick % 2 == 0:
                await ws.send(json.dumps(build_heartbeat_envelope(self.robot_id), separators=(',', ':')))
            tick += 1
            await asyncio.sleep(0.5)

    async def _rx_loop(self, ws) -> None:
        async for raw in ws:
            try:
                cmd = json.loads(raw)
            except json.JSONDecodeError:
                continue
            if cmd.get('type') not in ('command', None) or 'command_id' not in cmd:
                continue
            cid = cmd['command_id']
            ok, reason = validate_inbound_command(cmd, estop_active=self.estop_active)
            if not ok:
                await ws.send(json.dumps(build_command_report(
                    robot_id=self.robot_id, msg_type='command_result', command_id=cid, status='FAILED', detail=reason
                )))
                continue
            await ws.send(json.dumps(build_command_report(
                robot_id=self.robot_id, msg_type='command_ack', command_id=cid, status='ACTIVE'
            )))
            kind = cmd.get('kind')
            payload = cmd.get('payload') or {}
            if kind == 'stop':
                self.estop_active = True
                self.pub_estop.publish(Bool(data=True))
                self.pub_cmd_vel.publish(Twist())
            elif kind == 'reset_estop':
                self.estop_active = False
                self.pub_estop.publish(Bool(data=False))
            elif kind in ('teleop', 'cmd_vel'):
                tw = Twist()
                tw.linear.x = float(payload.get('linear_x', payload.get('v', 0.0)))
                tw.angular.z = float(payload.get('angular_z', payload.get('w', 0.0)))
                self.pub_cmd_vel.publish(tw)
            elif kind == 'set_mode' and self.cli_set_mode.service_is_ready():
                req = SetMode.Request()
                req.mode = str(payload.get('mode', 'MANUAL'))
                self.mode = req.mode
                self.cli_set_mode.call_async(req)
            elif kind == 'record_destination' and self.cli_record_dest.service_is_ready():
                req = RecordDestination.Request()
                req.name = str(payload.get('name', 'Destination'))
                req.kind = str(payload.get('kind', 'destination'))
                req.map_name = str(payload.get('map_name', 'office_corridor'))
                req.marker_size_m = float(payload.get('marker_size_m', 0.12))
                req.is_home = bool(payload.get('is_home', False))
                self.cli_record_dest.call_async(req)
            elif kind in ('start_delivery', 'navigate') and self.cli_start_deliv.service_is_ready():
                req = StartDelivery.Request()
                req.map_name = str(payload.get('map_name', 'office_corridor'))
                req.destination_id = str(payload.get('destination_id', ''))
                req.delivery_id = str(payload.get('delivery_id', cid))
                self.mode = 'AUTONOMOUS'
                self.cli_start_deliv.call_async(req)

    def destroy_node(self) -> bool:
        self._stop.set()
        return super().destroy_node()


def main(args=None) -> None:
    rclpy.init(args=args)
    node = WsGatewayBridgeNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
