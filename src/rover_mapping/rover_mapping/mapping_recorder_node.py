"""ROS 2 Jazzy Mode 1 Dynamic Multi-Route Mapping & ArUco Sheet Service Node."""
from __future__ import annotations

import math
from pathlib import Path

import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from nav_msgs.msg import OccupancyGrid, Odometry
from sensor_msgs.msg import Range

from rover_interfaces.msg import ArucoPoseArray, RouteGraphState
from rover_interfaces.srv import MergeMap, RecordDestination
from rover_mapping.map_store import DynamicMapManager
from rover_vision.marker_sheet_generator import generate_marker_sheet


class MappingRecorderNode(Node):
    def __init__(self) -> None:
        super().__init__('mapping_recorder_node')
        self.declare_parameter('maps_root', '~/robot_data/maps')
        self.declare_parameter('map_name', 'office_corridor')
        self.declare_parameter('auto_start', False)

        maps_root = self.get_parameter('maps_root').get_parameter_value().string_value
        map_name = self.get_parameter('map_name').get_parameter_value().string_value
        auto_start = self.get_parameter('auto_start').get_parameter_value().bool_value

        self.mgr = DynamicMapManager(maps_root=maps_root)
        self.mgr.load_map(map_name)
        if auto_start:
            self.mgr.start_recording(map_name)

        self.latest_pose = (0.0, 0.0, 0.0)
        self.latest_us = [math.inf, math.inf, math.inf]

        self.pub_grid = self.create_publisher(OccupancyGrid, '/map/grid', 1)
        self.pub_state = self.create_publisher(RouteGraphState, '/mapping/state', 10)

        self.create_subscription(Odometry, '/odom/fused', self._on_odom, 10)
        self.create_subscription(ArucoPoseArray, '/aruco/detections', self._on_aruco, 10)
        self.create_subscription(Range, '/range/front/filtered', lambda m: self._on_range(0, m), qos_profile_sensor_data)
        self.create_subscription(Range, '/range/left/filtered', lambda m: self._on_range(1, m), qos_profile_sensor_data)
        self.create_subscription(Range, '/range/right/filtered', lambda m: self._on_range(2, m), qos_profile_sensor_data)

        self.create_service(RecordDestination, '/mapping/record_destination', self._srv_record_dest)
        self.create_service(MergeMap, '/mapping/merge_map', self._srv_merge_map)

        self.create_timer(0.5, self._publish_grid_and_state)
        self.get_logger().info(f'mapping_recorder_node ready (map={map_name}, recording={self.mgr.recording})')

    def _on_range(self, idx: int, msg: Range) -> None:
        self.latest_us[idx] = float(msg.range)

    def _on_odom(self, msg: Odometry) -> None:
        q = msg.pose.pose.orientation
        yaw = math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))
        self.latest_pose = (msg.pose.pose.position.x, msg.pose.pose.position.y, yaw)
        if self.mgr.recording:
            self.mgr.record_sample(self.latest_pose, self.latest_us[0], self.latest_us[1], self.latest_us[2])

    def _on_aruco(self, msg: ArucoPoseArray) -> None:
        if not self.mgr.recording:
            return
        for det in msg.detections:
            self.mgr.try_anchor_to_known_marker(
                marker_id=det.id,
                rel_x_base=det.x,
                rel_y_base=det.y,
                rel_yaw_base=det.yaw_rad,
                local_pose=self.latest_pose,
            )

    def _srv_record_dest(self, req: RecordDestination.Request, resp: RecordDestination.Response) -> RecordDestination.Response:
        if req.map_name and req.map_name != self.mgr.map_name:
            self.mgr.load_map(req.map_name)
        size_m = req.marker_size_m if req.marker_size_m > 0.03 else 0.12
        mid, nid = self.mgr.add_destination(
            name=req.name,
            kind=req.kind or 'destination',
            pose=self.latest_pose,
            marker_size_m=size_m,
            is_home=req.is_home,
        )
        sheets_dir = self.mgr.map_dir() / 'sheets'
        png_p, pdf_p = generate_marker_sheet(
            marker_id=mid,
            name=req.name,
            kind=req.kind or 'destination',
            marker_size_cm=size_m * 100.0,
            out_dir=sheets_dir,
        )
        self.mgr.save_map()
        resp.success = True
        resp.marker_id = mid
        resp.node_id = nid
        resp.sheet_png_path = str(png_p)
        resp.sheet_pdf_path = str(pdf_p)
        resp.message = f'Recorded {req.name} as {nid} with ArUco ID {mid}'
        return resp

    def _srv_merge_map(self, req: MergeMap.Request, resp: MergeMap.Response) -> MergeMap.Response:
        action = req.action
        mname = req.map_name or self.mgr.map_name
        if action == 'start_recording':
            self.mgr.start_recording(mname)
            resp.success = True
            resp.message = f'Recording started on {mname}'
        elif action == 'save_map':
            mdir = self.mgr.save_map(mname)
            resp.success = True
            resp.message = f'Saved map bundle to {mdir}'
        elif action == 'cancel_recording':
            self.mgr.recording = False
            resp.success = True
            resp.message = 'Recording cancelled'
        elif action == 'load_map':
            ok = self.mgr.load_map(mname)
            resp.success = ok
            resp.message = f'Loaded {mname}' if ok else f'Map {mname} not found'
        else:
            resp.success = False
            resp.message = f'Unknown action {action}'
        resp.total_nodes = len(self.mgr.nodes)
        resp.total_edges = len(self.mgr.edges)
        return resp

    def _publish_grid_and_state(self) -> None:
        now = self.get_clock().now().to_msg()
        grid = OccupancyGrid()
        grid.header.stamp = now
        grid.header.frame_id = 'map'
        grid.info.resolution = self.mgr.resolution_m
        grid.info.width = self.mgr.cells
        grid.info.height = self.mgr.cells
        grid.info.origin.position.x = self.mgr.origin_x
        grid.info.origin.position.y = self.mgr.origin_y
        grid.data = self.mgr.grid.flatten().tolist()
        self.pub_grid.publish(grid)

        st = RouteGraphState()
        st.header.stamp = now
        st.map_name = self.mgr.map_name
        st.node_count = len(self.mgr.nodes)
        st.edge_count = len(self.mgr.edges)
        st.destination_count = len(self.mgr.destinations)
        st.marker_count = len(self.mgr.markers)
        st.recording_active = self.mgr.recording
        st.last_merged_aruco_id = self.mgr.last_merged_aruco_id
        self.pub_state.publish(st)


def main(args=None) -> None:
    rclpy.init(args=args)
    node = MappingRecorderNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
