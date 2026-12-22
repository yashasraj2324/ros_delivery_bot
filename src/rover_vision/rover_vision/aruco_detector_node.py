"""ROS 2 Jazzy ArUco detector node consuming IP Webcam loopback (+ optional ESP32-CAM)."""
from __future__ import annotations

import threading
import time

import cv2
import numpy as np
import rclpy
from rclpy.node import Node

from rover_interfaces.msg import ArucoPose, ArucoPoseArray
from rover_vision.aruco_core import default_camera_matrix, detect_aruco_poses


class _LatestFrameReader:
    """Background MJPEG reader keeping only the freshest frame to avoid PRoot lag."""

    def __init__(self, url: str) -> None:
        self.url = url
        self._lock = threading.Lock()
        self._frame: np.ndarray | None = None
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        cap = None
        while not self._stop.is_set():
            if cap is None or not cap.isOpened():
                cap = cv2.VideoCapture(self.url)
                if not cap.isOpened():
                    time.sleep(1.0)
                    continue
            ok, frame = cap.read()
            if not ok:
                cap.release()
                cap = None
                time.sleep(0.5)
                continue
            with self._lock:
                self._frame = frame
        if cap is not None:
            cap.release()

    def read_latest(self) -> np.ndarray | None:
        with self._lock:
            return None if self._frame is None else self._frame.copy()

    def stop(self) -> None:
        self._stop.set()


class ArucoDetectorNode(Node):
    def __init__(self) -> None:
        super().__init__('aruco_detector_node')
        self.declare_parameter('phone_cam_url', 'http://127.0.0.1:8080/video')
        self.declare_parameter('esp32_cam_url', '')
        self.declare_parameter('marker_size_m', 0.12)
        self.declare_parameter('rate_hz', 12.0)
        self.declare_parameter('max_reproj_err_px', 2.0)
        self.declare_parameter('max_bearing_deg', 55.0)
        self.declare_parameter('camera_fx', 0.0)
        self.declare_parameter('camera_fy', 0.0)
        self.declare_parameter('camera_cx', 320.0)
        self.declare_parameter('camera_cy', 240.0)

        phone_url = self.get_parameter('phone_cam_url').get_parameter_value().string_value
        esp_url = self.get_parameter('esp32_cam_url').get_parameter_value().string_value
        self.marker_size_m = self.get_parameter('marker_size_m').get_parameter_value().double_value
        self.max_reproj = self.get_parameter('max_reproj_err_px').get_parameter_value().double_value
        self.max_bearing = self.get_parameter('max_bearing_deg').get_parameter_value().double_value
        rate_hz = max(1.0, self.get_parameter('rate_hz').get_parameter_value().double_value)

        fx = self.get_parameter('camera_fx').get_parameter_value().double_value
        fy = self.get_parameter('camera_fy').get_parameter_value().double_value
        cx = self.get_parameter('camera_cx').get_parameter_value().double_value
        cy = self.get_parameter('camera_cy').get_parameter_value().double_value
        if fx > 10.0 and fy > 10.0:
            self.K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
        else:
            self.K = default_camera_matrix(640, 480)

        self.readers: list[tuple[str, _LatestFrameReader]] = [('phone_front', _LatestFrameReader(phone_url))]
        if esp_url:
            self.readers.append(('esp32_cam', _LatestFrameReader(esp_url)))

        self.pub = self.create_publisher(ArucoPoseArray, '/aruco/detections', 10)
        self.create_timer(1.0 / rate_hz, self._tick)
        self.get_logger().info(f'aruco_detector_node listening on {phone_url}')

    def _tick(self) -> None:
        msg = ArucoPoseArray()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = 'base_link'

        for cam_name, reader in self.readers:
            frame = reader.read_latest()
            if frame is None:
                continue
            dets = detect_aruco_poses(
                frame,
                marker_size_m=self.marker_size_m,
                camera_matrix=self.K,
                source_camera=cam_name,
                max_reproj_err_px=self.max_reproj,
                max_bearing_deg=self.max_bearing,
            )
            for d in dets:
                p = ArucoPose()
                p.id = d.marker_id
                p.source_camera = d.source_camera
                p.x = d.x_m
                p.y = d.y_m
                p.z = d.z_m
                p.yaw_rad = d.yaw_rad
                p.bearing_rad = d.bearing_rad
                p.reproj_error_px = d.reproj_error_px
                p.confidence = d.confidence
                msg.detections.append(p)

        if msg.detections:
            self.pub.publish(msg)

    def destroy_node(self) -> bool:
        for _, r in self.readers:
            r.stop()
        return super().destroy_node()


def main(args=None) -> None:
    rclpy.init(args=args)
    node = ArucoDetectorNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
