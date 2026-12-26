"""ROS 2 Jazzy ArUco detector node consuming IP Webcam loopback (+ optional ESP32-CAM).

Low-latency design:
  * http(s) MJPEG URLs use ``MjpegStreamReader`` (socket reader that keeps only the newest
    JPEG) instead of ``cv2.VideoCapture`` (FFmpeg probing + internal buffering in PRoot).
  * Each frame is decoded (grayscale) and detected at most ONCE; ticks with no new frame
    publish nothing, so stale images are never re-published as fresh measurements.
  * The detection header stamp is the frame's arrival time, not the processing time, and
    frames older than ``max_frame_age_s`` are dropped.
"""
from __future__ import annotations

import threading
import time

import cv2
import numpy as np
import rclpy
from rclpy.duration import Duration
from rclpy.node import Node

from rover_interfaces.msg import ArucoPose, ArucoPoseArray
from rover_vision.aruco_core import default_camera_matrix, detect_aruco_poses
from rover_vision.mjpeg_reader import MjpegStreamReader


class _CvFrameReader:
    """Fallback for non-HTTP sources (e.g. rtsp://): cv2.VideoCapture in a thread, latest only."""

    def __init__(self, url: str) -> None:
        self.url = url
        self.connected = False
        self._lock = threading.Lock()
        self._frame: np.ndarray | None = None
        self._seq = 0
        self._arrival = 0.0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True, name='cv-reader')
        self._thread.start()

    def _run(self) -> None:
        cap = None
        while not self._stop.is_set():
            if cap is None or not cap.isOpened():
                cap = cv2.VideoCapture(self.url)
                if not cap.isOpened():
                    self.connected = False
                    self._stop.wait(1.0)
                    continue
            ok, frame = cap.read()
            if not ok:
                cap.release()
                cap = None
                self.connected = False
                self._stop.wait(0.5)
                continue
            self.connected = True
            with self._lock:
                self._frame = frame
                self._seq += 1
                self._arrival = time.monotonic()
        if cap is not None:
            cap.release()

    def latest(self):
        with self._lock:
            if self._frame is None:
                return None
            return self._seq, self._arrival, self._frame

    def stop(self) -> None:
        self._stop.set()


def make_reader(url: str):
    if url.lower().startswith(('http://', 'https://')):
        return MjpegStreamReader(url)
    return _CvFrameReader(url)


class ArucoDetectorNode(Node):
    def __init__(self) -> None:
        super().__init__('aruco_detector_node')
        self.declare_parameter('phone_cam_url', 'http://127.0.0.1:8080/video')
        self.declare_parameter('esp32_cam_url', '')
        self.declare_parameter('marker_size_m', 0.12)
        self.declare_parameter('rate_hz', 12.0)
        self.declare_parameter('max_frame_age_s', 0.5)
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
        self.max_frame_age_s = self.get_parameter('max_frame_age_s').get_parameter_value().double_value
        rate_hz = max(1.0, self.get_parameter('rate_hz').get_parameter_value().double_value)

        fx = self.get_parameter('camera_fx').get_parameter_value().double_value
        fy = self.get_parameter('camera_fy').get_parameter_value().double_value
        cx = self.get_parameter('camera_cx').get_parameter_value().double_value
        cy = self.get_parameter('camera_cy').get_parameter_value().double_value
        # Explicit calibration wins; otherwise intrinsics are derived from each frame's real size.
        self.K_fixed: np.ndarray | None = None
        if fx > 10.0 and fy > 10.0:
            self.K_fixed = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
        self._K_by_size: dict[tuple[int, int], np.ndarray] = {}

        self.readers: list[tuple[str, object]] = []
        self.last_seq: dict[str, int] = {}
        if phone_url:
            self.readers.append(('phone_front', make_reader(phone_url)))
        if esp_url:
            self.readers.append(('esp32_cam', make_reader(esp_url)))
        for name, _ in self.readers:
            self.last_seq[name] = 0

        self.pub = self.create_publisher(ArucoPoseArray, '/aruco/detections', 10)
        self.create_timer(1.0 / rate_hz, self._tick)
        self.get_logger().info(
            f'aruco_detector_node: phone={phone_url or "-"} esp32={esp_url or "-"} '
            f'max_frame_age_s={self.max_frame_age_s}')

    def _intrinsics(self, w: int, h: int) -> np.ndarray:
        if self.K_fixed is not None:
            return self.K_fixed
        k = self._K_by_size.get((w, h))
        if k is None:
            k = default_camera_matrix(w, h)
            self._K_by_size[(w, h)] = k
        return k

    def _tick(self) -> None:
        for cam_name, reader in self.readers:
            item = reader.latest()
            if item is None:
                continue
            seq, arrival, payload = item
            if seq == self.last_seq[cam_name]:
                continue  # no new frame since last tick: do not re-detect or re-publish
            self.last_seq[cam_name] = seq
            age_s = time.monotonic() - arrival
            if age_s > self.max_frame_age_s:
                continue  # stale (link stalled): never publish old data as a measurement

            if isinstance(payload, (bytes, bytearray)):
                frame = cv2.imdecode(np.frombuffer(payload, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
            else:
                frame = payload
            if frame is None or frame.size == 0:
                continue
            h, w = frame.shape[:2]

            dets = detect_aruco_poses(
                frame,
                marker_size_m=self.marker_size_m,
                camera_matrix=self._intrinsics(w, h),
                source_camera=cam_name,
                max_reproj_err_px=self.max_reproj,
                max_bearing_deg=self.max_bearing,
            )
            if not dets:
                continue

            msg = ArucoPoseArray()
            msg.header.stamp = (self.get_clock().now() - Duration(seconds=age_s)).to_msg()
            msg.header.frame_id = 'base_link'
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
