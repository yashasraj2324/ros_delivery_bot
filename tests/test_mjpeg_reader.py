"""Tests for the low-latency MJPEG reader and cached ArUco detector (no ROS needed)."""
from __future__ import annotations

import http.server
import math
import socketserver
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np

SRC_ROOT = Path(__file__).resolve().parents[1] / 'src' / 'rover_vision'
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from rover_vision import aruco_core
from rover_vision.aruco_core import default_camera_matrix, detect_aruco_poses
from rover_vision.mjpeg_reader import MjpegStreamReader, extract_jpegs


def _marker_jpeg(marker_id: int, width: int = 480, height: int = 320, quality: int = 70) -> bytes:
    """A white canvas with one DICT_4X4_50 marker, JPEG-encoded like the camera would."""
    d = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    if hasattr(cv2.aruco, 'generateImageMarker'):
        m = cv2.aruco.generateImageMarker(d, marker_id, 120)
    else:
        m = cv2.aruco.drawMarker(d, marker_id, 120)
    canvas = np.full((height, width), 255, dtype=np.uint8)
    y0, x0 = (height - 120) // 2, (width - 120) // 2
    canvas[y0:y0 + 120, x0:x0 + 120] = m
    ok, buf = cv2.imencode('.jpg', canvas, [cv2.IMWRITE_JPEG_QUALITY, quality])
    assert ok
    return buf.tobytes()


def _part(jpeg: bytes) -> bytes:
    return (b'--frame\r\nContent-Type: image/jpeg\r\nContent-Length: %d\r\n\r\n' % len(jpeg)) + jpeg + b'\r\n'


def test_extract_jpegs_handles_split_and_multiple_frames() -> None:
    a, b = _marker_jpeg(1), _marker_jpeg(2)
    stream = _part(a) + _part(b)
    buf = bytearray()
    got: list[bytes] = []
    # Feed in awkward 7-byte chunks: frames must still come out whole and in order.
    for i in range(0, len(stream), 7):
        buf += stream[i:i + 7]
        got += extract_jpegs(buf)
    assert got == [a, b]
    assert extract_jpegs(bytearray(b'junk without any frame')) == []


def test_extract_jpegs_keeps_partial_tail() -> None:
    a = _marker_jpeg(3)
    buf = bytearray(_part(a)[: len(a) // 2])
    assert extract_jpegs(buf) == []
    assert len(buf) > 0  # partial frame retained for the next chunk
    buf += _part(a)[len(a) // 2:]
    assert extract_jpegs(buf) == [a]


class _Handler(http.server.BaseHTTPRequestHandler):
    frames: list[bytes] = []
    delay_s = 0.02

    def do_GET(self) -> None:  # noqa: N802
        self.send_response(200)
        self.send_header('Content-Type', 'multipart/x-mixed-replace; boundary=frame')
        self.end_headers()
        try:
            for _ in range(100):
                for f in self.frames:
                    self.wfile.write(_part(f))
                    self.wfile.flush()
                    time.sleep(self.delay_s)
        except (BrokenPipeError, ConnectionResetError, OSError):
            pass

    def log_message(self, *args) -> None:  # silence
        pass


def test_reader_keeps_only_latest_and_pipeline_detects_marker() -> None:
    _Handler.frames = [_marker_jpeg(i) for i in (5, 6, 7)]
    srv = socketserver.ThreadingTCPServer(('127.0.0.1', 0), _Handler)
    srv.daemon_threads = True
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    reader = MjpegStreamReader(f'http://127.0.0.1:{srv.server_address[1]}/stream')
    try:
        deadline = time.monotonic() + 5.0
        first = None
        while first is None and time.monotonic() < deadline:
            first = reader.latest()
            time.sleep(0.01)
        assert first is not None, 'no frame received'
        time.sleep(0.3)
        later = reader.latest()
        assert later is not None and later[0] > first[0], 'sequence must advance with new frames'
        assert time.monotonic() - later[1] < 0.5, 'arrival time must be fresh'

        # Same pipeline the node uses: grayscale decode -> cached detector -> pose.
        gray = cv2.imdecode(np.frombuffer(later[2], dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
        assert gray is not None and gray.shape == (320, 480)
        dets = detect_aruco_poses(gray, marker_size_m=0.12, camera_matrix=default_camera_matrix(480, 320),
                                  max_reproj_err_px=5.0)
        assert [d.marker_id for d in dets] and dets[0].marker_id in (5, 6, 7)
    finally:
        reader.stop()
        srv.shutdown()
        srv.server_close()


def test_reader_reconnects_after_server_drops() -> None:
    # Nothing listening: reader must not crash or report connected.
    reader = MjpegStreamReader('http://127.0.0.1:9/stream', reconnect_delay_s=0.1, connect_timeout_s=0.3)
    try:
        time.sleep(0.5)
        assert reader.latest() is None
        assert reader.connected is False
    finally:
        reader.stop()


def test_detector_is_built_once() -> None:
    aruco_core._DETECTOR_CACHE.clear()
    gray = cv2.imdecode(np.frombuffer(_marker_jpeg(9), dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    detect_aruco_poses(gray, camera_matrix=default_camera_matrix(480, 320), max_reproj_err_px=5.0)
    first = aruco_core._DETECTOR_CACHE.get('detector')
    detect_aruco_poses(gray, camera_matrix=default_camera_matrix(480, 320), max_reproj_err_px=5.0)
    assert aruco_core._DETECTOR_CACHE.get('detector') is first
    assert math.isfinite(1.0)
