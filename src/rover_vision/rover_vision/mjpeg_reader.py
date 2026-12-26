"""Minimal-latency MJPEG-over-HTTP reader (no OpenCV, no ROS).

cv2.VideoCapture over FFmpeg probes the stream at start-up and buffers internally; the
CAP_PROP_BUFFERSIZE property is generally ignored by that backend, so on a slow phone the
node ends up processing seconds-old frames. This reader just pulls bytes from the socket,
cuts out complete JPEGs (SOI ``FFD8`` ... EOI ``FFD9``), and keeps ONLY the newest one.
Decoding is left to the caller so stale frames are never decoded.
"""
from __future__ import annotations

import threading
import time
import urllib.request

_SOI = b'\xff\xd8'
_EOI = b'\xff\xd9'


def extract_jpegs(buf: bytearray) -> list[bytes]:
    """Remove and return every complete JPEG in ``buf``; keep any partial tail in ``buf``."""
    frames: list[bytes] = []
    while True:
        i = buf.find(_SOI)
        if i < 0:
            # No frame start anywhere: nothing useful in the buffer.
            buf.clear()
            break
        j = buf.find(_EOI, i + 2)
        if j < 0:
            if i > 0:
                del buf[:i]  # drop multipart header bytes before the SOI
            break
        frames.append(bytes(buf[i:j + 2]))
        del buf[:j + 2]
    return frames


class MjpegStreamReader:
    """Background thread that keeps the latest JPEG from an HTTP MJPEG stream."""

    def __init__(self, url: str, *, connect_timeout_s: float = 5.0, read_timeout_s: float = 3.0,
                 reconnect_delay_s: float = 1.0, max_buffer_bytes: int = 2_000_000) -> None:
        self.url = url
        self._connect_timeout_s = connect_timeout_s
        self._read_timeout_s = read_timeout_s
        self._reconnect_delay_s = reconnect_delay_s
        self._max_buffer = max_buffer_bytes
        self._lock = threading.Lock()
        self._jpeg: bytes | None = None
        self._seq = 0
        self._arrival = 0.0
        self.connected = False
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True, name='mjpeg-reader')
        self._thread.start()

    def _run(self) -> None:
        while not self._stop.is_set():
            resp = None
            try:
                resp = urllib.request.urlopen(self.url, timeout=self._connect_timeout_s)
                try:
                    resp.fp.raw._sock.settimeout(self._read_timeout_s)  # type: ignore[attr-defined]
                except Exception:
                    pass
                self.connected = True
                buf = bytearray()
                while not self._stop.is_set():
                    chunk = resp.read1(32768)
                    if not chunk:
                        break
                    buf += chunk
                    frames = extract_jpegs(buf)
                    if frames:
                        with self._lock:
                            self._jpeg = frames[-1]  # newest only; older ones are dropped
                            self._seq += len(frames)
                            self._arrival = time.monotonic()
                    if len(buf) > self._max_buffer:
                        buf.clear()  # corrupt stream: resync on the next SOI
            except Exception:
                pass
            finally:
                self.connected = False
                if resp is not None:
                    try:
                        resp.close()
                    except Exception:
                        pass
            self._stop.wait(self._reconnect_delay_s)

    def latest(self) -> tuple[int, float, bytes] | None:
        """Return ``(sequence, arrival_monotonic_s, jpeg_bytes)`` or None before the first frame."""
        with self._lock:
            if self._jpeg is None:
                return None
            return self._seq, self._arrival, self._jpeg

    def stop(self) -> None:
        self._stop.set()
