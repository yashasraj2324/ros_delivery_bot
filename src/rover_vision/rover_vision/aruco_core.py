"""Pure-OpenCV DICT_4X4_50 ArUco detector + solvePnP metric pose estimator.

Works cleanly with both OpenCV >= 4.7 (`ArucoDetector`) and OpenCV 4.5/4.6
(`cv2.aruco.detectMarkers`) so it runs reliably across Ubuntu 24.04 & Windows.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

import cv2
import numpy as np


@dataclass(frozen=True)
class ArucoDetection:
    marker_id: int
    source_camera: str
    # Position in robot base frame (+X forward, +Y left, +Z up)
    x_m: float
    y_m: float
    z_m: float
    yaw_rad: float
    bearing_rad: float
    reproj_error_px: float
    confidence: float
    tvec_cam: tuple[float, float, float]
    rvec_cam: tuple[float, float, float]


def default_camera_matrix(width: int = 640, height: int = 480, hfov_deg: float = 62.0) -> np.ndarray:
    """Fallback pinhole intrinsics when checkerboard calibration hasn't been run yet."""
    fx = (width / 2.0) / math.tan(math.radians(hfov_deg / 2.0))
    fy = fx
    cx = width / 2.0
    cy = height / 2.0
    return np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)


_DETECTOR_CACHE: dict = {}


def _detect_dict_4x4_50(gray: np.ndarray):
    """Detect DICT_4X4_50 markers. The dictionary/parameters/detector are built once and reused
    (rebuilding them for every frame of every camera was pure overhead)."""
    cache = _DETECTOR_CACHE
    if not cache:
        cache['dict'] = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
        if hasattr(cv2.aruco, 'ArucoDetector'):
            cache['params'] = cv2.aruco.DetectorParameters()
            cache['detector'] = cv2.aruco.ArucoDetector(cache['dict'], cache['params'])
        else:
            cache['params'] = cv2.aruco.DetectorParameters_create()
            cache['detector'] = None
    if cache['detector'] is not None:
        return cache['detector'].detectMarkers(gray)
    return cv2.aruco.detectMarkers(gray, cache['dict'], parameters=cache['params'])


def detect_aruco_poses(
    frame_bgr: np.ndarray,
    *,
    marker_size_m: float = 0.12,
    camera_matrix: np.ndarray | None = None,
    dist_coeffs: np.ndarray | None = None,
    source_camera: str = 'phone_front',
    max_reproj_err_px: float = 2.0,
    max_bearing_deg: float = 55.0,
    min_range_m: float = 0.20,
    max_range_m: float = 3.50,
    cam_offset_xyz: Sequence[float] = (0.098, 0.0, 0.168),
) -> list[ArucoDetection]:
    """Detect DICT_4X4_50 markers and solve 3D pose in robot base frame."""
    if frame_bgr is None or frame_bgr.size == 0:
        return []
    h, w = frame_bgr.shape[:2]
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY) if frame_bgr.ndim == 3 else frame_bgr
    K = np.asarray(camera_matrix, dtype=np.float64) if camera_matrix is not None else default_camera_matrix(w, h)
    D = np.asarray(dist_coeffs, dtype=np.float64) if dist_coeffs is not None else np.zeros((5, 1), dtype=np.float64)

    corners_list, ids, _ = _detect_dict_4x4_50(gray)
    if ids is None or len(ids) == 0:
        return []

    half = marker_size_m / 2.0
    obj_pts = np.array(
        [[-half, half, 0.0], [half, half, 0.0], [half, -half, 0.0], [-half, -half, 0.0]],
        dtype=np.float64,
    )
    pnp_flag = getattr(cv2, 'SOLVEPNP_IPPE_SQUARE', cv2.SOLVEPNP_ITERATIVE)

    detections: list[ArucoDetection] = []
    for i, marker_id_arr in enumerate(ids):
        mid = int(marker_id_arr[0])
        img_pts = corners_list[i].reshape(4, 2).astype(np.float64)
        ok, rvec, tvec = cv2.solvePnP(obj_pts, img_pts, K, D, flags=pnp_flag)
        reproj_err = float('inf')
        if ok:
            proj_pts, _ = cv2.projectPoints(obj_pts, rvec, tvec, K, D)
            reproj_err = float(np.sqrt(np.mean(np.sum((proj_pts.reshape(4, 2) - img_pts) ** 2, axis=1))))
        if (not ok or not math.isfinite(reproj_err) or reproj_err > max_reproj_err_px) and pnp_flag != cv2.SOLVEPNP_ITERATIVE:
            # OpenCV SOLVEPNP_IPPE_SQUARE can degenerate on exact fronto-parallel views
            ok, rvec, tvec = cv2.solvePnP(obj_pts, img_pts, K, D, flags=cv2.SOLVEPNP_ITERATIVE)
            if ok:
                proj_pts, _ = cv2.projectPoints(obj_pts, rvec, tvec, K, D)
                reproj_err = float(np.sqrt(np.mean(np.sum((proj_pts.reshape(4, 2) - img_pts) ** 2, axis=1))))
        if not ok or not math.isfinite(reproj_err) or reproj_err > max_reproj_err_px:
            continue

        # Camera frame: +Z forward, +X right, +Y down -> Robot base: +X forward, +Y left, +Z up
        cx_cam, cy_cam, cz_cam = float(tvec[0, 0]), float(tvec[1, 0]), float(tvec[2, 0])
        dist = math.hypot(cx_cam, cz_cam)
        if dist < min_range_m or dist > max_range_m:
            continue

        bearing = math.atan2(-cx_cam, cz_cam)  # +left, -right
        if abs(math.degrees(bearing)) > max_bearing_deg:
            continue

        rmat, _ = cv2.Rodrigues(rvec)
        # Marker normal in camera frame is rmat[:, 2]; transform to robot yaw
        nx_base = float(rmat[2, 2])
        ny_base = float(-rmat[0, 2])
        yaw_rad = math.atan2(ny_base, nx_base)

        x_base = cz_cam + float(cam_offset_xyz[0])
        y_base = -cx_cam + float(cam_offset_xyz[1])
        z_base = -cy_cam + float(cam_offset_xyz[2])

        conf = max(0.0, min(1.0, 1.0 - (reproj_err / max_reproj_err_px) * 0.5))
        detections.append(
            ArucoDetection(
                marker_id=mid,
                source_camera=source_camera,
                x_m=round(x_base, 4),
                y_m=round(y_base, 4),
                z_m=round(z_base, 4),
                yaw_rad=round(yaw_rad, 4),
                bearing_rad=round(bearing, 4),
                reproj_error_px=round(reproj_err, 3),
                confidence=round(conf, 3),
                tvec_cam=(round(cx_cam, 4), round(cy_cam, 4), round(cz_cam, 4)),
                rvec_cam=(round(float(rvec[0, 0]), 4), round(float(rvec[1, 0]), 4), round(float(rvec[2, 0]), 4)),
            )
        )
    return detections
