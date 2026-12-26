"""Comprehensive headless tests for all rover_ws core algorithms and /ws/robot contract."""
from __future__ import annotations

import json
import math
from pathlib import Path
import sys

import cv2
import numpy as np

WS_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = WS_ROOT / 'src'
for pkg in ('rover_vision', 'rover_localization', 'rover_mapping', 'rover_navigation', 'rover_gateway_bridge'):
    p = str(SRC_ROOT / pkg)
    if p not in sys.path:
        sys.path.insert(0, p)

from rover_gateway_bridge.gateway_protocol import (
    build_command_report,
    build_heartbeat_envelope,
    build_hello_envelope,
    build_telemetry_envelope,
    validate_inbound_command,
)
from rover_localization.ekf_core import FaultTolerantEKF
from rover_mapping.map_store import DynamicMapManager
from rover_navigation.planner_core import DeliveryNavigator, astar_route
from rover_vision.aruco_core import default_camera_matrix, detect_aruco_poses
from rover_vision.marker_sheet_generator import generate_marker_sheet, render_aruco_patch


def test_aruco_sheet_generation_and_solvepnp_roundtrip(tmp_path: Path) -> None:
    png_p, pdf_p = generate_marker_sheet(
        marker_id=7,
        name='Room 101',
        kind='destination',
        marker_size_cm=12.0,
        out_dir=tmp_path,
        qr_url='https://example.local/deliveries/1',
    )
    assert png_p.exists() and pdf_p.exists()

    # Project a clean synthetic DICT_4X4_50 marker onto a 640x480 camera frame at z = 1.2 m
    K = default_camera_matrix(640, 480)
    patch = np.asarray(render_aruco_patch(7, 240))
    # Resize patch onto canvas using known homography / centered placement
    canvas = np.full((480, 640, 3), 235, dtype=np.uint8)
    # Physical size 0.12 m at z=1.2 m -> pixel width = fx * 0.12 / 1.2
    px_w = int(round(K[0, 0] * 0.12 / 1.2))
    # Crop just the marker bits + border (exclude quiet zone margin for exact black-square size)
    aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    if hasattr(cv2.aruco, 'generateImageMarker'):
        marker_raw = cv2.aruco.generateImageMarker(aruco_dict, 7, px_w)
    elif hasattr(cv2.aruco, 'drawMarker'):
        marker_raw = cv2.aruco.drawMarker(aruco_dict, 7, px_w)
    else:
        marker_raw = cv2.resize(patch, (px_w, px_w), interpolation=cv2.INTER_NEAREST)
    marker_bgr = cv2.cvtColor(marker_raw, cv2.COLOR_GRAY2BGR) if marker_raw.ndim == 2 else marker_raw
    x0, y0 = 320 - px_w // 2, 240 - px_w // 2
    canvas[y0 : y0 + px_w, x0 : x0 + px_w] = marker_bgr

    dets = detect_aruco_poses(canvas, marker_size_m=0.12, camera_matrix=K)
    assert len(dets) == 1
    assert dets[0].marker_id == 7
    assert 0.9 <= dets[0].x_m <= 1.6  # z_cam ~ 1.2 + cam_offset 0.098
    assert dets[0].reproj_error_px < 2.0


def test_ekf_4wheel_fault_fallback_and_aruco_reset() -> None:
    ekf = FaultTolerantEKF(meters_per_tick=0.005, dropout_streak_cycles=4)
    # Initial tick baseline
    ekf.predict(ticks=[0, 0, 0, 0], gz_rad_s=0.0, dt_s=0.02, pwm_l=0.5, pwm_r=0.5)
    # FL (idx 0) dead for 6 cycles while RL (idx 2), FR, RR advance 2 ticks/step
    for k in range(1, 7):
        ekf.predict(ticks=[0, 2 * k, 2 * k, 2 * k], gz_rad_s=0.0, dt_s=0.02, pwm_l=0.5, pwm_r=0.5)
    assert ekf.dead_wheels[0] is True
    assert ekf.dead_wheels[2] is False
    # 3 detection cycles (FL averaged as 0 with RL=2 -> 0.0075 m/step) + 3 fallback cycles (full RL=2 -> 0.01 m/step) = 0.0525 m
    assert abs(ekf.x - 0.0525) < 0.002
    x_after_detect = ekf.x
    for k in range(7, 11):
        ekf.predict(ticks=[0, 2 * k, 2 * k, 2 * k], gz_rad_s=0.0, dt_s=0.02, pwm_l=0.5, pwm_r=0.5)
    # After FL is flagged dead, 4 steps * 2 ticks * 0.005 m = 0.04 m (full RL fallback, NOT halved!)
    assert abs((ekf.x - x_after_detect) - 0.04) < 0.002

    # Stall gate stops linear motion
    ekf.update_tinyml_health({'ekf_v_scale': 0.0, 'flags': {'stall': True}})
    x_before = ekf.x
    ekf.predict(ticks=[0, 22, 22, 22], gz_rad_s=0.0, dt_s=0.02, pwm_l=0.5, pwm_r=0.5)
    assert ekf.x == x_before

    # ArUco reset snaps drifted pose back near truth
    ekf.set_pose(5.80, 0.25, 0.10)
    ekf.update_aruco(
        marker_id=10,
        marker_map_pose=(6.0, 0.0, math.pi),
        rel_x_base=1.0,
        rel_y_base=0.0,
        rel_yaw_base=0.0,
    )
    assert abs(ekf.x - 5.0) < 0.35
    assert ekf.last_aruco_id == 10


def test_mode1_dynamic_non_rectangular_multi_route_merge(tmp_path: Path) -> None:
    mgr = DynamicMapManager(maps_root=tmp_path, waypoint_spacing_m=1.0)
    # Route 1: L-shaped wing (NOT a rectangle!) Dock -> Hall -> Junction_A (ArUco ID 1)
    mgr.start_recording('l_wing')
    mgr.add_destination(name='Dock', kind='dock', pose=(0.0, 0.0, 0.0), is_home=True)
    mgr.record_sample((1.1, 0.0, 0.0), 3.0, 0.80, 0.82)
    mgr.record_sample((2.2, 0.0, 0.0), 3.0, 0.81, 0.79)
    j_mid, j_nid = mgr.add_destination(name='Junction A', kind='anchor', pose=(3.0, 0.0, math.pi / 2))
    mgr.save_map('l_wing')

    # Route 2: Started in fresh local frame (0,0), sees Junction A marker -> snaps & merges North branch!
    mgr2 = DynamicMapManager(maps_root=tmp_path, waypoint_spacing_m=1.0)
    mgr2.start_recording('l_wing')
    assert mgr2.anchored_to_global is False
    mgr2.record_sample((0.0, 0.0, 0.0), 3.0, 0.8, 0.8)
    snapped = mgr2.try_anchor_to_known_marker(
        marker_id=j_mid,
        rel_x_base=0.65,
        rel_y_base=0.0,
        rel_yaw_base=0.0,
        local_pose=(0.0, 0.0, 0.0),
    )
    assert snapped is not None and mgr2.anchored_to_global is True
    mgr2.record_sample((snapped[0], snapped[1] + 1.2, math.pi / 2), 3.0, 0.8, 0.8)
    _, lab_nid = mgr2.add_destination(name='Lab Wing', kind='destination', pose=(snapped[0], snapped[1] + 2.4, math.pi / 2))
    mgr2.save_map('l_wing')

    # Verify A* can route from Dock -> Junction A -> Lab Wing across merged routes!
    path = astar_route(mgr2.nodes, mgr2.edges, 'dock', lab_nid, set())
    assert path[0] == 'dock' and j_nid in path and path[-1] == lab_nid


def test_mode2_tier1_bypass_and_tier2_reroute() -> None:
    nodes = [
        {'id': 'dock', 'x': 0.0, 'y': 0.0},
        {'id': 'n1', 'x': 3.0, 'y': 0.0},
        {'id': 'n2', 'x': 3.0, 'y': 3.0},
        {'id': 'n3', 'x': 0.0, 'y': 3.0},
    ]
    edges = [
        {'u': 'dock', 'v': 'n1', 'length_m': 3.0, 'w_edge_m': 1.80, 'open_space': False},
        {'u': 'n1', 'v': 'n2', 'length_m': 3.0, 'w_edge_m': 1.80, 'open_space': False},
        {'u': 'n2', 'v': 'n3', 'length_m': 3.0, 'w_edge_m': 1.80, 'open_space': False},
        {'u': 'n3', 'v': 'dock', 'length_m': 3.0, 'w_edge_m': 1.80, 'open_space': False},
    ]
    # 1. Human with side clearance (us_left=1.1 m >= 0.52 m) triggers Tier 1 BYPASSING (not REROUTING!)
    nav = DeliveryNavigator()
    nav.load_graph(nodes, edges)
    assert nav.start_goal(0.0, 0.0, 'n1')
    for _ in range(12):
        nav.step(pose=(1.0, 0.0, 0.0), us_front=0.60, us_left=1.10, us_right=0.65, dt_s=0.05)
    assert nav.bypass_active is True and nav.phase == 'BYPASSING' and nav.rerouted is False

    # 2. Wide cart blocking both sides (us_left=0.30, us_right=0.30) triggers Tier 2 A* REROUTING via n3 -> n2!
    nav2 = DeliveryNavigator()
    nav2.load_graph(nodes, edges)
    assert nav2.start_goal(0.0, 0.0, 'n2')
    nav2.wp_idx = 1  # Moving dock -> n1
    for _ in range(12):
        nav2.step(pose=(1.0, 0.0, 0.0), us_front=0.50, us_left=0.30, us_right=0.30, dt_s=0.05)
    assert nav2.rerouted is True and nav2.phase in ('REROUTING', 'TURNING')
    assert nav2.node_path == ['dock', 'n3', 'n2']
    assert nav2.dist_remaining_m > 4.0 and nav2.eta_s > 5.0

    # 3. Low-speed docking floor (>= 0.12 m/s) and no near-goal spin (< 0.25 m)
    nav3 = DeliveryNavigator(cruise_speed_mps=0.15)
    nav3.load_graph(
        [{'id': 'dock', 'x': 0.0, 'y': 0.0}, {'id': 'n1', 'x': 2.0, 'y': 0.0}],
        [{'u': 'dock', 'v': 'n1', 'dist_m': 2.0, 'w_edge_m': 2.0, 'open_space': True}],
    )
    assert nav3.start_goal(0.0, 0.0, 'n1')
    v_dock, _ = nav3.step(pose=(1.5, 0.0, 0.0), us_front=3.5, us_left=3.5, us_right=3.5, dt_s=0.05)
    assert nav3.phase == 'DOCKING' and v_dock >= 0.12 - 1e-6
    v_near, _ = nav3.step(pose=(2.0, -0.20, 0.0), us_front=3.5, us_left=3.5, us_right=3.5, dt_s=0.05)
    assert nav3.phase != 'TURNING' and v_near > 0.0
    nav3.step(pose=(2.0, -0.14, 0.0), us_front=3.5, us_left=3.5, us_right=3.5, dt_s=0.05)
    assert nav3.mode == 'ARRIVED'

    # 4. Turning around toward dock does not trigger BYPASSING on side wall and uses anti-stiction creep
    nav4 = DeliveryNavigator(cruise_speed_mps=0.15)
    nav4.load_graph(
        [{'id': 'dock', 'x': 0.0, 'y': 0.0}, {'id': 'n1', 'x': 2.0, 'y': 0.0}],
        [{'u': 'dock', 'v': 'n1', 'dist_m': 2.0, 'w_edge_m': 2.0, 'open_space': True}],
    )
    assert nav4.start_goal(2.0, 0.0, 'dock')
    for _ in range(12):
        v_turn, w_turn = nav4.step(pose=(2.0, 0.0, 1.3), us_front=0.55, us_left=2.1, us_right=0.55, dt_s=0.05)
    assert nav4.phase == 'TURNING' and nav4.bypass_active is False
    assert abs(v_turn - 0.07) < 1e-6 and w_turn > 0.5


def test_ws_gateway_protocol_strict_backend_validation() -> None:
    hello = build_hello_envelope('rover-01')
    hb = build_heartbeat_envelope('rover-01')
    tel = build_telemetry_envelope(
        robot_id='rover-01',
        mode='AUTONOMOUS',
        controller_connected=True,
        safety_state='SAFE',
        localization_status='TRACKING',
        pose=(1.2, -2.5, 0.04),
        ultrasonic_m=[1.85, 0.84, 0.79],
        tinyml_diag={'tinyml': {'state': 'normal_tile', 'ekf_v_scale': 1.0}},
        nav_diag={'phase': 'DRIVING', 'dist_remaining_m': 3.4, 'marker_check': 'VERIFIED'},
    )
    ack = build_command_report(robot_id='rover-01', msg_type='command_ack', command_id='c-1', status='ACTIVE')
    res = build_command_report(robot_id='rover-01', msg_type='command_result', command_id='c-1', status='SUCCEEDED', detail='marker_check=VERIFIED')

    ok_cmd, _ = validate_inbound_command({'kind': 'goto', 'goal': {'x': 1.0, 'y': 2.0, 'theta': 0.0}})
    bad_cmd, _ = validate_inbound_command({'kind': 'velocity'})
    assert ok_cmd is True and bad_cmd is False

    backend_repo = WS_ROOT.parent / 'Indoor_delivery_bot'
    if (backend_repo / 'app' / 'gateway' / 'protocol.py').exists():
        sys.path.insert(0, str(backend_repo))
        from app.gateway.protocol import parse_envelope
        for msg in (hello, hb, tel, ack, res):
            raw = json.dumps(msg)
            assert len(raw.encode('utf-8')) < 16384
            parse_envelope(raw, max_bytes=16384)
