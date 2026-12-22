"""Dynamic ArUco-anchored multi-route map & occupancy grid manager (zero hardcoded layout).

Supports:
  - Recording arbitrary named routes on foot/teleop
  - Measuring per-edge median corridor width `W_edge` or `open_space: true`
  - Stopping & naming destinations -> reserving next unused DICT_4X4_50 ID
  - Automatically merging a newly recorded route into an existing map via `T_global_local`
    the moment a known ArUco anchor marker is seen
  - Exporting `occupancy_grid.pgm`, `map.yaml`, `graph.json`, `markers.json`, `destinations.json`
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np


def _wrap(a: float) -> float:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def compute_rigid_2d_transform(
    pose_global: tuple[float, float, float],
    pose_local: tuple[float, float, float],
) -> tuple[float, float, float]:
    """Return (tx, ty, dtheta) such that apply_2d(T, pose_local) == pose_global."""
    xg, yg, tg = pose_global
    xl, yl, tl = pose_local
    dth = _wrap(tg - tl)
    c, s = math.cos(dth), math.sin(dth)
    tx = xg - (c * xl - s * yl)
    ty = yg - (s * xl + c * yl)
    return tx, ty, dth


def apply_2d_transform(
    transform: tuple[float, float, float],
    pose: tuple[float, float, float],
) -> tuple[float, float, float]:
    tx, ty, dth = transform
    x, y, th = pose
    c, s = math.cos(dth), math.sin(dth)
    return (tx + c * x - s * y, ty + s * x + c * y, _wrap(th + dth))


class DynamicMapManager:
    def __init__(
        self,
        maps_root: Path | str,
        *,
        resolution_m: float = 0.05,
        grid_size_m: float = 40.0,
        waypoint_spacing_m: float = 1.25,
    ) -> None:
        self.maps_root = Path(maps_root).expanduser()
        self.resolution_m = float(resolution_m)
        self.cells = int(round(grid_size_m / resolution_m))
        self.origin_x = -grid_size_m / 2.0
        self.origin_y = -grid_size_m / 2.0
        self.waypoint_spacing_m = float(waypoint_spacing_m)

        self.map_name = 'default'
        self.recording = False
        self.anchored_to_global = False
        self.last_merged_aruco_id = -1

        self.nodes: dict[str, dict[str, Any]] = {}
        self.edges: list[dict[str, Any]] = []
        self.markers: dict[int, dict[str, Any]] = {}
        self.destinations: list[dict[str, Any]] = []

        # 2D grid: -1 unknown, 0 free, 100 occupied
        self.grid = np.full((self.cells, self.cells), -1, dtype=np.int8)

        # Active route recording buffer (in local frame until anchored to global)
        self._buf_poses: list[tuple[float, float, float]] = []
        self._buf_widths: list[float] = []
        self._buf_open_flags: list[bool] = []
        self._last_node_id: str | None = None
        self._last_sample_xy: tuple[float, float] | None = None

    def map_dir(self, map_name: str | None = None) -> Path:
        return self.maps_root / (map_name or self.map_name)

    def load_map(self, map_name: str) -> bool:
        self.map_name = map_name
        mdir = self.map_dir(map_name)
        if not mdir.exists():
            self.nodes = {}
            self.edges = []
            self.markers = {}
            self.destinations = []
            self.grid.fill(-1)
            return False

        g_file = mdir / 'graph.json'
        if g_file.exists():
            g = json.loads(g_file.read_text(encoding='utf-8'))
            self.nodes = {n['id']: n for n in g.get('nodes', [])}
            self.edges = list(g.get('edges', []))
        m_file = mdir / 'markers.json'
        if m_file.exists():
            raw_m = json.loads(m_file.read_text(encoding='utf-8'))
            self.markers = {int(k): v for k, v in raw_m.items()}
        d_file = mdir / 'destinations.json'
        if d_file.exists():
            self.destinations = list(json.loads(d_file.read_text(encoding='utf-8')))
        pgm_file = mdir / 'occupancy_grid.pgm'
        if pgm_file.exists():
            self._load_pgm(pgm_file)
        return True

    def start_recording(self, map_name: str) -> None:
        existed = self.load_map(map_name)
        self.recording = True
        self.anchored_to_global = not existed or len(self.nodes) == 0
        self.last_merged_aruco_id = -1
        self._buf_poses = []
        self._buf_widths = []
        self._buf_open_flags = []
        self._last_node_id = None
        self._last_sample_xy = None

    def _world_to_cell(self, x: float, y: float) -> tuple[int, int] | None:
        col = int(math.floor((x - self.origin_x) / self.resolution_m))
        row = int(math.floor((y - self.origin_y) / self.resolution_m))
        if 0 <= col < self.cells and 0 <= row < self.cells:
            return row, col
        return None

    def _stamp_footprint_and_ranges(
        self,
        pose: tuple[float, float, float],
        us_front: float,
        us_left: float,
        us_right: float,
    ) -> None:
        x, y, th = pose
        # Mark 3x3 cell robot footprint free
        rc = self._world_to_cell(x, y)
        if rc is not None:
            r0, c0 = rc
            self.grid[max(0, r0 - 1) : min(self.cells, r0 + 2), max(0, c0 - 1) : min(self.cells, c0 + 2)] = 0

        # Project finite ultrasonic wall hits into occupied cells
        beams = ((us_front, 0.0, 0.12), (us_left, math.pi / 2.0, 0.08), (us_right, -math.pi / 2.0, 0.08))
        for dist, ang_off, sensor_off in beams:
            if not math.isfinite(dist) or dist < 0.05 or dist >= 3.20:
                continue
            hx = x + (sensor_off + dist) * math.cos(th + ang_off)
            hy = y + (sensor_off + dist) * math.sin(th + ang_off)
            hc = self._world_to_cell(hx, hy)
            if hc is not None:
                self.grid[hc[0], hc[1]] = 100

    def _next_node_id(self, prefix: str = 'wp') -> str:
        i = len(self.nodes) + 1
        while f'{prefix}_{i}' in self.nodes:
            i += 1
        return f'{prefix}_{i}'

    def _next_marker_id(self) -> int:
        for mid in range(50):
            if mid not in self.markers:
                return mid
        raise RuntimeError('All 50 DICT_4X4_50 marker IDs are in use in this map.')

    def _commit_edge(self, u: str, v: str, widths: list[float], open_flags: list[bool]) -> None:
        if u == v:
            return
        nu, nv = self.nodes[u], self.nodes[v]
        length_m = round(math.hypot(nv['x'] - nu['x'], nv['y'] - nu['y']), 3)
        nom_yaw = round(math.atan2(nv['y'] - nu['y'], nv['x'] - nu['x']), 4)
        valid_w = [w for w, is_open in zip(widths, open_flags) if not is_open and 0.6 <= w <= 3.2]
        open_space = len(valid_w) < max(1, len(widths) // 3)
        w_edge = round(float(np.median(valid_w)), 3) if valid_w else 0.0
        self.edges.append({
            'u': u,
            'v': v,
            'length_m': length_m,
            'nominal_yaw': nom_yaw,
            'w_edge_m': w_edge,
            'open_space': bool(open_space),
        })

    def record_sample(
        self,
        pose: tuple[float, float, float],
        us_front: float,
        us_left: float,
        us_right: float,
    ) -> str | None:
        """Record a driving pose sample; returns newly created node_id if a waypoint was emitted."""
        if not self.recording:
            return None
        x, y, th = pose
        both_walls = (
            math.isfinite(us_left) and math.isfinite(us_right)
            and 0.15 <= us_left <= 2.40 and 0.15 <= us_right <= 2.40
        )
        width_est = (us_left + us_right + 0.18) if both_walls else 0.0

        if not self.anchored_to_global:
            self._buf_poses.append(pose)
            self._buf_widths.append(width_est)
            self._buf_open_flags.append(not both_walls)
            return None

        self._stamp_footprint_and_ranges(pose, us_front, us_left, us_right)
        self._buf_widths.append(width_est)
        self._buf_open_flags.append(not both_walls)

        if self._last_sample_xy is None:
            nid = self._find_nearby_node(x, y, radius_m=0.45) or self._next_node_id('wp')
            if nid not in self.nodes:
                self.nodes[nid] = {'id': nid, 'x': round(x, 3), 'y': round(y, 3), 'theta': round(th, 4), 'kind': 'waypoint'}
            self._last_node_id = nid
            self._last_sample_xy = (x, y)
            return nid

        if math.hypot(x - self._last_sample_xy[0], y - self._last_sample_xy[1]) >= self.waypoint_spacing_m:
            nid = self._find_nearby_node(x, y, radius_m=0.45) or self._next_node_id('wp')
            if nid not in self.nodes:
                self.nodes[nid] = {'id': nid, 'x': round(x, 3), 'y': round(y, 3), 'theta': round(th, 4), 'kind': 'waypoint'}
            if self._last_node_id is not None:
                self._commit_edge(self._last_node_id, nid, self._buf_widths, self._buf_open_flags)
            self._last_node_id = nid
            self._last_sample_xy = (x, y)
            self._buf_widths.clear()
            self._buf_open_flags.clear()
            return nid
        return None

    def _find_nearby_node(self, x: float, y: float, radius_m: float = 0.45) -> str | None:
        best_id = None
        best_d = radius_m
        for nid, n in self.nodes.items():
            d = math.hypot(n['x'] - x, n['y'] - y)
            if d < best_d:
                best_d = d
                best_id = nid
        return best_id

    def try_anchor_to_known_marker(
        self,
        *,
        marker_id: int,
        rel_x_base: float,
        rel_y_base: float,
        rel_yaw_base: float,
        local_pose: tuple[float, float, float],
    ) -> tuple[float, float, float] | None:
        """If ``marker_id`` exists in ``markers.json``, compute global robot pose & merge buffered route!

        Returns the snapped global pose ``(xg, yg, tg)`` so EKF can snap immediately.
        """
        if marker_id not in self.markers:
            return None
        m = self.markers[marker_id]
        zg_theta = _wrap(float(m['yaw']) + math.pi - rel_yaw_base)
        c, s = math.cos(zg_theta), math.sin(zg_theta)
        zg_x = float(m['x']) - (c * rel_x_base - s * rel_y_base)
        zg_y = float(m['y']) - (s * rel_x_base + c * rel_y_base)
        pose_global = (zg_x, zg_y, zg_theta)

        if not self.anchored_to_global:
            T = compute_rigid_2d_transform(pose_global, local_pose)
            self.anchored_to_global = True
            self.last_merged_aruco_id = int(marker_id)

            # Replay buffered local poses into the global map frame!
            buffered = list(self._buf_poses)
            widths = list(self._buf_widths)
            opens = list(self._buf_open_flags)
            self._buf_poses.clear()
            self._buf_widths.clear()
            self._buf_open_flags.clear()

            # Connect from the known anchor node if close, else start from snapped global pose
            anchor_nid = self._find_nearby_node(zg_x, zg_y, radius_m=1.0)
            if anchor_nid is not None:
                self._last_node_id = anchor_nid
                self._last_sample_xy = (self.nodes[anchor_nid]['x'], self.nodes[anchor_nid]['y'])

            for lp, w_est, is_open in zip(buffered, widths, opens):
                gp = apply_2d_transform(T, lp)
                self._stamp_footprint_and_ranges(gp, math.inf, math.inf, math.inf)
                if self._last_sample_xy is None or math.hypot(gp[0] - self._last_sample_xy[0], gp[1] - self._last_sample_xy[1]) >= self.waypoint_spacing_m:
                    nid = self._find_nearby_node(gp[0], gp[1], radius_m=0.45) or self._next_node_id('wp')
                    if nid not in self.nodes:
                        self.nodes[nid] = {'id': nid, 'x': round(gp[0], 3), 'y': round(gp[1], 3), 'theta': round(gp[2], 4), 'kind': 'waypoint'}
                    if self._last_node_id is not None:
                        self._commit_edge(self._last_node_id, nid, [w_est], [is_open])
                    self._last_node_id = nid
                    self._last_sample_xy = (gp[0], gp[1])
        else:
            self.last_merged_aruco_id = int(marker_id)
        return pose_global

    def add_destination(
        self,
        *,
        name: str,
        kind: str,
        pose: tuple[float, float, float],
        marker_size_m: float = 0.12,
        is_home: bool = False,
        marker_wall_offset_m: float = 0.65,
    ) -> tuple[int, str]:
        """Stop & name a destination/anchor/dock; reserves next DICT_4X4_50 ID."""
        x, y, th = pose
        mid = self._next_marker_id()
        slug = ''.join(ch.lower() if ch.isalnum() else '_' for ch in name.strip()).strip('_') or f'dest_{mid}'
        nid = slug if slug not in self.nodes else f'{slug}_{mid}'
        self.nodes[nid] = {'id': nid, 'x': round(x, 3), 'y': round(y, 3), 'theta': round(th, 4), 'kind': kind}
        if self._last_node_id is not None and self._last_node_id != nid:
            self._commit_edge(self._last_node_id, nid, self._buf_widths, self._buf_open_flags)
        self._last_node_id = nid
        self._last_sample_xy = (x, y)
        self._buf_widths.clear()
        self._buf_open_flags.clear()

        # Estimate marker mount pose ahead of the rover facing back at it
        mx = round(x + marker_wall_offset_m * math.cos(th), 3)
        my = round(y + marker_wall_offset_m * math.sin(th), 3)
        myaw = round(_wrap(th + math.pi), 4)
        self.markers[mid] = {
            'name': name,
            'type': kind,
            'size_m': float(marker_size_m),
            'x': mx,
            'y': my,
            'yaw': myaw,
        }
        if kind in ('destination', 'dock'):
            self.destinations.append({
                'id': nid,
                'name': name,
                'node_id': nid,
                'marker_id': mid,
                'x': round(x, 3),
                'y': round(y, 3),
                'theta': round(th, 4),
                'is_home': bool(is_home or kind == 'dock'),
                'dwell_s': 4.0,
            })
        return mid, nid

    def save_map(self, map_name: str | None = None) -> Path:
        mdir = self.map_dir(map_name)
        mdir.mkdir(parents=True, exist_ok=True)
        (mdir / 'graph.json').write_text(
            json.dumps({'nodes': list(self.nodes.values()), 'edges': self.edges}, indent=2),
            encoding='utf-8',
        )
        (mdir / 'markers.json').write_text(
            json.dumps({str(k): v for k, v in self.markers.items()}, indent=2),
            encoding='utf-8',
        )
        (mdir / 'destinations.json').write_text(
            json.dumps(self.destinations, indent=2),
            encoding='utf-8',
        )
        self._save_pgm_and_yaml(mdir)
        self.recording = False
        return mdir

    def _save_pgm_and_yaml(self, mdir: Path) -> None:
        # ROS standard PGM: 254=free(0), 0=occupied(100), 205=unknown(-1)
        img = np.full(self.grid.shape, 205, dtype=np.uint8)
        img[self.grid == 0] = 254
        img[self.grid >= 50] = 0
        # Flip vertically for PGM image origin at bottom-left
        img = np.flipud(img)
        pgm_path = mdir / 'occupancy_grid.pgm'
        with pgm_path.open('wb') as fh:
            fh.write(f'P5\n{self.cells} {self.cells}\n255\n'.encode('ascii'))
            fh.write(img.tobytes())

        yaml_text = (
            f'image: occupancy_grid.pgm\n'
            f'resolution: {self.resolution_m}\n'
            f'origin: [{self.origin_x}, {self.origin_y}, 0.0]\n'
            f'negate: 0\n'
            f'occupied_thresh: 0.65\n'
            f'free_thresh: 0.196\n'
        )
        (mdir / 'map.yaml').write_text(yaml_text, encoding='utf-8')

    def _load_pgm(self, pgm_path: Path) -> None:
        raw = pgm_path.read_bytes()
        parts = raw.split(b'\n', 3)
        if len(parts) < 4 or parts[0].strip() != b'P5':
            return
        w, h = [int(v) for v in parts[1].split()]
        if w != self.cells or h != self.cells:
            return
        arr = np.flipud(np.frombuffer(parts[3], dtype=np.uint8).reshape((h, w)))
        self.grid.fill(-1)
        self.grid[arr >= 240] = 0
        self.grid[arr <= 30] = 100
