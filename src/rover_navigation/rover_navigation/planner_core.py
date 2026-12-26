"""Pure-Python Mode 2 A* Planner, 2-Tier Avoidance (Bypass -> Reroute), Polyline ETA & Docking."""
from __future__ import annotations

import heapq
import math
from typing import Any


def wrap_angle(a: float) -> float:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def edge_key(a: str, b: str) -> tuple[str, str]:
    return (a, b) if a < b else (b, a)


def astar_route(
    nodes: dict[str, dict[str, Any]],
    edges: list[dict[str, Any]],
    start_id: str,
    goal_id: str,
    blocked_edges: set[tuple[str, str]],
) -> list[str]:
    """Generic A* over arbitrary merged graph.json (no hardcoded corridor topology)."""
    if start_id not in nodes or goal_id not in nodes:
        return []
    adj: dict[str, list[tuple[str, float]]] = {k: [] for k in nodes}
    for e in edges:
        u, v = e['u'], e['v']
        if u not in nodes or v not in nodes:
            continue
        if edge_key(u, v) in blocked_edges:
            continue
        d = float(e.get('length_m') or math.hypot(nodes[u]['x'] - nodes[v]['x'], nodes[u]['y'] - nodes[v]['y']))
        adj[u].append((v, d))
        adj[v].append((u, d))

    gx, gy = nodes[goal_id]['x'], nodes[goal_id]['y']
    heap: list[tuple[float, float, str]] = [
        (math.hypot(nodes[start_id]['x'] - gx, nodes[start_id]['y'] - gy), 0.0, start_id)
    ]
    came_from: dict[str, str] = {}
    g_score = {start_id: 0.0}

    while heap:
        _, g, cur = heapq.heappop(heap)
        if cur == goal_id:
            path = [cur]
            while cur in came_from:
                cur = came_from[cur]
                path.append(cur)
            path.reverse()
            return path
        if g > g_score.get(cur, float('inf')) + 1e-9:
            continue
        for nxt, cost in adj.get(cur, ()):
            ng = g + cost
            if ng < g_score.get(nxt, float('inf')):
                g_score[nxt] = ng
                came_from[nxt] = cur
                h = math.hypot(nodes[nxt]['x'] - gx, nodes[nxt]['y'] - gy)
                heapq.heappush(heap, (ng + h, ng, nxt))
    return []


def polyline_remaining_distance(
    cur_x: float,
    cur_y: float,
    waypoints: list[tuple[float, float]],
    wp_idx: int,
) -> float:
    if not waypoints or wp_idx >= len(waypoints):
        return 0.0
    rem = math.hypot(waypoints[wp_idx][0] - cur_x, waypoints[wp_idx][1] - cur_y)
    for i in range(wp_idx, len(waypoints) - 1):
        rem += math.hypot(waypoints[i + 1][0] - waypoints[i][0], waypoints[i + 1][1] - waypoints[i][1])
    return rem


class DeliveryNavigator:
    """Mode 2 autonomous controller implementing Tier 1 bypass -> Tier 2 A* reroute."""

    def __init__(
        self,
        *,
        cruise_speed_mps: float = 0.45,
        max_omega_rad_s: float = 1.25,
        retry_interval_s: float = 15.0,
        max_wait_retries: int = 3,
    ) -> None:
        self.cruise_speed = float(cruise_speed_mps)
        self.max_omega = float(max_omega_rad_s)
        self.retry_interval_s = float(retry_interval_s)
        self.max_wait_retries = int(max_wait_retries)

        self.nodes: dict[str, dict[str, Any]] = {}
        self.edges: list[dict[str, Any]] = []
        self.edge_lookup: dict[tuple[str, str], dict[str, Any]] = {}

        self.mode = 'IDLE'      # IDLE | AUTONOMOUS | ARRIVED | ERROR_ALERT | ESTOP
        self.phase = 'READY'    # READY | DRIVING | TURNING | BYPASSING | REROUTING | WAITING_CLEAR | DOCKING | ARRIVED | BLOCKED | ESTOP
        self.goal_id = ''
        self.active_command_id = ''
        self.blocked_edges: set[tuple[str, str]] = set()
        self.node_path: list[str] = []
        self.wp_idx = 0
        self.rerouted = False
        self.bypass_count = 0

        # Tier 1 local side-bypass state
        self.bypass_active = False
        self.bypass_stage = 'NONE'
        self.bypass_sign = 1.0
        self.bypass_origin_x = 0.0
        self.bypass_origin_y = 0.0
        self.bypass_edge_yaw = 0.0
        self.bypass_offset_m = 0.56
        self.bypass_pass_dist_m = 1.05

        self._block_timer = 0.0
        self._wait_timer = 0.0
        self._wait_attempts = 0
        self.dist_remaining_m = 0.0
        self.eta_s = 0.0
        self.marker_check = 'NOT_SEEN'

    def load_graph(self, nodes: list[dict[str, Any]], edges: list[dict[str, Any]]) -> None:
        self.nodes = {n['id']: n for n in nodes}
        self.edges = list(edges)
        self.edge_lookup = {edge_key(e['u'], e['v']): e for e in self.edges}

    def nearest_node_id(self, x: float, y: float) -> str:
        return min(self.nodes, key=lambda k: math.hypot(self.nodes[k]['x'] - x, self.nodes[k]['y'] - y))

    def start_goal(self, cur_x: float, cur_y: float, goal_id: str, command_id: str = '') -> bool:
        if goal_id not in self.nodes:
            return False
        self.goal_id = goal_id
        self.active_command_id = command_id
        self.blocked_edges.clear()
        self.rerouted = False
        self.bypass_active = False
        self.bypass_stage = 'NONE'
        self._block_timer = 0.0
        self._wait_timer = 0.0
        self._wait_attempts = 0
        self.marker_check = 'NOT_SEEN'

        start_id = self.nearest_node_id(cur_x, cur_y)
        path = astar_route(self.nodes, self.edges, start_id, goal_id, self.blocked_edges)
        if not path:
            self.mode = 'ERROR_ALERT'
            self.phase = 'BLOCKED'
            return False
        self.node_path = path
        self.wp_idx = 1 if len(path) > 1 and math.hypot(self.nodes[path[0]]['x'] - cur_x, self.nodes[path[0]]['y'] - cur_y) < 0.35 else 0
        self.mode = 'AUTONOMOUS'
        self.phase = 'DRIVING'
        return True

    def _escalate_to_reroute(self, prev_n: str, next_n: str) -> None:
        self.bypass_active = False
        self.bypass_stage = 'NONE'
        self._block_timer = 0.0
        self.blocked_edges.add(edge_key(prev_n, next_n))
        new_path = astar_route(self.nodes, self.edges, prev_n, self.goal_id, self.blocked_edges)
        if new_path:
            self.node_path = new_path
            self.wp_idx = 0
            self.rerouted = True
            self.phase = 'REROUTING'
        else:
            self.phase = 'WAITING_CLEAR'
            self._wait_timer = 0.0

    def step(
        self,
        *,
        pose: tuple[float, float, float],
        us_front: float,
        us_left: float,
        us_right: float,
        dt_s: float,
        target_marker_seen: bool = False,
        target_marker_err: tuple[float, float] | None = None,
    ) -> tuple[float, float]:
        """Compute (v_cmd, w_cmd) for the current control tick."""
        x, y, th = pose
        if self.mode != 'AUTONOMOUS' or not self.node_path:
            return 0.0, 0.0

        # Handle WAITING_CLEAR 15s x 3 retry loop when corridor is completely trapped
        if self.phase == 'WAITING_CLEAR':
            self._wait_timer += dt_s
            if self._wait_timer >= self.retry_interval_s:
                self._wait_timer = 0.0
                self._wait_attempts += 1
                if us_front >= 0.85:
                    self.blocked_edges.clear()
                    cur_n = self.nearest_node_id(x, y)
                    path = astar_route(self.nodes, self.edges, cur_n, self.goal_id, self.blocked_edges)
                    if path:
                        self.node_path = path
                        self.wp_idx = 0
                        self.phase = 'DRIVING'
                        return 0.0, 0.0
                if self._wait_attempts >= self.max_wait_retries:
                    self.mode = 'ERROR_ALERT'
                    self.phase = 'BLOCKED'
            return 0.0, 0.0

        v_cmd, w_cmd = 0.0, 0.0

        if self.bypass_active:
            c_e, s_e = math.cos(self.bypass_edge_yaw), math.sin(self.bypass_edge_yaw)
            dx_b, dy_b = x - self.bypass_origin_x, y - self.bypass_origin_y
            along = dx_b * c_e + dy_b * s_e
            lat = -dx_b * s_e + dy_b * c_e

            if self.bypass_stage == 'SHIFT':
                tgt_lat = self.bypass_sign * self.bypass_offset_m
                tgt_along = along + 0.55
                if us_front < 0.42:
                    self._block_timer += dt_s
                    if self._block_timer >= 0.45 and 0 < self.wp_idx < len(self.node_path):
                        self._escalate_to_reroute(self.node_path[self.wp_idx - 1], self.node_path[self.wp_idx])
                        return 0.0, 0.0
                else:
                    self._block_timer = max(0.0, self._block_timer - dt_s)
                    if abs(lat - tgt_lat) < 0.14 or along > 0.65:
                        self.bypass_stage = 'PASS'
            elif self.bypass_stage == 'PASS':
                tgt_lat = self.bypass_sign * self.bypass_offset_m
                tgt_along = along + 0.65
                if us_front < 0.48:
                    self._block_timer += dt_s
                    if self._block_timer >= 0.40 and 0 < self.wp_idx < len(self.node_path):
                        self._escalate_to_reroute(self.node_path[self.wp_idx - 1], self.node_path[self.wp_idx])
                        return 0.0, 0.0
                elif along >= self.bypass_pass_dist_m:
                    self.bypass_stage = 'REJOIN'
                    self._block_timer = 0.0
            else:  # REJOIN
                tgt_lat = 0.0
                tgt_along = along + 0.65
                if abs(lat) < 0.12 or along >= self.bypass_pass_dist_m + 0.85:
                    self.bypass_active = False
                    self.bypass_stage = 'NONE'
                    self._block_timer = 0.0

            if self.bypass_active:
                tx_b = self.bypass_origin_x + tgt_along * c_e - tgt_lat * s_e
                ty_b = self.bypass_origin_y + tgt_along * s_e + tgt_lat * c_e
                yaw_err = wrap_angle(math.atan2(ty_b - y, tx_b - x) - th)
                self.phase = 'BYPASSING'
                if abs(yaw_err) > 0.42:
                    v_cmd = 0.07 if us_front >= 0.45 else 0.0
                    w_cmd = max(-self.max_omega, min(self.max_omega, 2.4 * yaw_err))
                else:
                    v_cmd = 0.28 if us_front > 0.50 else 0.08
                    w_cmd = max(-self.max_omega, min(self.max_omega, 2.2 * yaw_err))

        elif (
            us_front < 0.82
            and 0 < self.wp_idx < len(self.node_path)
            and abs(wrap_angle(math.atan2(
                self.nodes[self.node_path[self.wp_idx]]['y'] - y,
                self.nodes[self.node_path[self.wp_idx]]['x'] - x,
            ) - th)) <= 0.65
        ):
            self._block_timer += dt_s
            if self._block_timer >= 0.40:
                prev_n, next_n = self.node_path[self.wp_idx - 1], self.node_path[self.wp_idx]
                if max(us_left, us_right) >= 0.52:
                    self.bypass_active = True
                    self.bypass_stage = 'SHIFT'
                    self.bypass_sign = 1.0 if us_left >= us_right else -1.0
                    self.bypass_origin_x = x
                    self.bypass_origin_y = y
                    self.bypass_edge_yaw = math.atan2(
                        self.nodes[next_n]['y'] - self.nodes[prev_n]['y'],
                        self.nodes[next_n]['x'] - self.nodes[prev_n]['x'],
                    )
                    avail = min(3.0, max(us_left, us_right))
                    self.bypass_offset_m = min(0.56, max(0.42, avail - 0.34))
                    self.bypass_count += 1
                    self._block_timer = 0.0
                    self.phase = 'BYPASSING'
                else:
                    self._escalate_to_reroute(prev_n, next_n)
            return 0.0, 0.0
        else:
            self._block_timer = max(0.0, self._block_timer - dt_s)
            tgt = self.nodes[self.node_path[self.wp_idx]]
            dx, dy = tgt['x'] - x, tgt['y'] - y
            dist = math.hypot(dx, dy)

            if dist < 0.15 or (self.wp_idx < len(self.node_path) - 1 and dist < 0.24):
                if self.wp_idx < len(self.node_path) - 1:
                    self.wp_idx += 1
                else:
                    if target_marker_seen:
                        self.marker_check = 'VERIFIED'
                    self.mode = 'ARRIVED'
                    self.phase = 'ARRIVED'
                    return 0.0, 0.0
            else:
                yaw_err = wrap_angle(math.atan2(dy, dx) - th)
                # Doorway-gated centering trim using per-edge W_edge
                lat_trim = 0.0
                if self.wp_idx > 0:
                    ek = edge_key(self.node_path[self.wp_idx - 1], self.node_path[self.wp_idx])
                    e_info = self.edge_lookup.get(ek)
                    if e_info and not e_info.get('open_space', True) and e_info.get('w_edge_m', 0.0) > 0.6:
                        if math.isfinite(us_left) and math.isfinite(us_right):
                            if abs((us_left + us_right + 0.18) - e_info['w_edge_m']) < 0.30 and abs(yaw_err) < 0.30:
                                lat_trim = max(-0.22, min(0.22, 0.45 * 0.5 * (us_left - us_right)))

                if abs(yaw_err) > 0.28 and dist >= 0.25:
                    self.phase = 'TURNING'
                    v_cmd = 0.07 if us_front >= 0.45 else 0.0
                    w_cmd = max(-self.max_omega, min(self.max_omega, 2.2 * yaw_err))
                else:
                    is_final = self.wp_idx == len(self.node_path) - 1 and dist < 0.90
                    self.phase = 'DOCKING' if is_final else ('REROUTING' if self.rerouted else 'DRIVING')
                    if is_final and target_marker_seen and target_marker_err is not None:
                        self.marker_check = 'VERIFIED'
                    v_scale = (1.0 if self.cruise_speed <= 0.20 else 0.55) if is_final else 1.0
                    v_min = 0.15 if self.cruise_speed <= 0.20 else 0.14
                    v_cmd = min(self.cruise_speed * v_scale, max(v_min, 0.75 * dist))
                    w_cmd = max(-self.max_omega, min(self.max_omega, 2.0 * yaw_err + lat_trim))

        wps = [(self.nodes[nid]['x'], self.nodes[nid]['y']) for nid in self.node_path]
        self.dist_remaining_m = polyline_remaining_distance(x, y, wps, self.wp_idx)
        self.eta_s = self.dist_remaining_m / max(self.cruise_speed * 0.8, 0.1)
        return v_cmd, w_cmd
