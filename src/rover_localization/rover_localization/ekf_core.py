"""4-Layer Fault-Tolerant 2D EKF: [x, y, theta, b_gz].

Layer 1: 4-wheel (FL+RL)/(FR+RR) encoder pairing with 8-cycle dropout fallback & slip min(|front|,|rear|)
Layer 2: MPU6050 gyro yaw integration + ZUPT stationary lock
Layer 3: TinyML ekf_v_scale velocity gate (0.0 on stall/lifted, >0 on single encoder_fault)
Layer 4: ArUco solvePnP map pose reset (T_map_robot = T_map_marker * inv(T_robot_marker))
"""
from __future__ import annotations

import math
from typing import Sequence

import numpy as np


def wrap_angle(a: float) -> float:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


class FaultTolerantEKF:
    def __init__(
        self,
        *,
        meters_per_tick: float = 0.005105,
        dropout_streak_cycles: int = 8,
    ) -> None:
        self.meters_per_tick = float(meters_per_tick)
        self.dropout_streak_cycles = int(dropout_streak_cycles)

        # State [x, y, theta, b_gz]
        self.x = 0.0
        self.y = 0.0
        self.theta = 0.0
        self.b_gz = 0.0
        self.P = np.diag([0.05, 0.05, 0.02, 1e-4]).astype(np.float64)

        self.prev_ticks: list[int] | None = None
        self.zero_streaks = [0, 0, 0, 0]
        self.dead_wheels = [False, False, False, False]

        # TinyML / health inputs
        self.ekf_v_scale = 1.0
        self.slip_active = False
        self.tinyml_faulty_wheels: set[str] = set()

        # Latest velocities for /odom/fused
        self.vx = 0.0
        self.omega = 0.0
        self.dist_travelled_m = 0.0
        self.last_aruco_id = -1

    def set_pose(self, x: float, y: float, theta: float) -> None:
        self.x = float(x)
        self.y = float(y)
        self.theta = wrap_angle(float(theta))
        self.P[:3, :3] = np.diag([0.01, 0.01, 0.005])

    def update_tinyml_health(self, state_dict: dict) -> None:
        self.ekf_v_scale = float(state_dict.get('ekf_v_scale', 1.0))
        flags = state_dict.get('flags', {})
        self.slip_active = bool(flags.get('slip', False))
        self.tinyml_faulty_wheels = set(state_dict.get('faulty_wheels', ()))

    def _validated_side_ticks(
        self,
        d_a: int,
        d_b: int,
        idx_a: int,
        idx_b: int,
        pwm_active: bool,
    ) -> float:
        # Track 8-cycle dropout streaks when side PWM is active and partner is moving
        for idx, d_self, d_peer in ((idx_a, d_a, d_b), (idx_b, d_b, d_a)):
            if pwm_active and d_self == 0 and abs(d_peer) >= 1:
                self.zero_streaks[idx] += 1
            elif d_self != 0:
                self.zero_streaks[idx] = 0
                self.dead_wheels[idx] = False
            if self.zero_streaks[idx] >= self.dropout_streak_cycles:
                self.dead_wheels[idx] = True

        names = ('fl', 'fr', 'rl', 'rr')
        a_dead = self.dead_wheels[idx_a] or (names[idx_a] in self.tinyml_faulty_wheels)
        b_dead = self.dead_wheels[idx_b] or (names[idx_b] in self.tinyml_faulty_wheels)

        if a_dead and not b_dead:
            return float(d_b)
        if b_dead and not a_dead:
            return float(d_a)
        if a_dead and b_dead:
            return 0.0
        if self.slip_active:
            return float(min(d_a, d_b, key=abs))
        return 0.5 * (d_a + d_b)

    def predict(
        self,
        *,
        ticks: Sequence[int],
        gz_rad_s: float,
        dt_s: float,
        pwm_l: float,
        pwm_r: float,
    ) -> tuple[float, float, float]:
        """Advance EKF one step using 4-wheel ticks + MPU6050 gyro + ZUPT + TinyML gate."""
        if dt_s <= 1e-5:
            return self.x, self.y, self.theta

        curr = [int(ticks[0]), int(ticks[1]), int(ticks[2]), int(ticks[3])]
        if self.prev_ticks is None:
            self.prev_ticks = curr
            return self.x, self.y, self.theta

        d_ticks = [curr[i] - self.prev_ticks[i] for i in range(4)]
        self.prev_ticks = curr

        dt_l = self._validated_side_ticks(d_ticks[0], d_ticks[2], 0, 2, abs(pwm_l) > 0.15)
        dt_r = self._validated_side_ticks(d_ticks[1], d_ticks[3], 1, 3, abs(pwm_r) > 0.15)

        ds_raw = 0.5 * (dt_l + dt_r) * self.meters_per_tick
        ds = ds_raw * max(0.0, self.ekf_v_scale)

        # Layer 2: ZUPT freeze & bias EMA when PWM is zero and chassis is stationary
        if abs(pwm_l) < 0.02 and abs(pwm_r) < 0.02 and abs(gz_rad_s) < 0.025:
            dtheta = 0.0
            self.b_gz = 0.995 * self.b_gz + 0.005 * gz_rad_s
            omega_eff = 0.0
        else:
            omega_eff = gz_rad_s - self.b_gz
            dtheta = omega_eff * dt_s

        mid_theta = self.theta + 0.5 * dtheta
        self.x += ds * math.cos(mid_theta)
        self.y += ds * math.sin(mid_theta)
        self.theta = wrap_angle(self.theta + dtheta)

        self.vx = ds / dt_s
        self.omega = omega_eff
        if self.ekf_v_scale > 0.0:
            self.dist_travelled_m += abs(ds)

        # Propagate Jacobian F and process noise Q
        F = np.eye(4, dtype=np.float64)
        F[0, 2] = -ds * math.sin(mid_theta)
        F[1, 2] = ds * math.cos(mid_theta)
        F[2, 3] = -dt_s
        q_pos = (0.04 * abs(ds) + 0.001 * dt_s) ** 2
        q_yaw = (0.02 * abs(dtheta) + 0.002 * dt_s) ** 2
        Q = np.diag([q_pos, q_pos, q_yaw, 1e-7])
        self.P = F @ self.P @ F.T + Q
        return self.x, self.y, self.theta

    def update_aruco(
        self,
        *,
        marker_id: int,
        marker_map_pose: tuple[float, float, float],
        rel_x_base: float,
        rel_y_base: float,
        rel_yaw_base: float,
        confidence: float = 0.9,
    ) -> tuple[float, float, float]:
        """Apply EKF measurement update from a known ArUco marker observation."""
        mx, my, myaw = marker_map_pose
        # Estimated robot yaw in map frame: marker_map_yaw - rel_yaw_base (marker faces robot)
        # Keep simple 2D rigid inverse: T_map_robot = T_map_marker * inv(T_robot_marker)
        # Robot-frame marker vector (rel_x, rel_y) rotated by est_robot_yaw gives map offset
        z_theta = wrap_angle(myaw + math.pi - rel_yaw_base)
        c, s = math.cos(z_theta), math.sin(z_theta)
        z_x = mx - (c * rel_x_base - s * rel_y_base)
        z_y = my - (s * rel_x_base + c * rel_y_base)

        y_res = np.array([z_x - self.x, z_y - self.y, wrap_angle(z_theta - self.theta)], dtype=np.float64)
        H = np.zeros((3, 4), dtype=np.float64)
        H[0, 0] = 1.0
        H[1, 1] = 1.0
        H[2, 2] = 1.0

        r_scale = max(0.25, 1.5 - confidence)
        R = np.diag([0.003 * r_scale, 0.003 * r_scale, 0.004 * r_scale])
        S = H @ self.P @ H.T + R
        K = self.P @ H.T @ np.linalg.inv(S)
        dx = K @ y_res
        self.x += float(dx[0])
        self.y += float(dx[1])
        self.theta = wrap_angle(self.theta + float(dx[2]))
        self.b_gz += float(dx[3])
        self.P = (np.eye(4) - K @ H) @ self.P
        self.last_aruco_id = int(marker_id)
        return self.x, self.y, self.theta
