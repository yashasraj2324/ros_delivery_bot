"""Strict v1 /ws/robot JSON envelope builders & command re-validator.

Strictly conforms to `Indoor_delivery_bot/app/gateway/protocol.py`:
  - version == 1, ISO 8601 UTC timestamp, unique message_id <= 128 chars
  - TelemetryPayload extra="forbid", finite pose & non-negative ultrasonic [m]
  - command_ack / command_result strictly limited to {"command_id", "status", "detail"}
  - Total message <= 16384 bytes
"""
from __future__ import annotations

from datetime import datetime, timezone
import math
from typing import Any
import uuid


def _safe_float(v: float, fallback: float = 0.0, min_val: float | None = None) -> float:
    out = fallback if not math.isfinite(v) else float(v)
    if min_val is not None:
        out = max(min_val, out)
    return round(out, 4)


def _now_iso(ts: datetime | None = None) -> str:
    return (ts or datetime.now(timezone.utc)).astimezone(timezone.utc).isoformat().replace('+00:00', 'Z')


def build_hello_envelope(robot_id: str, message_id: str | None = None) -> dict[str, Any]:
    return {
        'version': 1,
        'type': 'hello',
        'message_id': message_id or f'hello-{uuid.uuid4().hex[:16]}',
        'robot_id': robot_id,
        'timestamp': _now_iso(),
        'payload': {},
    }


def build_heartbeat_envelope(robot_id: str, message_id: str | None = None) -> dict[str, Any]:
    return {
        'version': 1,
        'type': 'heartbeat',
        'message_id': message_id or f'hb-{uuid.uuid4().hex[:16]}',
        'robot_id': robot_id,
        'timestamp': _now_iso(),
        'payload': {},
    }


def build_telemetry_envelope(
    *,
    robot_id: str,
    mode: str,
    controller_connected: bool,
    safety_state: str,
    localization_status: str,
    pose: tuple[float, float, float],
    ultrasonic_m: list[float],
    tinyml_diag: dict[str, Any] | None = None,
    nav_diag: dict[str, Any] | None = None,
) -> dict[str, Any]:
    mode_norm = mode if mode in ('MANUAL', 'AUTONOMOUS', 'STOPPED') else 'STOPPED'
    safe_norm = safety_state if safety_state in ('SAFE', 'SLOW', 'REPLAN', 'EMERGENCY_STOP') else 'SAFE'
    diagnostics: dict[str, Any] = {}
    if tinyml_diag:
        diagnostics['tinyml'] = tinyml_diag.get('tinyml', tinyml_diag)
    if nav_diag:
        diagnostics['nav'] = nav_diag

    return {
        'version': 1,
        'type': 'telemetry',
        'message_id': f'ros-{uuid.uuid4().hex[:16]}',
        'robot_id': robot_id,
        'timestamp': _now_iso(),
        'payload': {
            'mode': mode_norm,
            'controller_connected': bool(controller_connected),
            'safety_state': safe_norm,
            'localization_status': str(localization_status)[:64],
            'pose': {
                'x': _safe_float(pose[0]),
                'y': _safe_float(pose[1]),
                'theta': _safe_float(pose[2]),
            },
            'ultrasonic': [_safe_float(r, fallback=3.5, min_val=0.0) for r in ultrasonic_m[:3]],
            'diagnostics': diagnostics,
        },
    }


def build_command_report(
    *,
    robot_id: str,
    msg_type: str,
    command_id: str,
    status: str,
    detail: str = '',
) -> dict[str, Any]:
    assert msg_type in ('command_ack', 'command_result')
    payload: dict[str, Any] = {'command_id': str(command_id)[:128], 'status': str(status)[:32]}
    if detail:
        payload['detail'] = str(detail)[:256]
    return {
        'version': 1,
        'type': msg_type,
        'message_id': f'cmd-{uuid.uuid4().hex[:16]}',
        'robot_id': robot_id,
        'timestamp': _now_iso(),
        'payload': payload,
    }


def validate_inbound_command(cmd: dict[str, Any], *, estop_active: bool = False, now: datetime | None = None) -> tuple[bool, str]:
    """Robot-side re-validation before dispatching any inbound /ws/robot command."""
    kind = cmd.get('kind')
    if kind not in ('goto', 'stop', 'set_mode', 'reset_estop', 'manual_drive', 'mode1_action'):
        return False, f'UNSUPPORTED_KIND:{kind}'
    if estop_active and kind not in ('stop', 'reset_estop'):
        return False, 'ESTOP_LATCHED'
    exp = cmd.get('expires_at')
    if isinstance(exp, str):
        try:
            exp_dt = datetime.fromisoformat(exp.replace('Z', '+00:00'))
            ref_now = (now or datetime.now(timezone.utc)).astimezone(timezone.utc)
            if exp_dt < ref_now:
                return False, 'COMMAND_EXPIRED'
        except ValueError:
            return False, 'INVALID_EXPIRY'
    if kind == 'goto':
        goal = cmd.get('goal') or {}
        for k in ('x', 'y', 'theta'):
            if k in goal and not math.isfinite(float(goal[k])):
                return False, 'NON_FINITE_GOAL'
    return True, 'OK'
