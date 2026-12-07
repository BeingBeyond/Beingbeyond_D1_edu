"""Public-facing OpenCV dashboard for the D1 autonomous handshake demo."""

from collections import deque
from datetime import datetime
import math

import cv2
import numpy as np


LAYOUT_WIDTH = 1600
LAYOUT_HEIGHT = 900
DASHBOARD_WIDTH = 1920
DASHBOARD_HEIGHT = 1080

HAND_CONNECTIONS = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
)

STATE_ORDER = (
    "HOME_WAIT",
    "SEARCH",
    "APPROACH",
    "SHAKE_CLOSE",
    "WAIT_CLOSE",
    "HOLD",
    "RELEASE",
    "RETURN",
)

STATE_DESCRIPTIONS = {
    "HOME_WAIT": "STABILIZING ROBOT AT HOME POSE",
    "SEARCH": "SCANNING FOR THE TARGET HAND",
    "APPROACH": "ALIGNING THE END EFFECTOR",
    "SHAKE_CLOSE": "INITIATING GENTLE HAND CONTACT",
    "WAIT_CLOSE": "CONFIRMING THE GRASP POSITION",
    "HOLD": "PERFORMING THE HANDSHAKE MOTION",
    "RELEASE": "OPENING HAND - PLEASE WAIT",
    "RELEASE_BLOCKED": "HAND OPENING NOT CONFIRMED",
    "RETURN": "RETURNING TO THE READY POSE",
}

BG_TOP = np.array([24, 15, 8], dtype=np.float32)
BG_BOTTOM = np.array([9, 6, 4], dtype=np.float32)
PANEL_FILL = (24, 20, 16)
PANEL_EDGE = (78, 67, 48)
TEXT_MAIN = (238, 244, 248)
TEXT_DIM = (145, 157, 166)
CYAN = (255, 222, 34)
CYAN_DIM = (115, 88, 17)
MAGENTA = (230, 74, 224)
GREEN = (112, 236, 91)
AMBER = (52, 194, 255)
RED = (80, 80, 255)


def _finite_float(value):
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _finite_vector(value, size=3):
    if value is None:
        return None
    array = np.asarray(value, dtype=float).reshape(-1)
    if array.size < size or not np.all(np.isfinite(array[:size])):
        return None
    return array[:size]


def _safe_int(value, default=0):
    number = _finite_float(value)
    return int(number) if number is not None else int(default)


def _normalize(vector, eps=1e-8):
    vector = np.asarray(vector, dtype=float)
    norm = float(np.linalg.norm(vector))
    if not np.all(np.isfinite(vector)) or norm < eps:
        return None
    return vector / norm


class PublicDashboard:
    """Compose a fixed-size public dashboard without touching robot state."""

    def __init__(self, width=DASHBOARD_WIDTH, height=DASHBOARD_HEIGHT, history_size=150):
        self.width = int(width)
        self.height = int(height)
        if (self.width, self.height) != (DASHBOARD_WIDTH, DASHBOARD_HEIGHT):
            raise ValueError("The public dashboard uses a fixed 1920x1080 display")

        self._background = self._build_background()
        self._history = {
            "distance": deque(maxlen=history_size),
            "depth": deque(maxlen=history_size),
            "confidence": deque(maxlen=history_size),
            "fps": deque(maxlen=history_size),
        }

        rx = math.radians(18.0)
        ry = math.radians(-28.0)
        rot_x = np.array(
            [[1.0, 0.0, 0.0],
             [0.0, math.cos(rx), -math.sin(rx)],
             [0.0, math.sin(rx), math.cos(rx)]],
            dtype=float,
        )
        rot_y = np.array(
            [[math.cos(ry), 0.0, math.sin(ry)],
             [0.0, 1.0, 0.0],
             [-math.sin(ry), 0.0, math.cos(ry)]],
            dtype=float,
        )
        self._view_rotation = rot_x @ rot_y

    def _build_background(self):
        blend = np.linspace(0.0, 1.0, LAYOUT_HEIGHT, dtype=np.float32)[:, None, None]
        row = BG_TOP[None, None, :] * (1.0 - blend) + BG_BOTTOM[None, None, :] * blend
        background = np.repeat(row, LAYOUT_WIDTH, axis=1).astype(np.uint8)

        for x in range(0, LAYOUT_WIDTH, 80):
            cv2.line(background, (x, 0), (x, LAYOUT_HEIGHT), (18, 17, 14), 1)
        for y in range(0, LAYOUT_HEIGHT, 80):
            cv2.line(background, (0, y), (LAYOUT_WIDTH, y), (18, 17, 14), 1)
        return background

    @staticmethod
    def _panel(canvas, rect, title=None, accent=CYAN):
        x, y, w, h = rect
        cv2.rectangle(canvas, (x, y), (x + w, y + h), PANEL_FILL, -1)
        cv2.rectangle(canvas, (x, y), (x + w, y + h), PANEL_EDGE, 1)
        corner = 18
        for sx, sy in ((x, y), (x + w, y), (x, y + h), (x + w, y + h)):
            dx = corner if sx == x else -corner
            dy = corner if sy == y else -corner
            cv2.line(canvas, (sx, sy), (sx + dx, sy), accent, 2)
            cv2.line(canvas, (sx, sy), (sx, sy + dy), accent, 2)
        if title:
            cv2.putText(
                canvas,
                title,
                (x + 16, y + 27),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.58,
                TEXT_MAIN,
                2,
                cv2.LINE_AA,
            )
            cv2.line(canvas, (x + 15, y + 38), (x + w - 15, y + 38), PANEL_EDGE, 1)

    @staticmethod
    def _format_number(value, pattern):
        value = _finite_float(value)
        return "--" if value is None else pattern.format(value)

    def _draw_header(self, canvas, telemetry, timestamp):
        state = str(telemetry.get("state", "UNKNOWN"))
        fps = self._format_number(telemetry.get("fps"), "{:.1f}")
        clock = datetime.fromtimestamp(timestamp).strftime("%H:%M:%S")

        cv2.putText(
            canvas,
            "HUMAN-ROBOT INTERACTION",
            (28, 38),
            cv2.FONT_HERSHEY_DUPLEX,
            1.12,
            TEXT_MAIN,
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            canvas,
            "HAND POSE & AUTONOMOUS HANDSHAKE",
            (30, 62),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            CYAN,
            1,
            cv2.LINE_AA,
        )

        cv2.circle(canvas, (1135, 34), 6, GREEN, -1)
        cv2.putText(
            canvas,
            "SYSTEM ONLINE",
            (1150, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.56,
            TEXT_MAIN,
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            canvas,
            f"STATE  {state}",
            (1300, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            CYAN,
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            canvas,
            f"LOOP  {fps} FPS    {clock}",
            (1300, 55),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            TEXT_DIM,
            1,
            cv2.LINE_AA,
        )
        cv2.line(canvas, (24, 75), (1576, 75), CYAN_DIM, 1)

    @staticmethod
    def _hand_points(points, dimensions):
        if points is None:
            return None
        array = np.asarray(points, dtype=float)
        if array.shape != (21, dimensions) or not np.all(np.isfinite(array)):
            return None
        return array

    def _draw_camera(
        self,
        canvas,
        frame_bgr,
        hand_points_2d,
        timestamp,
        show_waiting_prompt,
        show_unreachable,
    ):
        panel = (24, 88, 750, 562)
        self._panel(canvas, panel, "LIVE PERCEPTION", CYAN)
        image_rect = (63, 132, 672, 504)
        ix, iy, iw, ih = image_rect

        if frame_bgr is None:
            camera = np.zeros((ih, iw, 3), dtype=np.uint8)
        else:
            source = np.asarray(frame_bgr)
            if source.ndim != 3 or source.shape[2] != 3:
                raise ValueError("frame_bgr must be an HxWx3 image")
            camera = cv2.resize(source, (iw, ih), interpolation=cv2.INTER_LINEAR)

        points = self._hand_points(hand_points_2d, 2)
        if points is not None:
            cv2.putText(camera, "SELECTED HAND", (20, 32), cv2.FONT_HERSHEY_SIMPLEX,
                        0.65, CYAN, 2, cv2.LINE_AA)
            px = np.column_stack((points[:, 0] * iw, points[:, 1] * ih)).astype(int)
            for a, b in HAND_CONNECTIONS:
                cv2.line(camera, tuple(px[a]), tuple(px[b]), (20, 30, 35), 8, cv2.LINE_AA)
                cv2.line(camera, tuple(px[a]), tuple(px[b]), CYAN, 3, cv2.LINE_AA)
            pulse = 1 + int(1.5 * (1.0 + math.sin(timestamp * 5.0)))
            for idx, point in enumerate(px):
                color = MAGENTA if idx in (0, 5, 9, 17) else TEXT_MAIN
                cv2.circle(camera, tuple(point), 4 + pulse, (15, 12, 18), -1, cv2.LINE_AA)
                cv2.circle(camera, tuple(point), 2 + pulse, color, -1, cv2.LINE_AA)

            palm_center = np.mean(px[[0, 5, 9, 17]], axis=0)
            x_axis = _normalize(px[5].astype(float) - px[17])
            y_axis = _normalize(px[9].astype(float) - px[0])
            center = tuple(np.rint(palm_center).astype(int))
            cv2.circle(camera, center, 8, MAGENTA, 2, cv2.LINE_AA)
            for axis, color, label in ((x_axis, RED, "X"), (y_axis, GREEN, "Y")):
                if axis is None:
                    continue
                end = tuple(np.rint(palm_center + 58.0 * axis).astype(int))
                cv2.arrowedLine(camera, center, end, color, 2, cv2.LINE_AA, tipLength=0.20)
                cv2.putText(camera, label, end, cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)

            web = np.rint((px[2] + px[5]) / 2.0).astype(int)
            cv2.drawMarker(camera, tuple(web), AMBER, cv2.MARKER_CROSS, 22, 2, cv2.LINE_AA)
            cv2.putText(
                camera,
                "WEB TARGET",
                (int(web[0]) + 12, max(20, int(web[1]) - 10)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                AMBER,
                1,
                cv2.LINE_AA,
            )

            x0, y0 = np.min(px, axis=0)
            x1, y1 = np.max(px, axis=0)
            pad = 18
            x0, y0 = max(0, x0 - pad), max(0, y0 - pad)
            x1, y1 = min(iw - 1, x1 + pad), min(ih - 1, y1 + pad)
            bracket = 22
            for sx, sy, dx, dy in (
                (x0, y0, bracket, bracket), (x1, y0, -bracket, bracket),
                (x0, y1, bracket, -bracket), (x1, y1, -bracket, -bracket),
            ):
                cv2.line(camera, (sx, sy), (sx + dx, sy), CYAN, 2)
                cv2.line(camera, (sx, sy), (sx, sy + dy), CYAN, 2)
        elif show_waiting_prompt:
            overlay = camera.copy()
            cv2.rectangle(overlay, (0, 0), (iw, ih), (8, 8, 8), -1)
            cv2.addWeighted(overlay, 0.20, camera, 0.80, 0.0, camera)
            cv2.putText(
                camera,
                "PRESENT YOUR RIGHT HAND",
                (190, 275),
                cv2.FONT_HERSHEY_DUPLEX,
                0.80,
                TEXT_MAIN,
                2,
                cv2.LINE_AA,
            )

        if show_unreachable:
            overlay = camera.copy()
            cv2.rectangle(overlay, (0, ih - 112), (iw, ih), (18, 18, 42), -1)
            cv2.addWeighted(overlay, 0.76, camera, 0.24, 0.0, camera)
            cv2.putText(
                camera,
                "HAND OUT OF REACH",
                (170, ih - 63),
                cv2.FONT_HERSHEY_DUPLEX,
                0.88,
                RED,
                2,
                cv2.LINE_AA,
            )
            cv2.putText(
                camera,
                "PLEASE ADJUST YOUR HAND POSITION",
                (157, ih - 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                TEXT_MAIN,
                1,
                cv2.LINE_AA,
            )

        scan_y = int((timestamp * 90.0) % ih)
        cv2.line(camera, (0, scan_y), (iw, scan_y), CYAN_DIM, 1)
        cv2.rectangle(camera, (0, 0), (iw - 1, ih - 1), CYAN_DIM, 1)
        canvas[iy:iy + ih, ix:ix + iw] = camera

    def _project_world(self, points, center, scale):
        rotated = points @ self._view_rotation.T
        projected = np.empty((points.shape[0], 2), dtype=float)
        projected[:, 0] = center[0] + rotated[:, 0] * scale
        projected[:, 1] = center[1] - rotated[:, 1] * scale
        return projected, rotated

    def _draw_idle_radar(self, canvas, rect, timestamp, show_waiting_prompt):
        x, y, w, h = rect
        center = (x + w // 2, y + h // 2 + 5)
        max_radius = min(w, h) // 3
        for radius in range(max_radius // 3, max_radius + 1, max_radius // 3):
            cv2.circle(canvas, center, radius, CYAN_DIM, 1, cv2.LINE_AA)
        angle = timestamp * 1.7
        end = (
            int(center[0] + max_radius * math.cos(angle)),
            int(center[1] + max_radius * math.sin(angle)),
        )
        cv2.line(canvas, center, end, CYAN, 2, cv2.LINE_AA)
        cv2.circle(canvas, center, 4, CYAN, -1, cv2.LINE_AA)
        if show_waiting_prompt:
            cv2.putText(
                canvas,
                "AWAITING HAND POSE",
                (x + 87, y + h - 24),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                TEXT_DIM,
                1,
                cv2.LINE_AA,
            )

    def _draw_hand_3d(
        self,
        canvas,
        hand_world_points,
        palm_pose,
        timestamp,
        show_waiting_prompt,
    ):
        panel = (790, 88, 380, 330)
        self._panel(canvas, panel, "3D HAND POSE", MAGENTA)
        x, y, w, h = panel
        viewport = (x + 14, y + 45, w - 28, h - 58)
        vx, vy, vw, vh = viewport

        for step in range(1, 6):
            gy = vy + int(step * vh / 6)
            cv2.line(canvas, (vx + 12, gy), (vx + vw - 12, gy), (38, 31, 31), 1)
        for step in range(1, 7):
            gx = vx + int(step * vw / 7)
            cv2.line(canvas, (gx, vy + 12), (gx, vy + vh - 12), (38, 31, 31), 1)

        points = self._hand_points(hand_world_points, 3)
        if points is None:
            self._draw_idle_radar(
                canvas,
                viewport,
                timestamp,
                show_waiting_prompt,
            )
            return

        centered = points - np.mean(points[[0, 5, 9, 17]], axis=0)
        radius = float(np.max(np.linalg.norm(centered, axis=1)))
        if not math.isfinite(radius) or radius < 1e-6:
            self._draw_idle_radar(
                canvas,
                viewport,
                timestamp,
                show_waiting_prompt,
            )
            return

        scale = 0.76 * min(vw, vh) / (2.0 * radius)
        center = np.array([vx + vw * 0.50, vy + vh * 0.50], dtype=float)
        projected, rotated = self._project_world(centered, center, scale)
        projected = np.rint(projected).astype(int)

        finger_colors = (CYAN, AMBER, GREEN, MAGENTA, (255, 155, 80))
        for edge_idx, (a, b) in enumerate(HAND_CONNECTIONS):
            color = finger_colors[min(edge_idx // 4, len(finger_colors) - 1)]
            cv2.line(canvas, tuple(projected[a]), tuple(projected[b]), (20, 18, 24), 8, cv2.LINE_AA)
            cv2.line(canvas, tuple(projected[a]), tuple(projected[b]), color, 3, cv2.LINE_AA)

        depth_order = np.argsort(rotated[:, 2])
        for idx in depth_order:
            pulse = 1 + int(1.2 * (1.0 + math.sin(timestamp * 4.5 + idx * 0.55)))
            cv2.circle(canvas, tuple(projected[idx]), 5 + pulse, (16, 14, 22), -1, cv2.LINE_AA)
            cv2.circle(canvas, tuple(projected[idx]), 2 + pulse, TEXT_MAIN, -1, cv2.LINE_AA)

        pose_rotation = None
        pose_rpy = None
        if isinstance(palm_pose, dict):
            candidate = np.asarray(palm_pose.get("rotation"), dtype=float)
            if candidate.shape == (3, 3) and np.all(np.isfinite(candidate)):
                pose_rotation = candidate
            candidate_rpy = _finite_vector(palm_pose.get("rpy_deg"), size=3)
            if candidate_rpy is not None:
                pose_rpy = candidate_rpy

        if pose_rotation is not None:
            origin = np.zeros(3, dtype=float)
            axis_length = radius * 0.62
            origin_2d, _ = self._project_world(origin[None, :], center, scale)
            origin_px = tuple(np.rint(origin_2d[0]).astype(int))
            for axis_idx, color, label in ((0, RED, "X"), (1, GREEN, "Y"), (2, CYAN, "Z")):
                endpoint = pose_rotation[:, axis_idx] * axis_length
                endpoint_2d, _ = self._project_world(endpoint[None, :], center, scale)
                end_px = tuple(np.rint(endpoint_2d[0]).astype(int))
                cv2.arrowedLine(canvas, origin_px, end_px, color, 2, cv2.LINE_AA, tipLength=0.18)
                cv2.putText(canvas, label, end_px, cv2.FONT_HERSHEY_SIMPLEX, 0.42, color, 1)

        scan_y = vy + int((timestamp * 55.0) % max(1, vh))
        cv2.line(canvas, (vx, scan_y), (vx + vw, scan_y), (90, 45, 90), 1)
        if pose_rpy is None:
            pose_text = "RPY  -- / -- / --"
        else:
            pose_text = f"RPY  {pose_rpy[0]:+.1f} / {pose_rpy[1]:+.1f} / {pose_rpy[2]:+.1f} DEG"
        cv2.putText(canvas, pose_text, (vx + 10, vy + vh - 22), cv2.FONT_HERSHEY_SIMPLEX, 0.42, TEXT_MAIN, 1)
        cv2.putText(
            canvas,
            "MEDIAPIPE RELATIVE / DISPLAY ONLY",
            (vx + 10, vy + vh - 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.34,
            MAGENTA,
            1,
            cv2.LINE_AA,
        )

    def _draw_state_machine(self, canvas, telemetry, timestamp):
        panel = (790, 434, 380, 216)
        self._panel(canvas, panel, "INTERACTION PIPELINE", CYAN)
        x, y, w, h = panel
        active_state = str(telemetry.get("state", "UNKNOWN"))
        pulse = 2 + int(2 * (1.0 + math.sin(timestamp * 4.0)))

        for idx, state in enumerate(STATE_ORDER):
            row, col = divmod(idx, 4)
            cx = x + 48 + col * 94
            cy = y + 72 + row * 61
            if col < 3:
                cv2.line(canvas, (cx + 15, cy), (cx + 79, cy), PANEL_EDGE, 1)
            active = state == active_state
            color = CYAN if active else PANEL_EDGE
            cv2.circle(canvas, (cx, cy), 12 + (pulse if active else 0), color, 1, cv2.LINE_AA)
            cv2.circle(canvas, (cx, cy), 5, color, -1, cv2.LINE_AA)
            label = state.replace("_", " ")
            cv2.putText(
                canvas,
                label,
                (cx - 38, cy + 27),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.30,
                TEXT_MAIN if active else TEXT_DIM,
                1,
                cv2.LINE_AA,
            )

        unreachable = str(telemetry.get("search_reason", "")).lower() == "unreachable"
        if unreachable:
            description = "HAND DETECTED - TARGET OUT OF REACH"
            description_color = RED
        elif active_state == "SEARCH" and telemetry.get("hand_selected"):
            description = "HAND SELECTED - HOLD STILL"
            description_color = CYAN
        elif active_state == "SEARCH" and telemetry.get("search_reason") == "tracking_lost":
            description = "HAND LOST - PLEASE HOLD YOUR HAND IN VIEW"
            description_color = CYAN
        else:
            description = STATE_DESCRIPTIONS.get(active_state, "MONITORING THE INTERACTION")
            description_color = CYAN
        cv2.putText(
            canvas,
            description,
            (x + 16, y + h - 12),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.37,
            description_color,
            1,
            cv2.LINE_AA,
        )

    def _metric_card(self, canvas, x, y, w, label, value, unit="", accent=CYAN):
        cv2.rectangle(canvas, (x, y), (x + w, y + 58), (31, 26, 22), -1)
        cv2.rectangle(canvas, (x, y), (x + w, y + 58), PANEL_EDGE, 1)
        cv2.rectangle(canvas, (x, y), (x + 3, y + 58), accent, -1)
        cv2.putText(canvas, label, (x + 12, y + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.34, TEXT_DIM, 1, cv2.LINE_AA)
        cv2.putText(canvas, value, (x + 12, y + 45), cv2.FONT_HERSHEY_DUPLEX, 0.68, TEXT_MAIN, 1, cv2.LINE_AA)
        if unit:
            cv2.putText(canvas, unit, (x + w - 52, y + 44), cv2.FONT_HERSHEY_SIMPLEX, 0.34, accent, 1, cv2.LINE_AA)

    def _draw_telemetry(self, canvas, telemetry):
        panel = (1184, 88, 392, 562)
        self._panel(canvas, panel, "LIVE TELEMETRY", AMBER)
        x, y, w, _ = panel
        gap = 10
        card_w = (w - 42) // 2
        left = x + 14
        right = left + card_w + gap

        values = (
            ("HAND CONFIDENCE", self._format_number(telemetry.get("confidence"), "{:.0%}"), "", CYAN),
            ("HAND DEPTH", self._format_number(telemetry.get("depth"), "{:.3f}"), "M", MAGENTA),
            ("EE-HAND DISTANCE", self._format_number(telemetry.get("distance"), "{:.3f}"), "M", AMBER),
            ("LAST IK COST", self._format_number(telemetry.get("ik_cost"), "{:.4f}"), "", RED),
            ("CONTROL LOOP", self._format_number(telemetry.get("fps"), "{:.1f}"), "FPS", GREEN),
            ("HANDSHAKE CYCLES", str(_safe_int(telemetry.get("cycles"))), "", CYAN),
            ("HEAD YAW", self._format_number(telemetry.get("head_yaw_deg"), "{:+.1f}"), "DEG", MAGENTA),
            ("HEAD PITCH", self._format_number(telemetry.get("head_pitch_deg"), "{:+.1f}"), "DEG", MAGENTA),
        )
        for idx, (label, value, unit, accent) in enumerate(values):
            row, col = divmod(idx, 2)
            self._metric_card(canvas, left if col == 0 else right, y + 50 + row * 70, card_w, label, value, unit, accent)

        target = _finite_vector(telemetry.get("target_base"), 3)
        ee = _finite_vector(telemetry.get("ee_position"), 3)
        target_text = "-- / -- / --" if target is None else f"{target[0]:+.2f} / {target[1]:+.2f} / {target[2]:+.2f}"
        ee_text = "-- / -- / --" if ee is None else f"{ee[0]:+.2f} / {ee[1]:+.2f} / {ee[2]:+.2f}"

        base_y = y + 342
        cv2.putText(canvas, "TARGET BASE XYZ  [M]", (left, base_y), cv2.FONT_HERSHEY_SIMPLEX, 0.34, TEXT_DIM, 1)
        cv2.putText(canvas, target_text, (left, base_y + 25), cv2.FONT_HERSHEY_SIMPLEX, 0.48, TEXT_MAIN, 1)
        cv2.putText(canvas, "END EFFECTOR XYZ  [M]", (left, base_y + 60), cv2.FONT_HERSHEY_SIMPLEX, 0.34, TEXT_DIM, 1)
        cv2.putText(canvas, ee_text, (left, base_y + 85), cv2.FONT_HERSHEY_SIMPLEX, 0.48, TEXT_MAIN, 1)

        search_reason = str(telemetry.get("search_reason", "--")).upper()
        confirm = _safe_int(telemetry.get("search_confirm"))
        confirm_total = max(1, _safe_int(telemetry.get("search_confirm_total"), 1))
        occlusion = _safe_int(telemetry.get("occlusion_count"))
        occlusion_total = max(1, _safe_int(telemetry.get("occlusion_total"), 1))
        cv2.putText(canvas, f"VISION  {search_reason}", (left, base_y + 127), cv2.FONT_HERSHEY_SIMPLEX, 0.39, CYAN, 1)
        self._progress_bar(canvas, left, base_y + 144, w - 28, confirm / confirm_total, "TARGET CONFIRM")
        self._progress_bar(canvas, left, base_y + 178, w - 28, occlusion / occlusion_total, "OCCLUSION HOLD", MAGENTA)

    @staticmethod
    def _progress_bar(canvas, x, y, w, progress, label, color=CYAN):
        progress = float(np.clip(progress, 0.0, 1.0))
        cv2.putText(canvas, label, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.31, TEXT_DIM, 1)
        cv2.rectangle(canvas, (x, y + 8), (x + w, y + 17), (40, 34, 30), -1)
        cv2.rectangle(canvas, (x, y + 8), (x + int(w * progress), y + 17), color, -1)

    def _append_history(self, telemetry):
        for name, source in (
            ("distance", "distance"),
            ("depth", "depth"),
            ("confidence", "confidence"),
            ("fps", "fps"),
        ):
            value = _finite_float(telemetry.get(source))
            self._history[name].append(np.nan if value is None else value)

    @staticmethod
    def _sparkline(canvas, rect, values, value_range, color, title, unit="", reference=None):
        x, y, w, h = rect
        cv2.rectangle(canvas, (x, y), (x + w, y + h), PANEL_FILL, -1)
        cv2.rectangle(canvas, (x, y), (x + w, y + h), PANEL_EDGE, 1)
        cv2.putText(canvas, title, (x + 12, y + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.40, TEXT_MAIN, 1, cv2.LINE_AA)

        array = np.asarray(values, dtype=float)
        finite = array[np.isfinite(array)]
        current = "--" if finite.size == 0 else f"{finite[-1]:.3f}{unit}"
        cv2.putText(canvas, current, (x + w - 112, y + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.38, color, 1, cv2.LINE_AA)

        plot_x0, plot_y0 = x + 12, y + 34
        plot_w, plot_h = w - 24, h - 46
        for idx in range(1, 4):
            gy = plot_y0 + int(idx * plot_h / 4)
            cv2.line(canvas, (plot_x0, gy), (plot_x0 + plot_w, gy), (37, 32, 28), 1)

        lo, hi = value_range
        if reference is not None and lo <= reference <= hi:
            ry = plot_y0 + plot_h - int((reference - lo) / (hi - lo) * plot_h)
            cv2.line(canvas, (plot_x0, ry), (plot_x0 + plot_w, ry), CYAN_DIM, 1)

        if len(array) < 2:
            return
        xs = np.linspace(plot_x0, plot_x0 + plot_w, len(array))
        segments = []
        current_segment = []
        for px, value in zip(xs, array):
            if not math.isfinite(float(value)):
                if len(current_segment) >= 2:
                    segments.append(current_segment)
                current_segment = []
                continue
            normalized = float(np.clip((value - lo) / (hi - lo), 0.0, 1.0))
            py = plot_y0 + plot_h - normalized * plot_h
            current_segment.append((int(px), int(py)))
        if len(current_segment) >= 2:
            segments.append(current_segment)
        for segment in segments:
            points = np.asarray(segment, dtype=np.int32)
            cv2.polylines(canvas, [points], False, color, 2, cv2.LINE_AA)

    def _draw_history(self, canvas):
        y = 670
        width = 376
        height = 206
        gap = 16
        charts = (
            ("distance", (0.0, 0.60), AMBER, "EE-HAND DISTANCE", " M", 0.060),
            ("depth", (0.18, 1.20), MAGENTA, "HAND DEPTH", " M", None),
            ("confidence", (0.0, 1.0), CYAN, "DETECTION CONFIDENCE", "", None),
            ("fps", (0.0, 30.0), GREEN, "CONTROL LOOP RATE", " FPS", 25.0),
        )
        for idx, (name, limits, color, title, unit, reference) in enumerate(charts):
            x = 24 + idx * (width + gap)
            self._sparkline(
                canvas,
                (x, y, width, height),
                self._history[name],
                limits,
                color,
                title,
                unit,
                reference,
            )

    def render(
        self,
        frame_bgr,
        telemetry,
        hand_points_2d=None,
        hand_world_points=None,
        palm_pose=None,
        timestamp=None,
    ):
        """Return a native 1920x1080 BGR dashboard image."""
        if not isinstance(telemetry, dict):
            raise TypeError("telemetry must be a dictionary")
        timestamp = float(timestamp) if timestamp is not None else datetime.now().timestamp()
        state = str(telemetry.get("state", "UNKNOWN"))
        show_unreachable = (
            state in ("HOME_WAIT", "SEARCH")
            and str(telemetry.get("search_reason", "")).lower() == "unreachable"
        )
        show_waiting_prompt = (state in ("HOME_WAIT", "SEARCH") and not show_unreachable
                               and not telemetry.get("hand_selected", False))
        canvas = self._background.copy()
        self._append_history(telemetry)
        self._draw_header(canvas, telemetry, timestamp)
        self._draw_camera(
            canvas,
            frame_bgr,
            hand_points_2d,
            timestamp,
            show_waiting_prompt,
            show_unreachable,
        )
        self._draw_hand_3d(
            canvas,
            hand_world_points,
            palm_pose,
            timestamp,
            show_waiting_prompt,
        )
        self._draw_state_machine(canvas, telemetry, timestamp)
        self._draw_telemetry(canvas, telemetry)
        self._draw_history(canvas)

        cv2.putText(
            canvas,
            "[F] FULLSCREEN   [V] DASHBOARD   [Q] EXIT",
            (1195, 70),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.43,
            TEXT_DIM,
            1,
            cv2.LINE_AA,
        )
        output = cv2.resize(
            canvas,
            (self.width, self.height),
            interpolation=cv2.INTER_LANCZOS4,
        )
        # Restore edge contrast after scaling the logical 1600x900 layout to 1080p.
        softened = cv2.GaussianBlur(output, (0, 0), 0.65)
        return cv2.addWeighted(output, 1.22, softened, -0.22, 0.0)
