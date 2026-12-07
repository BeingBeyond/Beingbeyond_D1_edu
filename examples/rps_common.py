"""Camera and hand-tracking helpers for the two rock-paper-scissors examples."""
import importlib.util
import sys
from dataclasses import dataclass, field
from collections import deque, Counter
from pathlib import Path
from typing import Dict, Optional, Tuple

import cv2
import numpy as np

from d1_example_errors import missing_joints_error

EXAMPLES_DIR = Path(__file__).resolve().parent
D1_EDU_DIR = EXAMPLES_DIR.parent
DEX_RETARGETING_DIR = D1_EDU_DIR / "lib" / "dex-retargeting"
DEX_VECTOR_EXAMPLE_DIR = DEX_RETARGETING_DIR / "example" / "vector_retargeting"

sys.path.append(str(DEX_RETARGETING_DIR))
sys.path.append(str(DEX_VECTOR_EXAMPLE_DIR))

from dex_retargeting.constants import RobotName, RetargetingType, HandType, get_default_config_path
from dex_retargeting.retargeting_config import RetargetingConfig
from single_hand_detector import SingleHandDetector


FINGER_ORDER = ("thumb", "index", "middle", "ring", "pinky")


@dataclass(frozen=True)
class StereoCfg:
    device: str = "auto"
    single_width: int = 640
    single_height: int = 480
    fps: int = 30
    fourcc: str = "MJPG"
    swap_lr: bool = False
    view: str = "right"


@dataclass
class StableGesture:
    last_stable: str = "unknown"
    history: deque = field(default_factory=lambda: deque(maxlen=3))
    unknown_count: int = 0

    def update(self, raw: str, stable_frames: int = 2, unknown_reset_frames: int = 3) -> str:
        # Two matching observations in the last three tolerate a dropped frame.
        self.history.append(raw)
        if raw == "unknown":
            self.unknown_count += 1
            if self.unknown_count >= unknown_reset_frames:
                self.last_stable = "unknown"
                self.history.clear()
            return self.last_stable
        self.unknown_count = 0
        counts = Counter(self.history)
        if counts[raw] >= stable_frames:
            self.last_stable = raw
        return self.last_stable


class RpsHandDetector:
    """Select the largest right hand, then track it by wrist position and size."""
    def __init__(self):
        import mediapipe as mp
        self.mp = mp
        self.hands = mp.solutions.hands.Hands(
            static_image_mode=False, max_num_hands=4,
            min_detection_confidence=0.8, min_tracking_confidence=0.8)
        self.target = None
        self.missing_frames = 0

    def detect(self, rgb, image):
        results = self.hands.process(rgb)
        landmarks = results.multi_hand_landmarks or []
        labels = results.multi_handedness or []
        candidates = []
        boxes = []
        for i, (points, handedness) in enumerate(zip(landmarks, labels)):
            xs = [p.x for p in points.landmark]
            ys = [p.y for p in points.landmark]
            box = (min(xs), min(ys), max(xs), max(ys))
            area = max(0, box[2] - box[0]) * max(0, box[3] - box[1])
            wrist = np.array([points.landmark[0].x, points.landmark[0].y])
            right = handedness.classification[0].label == "Left"  # unmirrored input
            boxes.append((i, box, right))
            if right:
                candidates.append((i, wrist, area))

        selected = None
        if self.target is None and candidates:
            selected = max(candidates, key=lambda item: item[2])
        elif self.target is not None and candidates:
            old_wrist, old_area = self.target
            # Limit displacement relative to hand size, with a small minimum for motion.
            nearby = [item for item in candidates
                      if np.linalg.norm(item[1] - old_wrist) < max(0.12, 1.2 * np.sqrt(old_area))
                      and 0.25 < item[2] / max(old_area, 1e-8) < 4.0]
            if nearby:
                selected = min(nearby, key=lambda item: np.linalg.norm(item[1] - old_wrist))
        if selected is None and self.target is not None:
            self.missing_frames += 1
            if self.missing_frames >= 3:
                self.target = None
                self.missing_frames = 0
        elif selected is not None:
            self.target = (selected[1], selected[2])
            self.missing_frames = 0

        h, w = image.shape[:2]
        for i, box, right in boxes:
            active = selected is not None and i == selected[0]
            color = (0, 255, 0) if active else (0, 180, 255)
            SingleHandDetector.draw_skeleton_on_image(image, landmarks[i], style="default")
            x1, y1, x2, y2 = box
            x1, x2 = [max(0, min(w - 1, int(x * w))) for x in (x1, x2)]
            y1, y2 = [max(0, min(h - 1, int(y * h))) for y in (y1, y2)]
            cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
            text = "Playing hand" if active else ("Right" if right else "Left")
            cv2.putText(image, text, (x1, max(20, y1 - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2, cv2.LINE_AA)
        if selected is None:
            if self.target is not None:
                return "unknown", "Tracking hand lost"
            return "unknown", "Please use your right hand" if landmarks else "Place your right hand in view"
        world = results.multi_hand_world_landmarks or []
        if selected[0] >= len(world):
            return "unknown", "Tracking hand lost"
        return classify_landmarks(world[selected[0]]), "Right hand detected"

    def close(self):
        self.hands.close()


def classify_landmarks(landmarks):
    """Classify finger extension using 3D joint angles, independent of robot joints."""
    pts = np.array([(p.x, p.y, p.z) for p in landmarks.landmark])
    palm = max(np.linalg.norm(pts[0] - pts[9]), 1e-8)
    states = []
    for mcp, pip, dip, tip in ((5, 6, 7, 8), (9, 10, 11, 12),
                                (13, 14, 15, 16), (17, 18, 19, 20)):
        u, v = pts[mcp] - pts[pip], pts[dip] - pts[pip]
        denom = np.linalg.norm(u) * np.linalg.norm(v)
        if denom < 1e-8:
            return "unknown"
        angle = np.degrees(np.arccos(np.clip(np.dot(u, v) / denom, -1, 1)))
        # Compare tip and middle joint distances to the wrist, scaled by palm size.
        extension = (np.linalg.norm(pts[tip] - pts[0]) -
                     np.linalg.norm(pts[pip] - pts[0])) / palm
        if angle > 135 or (angle > 115 and extension > 0.20):
            states.append("open")
        elif angle < 125 or extension < 0.05:
            states.append("bent")
        else:
            states.append("unknown")
    if states == ["open"] * 4:
        return "paper"
    if states.count("bent") >= 3 and states[0] != "open" and states[1] != "open":
        return "rock"
    # Ring and little fingers can occlude one another; one clear bent finger
    # is sufficient provided neither is confidently extended.
    if (states[0] == "open" and states[1] == "open"
            and "open" not in states[2:] and "bent" in states[2:]):
        return "scissors"
    return "unknown"



def init_right_hand_retargeting():
    robot_name = RobotName.d1hand

    dex_pkg = importlib.util.find_spec("dex_retargeting")
    if dex_pkg and dex_pkg.origin:
        robot_dir = Path(dex_pkg.origin).absolute().parent.parent / "assets" / "robots" / "hands"
    else:
        robot_dir = DEX_RETARGETING_DIR / "assets" / "robots" / "hands"
    RetargetingConfig.set_default_urdf_dir(str(robot_dir))

    config_path = get_default_config_path(robot_name, RetargetingType.dexpilot, HandType.right)
    return RetargetingConfig.load_from_file(config_path).build()


def retarget_joint_pos(retargeting, joint_pos: np.ndarray) -> np.ndarray:
    retargeting_type = retargeting.optimizer.retargeting_type
    indices = retargeting.optimizer.target_link_human_indices

    if retargeting_type == "POSITION":
        ref_value = joint_pos[indices, :]
    else:
        origin_indices = indices[0, :]
        task_indices = indices[1, :]
        ref_value = joint_pos[task_indices, :] - joint_pos[origin_indices, :]

    return retargeting.retarget(ref_value)


def infer_finger_indices(joint_names) -> Dict[str, Tuple[int, ...]]:
    aliases = {
        "thumb": ("thumb",),
        "index": ("index",),
        "middle": ("middle",),
        "ring": ("ring",),
        "pinky": ("pinky", "little"),
    }
    indices = {finger: [] for finger in FINGER_ORDER}
    for i, name in enumerate(joint_names):
        lname = name.lower()
        for finger, keys in aliases.items():
            if any(key in lname for key in keys):
                indices[finger].append(i)

    missing = [finger for finger, values in indices.items() if not values]
    if missing:
        raise missing_joints_error(missing)
    return {finger: tuple(values) for finger, values in indices.items()}


def finger_bend_scores(qpos: np.ndarray, finger_indices: Dict[str, Tuple[int, ...]]) -> Dict[str, float]:
    scores = {}
    for finger, indices in finger_indices.items():
        values = np.abs(qpos[list(indices)])
        scores[finger] = float(np.max(values))
    return scores


def winning_gesture(human_gesture: str) -> Optional[str]:
    return {
        "rock": "paper",
        "paper": "scissors",
        "scissors": "rock",
    }.get(human_gesture)


def draw_overlay(
    image: np.ndarray,
    fps: float,
    camera,
    human: str,
    robot: Optional[str],
    scores: Optional[Dict[str, float]],
    thresholds: Dict[str, float],
    status: str = "",
    raw: str = "unknown",
) -> np.ndarray:
    out = image.copy()
    lines = [
        f"RIGHT CAMERA | FPS: {fps:.1f}",
        "Use your RIGHT hand",
        status,
        f"Raw: {raw.upper()}",
        f"Human: {human.upper()}",
        f"D1: {robot.upper() if robot else '-'}",
    ]
    if scores is not None:
        score_text = " ".join(
            f"{finger[0]}:{scores[finger]:.2f}/{thresholds[finger]:.2f}"
            for finger in FINGER_ORDER
        )
        lines.append(score_text)
    lines.append("q: quit")

    for i, line in enumerate(lines):
        y = 28 + i * 26
        cv2.putText(out, line, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(out, line, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 1, cv2.LINE_AA)
    return out
