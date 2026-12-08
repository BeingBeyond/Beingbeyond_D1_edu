"""
D1 autonomous handshake demo using the side-by-side USB stereo camera.

Workflow:
1. Move the head and arm to the calibrated HOME_DEG pose.
2. SEARCH for the participant's right hand while the head tracks it.
3. Transform the thumb-index web target into the robot base frame, then use
   inverse kinematics (IK) to calculate the six arm-joint targets for APPROACH.
4. Close the dexterous hand after stable contact confirmation.
5. Perform the handshake motion, release, and return home.

Important parameters:
- HOME_DEG: calibrated starting pose; update it for the physical robot.
- HANDSHAKE_Z_SLOPE: depth-dependent vertical compensation.
- TARGET_HANDEDNESS: "Left" means the human right hand for unmirrored input.
- CONTACT_DIST: grasp-point distance used to initiate hand closure.
- IK_COST_RELAX: diagnostic threshold for reporting IK solution quality.
"""

import argparse
from contextlib import ExitStack
import math
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from d1_example_errors import install_error_hook

if __name__ == "__main__":
    install_error_hook()

from device_detection import resolve_camera_device, resolve_can_iface, resolve_head_arm

import cv2
import numpy as np
from scipy.spatial.transform import Rotation as R
from scipy.optimize import least_squares, linprog, minimize

from beingbeyond_d1_edu_sdk import HeadArmRobot
from beingbeyond_d1_edu_sdk.hand import DexHand
from beingbeyond_d1_edu_sdk.pin_kinematics import D1Kinematics, D1KinematicsConfig
from beingbeyond_d1_edu_sdk.urdf_path import get_default_urdf_path
if __package__:
    from .hand_selection import HandSelector
    from .handshake_dashboard import PublicDashboard
    from .handshake_vision import DEFAULT_CALIBRATION, LatestStereoCamera, StereoDepthCamera
else:
    from hand_selection import HandSelector
    from handshake_dashboard import PublicDashboard
    from handshake_vision import DEFAULT_CALIBRATION, LatestStereoCamera, StereoDepthCamera

try:
    import mediapipe as mp

    MP_AVAILABLE = True
    MP_IMPORT_ERR = ""
except Exception as e:
    mp = None
    MP_AVAILABLE = False
    MP_IMPORT_ERR = str(e)


# ------------------------ Tunable parameters ------------------------
# Head + arm profile: two head joints followed by six arm joints.
HEAD_ARM_SPEED_DEG_S = [120.0] * 8
RETURN_SPEED_DEG_S = [60.0] * 8
HEAD_ARM_ACCEL_DEG_S2 = [math.degrees(1.0)] * 8

# Camera resolution and control/display update rates.
IMG_W, IMG_H = 640, 480
CTRL_HZ = 30.0
PUBLIC_UI_HZ = 30.0
MAX_FRAME_AGE_SEC = 0.35  # Time since OpenCV delivered the stereo pair.
PUBLIC_WINDOW_NAME = "Human-Robot Interaction"

# Head tracking gains, deadband, and command-rate limit.
HEAD_YAW_KP   = 0.0010
HEAD_PITCH_KP = 0.0010
HEAD_MAX_STEP = math.radians(1.5)   # Smaller per-update step reduces overshoot.
HEAD_DEADBAND_PX = 30               # Ignore small pixel error to prevent jitter.
HEAD_CTRL_HZ = 10.0                 # Limit the head motor command rate.
# On this EDU head, negative pitch looks down and positive pitch looks up.
SEARCH_HEAD_PITCH_DEG = -15.0

DEPTH_MIN = 0.18
DEPTH_MAX = 1.20

# The stereo RGB/depth result is expressed in the rectified left-camera
# optical frame.  In the EDU URDF, ``left_eye`` is that camera's physical
# center; the parent ``camera`` link uses different axes and is not an OpenCV
# optical frame.
CAMERA_KINEMATICS_LINK = "left_eye"

# Calibrate the starting pose for the physical robot.
HOME_DEG = [0, -20, 15, -70, 20, 40, 60, 55]


# Normalized dexterous-hand commands.
HAND_OPEN = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
# SDK hand positions are normalized: 0 is open and 1 is closed.
HAND_SHAKE_POSITION = [0.5, 0.3, 0.4, 0.5, 0.6, 0.7]

# Approach and contact thresholds, measured from the robot grasp point.
PRE_CONTACT_DIST = 0.13
CONTACT_DIST = 0.06
CONTACT_STABLE_FRAMES = 2

# Require minimum approach time and progress before contact can trigger.
MIN_APPROACH_SEC = 0.8
MIN_APPROACH_PROGRESS = 0.03

# Legacy depth-dependent corrections are disabled for the calibrated stereo setup.
HANDSHAKE_Z_SLOPE = 0.0
FAR_HAND_Z_LIFT_START_DEPTH_M = 0.50
FAR_HAND_Z_LIFT_SLOPE = 0.0
FAR_HAND_Z_LIFT_MAX_M = 0.0

# Track only one handedness. With unmirrored stereo input, MediaPipe labels
# a human right hand as "Left" and a human left hand as "Right".
TARGET_HANDEDNESS = "Left"

# Diagnostic IK cost threshold and stable frame count.
IK_COST_RELAX = 0.45
IK_PRECHECK_FRAMES = 2

# Base-frame workspace limits reject implausible targets and robot self-detections.
TARGET_RADIUS_MIN = 0.20
TARGET_RADIUS_MAX = 0.90
TARGET_X_MIN = 0.0
TARGET_Z_MIN = 0.10
MAX_REACQUIRE_JUMP = 0.45

# Keep the tracked target through brief occlusions before returning to SEARCH.
OCCLUSION_HOLD_FRAMES = 50

# Hand speed and torque for the handshake grip.
HAND_SHAKE_SPEED = [0.35] * 6
HAND_SHAKE_TORQUE = [0.1] * 6

# Confirm hand closure by joint error, with a timeout fallback.
CLOSE_POS_ERR = 0.10
CLOSE_WAIT_TIMEOUT_SEC = 1.5
RELEASE_OPEN_TOL = 0.10
RELEASE_OPEN_STABLE_FRAMES = 2
RELEASE_WAIT_TIMEOUT_SEC = 4.0
RELEASE_RETRY_INTERVAL_SEC = 0.2
RELEASE_MAX_COMMANDS = 3


# Wait for a stable home pose before starting another cycle.
HOME_SETTLE_FRAMES = 3
HOME_POS_TOL_DEG = 10.0
HOME_WAIT_TIMEOUT_SEC = 2.5

# Maximum Cartesian approach step per control update.
APPROACH_STEP_M = 0.18
ROBOT_GRASP_OFFSET_M = (0.01, 0.0, 0.10)  # ee-local coordinates, metres
PRE_HANDSHAKE_OFFSET_M = np.array([-0.09, -0.09, 0.0])  # link0, for target Y < 0
PRE_HANDSHAKE_SMALL_OFFSET_M = np.array([-0.01, -0.01, 0.0])  # link0, for target Y >= 0
WAYPOINT_REACHED_M = 0.03

# Reachability gate measured from the robot grasp point to the final
# handshake target.  A detected hand beyond this distance stays visible in the
# dashboard, but no head/arm tracking or IK motion is attempted.
MAX_APPROACH_DIST = 0.4

# Require consecutive valid detections before leaving SEARCH.
SEARCH_CONFIRM_FRAMES = 10

# Return home if approach distance does not improve within the timeout.
STUCK_TIMEOUT_SEC = 2.5
STUCK_PROGRESS_THR = 0.008  # Minimum distance improvement in meters.

# Handshake motion parameters.
SHAKE_START_DELAY_SEC = 0.7   # Hold the half-grip visibly before moving.
SHAKE_UP_M = 0.11
SHAKE_DOWN_M = 0.08
SHAKE_CYCLES = 3
SHAKE_HZ = 1.0
SHAKE_TRACKING_LIMIT_M = 0.06
SHAKE_ACCEL_DEG_S2 = 180.0
SHAKE_UPWARD_TRIM = 0.20  # Fraction of the joint-direction amplitude, phased in over beat one.

# Exponential smoothing coefficient for the 3D target.
TARGET_SMOOTH_ALPHA = 0.5

# Convert a list of angles from degrees to radians.
def deg2rad(xs):
    return [math.radians(v) for v in xs]


def camera_device(value):
    """Allow either an OpenCV index (for example 6) or a /dev path."""
    return int(value) if str(value).isdigit() else value


def parse_args():
    parser = argparse.ArgumentParser(
        description="D1 autonomous handshake with USB stereo depth"
    )
    parser.add_argument(
        "--camera",
        type=camera_device,
        default="auto",
        help="Camera index or device path (default: auto detect)",
    )
    parser.add_argument(
        "--calibration",
        type=Path,
        default=DEFAULT_CALIBRATION,
        help="Stereo calibration .npz file",
    )
    parser.add_argument(
        "--swap-lr",
        action="store_true",
        help="Swap the left and right halves of the camera frame",
    )
    parser.add_argument(
        "--arm-dev",
        default="auto",
        help="Head/arm serial device (default: auto detect)",
    )
    parser.add_argument("--can-iface", default="auto", help="Hand CAN interface (default: auto detect)")
    parser.add_argument("--sync-camera", action="store_true", help="Use synchronous camera capture for comparison")
    parser.add_argument(
        "--camera-test",
        action="store_true",
        help="Preview rectified RGB/depth without connecting to the robot",
    )
    return parser.parse_args()


def create_stereo_camera(args):
    camera = StereoDepthCamera(
        device=args.camera,
        calibration_path=args.calibration,
        width=IMG_W,
        height=IMG_H,
        hz=30,
        swap_lr=args.swap_lr,
        min_depth_m=DEPTH_MIN,
        max_depth_m=DEPTH_MAX,
        # 256 covers roughly 0.22 m and farther with this calibration,
        # while retaining more usable horizontal field of view than 320.
        num_disparities=256,
    )
    if getattr(args, "sync_camera", False):
        return camera
    try:
        return LatestStereoCamera(camera)
    except Exception:
        camera.stop()
        raise


def run_camera_test(args):
    """Preview exactly the RGB/depth pair that the handshake loop will use."""
    camera = create_stereo_camera(args)
    print("[CAMERA TEST] Press q or Esc to exit.")
    try:
        while True:
            frame_rgb, depth_m = camera.get_aligned_frames()
            frame_bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)

            depth_u8 = np.zeros(depth_m.shape, dtype=np.uint8)
            valid = depth_m > 0.0
            if np.any(valid):
                scaled = (DEPTH_MAX - depth_m[valid]) / (DEPTH_MAX - DEPTH_MIN)
                depth_u8[valid] = np.clip(scaled * 255.0, 0.0, 255.0).astype(
                    np.uint8
                )
            depth_bgr = cv2.applyColorMap(depth_u8, cv2.COLORMAP_TURBO)
            depth_bgr[~valid] = 0

            valid_ratio = 100.0 * float(np.count_nonzero(valid)) / valid.size
            cv2.putText(
                frame_bgr,
                f"Valid depth: {valid_ratio:.1f}%",
                (10, 28),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (0, 255, 0),
                2,
                cv2.LINE_AA,
            )
            preview = cv2.hconcat([frame_bgr, depth_bgr])
            cv2.imshow("Stereo handshake camera test: RGB | depth", preview)
            if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                break
    finally:
        camera.stop()
        cv2.destroyAllWindows()
    return 0

# Deproject a pixel and depth value into camera coordinates in meters.
def pixel_to_cam(u, v, z, intr):
    return np.array(
        [
            (u - intr.ppx) * z / intr.fx,
            (v - intr.ppy) * z / intr.fy,
            z,
        ],
        dtype=float,
    )


def optical_to_urdf_camera(point_optical):
    """Convert OpenCV optical axes into the EDU URDF ``left_eye`` axes.

    OpenCV uses +x right, +y down, +z forward.  The URDF left-eye frame uses
    +x left, +y up, +z forward, so x and y must be negated.
    """
    x_right, y_down, z_forward = np.asarray(point_optical, dtype=float)
    return np.array([-x_right, -y_down, z_forward], dtype=float)


def hardware_head_to_kinematics(q_head_hardware):
    """Convert EDU head feedback/commands to the URDF joint convention.

    On the physical EDU head, negative pitch looks down.  The supplied URDF
    uses the opposite pitch sign, so camera FK must negate joint 8.  Yaw uses
    the same sign in both conventions.
    """
    q_head_hardware = np.asarray(q_head_hardware, dtype=float).reshape(2)
    return np.array(
        [q_head_hardware[0], -q_head_hardware[1]],
        dtype=float,
    )


# Sample a local depth patch, reject invalid values, and return its median.
def sample_depth(depth_map, u, v, r=7):
    y0, y1 = max(0, v - r), min(IMG_H, v + r + 1)
    x0, x1 = max(0, u - r), min(IMG_W, u + r + 1)
    patch = depth_map[y0:y1, x0:x1]
    valid = patch[(patch > DEPTH_MIN) & (patch < DEPTH_MAX)]
    return float(np.median(valid)) if valid.size > 0 else None


def sample_depth_with_diag(depth_map, u, v, r=7):
    """Sample depth with expanding windows and return diagnostics for SEARCH logs."""
    diag = {
        "r": r,
        "raw_count": 0,
        "valid_count": 0,
        "raw_min": None,
        "raw_med": None,
        "raw_max": None,
    }
    for rr in (r, max(16, r * 2), max(32, r * 4), max(48, r * 6)):
        y0, y1 = max(0, v - rr), min(IMG_H, v + rr + 1)
        x0, x1 = max(0, u - rr), min(IMG_W, u + rr + 1)
        patch = depth_map[y0:y1, x0:x1]
        raw = patch[patch > 0.0]
        valid = raw[(raw > DEPTH_MIN) & (raw < DEPTH_MAX)]
        diag["r"] = rr
        diag["raw_count"] = int(raw.size)
        diag["valid_count"] = int(valid.size)
        if raw.size > 0:
            diag["raw_min"] = float(np.min(raw))
            diag["raw_med"] = float(np.median(raw))
            diag["raw_max"] = float(np.max(raw))
        if valid.size > 0:
            return float(np.median(valid)), diag
    return None, diag

# Compute the handshake target pixel from MediaPipe landmarks. The target is
# the thumb-index web midpoint between thumb MCP (2) and index MCP (5).
def pick_handshake_target_pixel(hand_landmarks):
    ids = [2, 5]
    xs = [hand_landmarks.landmark[i].x for i in ids]
    ys = [hand_landmarks.landmark[i].y for i in ids]
    u = int(np.clip(np.mean(xs) * IMG_W, 0, IMG_W - 1))
    v = int(np.clip(np.mean(ys) * IMG_H, 0, IMG_H - 1))
    return u, v

# Convert one normalized MediaPipe landmark to image pixels.
def landmark_pixel(hand_landmarks, idx):
    lm = hand_landmarks.landmark[idx]
    u = int(np.clip(lm.x * IMG_W, 0, IMG_W - 1))
    v = int(np.clip(lm.y * IMG_H, 0, IMG_H - 1))
    return u, v

# Normalize a finite nonzero vector, otherwise return None.
def _normalized_vector(vec, eps=1e-6):
    vec = np.asarray(vec, dtype=float)
    if not np.all(np.isfinite(vec)):
        return None
    norm = float(np.linalg.norm(vec))
    if norm < eps:
        return None
    return vec / norm

# Estimate palm orientation from MediaPipe world landmarks for display only.
def compute_palm_pose(world_landmarks):
    """Estimate a palm frame in MediaPipe's hand-relative world coordinates."""
    if world_landmarks is None or len(world_landmarks.landmark) < 18:
        return None

    points = np.array(
        [
            [lm.x, lm.y, lm.z]
            for lm in world_landmarks.landmark
        ],
        dtype=float,
    )
    if not np.all(np.isfinite(points)):
        return None

    x_axis = _normalized_vector(points[5] - points[17])
    y_hint = _normalized_vector(points[9] - points[0])
    if x_axis is None or y_hint is None:
        return None

    z_axis = _normalized_vector(np.cross(x_axis, y_hint))
    if z_axis is None:
        return None
    y_axis = _normalized_vector(np.cross(z_axis, x_axis))
    if y_axis is None:
        return None

    rotation = np.column_stack((x_axis, y_axis, z_axis))
    try:
        rpy_deg = R.from_matrix(rotation).as_euler("xyz", degrees=True)
    except ValueError:
        return None

    return {
        "center": np.mean(points[[0, 5, 9, 17]], axis=0),
        "rotation": rotation,
        "rpy_deg": rpy_deg,
    }

def select_pre_offset(target_base):
    """Select a fixed pre-handshake offset from the target's link0 Y coordinate."""
    return (PRE_HANDSHAKE_OFFSET_M if float(target_base[1]) < 0.0
            else PRE_HANDSHAKE_SMALL_OFFSET_M).copy()


def required_approach_progress(initial_distance):
    """Do not require more progress than needed to enter the contact zone."""
    if initial_distance is None:
        return MIN_APPROACH_PROGRESS
    return min(MIN_APPROACH_PROGRESS, max(0.0, initial_distance - CONTACT_DIST))


def should_lock_contact(waypoint_pending, already_locked, distance, feedback_ok):
    return (not waypoint_pending and not already_locked and feedback_ok
            and math.isfinite(distance) and distance < CONTACT_DIST)


def waypoint_completed(waypoint_distance, hand_distance):
    """Proceed when either the pre-position or the hand is already close."""
    return waypoint_distance < WAYPOINT_REACHED_M or hand_distance < CONTACT_DIST


def grasp_in_base(ee_transform):
    """Return the robot grasp point in link0 coordinates."""
    return ee_transform[:3, 3] + ee_transform[:3, :3] @ ROBOT_GRASP_OFFSET_M


def hand_is_open(positions):
    positions = np.asarray(positions, dtype=float)
    return (positions.shape == (6,) and np.all(np.isfinite(positions))
            and np.all(np.abs(positions - np.asarray(HAND_OPEN)) <= RELEASE_OPEN_TOL))


def shake_vertical_offset(t):
    phase = t * SHAKE_HZ
    if phase <= 0 or phase >= SHAKE_CYCLES:
        return 0.0
    ramp = min(1.0, 2.0 * phase, 2.0 * (SHAKE_CYCLES - phase))
    gain = ramp**3 * (10.0 + ramp * (-15.0 + 6.0 * ramp))
    wave = math.sin(2.0 * math.pi * phase)
    return gain * wave * (SHAKE_UP_M if wave >= 0 else SHAKE_DOWN_M)


def plan_shake(kin, head, arm, bounds):
    """Plan from the measured grip pose and reject joint jumps before moving."""
    pose = kin.ee_in_base(head, arm)
    center = grasp_in_base(pose)
    # Use one continuous joint-space direction for both halves of the shake.
    # Maximize vertical travel within the motor profile, with zero first-order
    # lateral motion. Verify the resulting curved path with forward kinematics.
    steps = round(SHAKE_CYCLES / SHAKE_HZ * CTRL_HZ)
    period = SHAKE_CYCLES / SHAKE_HZ / steps
    phase = np.arange(steps + 1) / steps * SHAKE_CYCLES
    ramp = np.clip(np.minimum(phase, SHAKE_CYCLES - phase), 0, 1)
    # Apply the same envelope to position, including the small asymmetric bias.
    sine = np.sin(2 * np.pi * phase)
    bias = (SHAKE_UP_M - SHAKE_DOWN_M) / (2 * SHAKE_UP_M)
    wave = (ramp**3 * (10 - 15*ramp + 6*ramp*ramp)
            * ((1 - bias)*sine + bias))
    wave[[0, -1]] = 0
    # Measured motion consistently sits below the commanded center. Bring in
    # a bounded upward bias smoothly, retaining it through the release sample.
    trim_phase = np.clip(phase, 0, 1)
    wave += SHAKE_UPWARD_TRIM * trim_phase**3 * (10 - 15*trim_phase + 6*trim_phase**2)
    velocity = np.diff(wave) / period
    acceleration = np.diff(np.r_[0, velocity, 0]) / period
    limit = np.minimum(np.radians(HEAD_ARM_SPEED_DEG_S[2:]) / max(abs(velocity)),
                       math.radians(SHAKE_ACCEL_DEG_S2) / max(abs(acceleration)))
    lower, upper = bounds
    lo, hi = -limit, limit
    for amplitude in (wave.min(), wave.max()):
        ends = np.array([(lower-arm)/amplitude, (upper-arm)/amplitude])
        lo, hi = np.maximum(lo, ends.min(axis=0)), np.minimum(hi, ends.max(axis=0))
    if np.any(lo > hi):
        return None
    jac = np.column_stack([(grasp_in_base(kin.ee_in_base(head, arm + axis*1e-5)) - center)/1e-5
                           for axis in np.eye(6)])
    fit = linprog(-jac[2], A_eq=jac[:2], b_eq=[0, 0], bounds=list(zip(lo, hi)), method='highs')
    if not fit.success:
        return None
    # Allocate motion across joints with the endpoint constraints in the
    # optimization. Uniformly shrinking an unconstrained direction loses travel
    # even when other joints still have speed and acceleration to spare.
    rotation = R.from_matrix(pose[:3, :3])
    def margins(direction):
        result = []
        for amplitude in (wave.min(), wave.max()):
            endpoint = kin.ee_in_base(head, arm + amplitude * direction)
            displacement = grasp_in_base(endpoint) - center
            angle = (rotation.inv() * R.from_matrix(endpoint[:3, :3])).magnitude()
            result.extend((1 - np.dot(displacement[:2], displacement[:2]) / .0049**2,
                           1 - (angle / math.radians(9.9))**2,
                           1 - displacement[2] / SHAKE_UP_M,
                           1 + displacement[2] / SHAKE_DOWN_M))
        return np.array(result)

    optimized = minimize(lambda d: -jac[2] @ d, fit.x * 0.5, jac=lambda d: -jac[2],
                         method="SLSQP", bounds=list(zip(lo, hi)),
                         constraints=[dict(type="eq", fun=lambda d: jac[:2] @ d),
                                      dict(type="ineq", fun=margins)],
                         options=dict(maxiter=40, ftol=1e-8))
    direction = optimized.x if optimized.success else fit.x
    for _ in range(8):
        joints = arm + wave[:, None]*direction
        poses = [kin.ee_in_base(head, row) for row in joints]
        xyz = np.array([grasp_in_base(item) for item in poses])
        travel = xyz[:, 2] - center[2]
        tilt = max((R.from_matrix(pose[:3,:3]).inv() * R.from_matrix(item[:3,:3])).magnitude()
                   for item in poses)
        if (travel.max() <= SHAKE_UP_M and -travel.min() <= SHAKE_DOWN_M
                and np.max(np.linalg.norm(xyz[:, :2] - center[:2], axis=1)) <= .005
                and tilt <= math.radians(10)):
            targets = xyz.copy()
            targets[:, :2] = center[:2]
            return travel.max()/SHAKE_UP_M, joints, targets, np.linalg.norm(xyz-targets, axis=1)
        direction *= .8
    return None


def set_head_arm_profile(robot, speed_deg_s):
    robot.set_profile([math.radians(v) for v in speed_deg_s],
                      [math.radians(a) for a in HEAD_ARM_ACCEL_DEG_S2])


def arm_joint_limits(urdf_path):
    root = ET.parse(urdf_path).getroot()
    joints = {joint.get("name"): joint for joint in root.findall("joint")}
    limits = [joints[f"joint_{i}"].find("limit") for i in range(1, 7)]
    return (np.array([float(limit.get("lower")) for limit in limits]),
            np.array([float(limit.get("upper")) for limit in limits]))


def solve_grasp_ik(kin, head, arm, grasp_target, home_orientation, bounds, *, seed=None, orientation_weight=0.025):
    """Match the grasp point while softly preferring the home orientation."""
    reference = R.from_quat(home_orientation)
    lower, upper = bounds
    initial = np.clip(arm if seed is None else seed, lower + 1e-7, upper - 1e-7)

    def residual(candidate):
        pose = kin.ee_in_base(head, candidate)
        rotation = R.from_matrix(pose[:3, :3])
        return np.r_[grasp_in_base(pose) - grasp_target,
                     orientation_weight * (reference.inv() * rotation).as_rotvec(),
                     0.002 * (candidate - arm)]

    result = least_squares(residual, initial, bounds=bounds, max_nfev=250)
    actual = grasp_in_base(kin.ee_in_base(head, result.x))
    return result.x, float(np.linalg.norm(actual - grasp_target))


def ik_solution_valid(joints, cost):
    joints = np.asarray(joints, dtype=float)
    return joints.shape == (6,) and np.all(np.isfinite(joints)) and math.isfinite(cost)


# Reject implausible base-frame targets, including likely robot self-detections.
# target_base x, y, and z represent forward, lateral, and vertical position.
def is_valid_hand_target(target_base):
    x, y, z = (float(value) for value in target_base[:3])
    radius = math.sqrt(x*x + y*y + z*z)
    return (TARGET_RADIUS_MIN < radius < TARGET_RADIUS_MAX
            and x > TARGET_X_MIN and z > TARGET_Z_MIN)


# Check whether all head-arm joints are within tolerance of the home pose.
def is_robot_home(robot, home_q, pos_tol_deg=3.0):
    try:
        q_now = np.asarray(robot.get_positions(), dtype=float)
        if q_now.shape[0] < len(home_q):
            return False
        diff_deg = np.abs(np.degrees(q_now[: len(home_q)] - home_q))
        return bool(np.max(diff_deg) <= pos_tol_deg)
    except Exception:
        return False


def main(args=None):
    if args is None:
        args = parse_args()

    if not args.calibration.expanduser().is_file():
        raise FileNotFoundError(f"Stereo calibration not found: {args.calibration}")
    args.camera = resolve_camera_device(args.camera)
    if args.camera_test:
        return run_camera_test(args)

    if not MP_AVAILABLE:
        raise RuntimeError(f"MediaPipe is unavailable: {MP_IMPORT_ERR}")
    with ExitStack() as stack:
        cam = create_stereo_camera(args)
        stack.callback(cam.stop)
        intrinsics = cam.get_camera_intrinsics()
        hands = mp.solutions.hands.Hands(
            static_image_mode=False, max_num_hands=4, model_complexity=1,
            min_detection_confidence=0.6, min_tracking_confidence=0.5,
        )
        stack.callback(hands.close)
        print("[VISION] MediaPipe hand-landmark tracking is ready.")
        return run_handshake(args, cam, intrinsics, hands, stack)


def run_handshake(args, cam, intrinsics, hands, stack):
    print("\033[91mWARNING: Keep the emergency stop within reach.\033[0m")
    print("\033[91m         Press it immediately if the motion is abnormal.\033[0m\n")

    # Initialize kinematics, the head-arm controller, and the dexterous hand.
    urdf = get_default_urdf_path()
    kin = D1Kinematics(
        D1KinematicsConfig(
            urdf_path=urdf,
            base_link="link0",
            ee_link="ee",
            camera_link=CAMERA_KINEMATICS_LINK,
        )
    )
    joint_bounds = arm_joint_limits(urdf)
    args.arm_dev = resolve_head_arm(args.arm_dev)
    robot = HeadArmRobot(urdf_path=urdf, dev=args.arm_dev, baudrate=1_000_000)
    robot_closed = [False]
    def close_robot():
        if not robot_closed[0]:
            robot.close()
    stack.callback(close_robot)

    print(f"[Profile] Head/arm speed (deg/s): {HEAD_ARM_SPEED_DEG_S}; acceleration (deg/s²): {HEAD_ARM_ACCEL_DEG_S2}")
    set_head_arm_profile(robot, HEAD_ARM_SPEED_DEG_S)

    try:
        can_iface = resolve_can_iface(args.can_iface)
        hand = DexHand(hand_type="right", can_iface=can_iface)
        stack.callback(hand.close_can)
        # Creating the CAN object alone does not prove that the hand controller
        # is replying.  Confirm feedback now so a missing hand cannot silently
        # turn the grip stage into a no-op.
        hand_feedback = None
        hand_feedback_error = None
        for _ in range(3):
            try:
                hand_feedback = np.asarray(hand.read_joint_pos(), dtype=float)
                if hand_feedback.shape[0] >= 6:
                    break
            except Exception as exc:
                hand_feedback_error = exc
                time.sleep(0.1)
        if hand_feedback is None or hand_feedback.shape[0] < 6:
            raise RuntimeError(
                f"No valid dexterous-hand feedback on {can_iface}"
                + (
                    f": {hand_feedback_error}"
                    if hand_feedback_error is not None
                    else ""
                )
            )
        has_hand = True
        print("[HAND] Hand connected.")
    except Exception as exc:
        raise RuntimeError(f"DexHand is unavailable; handshake cannot start: {exc}") from exc

    target_q = deg2rad(HOME_DEG)
    robot.set_positions(target_q)

    # Restore default hand limits and open the hand before starting.
    if has_hand:
        hand.set_speed(speed=[1.0] * 6)
        hand.set_torque(torque=HAND_SHAKE_TORQUE)
        hand.set_joint_pos(HAND_OPEN)

    # Cache the calibrated home orientation as the IK orientation reference.
    q_head_home_hardware, q_arm_home = kin.split_q(np.array(target_q))
    q_head_home = hardware_head_to_kinematics(q_head_home_hardware)
    T_home = kin.ee_in_base(q_head_home, q_arm_home)
    home_quat = R.from_matrix(T_home[:3, :3]).as_quat()



    hand_selector = HandSelector()
    dashboard = PublicDashboard()
    dashboard_visible = True
    dashboard_fullscreen = False
    dashboard_canvas = None
    dashboard_last_t = 0.0
    cv2.namedWindow(PUBLIC_WINDOW_NAME, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(PUBLIC_WINDOW_NAME, 1920, 1080)

    # State machine: HOME_WAIT -> SEARCH -> APPROACH -> SHAKE_CLOSE ->
    # WAIT_CLOSE -> HOLD -> RELEASE -> RETURN -> HOME_WAIT.
    state = "HOME_WAIT"
    running = True
    contact_count = 0
    ik_precheck_count = 0
    close_wait_start = None
    release_wait_start = None
    release_command_sent = False
    release_open_count = 0
    release_command_count = 0
    release_last_command_t = None
    smoothed_target_base = None
    last_valid_target_base = None
    occlusion_hold_count = 0
    track_radius = 8
    home_settle_count = 0
    grasp_cycle_count = 0
    home_wait_t0 = time.time()
    return_profile_active = False
    return_wait_warning_printed = False
    approach_waypoint_pending = False
    approach_pre_offset = None
    contact_lock_target = None
    contact_lock_started = None
    approach_start_t = None
    approach_start_dist = None
    search_confirm_count = 0          # Consecutive valid frames in SEARCH.
    approach_min_dist = float("inf")  # Best distance seen during APPROACH.
    last_progress_t = None            # Last time approach distance improved.
    shake_plan = None
    shake_index = 0
    shake_next_tick = None
    prev_state = state
    last_valid_depth = 0.50  # Latest valid camera depth for Z compensation.
    head_ctrl_t = 0.0        # Timestamp used to rate-limit head tracking.
    last_ik_cost = None
    loop_fps = 0.0
    previous_loop_t = None
    stale_since = None
    stale_hold_sent = False
    # Preserve the last dashboard hand pose during brief approach occlusion.
    last_dashboard_hand_points_2d = None
    last_dashboard_hand_world_points = None
    last_dashboard_palm_pose = None

    print("[READY] Returning home before detection starts. Press q to quit, r to reset, or o to open the hand.")

    try:
        while running:
            loop_t0 = time.time()
            frame_state = state
            loop_period = None
            motion_dist = approach_elapsed = progress = can_contact = required_progress = None
            candidate_target_base = None
            feedback_ok = False
            if previous_loop_t is not None:
                loop_period = loop_t0 - previous_loop_t
                if loop_period > 1e-6:
                    measured_fps = 1.0 / loop_period
                    loop_fps = measured_fps if loop_fps <= 0.0 else 0.85 * loop_fps + 0.15 * measured_fps
            previous_loop_t = loop_t0
            # Read aligned RGB and depth frames. Local median sampling below
            # handles depth noise without adding full-frame filtering latency.
            if frame_state != "HOLD":
                frame_rgb, depth_m = cam.get_aligned_frames(filtered=False)
            capture_time = getattr(cam, "last_frame_capture_monotonic", None)
            frame_age_ms = None
            stale_frame = False
            # Update the target only until the grip phase begins.
            target_px = None
            target_base = None
            hand_count = 0
            detected_labels = []
            selected_label = None
            selected_score = None
            selected_hand_lm = None
            selected_world_lm = None
            sampled_depth = None
            depth_diag = None
            depth_support_pixels = []
            rejected_target_base = None
            search_reason = "no_hand"
            target_reachable = False
            if state in ("HOME_WAIT", "SEARCH", "APPROACH") and contact_lock_target is None:
                # Stereo matching can contain holes on low-texture skin.  Detect on
                # the complete rectified RGB image, then validate the selected hand
                # using local depth samples below.  Masking RGB with sparse stereo
                # depth here would make MediaPipe lose otherwise visible hands.
                result = hands.process(frame_rgb)

                if capture_time is not None:
                    frame_age_ms = (time.monotonic() - capture_time) * 1000
                    stale_frame = frame_age_ms > MAX_FRAME_AGE_SEC * 1000
                if stale_frame:
                    search_reason = "stale_frame"
                else:
                    landmarks = result.multi_hand_landmarks or []
                    labels = result.multi_handedness or []
                    hand_count = len(landmarks)
                    detected_labels = [item.classification[0].label for item in labels
                                       if item.classification]
                    selected_index, acquired = hand_selector.select(
                        result, TARGET_HANDEDNESS, allow_reselection=state in ("HOME_WAIT", "SEARCH")
                    )
                    if acquired:
                        # A new participant must not inherit a previous target or confirmation.
                        smoothed_target_base = None
                        last_valid_target_base = None
                        occlusion_hold_count = 0
                        search_confirm_count = 0
                    if selected_index is not None:
                        selected_hand_lm = landmarks[selected_index]
                        classification = labels[selected_index].classification[0]
                        selected_label = classification.label
                        selected_score = float(classification.score)
                        if (result.multi_hand_world_landmarks
                                and selected_index < len(result.multi_hand_world_landmarks)):
                            selected_world_lm = result.multi_hand_world_landmarks[selected_index]
                        target_px = pick_handshake_target_pixel(selected_hand_lm)
                        depth_support_pixels = [landmark_pixel(selected_hand_lm, idx) for idx in range(21)]
                        track_radius = 8
                        search_reason = "need_depth"
                    elif hand_count:
                        search_reason = "tracking_lost" if hand_selector.target is not None else "wrong_hand"

            # Use measured joints for camera and end-effector poses.
            try:
                # If feedback fails, retain the previous measured/commanded fallback.
                measured_positions, measured_velocities = robot.get_positions_and_velocities()
                q_meas = np.asarray(measured_positions, dtype=float)
                dq = np.asarray(measured_velocities, dtype=float)
                if q_meas.shape == (8,) and dq.shape == (8,) and np.all(np.isfinite(q_meas)) and np.all(np.isfinite(dq)):
                    feedback_ok = True
                    q_head_meas = q_meas[:2]
                    q_arm_meas = q_meas[2:8]
                else:
                    q_head_meas = np.array(target_q[:2])
                    q_arm_meas = np.array(target_q[2:8])
            except Exception as exc:
                q_head_meas = np.array(target_q[:2])
                q_arm_meas = np.array(target_q[2:8])


            # Sample target depth, transform it to the robot base frame, then
            # apply workspace, jump, and smoothing filters.
            if target_px is not None:
                # Prefer the hand-web depth; fall back to landmark depth samples.
                z, depth_diag = sample_depth_with_diag(depth_m, target_px[0], target_px[1], r=track_radius)
                if z is None:
                    support_depths = []
                    support_diags = []
                    for support_u, support_v in depth_support_pixels:
                        support_z, support_diag = sample_depth_with_diag(depth_m, support_u, support_v, r=track_radius)
                        support_diags.append(support_diag)
                        if support_z is not None:
                            support_depths.append(support_z)
                    if support_depths:
                        z = float(np.median(support_depths))
                        depth_diag = max(support_diags, key=lambda item: item["valid_count"])
                        search_reason = "support_depth"
                sampled_depth = z
                if z is not None:
                    search_reason = "need_base_filter"
                    # Pixel/depth deprojection is in the rectified-left frame.
                    # Undo stereo rectification before converting into the
                    # physical left-eye axes used by the EDU URDF.
                    target_cam_rect = pixel_to_cam(
                        target_px[0], target_px[1], z, intrinsics
                    )
                    target_cam_opt = cam.rectified_to_left_optical(target_cam_rect)
                    target_cam_link = optical_to_urdf_camera(target_cam_opt)

                    q_head_kin = hardware_head_to_kinematics(q_head_meas)
                    T_base_cam = kin.camera_in_base(q_head_kin, q_arm_meas)
                    candidate_target_base = (
                        T_base_cam @ np.append(target_cam_link, 1.0)
                    )[:3]

                    if is_valid_hand_target(candidate_target_base):
                        if last_valid_target_base is not None:
                            jump = np.linalg.norm(
                                candidate_target_base - last_valid_target_base
                            )
                        else:
                            jump = 0.0

                        if (last_valid_target_base is None) or (jump < MAX_REACQUIRE_JUMP) or state == "SEARCH":
                            if smoothed_target_base is None:
                                smoothed_target_base = candidate_target_base.copy()
                            else:
                                smoothed_target_base = (
                                    TARGET_SMOOTH_ALPHA * candidate_target_base
                                    + (1.0 - TARGET_SMOOTH_ALPHA) * smoothed_target_base
                                )
                            target_base = smoothed_target_base.copy()
                            last_valid_target_base = target_base.copy()
                            last_valid_depth = z  # Keep depth for dynamic Z compensation.
                            occlusion_hold_count = 0
                            search_reason = "target_ok"
                        else:
                            search_reason = "target_jump"
                            rejected_target_base = candidate_target_base.copy()
                    else:
                        # Keep the detected hand visible, but do not feed an
                        # implausible/out-of-workspace point to head tracking or
                        # IK.  The public dashboard maps this reason to an
                        # explicit OUT OF REACH warning.
                        search_reason = "unreachable"
                        rejected_target_base = candidate_target_base.copy()
                        search_confirm_count = 0
                        last_ik_cost = None
                else:
                    if depth_diag is not None and depth_diag["raw_count"] > 0:
                        search_reason = "depth_out_of_range"
                    else:
                        search_reason = "no_depth"

            if state == "APPROACH" and contact_lock_target is not None:
                target_base = contact_lock_target.copy()
                search_reason = "contact_locked"
            # During approach occlusion, temporarily hold the last valid target.
            if (not stale_frame and target_base is None and last_valid_target_base is not None
                    and state == "APPROACH"):
                if occlusion_hold_count < OCCLUSION_HOLD_FRAMES:
                    target_base = last_valid_target_base.copy()
                    occlusion_hold_count += 1

            q_head_now = q_head_meas
            q_arm_now = q_arm_meas
            q_head_now_kin = hardware_head_to_kinematics(q_head_now)
            T_ee = kin.ee_in_base(q_head_now_kin, q_arm_now)
            ee_p = T_ee[:3, 3]
            grasp_p = grasp_in_base(T_ee)

            # Apply base vertical compensation plus a capped far-distance lift.
            if target_base is not None:
                approach_target = target_base.copy()
                far_z_lift = min(
                    FAR_HAND_Z_LIFT_MAX_M,
                    max(0.0, last_valid_depth - FAR_HAND_Z_LIFT_START_DEPTH_M)
                    * FAR_HAND_Z_LIFT_SLOPE,
                )
                z_offset = HANDSHAKE_Z_SLOPE * last_valid_depth + far_z_lift
                approach_target[2] += z_offset
                dist = float(np.linalg.norm(approach_target - grasp_p))
                target_reachable = bool(dist <= MAX_APPROACH_DIST)
                if not target_reachable and state in ["SEARCH", "APPROACH"]:
                    # Preserve perception and telemetry so the participant can
                    # see that their hand was found.  Only block robot motion.
                    search_reason = "unreachable"
                    search_confirm_count = 0
                    ik_precheck_count = 0
                    last_ik_cost = None
            else:
                approach_target = None
                dist = float("inf")

            if not stale_frame:
                stale_since = None
                stale_hold_sent = False
            elif state == "APPROACH" and last_progress_t is not None:
                last_progress_t = time.time()

            # Track only the accepted in-range hand with the robot head.
            now_t = time.time()
            if (
                target_px is not None
                and target_base is not None
                and target_reachable
                and state in ["SEARCH", "APPROACH"]
                and (now_t - head_ctrl_t) >= 1.0 / HEAD_CTRL_HZ
            ):
                # Rectification can move the optical principal point away from
                # the array midpoint (the supplied calibration has cx≈400).
                # Track toward the calibrated optical axis, not (320, 240).
                err_x = target_px[0] - intrinsics.ppx
                err_y = target_px[1] - intrinsics.ppy
                if abs(err_x) > HEAD_DEADBAND_PX:
                    dq_yaw = -float(
                        np.clip(HEAD_YAW_KP * err_x, -HEAD_MAX_STEP, HEAD_MAX_STEP)
                    )
                    target_q[0] = float(np.clip(target_q[0] + dq_yaw, -1.5, 1.5))
                if abs(err_y) > HEAD_DEADBAND_PX:
                    # A target below the optical center has positive err_y;
                    # negative joint pitch is the physical downward direction.
                    dq_pitch = -float(
                        np.clip(HEAD_PITCH_KP * err_y, -HEAD_MAX_STEP, HEAD_MAX_STEP)
                    )
                    target_q[1] = float(np.clip(target_q[1] + dq_pitch, -0.8, 0.8))
                head_ctrl_t = now_t

            if state == "HOME_WAIT":
                if is_robot_home(robot, target_q, pos_tol_deg=HOME_POS_TOL_DEG):
                    home_settle_count += 1
                else:
                    home_settle_count = 0

                home_wait_expired = (time.time() - home_wait_t0) > HOME_WAIT_TIMEOUT_SEC
                if return_profile_active and home_wait_expired and not return_wait_warning_printed:
                    print("[RETURN] Waiting for the robot to settle at home before the next cycle.")
                    try:
                        actual = np.asarray(robot.get_positions(), dtype=float)
                        if actual.shape != (8,) or not np.all(np.isfinite(actual)):
                            raise ValueError(f"invalid joint feedback: {actual}")
                        errors = np.degrees(actual - np.asarray(target_q))
                        print(f"[RETURN] Joint errors (degrees): {np.round(errors, 1).tolist()}; tolerance: {HOME_POS_TOL_DEG} degrees.")
                    except Exception as exc:
                        print(f"[RETURN] Cannot read joint positions: {exc}")
                    return_wait_warning_printed = True
                if (home_settle_count >= HOME_SETTLE_FRAMES) or (home_wait_expired and not return_profile_active):
                    if return_profile_active:
                        set_head_arm_profile(robot, HEAD_ARM_SPEED_DEG_S)
                        return_profile_active = False
                        print(f"[Profile] Restored working speed: {HEAD_ARM_SPEED_DEG_S} deg/s")
                    state = "SEARCH"
                    contact_count = 0
                    ik_precheck_count = 0
                    smoothed_target_base = None
                    last_valid_target_base = None
                    occlusion_hold_count = 0
                    search_confirm_count = 0
                    # Tilt the head for search while the arm stays at home.
                    target_q[1] = math.radians(SEARCH_HEAD_PITCH_DEG)
                    robot.set_positions(target_q)

            elif state == "SEARCH":
                # In SEARCH, send head-tracking updates while the arm stays still.
                robot.set_positions(target_q)
                if target_base is not None and target_reachable:
                    # Enter APPROACH only after enough consecutive valid frames.
                    search_confirm_count += 1
                    if search_confirm_count >= SEARCH_CONFIRM_FRAMES:
                        state = "APPROACH"
                        approach_waypoint_pending = True
                        contact_lock_target = None
                        contact_lock_started = None
                        approach_pre_offset = select_pre_offset(approach_target)
                        print("[APPROACH] Approaching the hand.")
                        contact_count = 0
                        ik_precheck_count = 0
                        occlusion_hold_count = 0
                        approach_start_t = time.time()
                        approach_start_dist = dist
                        approach_min_dist = float("inf")
                        last_progress_t = time.time()
                else:
                    search_confirm_count = max(0, search_confirm_count - 1)

            elif state == "APPROACH":
                if stale_frame and contact_lock_target is None:
                    if stale_since is None:
                        stale_since = time.monotonic()
                    if feedback_ok and not stale_hold_sent:
                        target_q[:8] = np.r_[q_head_meas, q_arm_meas].tolist()
                        robot.set_positions(target_q)
                        stale_hold_sent = True
                        print("[CAMERA] Stale frame; holding position while waiting for a fresh frame.")
                    if time.monotonic() - stale_since > STUCK_TIMEOUT_SEC:
                        print("[CAMERA] Fresh frames unavailable; returning home.")
                        state = "RETURN"
                # If the participant moves out of the reachable workspace,
                # cancel immediately instead of repeatedly attempting IK.
                elif (
                    target_base is not None
                    and approach_target is not None
                    and not target_reachable
                ):
                    print(
                        "[APPROACH] Hand target is out of reach "
                        f"(dist={dist:.3f}m, limit={MAX_APPROACH_DIST:.3f}m); "
                        "returning home."
                    )
                    state = "RETURN"
                    ik_precheck_count = 0
                    search_confirm_count = 0
                    approach_start_t = None
                    approach_start_dist = None
                    approach_min_dist = float("inf")
                    last_progress_t = None
                # After occlusion hold expires, return to SEARCH and reacquire.
                elif target_base is None or approach_target is None:
                    state = "SEARCH"
                    ik_precheck_count = 0
                    search_confirm_count = 0
                    approach_start_t = None
                    approach_start_dist = None
                    approach_min_dist = float("inf")
                    last_progress_t = None
                else:
                    motion_target = approach_target.copy()
                    if approach_waypoint_pending:
                        motion_target += approach_pre_offset
                        waypoint_dist = float(np.linalg.norm(motion_target - grasp_p))
                        if waypoint_completed(waypoint_dist, dist):
                            approach_waypoint_pending = False
                            motion_target = approach_target.copy()
                            approach_start_t = time.time()
                            approach_start_dist = dist
                            approach_min_dist = float("inf")
                            last_progress_t = time.time()
                            print("[APPROACH] Pre-position complete or hand already close; approaching the hand.")
                    motion_dist = float(np.linalg.norm(motion_target - grasp_p))
                    if should_lock_contact(approach_waypoint_pending, contact_lock_target is not None,
                                           dist, feedback_ok):
                        # Freeze at measured joints before commanding any further approach.
                        contact_lock_target = target_base.copy()
                        contact_lock_started = time.time()
                        target_q[:8] = np.r_[q_head_meas, q_arm_meas].tolist()
                        robot.set_positions(target_q)
                        contact_count = 0
                        print("[CONTACT] Hand detected; preparing to shake.")
                    if contact_lock_target is not None:
                        last_progress_t = time.time()
                        approach_elapsed = 0.0 if approach_start_t is None else time.time() - approach_start_t
                        progress = 0.0 if approach_start_dist is None else max(0.0, approach_start_dist - dist)
                        required_progress = required_approach_progress(approach_start_dist)
                        can_contact = (feedback_ok and approach_elapsed >= MIN_APPROACH_SEC
                                       and progress >= required_progress)
                        contact_count = contact_count + 1 if can_contact and dist < CONTACT_DIST else 0
                        if contact_count >= CONTACT_STABLE_FRAMES:
                            state = "SHAKE_CLOSE"
                            ik_precheck_count = 0
                            print("[CONTACT] Locked target confirmed; closing hand.")
                        elif time.time() - contact_lock_started > STUCK_TIMEOUT_SEC:
                            print("[CONTACT] Could not confirm locked target; returning home.")
                            state = "RETURN"
                    # Measure progress against the active waypoint, not the final hand.
                    if motion_dist < approach_min_dist - STUCK_PROGRESS_THR:
                        approach_min_dist = motion_dist
                        last_progress_t = time.time()
                    stuck = (last_progress_t is not None) and (time.time() - last_progress_t) > STUCK_TIMEOUT_SEC
                    if stuck:
                        print(f"[APPROACH] No progress for {STUCK_TIMEOUT_SEC:.1f}s; returning home.")
                        state = "RETURN"
                        ik_precheck_count = 0
                        search_confirm_count = 0
                        approach_start_t = None
                        approach_start_dist = None
                        approach_min_dist = float("inf")
                        last_progress_t = None

                    if not stuck and contact_lock_target is None and (approach_waypoint_pending or dist >= CONTACT_DIST):
                        # Advance toward the target by at most one Cartesian step.
                        delta = motion_target - grasp_p
                        delta_norm = np.linalg.norm(delta) + 1e-9
                        if delta_norm > PRE_CONTACT_DIST:
                            p_target = grasp_p + (delta / delta_norm) * min(APPROACH_STEP_M, delta_norm)
                        else:
                            p_target = motion_target

                        # Use commanded head angles so IK matches the moving reference frame.
                        q_head_for_ik = hardware_head_to_kinematics(target_q[:2])
                        T_home_now = kin.ee_in_base(q_head_for_ik, q_arm_home)
                        home_quat_now = R.from_matrix(T_home_now[:3, :3]).as_quat()
                        best_q_arm, best_cost = solve_grasp_ik(
                            kin, q_head_for_ik, q_arm_now, p_target,
                            home_quat_now, joint_bounds,
                        )
                        last_ik_cost = float(best_cost)

                        if not ik_solution_valid(best_q_arm, best_cost):
                            print(f"[IK] Invalid solution (cost={best_cost:.4f}); returning home.")
                            state = "RETURN"
                            contact_count = 0
                            ik_precheck_count = 0
                        else:
                            target_q[2:8] = list(best_q_arm)
                            if best_cost < IK_COST_RELAX:
                                ik_precheck_count += 1
                                ik_precheck_count = min(ik_precheck_count, IK_PRECHECK_FRAMES)
                            else:
                                ik_precheck_count = 0

                            robot.set_positions(target_q)

                            approach_elapsed = 0.0 if approach_start_t is None else (time.time() - approach_start_t)
                            if approach_start_dist is None:
                                progress = 0.0
                            else:
                                progress = max(0.0, float(approach_start_dist - dist))

                            required_progress = required_approach_progress(approach_start_dist)
                            can_contact = (
                                approach_elapsed >= MIN_APPROACH_SEC
                                and progress >= required_progress
                            )


            elif state == "SHAKE_CLOSE":
                if has_hand:
                    hand.set_speed(speed=HAND_SHAKE_SPEED)
                    hand.set_torque(torque=HAND_SHAKE_TORQUE)
                    hand.set_joint_pos(HAND_SHAKE_POSITION)
                    print(
                        "[HAND] Contact confirmed; commanding the reference "
                        f"grip {HAND_SHAKE_POSITION}."
                    )
                    close_wait_start = time.time()
                    state = "WAIT_CLOSE"
                else:
                    # Without a hand connection, skip directly to HOLD timing.
                    state = "HOLD"

            elif state == "WAIT_CLOSE":
                close_done = False
                close_timeout = False
                if close_wait_start is not None and (time.time() - close_wait_start) >= CLOSE_WAIT_TIMEOUT_SEC:
                    close_timeout = True

                if has_hand:
                    try:
                        q_hand = np.asarray(hand.read_joint_pos(), dtype=float)
                        q_tgt = np.asarray(HAND_SHAKE_POSITION, dtype=float)
                        if q_hand.shape[0] >= 6:
                            # Mean error in normalized joint positions.
                            err = float(np.mean(np.abs(q_hand[:6] - q_tgt[:6])))
                            close_done = err <= CLOSE_POS_ERR
                    except Exception:
                        pass

                if close_done or close_timeout:
                    result_text = "position reached" if close_done else "timeout fallback"
                    print(f"[HAND] Grip phase complete ({result_text}); starting shake motion.")
                    state = "HOLD"

            elif state == "HOLD":
                if not feedback_ok:
                    state = "RELEASE"
                elif shake_plan is None:
                    shake_plan = plan_shake(kin, q_head_now_kin, q_arm_now, joint_bounds)
                    if shake_plan is None:
                        print("[SHAKE] No feasible trajectory at 1 Hz; releasing hand.")
                        state = "RELEASE"
                    else:
                        scale, joints, targets, errors = shake_plan
                        print(f"[SHAKE] Planned up {(max(point[2] for point in targets) - targets[0][2])*1000:.1f} mm, "
                              f"down {(targets[0][2] - min(point[2] for point in targets))*1000:.1f} mm.", flush=True)
                        robot.set_profile(
                            [math.radians(v) for v in HEAD_ARM_SPEED_DEG_S],
                            [math.radians(SHAKE_ACCEL_DEG_S2)] * 8,
                        )
                        target_q[:2] = q_head_meas.tolist()
                        target_q[2:8] = joints[0].tolist()
                        robot.set_positions(target_q)
                        shake_index = 0
                        shake_next_tick = time.monotonic() + SHAKE_START_DELAY_SEC
                else:
                    _, joints, targets, errors = shake_plan
                    now = time.monotonic()
                    period = SHAKE_CYCLES / SHAKE_HZ / (len(joints) - 1)
                    tracking_error = np.linalg.norm(grasp_p - targets[shake_index])
                    if tracking_error > SHAKE_TRACKING_LIMIT_M:
                        print(f"[SHAKE] Tracking error {tracking_error * 1000:.0f} mm; releasing hand.")
                        state = "RELEASE"
                    elif now >= shake_next_tick and shake_index < len(joints) - 1:
                        # Advance one sample at a time so a late frame cannot skip joint targets.
                        shake_index += 1
                        target_q[2:8] = joints[shake_index].tolist()
                        send_start = time.monotonic()
                        robot.set_positions(target_q)
                        shake_next_tick = send_start + period
                        if shake_index == len(joints) - 1:
                            state = "RELEASE"

            elif state in ("RELEASE", "RELEASE_BLOCKED"):
                if release_wait_start is None:
                    release_wait_start = time.monotonic()
                if not release_command_sent and feedback_ok:
                    # Stop the last shake command at the measured pose before opening.
                    set_head_arm_profile(robot, RETURN_SPEED_DEG_S)
                    target_q[:8] = np.r_[q_head_meas, q_arm_meas].tolist()
                    robot.set_positions(target_q)
                    hand.set_speed(speed=[1.0] * 6)
                    hand.set_torque(torque=HAND_SHAKE_TORQUE)
                    hand.set_joint_pos(HAND_OPEN)
                    release_command_sent = True
                    release_command_count = 1
                    release_last_command_t = time.monotonic()
                    print(f"[RELEASE] Sending open command (1/{RELEASE_MAX_COMMANDS}).")

                if (state == "RELEASE" and release_command_sent
                        and release_command_count < RELEASE_MAX_COMMANDS
                        and time.monotonic() - release_last_command_t >= RELEASE_RETRY_INTERVAL_SEC):
                    hand.set_joint_pos(HAND_OPEN)
                    release_command_count += 1
                    release_last_command_t = time.monotonic()
                    print(f"[RELEASE] Retrying open command ({release_command_count}/{RELEASE_MAX_COMMANDS}).")

                if (state == "RELEASE" and release_command_sent
                        and release_command_count >= RELEASE_MAX_COMMANDS
                        and time.monotonic() - release_last_command_t >= RELEASE_RETRY_INTERVAL_SEC):
                    print("[RELEASE] Open commands sent; returning home.")
                    state = "RETURN"
                elif (state == "RELEASE" and not release_command_sent
                      and time.monotonic() - release_wait_start >= RELEASE_WAIT_TIMEOUT_SEC):
                    state = "RELEASE_BLOCKED"
                    print("[RELEASE] No valid arm feedback; cannot safely start release.")

            elif state == "RETURN":
                set_head_arm_profile(robot, RETURN_SPEED_DEG_S)
                return_profile_active = True
                return_wait_warning_printed = False
                print(f"[Profile] Return speed: {RETURN_SPEED_DEG_S} deg/s")
                target_q[:] = deg2rad(HOME_DEG)
                robot.set_positions(target_q)
                state = "HOME_WAIT"
                home_wait_t0 = time.time()
                smoothed_target_base = None
                last_valid_target_base = None
                contact_lock_target = None
                contact_lock_started = None
                contact_count = 0
                ik_precheck_count = 0
                occlusion_hold_count = 0
                home_settle_count = 0
                grasp_cycle_count += 1
                approach_start_t = None
                approach_start_dist = None
                close_wait_start = None
                release_wait_start = None
                release_command_sent = False
                release_open_count = 0
                release_command_count = 0
                release_last_command_t = None
                search_confirm_count = 0
                approach_min_dist = float("inf")
                last_progress_t = None
                shake_plan = None

            if state != prev_state:
                print(f"[STATE] {state}")
                prev_state = state

            # The public dashboard still needs palm orientation for 3D display.
            selected_palm_pose = compute_palm_pose(selected_world_lm)


            dashboard_now = time.time()
            if (
                dashboard_visible
                and frame_state != "HOLD"
                and (
                    dashboard_canvas is None
                    or (dashboard_now - dashboard_last_t) >= 1.0 / PUBLIC_UI_HZ
                )
            ):
                hand_points_2d = None
                if selected_hand_lm is not None:
                    candidate_2d = np.array(
                        [[lm.x, lm.y] for lm in selected_hand_lm.landmark],
                        dtype=float,
                    )
                    if candidate_2d.shape == (21, 2) and np.all(np.isfinite(candidate_2d)):
                        hand_points_2d = candidate_2d
                        last_dashboard_hand_points_2d = candidate_2d.copy()

                hand_world_points = None
                if selected_world_lm is not None:
                    candidate_world = np.array(
                        [[lm.x, lm.y, lm.z] for lm in selected_world_lm.landmark],
                        dtype=float,
                    )
                    if candidate_world.shape == (21, 3) and np.all(np.isfinite(candidate_world)):
                        hand_world_points = candidate_world
                        last_dashboard_hand_world_points = candidate_world.copy()

                if selected_palm_pose is not None:
                    last_dashboard_palm_pose = selected_palm_pose

                # During brief approach occlusion, keep the last dashboard pose
                # so the prompt does not incorrectly ask for the hand again.
                if state == "APPROACH" and occlusion_hold_count > 0:
                    if hand_points_2d is None and last_dashboard_hand_points_2d is not None:
                        hand_points_2d = last_dashboard_hand_points_2d.copy()
                    if hand_world_points is None and last_dashboard_hand_world_points is not None:
                        hand_world_points = last_dashboard_hand_world_points.copy()
                    if selected_palm_pose is None:
                        selected_palm_pose = last_dashboard_palm_pose

                telemetry = {
                    "state": state,
                    "search_reason": search_reason,
                    "hand_selected": selected_hand_lm is not None,
                    "target_reachable": target_reachable,
                    "reach_limit": MAX_APPROACH_DIST,
                    "distance": dist,
                    "depth": sampled_depth,
                    "confidence": selected_score,
                    "ik_cost": last_ik_cost,
                    "fps": loop_fps,
                    "cycles": grasp_cycle_count,
                    "head_yaw_deg": math.degrees(float(q_head_meas[0])),
                    "head_pitch_deg": math.degrees(float(q_head_meas[1])),
                    "target_base": approach_target,
                    "ee_position": ee_p,
                    "search_confirm": search_confirm_count,
                    "search_confirm_total": SEARCH_CONFIRM_FRAMES,
                    "occlusion_count": occlusion_hold_count,
                    "occlusion_total": OCCLUSION_HOLD_FRAMES,
                }
                public_frame = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
                dashboard_canvas = dashboard.render(
                    public_frame,
                    telemetry,
                    hand_points_2d,
                    hand_world_points,
                    selected_palm_pose,
                    dashboard_now,
                )
                dashboard_last_t = dashboard_now

            if dashboard_visible and dashboard_canvas is not None and frame_state != "HOLD":
                cv2.imshow(PUBLIC_WINDOW_NAME, dashboard_canvas)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                running = False
            elif key == ord("o") and has_hand:
                hand.set_joint_pos(HAND_OPEN)
            elif key == ord("r"):
                set_head_arm_profile(robot, RETURN_SPEED_DEG_S)
                return_profile_active = True
                return_wait_warning_printed = False
                target_q[:] = deg2rad(HOME_DEG)
                robot.set_positions(target_q)
                if has_hand:
                    hand.set_joint_pos(HAND_OPEN)
                state = "HOME_WAIT"
                home_wait_t0 = time.time()
                smoothed_target_base = None
                last_valid_target_base = None
                contact_lock_target = None
                contact_lock_started = None
                contact_count = 0
                ik_precheck_count = 0
                occlusion_hold_count = 0
                home_settle_count = 0
                approach_start_t = None
                approach_start_dist = None
                close_wait_start = None
                release_wait_start = None
                release_command_sent = False
                release_open_count = 0
                release_command_count = 0
                release_last_command_t = None
                search_confirm_count = 0
                approach_min_dist = float("inf")
                last_progress_t = None
                shake_plan = None
            elif key == ord("v"):
                dashboard_visible = not dashboard_visible
                if dashboard_visible:
                    cv2.namedWindow(PUBLIC_WINDOW_NAME, cv2.WINDOW_NORMAL)
                    cv2.resizeWindow(PUBLIC_WINDOW_NAME, 1920, 1080)
                    if dashboard_fullscreen:
                        cv2.setWindowProperty(
                            PUBLIC_WINDOW_NAME,
                            cv2.WND_PROP_FULLSCREEN,
                            cv2.WINDOW_FULLSCREEN,
                        )
                    dashboard_last_t = 0.0
                else:
                    try:
                        cv2.destroyWindow(PUBLIC_WINDOW_NAME)
                    except cv2.error:
                        pass
            elif key == ord("f") and dashboard_visible:
                dashboard_fullscreen = not dashboard_fullscreen
                cv2.setWindowProperty(
                    PUBLIC_WINDOW_NAME,
                    cv2.WND_PROP_FULLSCREEN,
                    cv2.WINDOW_FULLSCREEN if dashboard_fullscreen else cv2.WINDOW_NORMAL,
                )


            dt = time.time() - loop_t0
            sleep_t = max(0.0, (1.0 / CTRL_HZ) - dt)
            if state == "HOLD" and shake_plan is not None and shake_index < len(shake_plan[1]) - 1:
                until_tick = shake_next_tick - time.monotonic()
                if until_tick > 0:
                    sleep_t = min(1.0 / CTRL_HZ, until_tick) if shake_index == 0 else until_tick
                else:
                    sleep_t = 0.0
            time.sleep(sleep_t)

    except KeyboardInterrupt:
        pass
    finally:
        cv2.destroyAllWindows()
        if has_hand:
            try:
                hand.open_hand()
            except Exception:
                pass
        if state in ("RELEASE", "RELEASE_BLOCKED"):
            print("[DONE] Release not confirmed; closing controller without a homing command.")
            robot.close()
        else:
            robot.home_and_close()
        robot_closed[0] = True
        print("[DONE] Autonomous handshake demo exited.")


if __name__ == "__main__":
    main()
