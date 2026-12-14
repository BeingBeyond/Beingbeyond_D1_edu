#!/usr/bin/env python3
"""AVP right wrist/fingers -> real D1. No Isaac Gym dependency.

Default is a hardware-free dry run; --execute immediately connects and moves HOME.
Terminal keys (no Enter): S rebase/start, Space pause, Q stop/exit.
HOME matches example 8's initial head/arm pose; the hand is opened on startup.
No YES/RELEASE prompts. Q/Ctrl+C returns to that HOME, opens the hand, then
releases torque; a second Ctrl+C aborts the return/opening sequence.
There is no collision avoidance. Keep the return path clear and the physical
emergency stop within reach. Unexpected failures do not initiate automatic HOME.
"""
import argparse
from dataclasses import dataclass
import os
from pathlib import Path
import select
import sys
import termios
import threading
import time
import tty
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation


HEAD = ("joint_7_head_yaw", "joint_8_head_pitch")
ARM = tuple("joint_%d" % i for i in range(1, 7))
HAND = ("thumb_cmc_pitch", "thumb_cmc_yaw", "index_mcp_pitch",
        "middle_mcp_pitch", "ring_mcp_pitch", "pinky_mcp_pitch")
AVP_FINGERS = [0, 1, 2, 3, 4, 6, 7, 8, 9, 11, 12, 13, 14, 16, 17, 18, 19, 21, 22, 23, 24]
OPERATOR2AVP_RIGHT = np.array([[0., 0., -1.], [-1., 0., 0.], [0., 1., 0.]])
# examples/8_exo_teleop_real.py: TeleopRealCfg.head_deg + arm_init_deg.
HOME_DEG = (-15., -60., 0., -90., 90., 0., 0., 0.)


class SafetyStop(RuntimeError):
    """Requires a new S/rebase, never automatically resumes."""


class TargetRejected(RuntimeError):
    """Keep the arm still for this target without disabling teleoperation."""


def vector(value, size):
    out = np.asarray(value, dtype=float)
    if out.shape != (size,) or not np.isfinite(out).all():
        raise SafetyStop("关节数据无效 / invalid joint data")
    return out.copy()


def name_indices(source, desired):
    if len(set(source)) != len(source) or len(set(desired)) != len(desired):
        raise ValueError("Duplicate joint names")
    missing = set(desired) - set(source)
    if missing:
        raise ValueError("Missing joints: %s" % sorted(missing))
    return np.array([list(source).index(name) for name in desired], dtype=int)


def read_limits(urdf, names):
    joints = {j.attrib["name"]: j for j in ET.parse(urdf).getroot().findall("joint")}
    limits = np.array([[float(joints[n].find("limit").attrib[k]) for k in ("lower", "upper")]
                       for n in names])
    if not np.isfinite(limits).all() or np.any(limits[:, 1] <= limits[:, 0]):
        raise ValueError("Invalid URDF limits")
    return limits


def check_limits(q, limits, tolerance=0.):
    q = vector(q, len(limits))
    if np.any(q < limits[:, 0] - tolerance) or np.any(q > limits[:, 1] + tolerance):
        raise SafetyStop("超出 URDF 关节限位 / joint limit")
    return np.clip(q, limits[:, 0], limits[:, 1])


def hand_normalized(qpos, retarget_names, hardware_limits):
    # Use the REAL robot's URDF, not the retarget model's range. Their thumb yaw
    # maxima differ (1.54 vs 1.1 rad); stretching would change the physical angle.
    angles = vector(qpos, len(retarget_names))[name_indices(retarget_names, HAND)]
    return np.clip((angles - hardware_limits[:, 0]) /
                   (hardware_limits[:, 1] - hardware_limits[:, 0]), 0., 1.)


def valid_pose(value):
    pose = np.asarray(value, dtype=float)
    if pose.shape == (1, 4, 4):
        pose = pose[0]
    if (pose.shape != (4, 4) or not np.isfinite(pose).all()
            or not np.allclose(pose[3], [0, 0, 0, 1], atol=1e-4)
            or not np.allclose(pose[:3, :3].T @ pose[:3, :3], np.eye(3), atol=0.02)
            or abs(np.linalg.det(pose[:3, :3]) - 1.) > 0.02
            or np.allclose(pose, np.eye(4), atol=1e-8)):
        raise SafetyStop("右手位姿无效 / invalid right wrist")
    return pose.copy()


@dataclass
class Frame:
    wrist: np.ndarray
    fingers: np.ndarray
    received: float


class TrackingWatch:
    """Observe raw-dict replacement, not wrapper identity (get_latest wraps anew).

    Run on a separate thread so a slow IK/serial call cannot refresh stale data.
    avp_stream 2.51 has no hand-tracked flag; reject malformed/zero skeletons.
    A new packet containing the same pose is NOT a network disconnect.
    """
    def __init__(self):
        self.lock = threading.Lock()
        self.raw = None
        self.frame = None
        self.error = "等待右手数据 / waiting for right hand"

    def observe(self, raw, now):
        with self.lock:
            if raw is None or raw is self.raw:
                return
            self.raw = raw  # retain reference, avoid Python id reuse
            try:
                wrist = valid_pose(raw["right_wrist"])
                fingers = np.asarray(raw["right_fingers"], dtype=float)
                if (fingers.shape != (25, 4, 4) or not np.isfinite(fingers).all()
                        or np.max(np.linalg.norm(fingers[:, :3, 3], axis=1)) < 0.01):
                    raise SafetyStop("手指跟踪无效 / invalid finger skeleton")
                self.frame = Frame(wrist, fingers.copy(), now)
                self.error = None
            except (KeyError, TypeError, ValueError, SafetyStop) as exc:
                self.error = str(exc)

    def snapshot(self, now, timeout=0.5):
        with self.lock:
            if self.error:
                raise SafetyStop(self.error)
            if self.frame is None or now - self.frame.received > timeout:
                raise SafetyStop("AVP 断流 / stale tracking")
            return self.frame


def tracking_worker(streamer, watch, stop):
    while not stop.is_set():
        try:
            latest = streamer.get_latest()
            watch.observe(latest.raw if latest is not None else None, time.monotonic())
        except Exception as exc:
            with watch.lock:
                watch.error = "AVP: %s" % exc
        stop.wait(0.005)


class ArmMapping:
    """Controller canonical order is head(2), arm(6); SDK order is name-mapped."""
    def __init__(self, sdk_names):
        if len(sdk_names) != 8:
            raise ValueError("Expected 8 head/arm joints")
        self.indices = name_indices(sdk_names, HEAD + ARM)

    def read(self, sdk_q):
        return vector(sdk_q, 8)[self.indices]

    def write(self, canonical_q):
        out = np.empty(8)
        out[self.indices] = vector(canonical_q, 8)
        return out.tolist()


def pose_error(actual, desired):
    return (np.linalg.norm(actual[:3, 3] - desired[:3, 3]),
            Rotation.from_matrix(desired[:3, :3] @ actual[:3, :3].T).magnitude())


def pose_cost(actual, desired):
    pe, re = pose_error(actual, desired)
    return float(pe * pe + re * re)


class ArmController:
    def __init__(self, kin, limits, scale=0.5, min_z=0.05,
                 max_offset=None):
        self.kin, self.limits = kin, limits
        self.scale, self.min_z, self.max_offset = scale, min_z, max_offset
        # Same frame convention as d1_isaac_control.py.
        self.correction = Rotation.from_euler("xyz", [0, 0, -90], degrees=True).as_matrix()
        self.active = False
        self.ik_status = "paused"
        self.ik_error = (0., 0.)

    def rebase(self, q, wrist):
        q = check_limits(q, self.limits)
        wrist = valid_pose(wrist)
        ee = np.asarray(self.kin.ee_in_base(q[:2], q[2:]), dtype=float)
        if not np.isfinite(ee).all() or ee[2, 3] < self.min_z:
            raise SafetyStop("当前位置低于最小高度；先安全摆好机械臂 / start pose too low")
        self.q_head = q[:2].copy()
        self.last_q = q.copy()
        # Keep the numerical IK iterate separate from feedback-bounded targets,
        # just as the simulation carries its solution into the next frame.
        self.ik_arm = q[2:].copy()
        self.ee_ref, self.wrist_ref = ee.copy(), wrist.copy()
        self.last_wrist = wrist.copy()
        self.active = True
        self.ik_status = "ready"
        self.ik_error = (0., 0.)

    def pause(self):
        self.active = False
        self.ik_status = "paused"

    def propose(self, measured, wrist):
        if not self.active:
            raise SafetyStop("未启动 / paused")
        measured = check_limits(measured, self.limits)
        wrist = valid_pose(wrist)
        dp, dr = pose_error(self.last_wrist, wrist)
        if dp > 0.08 or dr > np.deg2rad(45):
            raise SafetyStop("AVP 位姿跳变 / tracking jump")
        self.last_wrist = wrist.copy()
        delta = self.scale * self.correction @ (wrist[:3, 3] - self.wrist_ref[:3, 3])
        target = self.ee_ref.copy()
        target[:3, 3] += delta
        target[:3, :3] = (self.correction @ wrist[:3, :3] @ self.wrist_ref[:3, :3].T
                          @ self.correction.T @ self.ee_ref[:3, :3])
        if ((self.max_offset is not None and np.linalg.norm(delta) > self.max_offset)
                or target[2, 3] < self.min_z):
            raise TargetRejected("目标超出工作范围 / target outside workspace")
        return self.advance_ik(measured, target)

    def advance_ik(self, measured, target):
        current_pose = self.kin.ee_in_base(self.q_head, self.last_q[2:])
        current_cost = pose_cost(current_pose, target)
        best_arm = self.last_q[2:].copy()
        best_cost = current_cost
        cached_pose = self.kin.ee_in_base(self.q_head, self.ik_arm)
        cached_cost = pose_cost(cached_pose, target)
        if cached_cost < best_cost:
            best_arm, best_cost = self.ik_arm.copy(), cached_cost
        quatpose = np.r_[target[:3, 3], Rotation.from_matrix(target[:3, :3]).as_quat()]
        for _ in range(5):
            pe, re = pose_error(self.kin.ee_in_base(self.q_head, best_arm), target)
            if pe <= 0.002 and re <= 0.02:
                break
            _, q_arm, _, _ = self.kin.ik_ee_quatpose_with_arm_only(
                target_ee_quatpose=quatpose, q_head=self.q_head, q_arm_init=best_arm)
            q_arm = vector(q_arm, 6)
            try:
                # QP numerical tolerance is not a physical joint-limit override.
                q_arm = check_limits(q_arm, self.limits[2:], tolerance=1e-4)
            except SafetyStop:
                break
            cost = pose_cost(self.kin.ee_in_base(self.q_head, q_arm), target)
            if not np.isfinite(cost):
                raise SafetyStop("IK 返回无效结果 / nonfinite IK result")
            if cost >= best_cost - 1e-12:
                break
            best_arm, best_cost = q_arm.copy(), cost
        self.ik_arm = best_arm.copy()
        pe, re = pose_error(self.kin.ee_in_base(self.q_head, best_arm), target)
        self.ik_error = (float(pe), float(re))
        converged = pe <= 0.002 and re <= 0.02
        self.ik_status = "converged" if converged else "iterating"
        # Incomplete convergence is not failure: permit improving, bounded steps
        # and continue from the cached iterate next frame. Reject only no progress.
        if best_cost >= current_cost - 1e-12:
            if converged:
                return self.last_q.copy()
            self.ik_status = "stalled"
            raise TargetRejected("IK 暂无改进，可能接近奇异点或受限位约束 / IK target rejected "
                                 "(%.3f m, %.1f deg)" % (pe, np.rad2deg(re)))
        solution = np.r_[self.q_head, best_arm]
        delta = solution - self.last_q
        moving = np.abs(delta) > 1e-12
        if not np.any(moving):
            return self.last_q.copy()
        # No extra speed*dt ramp: the SDK motor profile controls physical speed.
        # Retain the measured-position lead guard so targets cannot run far ahead
        # of a stalled/lagging motor. One factor preserves the IK direction.
        lead_room = np.deg2rad(8) - np.sign(delta[moving]) * (self.last_q - measured)[moving]
        alpha = min(1., float(np.min(np.maximum(lead_room, 0.) / np.abs(delta[moving]))))
        if alpha <= 1e-12:
            self.ik_status = "waiting_for_motor"
            return self.last_q.copy()
        for _ in range(8):
            command = check_limits(self.last_q + alpha * delta, self.limits)
            pose = self.kin.ee_in_base(command[:2], command[2:])
            if pose[2, 3] >= self.min_z and pose_cost(pose, target) < current_cost - 1e-12:
                return command
            alpha *= 0.5
        self.ik_status = "stalled"
        raise TargetRejected("IK 步进没有改善误差 / no improving bounded IK step")


class Hardware:
    def __init__(self, limits):
        self.arm = self.hand = self.mapping = self.hand_map = None
        self.limits = limits

    def read_raw(self):
        """Fresh feedback without URDF clipping, for recovery-path planning only."""
        q = self.mapping.read(self.arm.get_positions())
        # The SDK's single-turn servo encoding spans approximately [-pi, pi].
        # A plausible out-of-URDF reading can be recovered; corrupt data cannot.
        if np.any(np.abs(q) > np.pi + np.deg2rad(1.)):
            raise SafetyStop("反馈超出单圈编码范围 / implausible encoder feedback")
        return q

    def read(self):
        # Servo feedback is quantized; HOME sits on the +/-90 degree bounds.
        return check_limits(self.read_raw(), self.limits,
                            tolerance=np.deg2rad(0.5))

    def send_arm(self, q):
        self.arm.set_positions(self.mapping.write(check_limits(q, self.limits)))

    def stop_arm(self):
        q = self.read()
        self.send_arm(q)
        return q

    def move_home(self, speed_deg, *, open_hand=True):
        """Same initial pose as example 8, with a checked arrival before AVP control."""
        target = check_limits(np.deg2rad(HOME_DEG), self.limits)
        current = self.read_raw()
        outside = (current < self.limits[:, 0]) | (current > self.limits[:, 1])
        if np.any(outside):
            detail = ["%s=%.2f°" % (name, np.rad2deg(angle))
                      for name, angle, bad in zip(HEAD + ARM, current, outside) if bad]
            print("[HOME RECOVERY] 当前超出 URDF 限位：%s；仅允许回到限位内的 HOME。" % ", ".join(detail))
        # The compiled SDK requires a built-in float, not numpy.float64.
        timeout = float(3. + 2. * np.max(np.abs(target - current)) / np.deg2rad(speed_deg))
        print("[HOME] head_deg=%s arm_deg=%s；开始移动；%s。" %
              (HOME_DEG[:2], HOME_DEG[2:], "手张开" if open_hand else "保持手指姿态"))
        if self.hand is not None and open_hand:
            self.send_hand(np.zeros(6))
        self.send_arm(target)
        reached = self.arm.wait_until_reached(
            self.mapping.write(target), active_joint_indices=range(8),
            pos_tol_deg=5., vel_tol_deg_s=5., timeout_s=timeout)
        current = self.read()
        if reached is None or np.max(np.abs(current - target)) > np.deg2rad(5):
            raise SafetyStop("HOME 未到位，停止启动 / HOME not reached")
        print("[HOME] 已到位。")
        return current

    def read_hand(self):
        # The convenience read_joint_pos() silently allows cached replies. Require
        # a fresh CAN response here, including when rebasing after an interruption.
        raw = self.hand.hand.get_state(need_all_10=False, timeout=0.03, retries=2,
                                       return_last_valid=False)
        raw = vector(np.asarray(raw)[:6], 6)
        low = vector(self.hand.hardware_joint_limit_low, 6)
        high = vector(self.hand.hardware_joint_limit_high, 6)
        if np.any(high <= low) or np.any(raw < low) or np.any(raw > high):
            raise SafetyStop("Invalid hand feedback")
        return (1. - (raw - low) / (high - low))[self.hand_map]

    def send_hand(self, q):
        q = vector(q, 6)
        if np.any(q < 0.) or np.any(q > 1.):
            raise SafetyStop("Invalid hand command")
        out = np.empty(6)
        out[self.hand_map] = q
        self.hand.set_joint_pos(out.tolist())

    def hold(self):
        # Best effort only: communication failures require the physical E-stop.
        if self.arm is not None and self.mapping is not None:
            try:
                self.stop_arm()
            except Exception as exc:
                print("[HOLD FAILED] 无法确认机械臂停止，请使用物理急停:", exc)
        if self.hand is not None and self.hand_map is not None:
            try:
                self.send_hand(self.read_hand())
            except Exception as exc:
                print("[HAND HOLD FAILED] 请检查手部状态:", exc)

    def close(self, *, return_home=False, speed_deg=120.):
        try:
            if return_home and self.arm is not None and self.mapping is not None:
                try:
                    print("[EXIT HOME] 返回示例 8 的 HOME，到位后主动张手；再次 Ctrl+C 可中止。")
                    self.move_home(speed_deg, open_hand=False)
                    if self.hand is not None:
                        print("[EXIT HAND] HOME 已到位，主动张手。")
                        self.hand.open_hand()
                except KeyboardInterrupt:
                    print("[EXIT] 回位/张手已中止，请支撑机械臂；随后释放力矩。")
                    self.hold()
                except Exception as exc:
                    print("[EXIT HOME/HAND FAILED] 回位或张手未完成，请支撑机械臂：", exc)
                    self.hold()
        finally:
            try:
                if self.hand is not None:
                    self.hand.close_can()
            finally:
                if self.arm is not None:
                    # Do not call SDK home=True: its two-stage HOME is different.
                    self.arm.close(home=False)


class Terminal:
    def __enter__(self):
        self.old = termios.tcgetattr(sys.stdin)
        tty.setcbreak(sys.stdin.fileno())
        return self

    def key(self):
        if select.select([sys.stdin], [], [], 0)[0]:
            return os.read(sys.stdin.fileno(), 1).decode("ascii", errors="ignore").lower()
        return ""

    def __exit__(self, *_):
        termios.tcsetattr(sys.stdin, termios.TCSADRAIN, self.old)


def build_retargeting():
    from dex_retargeting.constants import RobotName, RetargetingType, HandType, get_default_config_path
    from dex_retargeting.retargeting_config import RetargetingConfig
    root = Path(__file__).resolve().parents[1] / "lib/dex-retargeting/assets/robots/hands"
    RetargetingConfig.set_default_urdf_dir(str(root))
    cfg = RetargetingConfig.load_from_file(
        get_default_config_path(RobotName.d1hand, RetargetingType.dexpilot, HandType.right),
        override={"add_dummy_free_joint": True})
    return cfg.build()


def retarget_hand(retarget, fingers, hand_limits):
    points = (fingers[:, :3, 3] @ OPERATOR2AVP_RIGHT)[AVP_FINGERS]
    indices = retarget.optimizer.target_link_human_indices
    q = retarget.retarget(points[indices[1]] - points[indices[0]])
    return hand_normalized(q, retarget.joint_names, hand_limits)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ip", default="192.168.70.206", help="Vision Pro IP")
    p.add_argument("--execute", action="store_true", help="connect and move HOME immediately (default: dry run)")
    p.add_argument("--arm-dev", default="auto", help="auto or /dev/serial/by-id/... or /dev/ttyACM0")
    p.add_argument("--arm-baud", type=int, default=1000000)
    p.add_argument("--hand-can", default="auto", help="auto or e.g. can0")
    p.add_argument("--no-hand", action="store_true", help="arm only; do not open CAN")
    p.add_argument("--max-speed", type=float, default=120., help="SDK motor profile deg/s (default 120, maximum 120)")
    p.add_argument("--max-acc", type=float, default=100., help="SDK motor profile deg/s^2 (default 100, maximum 120)")
    p.add_argument("--position-scale", type=float, default=0.5, help="robot/AVP translation ratio")
    p.add_argument("--hz", type=float, default=20.)
    p.add_argument("--min-z", type=float, default=0.05, help="EE min height in robot base frame, metres")
    p.add_argument("--max-offset", type=float, default=None,
                   help="optional EE displacement cap from S reference in metres (default: no extra cap)")
    p.add_argument("--tracking-timeout", type=float, default=0.5, help="stale tracking/command timeout, seconds")
    a = p.parse_args(argv)
    for name, lo, hi in [("max_speed", 0., 120.), ("max_acc", 0., 120.),
                         ("position_scale", 0., 1.), ("hz", 0., 30.),
                         ("tracking_timeout", 0., 1.)]:
        if not lo < getattr(a, name) <= hi:
            p.error("%s must be in (%s, %s]" % (name, lo, hi))
    if not np.isfinite(a.min_z) or a.min_z < 0. or a.arm_baud <= 0:
        p.error("invalid min-z or arm-baud")
    if a.max_offset is not None and (not np.isfinite(a.max_offset) or a.max_offset <= 0.):
        p.error("max-offset must be positive")
    return a


def main(argv=None):
    args = parse_args(argv)
    if not sys.stdin.isatty():
        raise SystemExit("请在交互终端运行，需要 S / Space / Q 键。")
    # No Isaac Gym import here. Load kinematics before any hardware construction.
    from beingbeyond_d1_edu_sdk.pin_kinematics import D1Kinematics, D1KinematicsConfig
    from beingbeyond_d1_edu_sdk.urdf_path import get_default_urdf_path
    urdf = get_default_urdf_path()
    kin = D1Kinematics(D1KinematicsConfig(urdf_path=urdf))
    if tuple(kin.head_joint_names) != HEAD or tuple(kin.arm_joint_names) != ARM:
        raise RuntimeError("Kinematics joint names do not match the D1 model")
    limits, hand_limits = read_limits(urdf, HEAD + ARM), read_limits(urdf, HAND)
    control = ArmController(kin, limits, scale=args.position_scale,
                            min_z=args.min_z, max_offset=args.max_offset)
    retarget = None if args.no_hand else build_retargeting()
    hw = Hardware(limits)
    streamer = thread = None
    stop = threading.Event()
    watch = TrackingWatch()
    q = np.deg2rad(HOME_DEG)  # dry-run mirrors real startup posture
    hand_q = np.zeros(6)
    return_home_on_exit = False
    try:
        if args.execute:
            print("真机模式：立即使能并进入示例 8 的 HOME 姿态、张手；请清空工作区并准备物理急停。")
            print("没有文字确认。S 开始跟随，Space 暂停；Q/Ctrl+C 先回 HOME、张手，再释放力矩，请保持返回路径畅通并确认物品有支撑。")
            sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))
            from device_detection import resolve_head_arm, resolve_can_iface
            from beingbeyond_d1_edu_sdk.head_arm import HeadArmRobot
            port = resolve_head_arm(args.arm_dev, args.arm_baud)
            iface = None if args.no_hand else resolve_can_iface(args.hand_can)
            hw.arm = HeadArmRobot(dev=port, urdf_path=urdf, baudrate=args.arm_baud,
                                  default_vel_rad=float(np.deg2rad(args.max_speed)),
                                  default_acc_rad=float(np.deg2rad(args.max_acc)),
                                  max_retry=2, read_retry=1, reconnect_attempts=0,
                                  write_timeout_s=0.05)
            hw.mapping = ArmMapping(hw.arm.joint_names)
            initial = hw.read_raw()
            # Never command an out-of-limit initial reading or reject recovery
            # merely because it is outside the teleoperation software envelope.
            if np.all(initial >= limits[:, 0]) and np.all(initial <= limits[:, 1]):
                hw.send_arm(initial)
            if not args.no_hand:
                from beingbeyond_d1_edu_sdk.hand import DexHand
                hw.hand = DexHand(hand_type="right", can_iface=iface, baudrate=1000000)
                hw.hand_map = name_indices(hw.hand.joint_names, HAND)
                hand_q = hw.read_hand()
                hw.hand.set_speed([1.0] * 6)  # SDK maximum speed for all six joints.
                # Keep the existing grasp-force setting.
            print("[REAL] arm=%s, hand=%s" % (port, iface or "disabled"))
            q = hw.move_home(args.max_speed)
            if hw.hand is not None:
                hand_q = hw.read_hand()
        else:
            print("[DRY RUN] 仅计算目标；不打开串口或 CAN，不驱动真机。")

        from avp_stream import VisionProStreamer
        streamer = VisionProStreamer(ip=args.ip, record=False, ht_backend="grpc")
        thread = threading.Thread(target=tracking_worker, args=(streamer, watch, stop), daemon=True)
        thread.start()
        print("终端按 S：当前姿态对齐并跟随；Space：暂停；Q：退出。右手需保持在 AVP 可见范围。")
        print("SDK 电机速度 %.1f deg/s；无额外软件速度裁剪；平移比例 %.2f；头部固定。" %
              (args.max_speed, args.position_scale))
        if retarget is not None:
            print("灵巧手：速度满档 1.0，直接跟随重定向目标；抓握力设置不变。")
        last_status, last_hand_feedback = 0., 0.
        target_blocked = False
        last_rejected_log = 0.
        with Terminal() as terminal:
            while True:
                start = time.monotonic()
                key = terminal.key()
                if key == "q":
                    return_home_on_exit = True
                    break
                if key == " ":
                    control.pause()
                    hw.hold()
                    print("[PAUSED] 按 S 重新对齐后继续")
                try:
                    frame = watch.snapshot(time.monotonic(), args.tracking_timeout)
                    if key == "s":
                        control.pause()
                        if retarget is not None:
                            # Warm up torch/retargeting BEFORE enabling arm tracking.
                            retarget_hand(retarget, frame.fingers, hand_limits)
                        if args.execute:
                            hw.hold()
                            q = hw.read()
                            if hw.hand is not None:
                                hand_q = hw.read_hand()
                        frame = watch.snapshot(time.monotonic(), args.tracking_timeout)
                        control.rebase(q, frame.wrist)
                        target_blocked = False
                        # No target motion on this iteration; tracking starts next frame.
                        print("[RUNNING] 已以当前真机/右手姿态对齐")
                        continue
                    if control.active:
                        measured_at = time.monotonic()
                        measured = hw.read() if args.execute else q.copy()
                        if hw.hand is not None and measured_at - last_hand_feedback >= 0.25:
                            hw.read_hand()  # loss of CAN feedback pauses both arm and fingers
                            last_hand_feedback = time.monotonic()
                        try:
                            q_next = control.propose(measured, frame.wrist)
                            target_blocked = False
                        except TargetRejected as exc:
                            if not target_blocked:
                                q = hw.stop_arm() if args.execute else q.copy()
                                control.last_q = q.copy()
                            target_blocked = True
                            q_next = q.copy()
                            if start - last_rejected_log >= 1.:
                                last_rejected_log = start
                                print("[TARGET WAIT] %s；手移回可达位置会继续，无需重新按 S。" % exc)
                        hand_next = hand_q.copy()
                        if retarget is not None:
                            # Follow the current retargeted pose without an extra
                            # software ramp; the hand enforces its hardware speed.
                            hand_next = retarget_hand(retarget, frame.fingers, hand_limits)
                        now = time.monotonic()
                        watch.snapshot(now, args.tracking_timeout)  # recheck after SDK/IK
                        if now - frame.received > args.tracking_timeout or now - measured_at > args.tracking_timeout:
                            raise SafetyStop("控制计算/通信超时 / control cycle timeout")
                        if args.execute:
                            if not target_blocked:
                                hw.send_arm(q_next)
                            if hw.hand is not None:
                                hw.send_hand(hand_next)
                        q, hand_q = q_next, hand_next
                        control.last_q = q.copy()
                    if start - last_status >= 1.:
                        last_status = start
                        print("[%s] arm_deg=%s hand=%s IK=%s (%.1f mm, %.1f deg)" % (
                            "RUN" if control.active else "PAUSED",
                            np.round(np.rad2deg(q[2:]), 1), np.round(hand_q, 2),
                            control.ik_status, control.ik_error[0] * 1000.,
                            np.rad2deg(control.ik_error[1])))
                except Exception as exc:
                    was_active = control.active
                    control.pause()
                    if was_active or key == "s":
                        hw.hold()
                        print("[HOLD] %s；检查后按 S 重新对齐，不会自动恢复。" % exc)
                    elif start - last_status >= 2.:
                        last_status = start
                        print("[WAIT]", exc)
                time.sleep(max(0., 1. / args.hz - (time.monotonic() - start)))
    except KeyboardInterrupt:
        return_home_on_exit = True
        print("\n收到退出请求，准备返回 HOME。")
    finally:
        control.pause()
        if not return_home_on_exit:
            hw.hold()  # failures stop; they must not initiate a homing motion
        try:
            hw.close(return_home=return_home_on_exit, speed_deg=args.max_speed)
        finally:
            stop.set()
            if thread is not None:
                thread.join(timeout=1.)
            if streamer is not None:
                streamer.cleanup()


if __name__ == "__main__":
    main()
