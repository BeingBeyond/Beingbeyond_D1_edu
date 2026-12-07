"""Stereo RGB-D camera used only by the autonomous handshake example.

This module is intentionally separate from ``vision.py`` so it can be added
to the upstream project without replacing the RGB camera helper used by the
other examples.
"""

from dataclasses import dataclass
from pathlib import Path
import threading
import time

import cv2
import numpy as np


DEFAULT_DEVICE = (
    "/dev/v4l/by-id/"
    "usb-SunplusIT_Inc_SPCA2100_PC_Camera-video-index0"
)
DEFAULT_CALIBRATION = Path(__file__).resolve().parent / "stereo_calibration.npz"


@dataclass(frozen=True)
class CameraIntrinsics:
    """Rectified pinhole intrinsics used by the handshake controller."""

    width: int
    height: int
    fx: float
    fy: float
    ppx: float
    ppy: float


class StereoDepthCamera:
    """Rectified RGB-D adapter for a side-by-side USB stereo camera.

    The returned RGB image and depth map share the rectified left-camera pixel
    coordinates. Depth values are expressed in metres; invalid pixels are 0.
    """

    def __init__(
        self,
        device=DEFAULT_DEVICE,
        calibration_path=DEFAULT_CALIBRATION,
        width=640,
        height=480,
        hz=30,
        fourcc="MJPG",
        swap_lr=False,
        min_depth_m=0.18,
        max_depth_m=2.0,
        calibration_unit_to_m=1e-3,
        num_disparities=None,
        block_size=5,
    ):
        self.device = device
        self.calibration_path = Path(calibration_path).expanduser().resolve()
        self.width = int(width)
        self.height = int(height)
        self.hz = int(hz)
        self.fourcc = str(fourcc)
        self.swap_lr = bool(swap_lr)
        self.min_depth_m = float(min_depth_m)
        self.max_depth_m = float(max_depth_m)
        self.calibration_unit_to_m = float(calibration_unit_to_m)
        self.cap = None
        self.last_disparity = None

        if self.min_depth_m <= 0.0 or self.max_depth_m <= self.min_depth_m:
            raise ValueError(
                "Depth range must satisfy 0 < min_depth_m < max_depth_m"
            )
        if self.calibration_unit_to_m <= 0.0:
            raise ValueError("calibration_unit_to_m must be positive")
        if block_size < 3 or block_size % 2 == 0:
            raise ValueError("block_size must be an odd integer >= 3")
        if not self.calibration_path.is_file():
            raise FileNotFoundError(
                f"Stereo calibration not found: {self.calibration_path}"
            )

        with np.load(str(self.calibration_path)) as calibration:
            required = {
                "image_size",
                "map_left_x",
                "map_left_y",
                "map_right_x",
                "map_right_y",
                "projection_left",
                "disparity_to_depth",
                "rectification_left",
                "translation",
            }
            missing = sorted(required.difference(calibration.files))
            if missing:
                raise RuntimeError(
                    "Calibration file is missing arrays: " + ", ".join(missing)
                )

            calibration_size = tuple(
                int(value)
                for value in calibration["image_size"].reshape(-1)[:2]
            )
            if calibration_size != (self.width, self.height):
                raise ValueError(
                    "Calibration/image size mismatch: "
                    f"calibration={calibration_size[0]}x{calibration_size[1]}, "
                    f"requested={self.width}x{self.height}"
                )

            self.left_map_x = calibration["map_left_x"].copy()
            self.left_map_y = calibration["map_left_y"].copy()
            self.right_map_x = calibration["map_right_x"].copy()
            self.right_map_y = calibration["map_right_y"].copy()
            self.q_matrix = calibration["disparity_to_depth"].astype(
                np.float32, copy=True
            )
            self.rectification_left = calibration["rectification_left"].astype(
                np.float64, copy=True
            )
            projection_left = calibration["projection_left"]
            translation = calibration["translation"].reshape(-1)

        self.intrinsics = CameraIntrinsics(
            width=self.width,
            height=self.height,
            fx=float(projection_left[0, 0]),
            fy=float(projection_left[1, 1]),
            ppx=float(projection_left[0, 2]),
            ppy=float(projection_left[1, 2]),
        )

        baseline_m = (
            float(np.linalg.norm(translation)) * self.calibration_unit_to_m
        )
        if num_disparities is None:
            required_disparities = int(
                np.ceil(self.intrinsics.fx * baseline_m / self.min_depth_m)
            )
            num_disparities = max(
                16, ((required_disparities + 15) // 16) * 16
            )
        num_disparities = int(num_disparities)
        if num_disparities <= 0 or num_disparities % 16 != 0:
            raise ValueError(
                "num_disparities must be a positive multiple of 16"
            )
        max_disparities = (self.width // 2 // 16) * 16
        if num_disparities > max_disparities:
            raise ValueError(
                f"num_disparities={num_disparities} is too large for width "
                f"{self.width}; use at most {max_disparities}"
            )
        self.num_disparities = num_disparities
        self.matcher_near_depth_m = (
            self.intrinsics.fx * baseline_m / self.num_disparities
        )

        self.matcher = cv2.StereoSGBM_create(
            minDisparity=0,
            numDisparities=self.num_disparities,
            blockSize=block_size,
            P1=8 * block_size * block_size,
            P2=32 * block_size * block_size,
            disp12MaxDiff=1,
            uniquenessRatio=8,
            speckleWindowSize=80,
            speckleRange=2,
            preFilterCap=63,
            mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY,
        )
        self.start()

    def start(self):
        if self.cap is not None:
            return

        cap = cv2.VideoCapture(self.device, cv2.CAP_V4L2)
        if not cap.isOpened():
            cap.release()
            raise RuntimeError(
                f"Could not open stereo camera: {self.device}. Check "
                "/dev/video* and /dev/v4l/by-id/, then pass --camera to "
                "the demo."
            )

        if self.fourcc.upper() != "NONE":
            if len(self.fourcc) != 4:
                cap.release()
                raise ValueError(
                    "fourcc must have 4 characters, e.g. MJPG or YUYV"
                )
            cap.set(
                cv2.CAP_PROP_FOURCC,
                cv2.VideoWriter_fourcc(*self.fourcc),
            )
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width * 2)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        cap.set(cv2.CAP_PROP_FPS, self.hz)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self.cap = cap

        print("============================================================")
        print("Stereo depth camera opened")
        print("Device:", self.device)
        print("Calibration:", self.calibration_path)
        print("Requested resolution:", self.width * 2, "x", self.height)
        print(
            "Actual resolution:",
            int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            "x",
            int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        )
        print("Disparities:", self.num_disparities)
        print(
            "Configured depth filter:",
            f"{self.min_depth_m:.2f}..{self.max_depth_m:.2f} m;",
            "matcher near limit:",
            f"~{self.matcher_near_depth_m:.2f} m",
        )
        print("============================================================")

    def _read_pair(self):
        if self.cap is None:
            self.start()
        ok, frame = self.cap.read()
        if not ok or frame is None:
            raise RuntimeError("Failed to read a frame from the stereo camera")

        frame_height, frame_width = frame.shape[:2]
        expected_width = self.width * 2
        if frame_height < self.height or frame_width < expected_width:
            raise RuntimeError(
                f"Stereo frame is {frame_width}x{frame_height}; expected at "
                f"least {expected_width}x{self.height}. Check camera FOURCC."
            )

        left = frame[: self.height, : self.width]
        right = frame[: self.height, self.width : expected_width]
        if self.swap_lr:
            left, right = right, left
        return left, right

    def get_aligned_frames(self, raw=False, filtered=False):
        """Return rectified left RGB and its aligned depth map in metres."""
        del filtered
        if raw:
            raise ValueError(
                "StereoDepthCamera does not expose SDK frame objects"
            )

        left_bgr, right_bgr = self._read_pair()
        return self._process_pair(left_bgr, right_bgr)

    def _process_pair(self, left_bgr, right_bgr):
        left_rect_bgr = cv2.remap(
            left_bgr,
            self.left_map_x,
            self.left_map_y,
            cv2.INTER_LINEAR,
        )
        right_rect_bgr = cv2.remap(
            right_bgr,
            self.right_map_x,
            self.right_map_y,
            cv2.INTER_LINEAR,
        )
        left_gray = cv2.cvtColor(left_rect_bgr, cv2.COLOR_BGR2GRAY)
        right_gray = cv2.cvtColor(right_rect_bgr, cv2.COLOR_BGR2GRAY)

        disparity = self.matcher.compute(left_gray, right_gray).astype(
            np.float32
        )
        disparity /= 16.0
        self.last_disparity = disparity

        points_3d = cv2.reprojectImageTo3D(
            disparity,
            self.q_matrix,
            handleMissingValues=False,
        )
        depth_m_raw = points_3d[:, :, 2] * self.calibration_unit_to_m
        valid = (
            np.isfinite(depth_m_raw)
            & (disparity > 0.0)
            & (depth_m_raw >= self.min_depth_m)
            & (depth_m_raw <= self.max_depth_m)
        )
        depth_m = np.zeros((self.height, self.width), dtype=np.float32)
        depth_m[valid] = depth_m_raw[valid]

        left_rect_rgb = cv2.cvtColor(left_rect_bgr, cv2.COLOR_BGR2RGB)
        return left_rect_rgb, depth_m

    def get_camera_intrinsics(self):
        return self.intrinsics

    def rectified_to_left_optical(self, point_rectified):
        """Convert a rectified 3-D point to the physical left optical frame."""
        point_rectified = np.asarray(
            point_rectified, dtype=np.float64
        ).reshape(3)
        return self.rectification_left.T @ point_rectified

    def stop(self):
        if self.cap is None:
            return
        try:
            self.cap.release()
        finally:
            self.cap = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.stop()

    def __del__(self):
        try:
            self.stop()
        except Exception:
            pass


class LatestStereoCamera:
    """Continuously capture and process only the latest available stereo frame.

    The timestamp is when OpenCV returns the frame, not the sensor exposure time.
    RGB and depth always originate from the same captured stereo pair.
    """

    def __init__(self, camera, timeout_s=3.0):
        self.camera = camera
        self.timeout_s = float(timeout_s)
        self.condition = threading.Condition()
        self.stopping = False
        self.error = None
        self.latest_raw = None
        self.latest_result = None
        self.capture_sequence = 0
        self.consumed_sequence = 0
        self.last_frame_capture_monotonic = None
        self.last_frame_sequence = None
        self.capture_thread = threading.Thread(target=self._capture, name="stereo-capture", daemon=True)
        self.process_thread = threading.Thread(target=self._process, name="stereo-depth", daemon=True)
        self.capture_thread.start()
        self.process_thread.start()

    def _fail(self, error):
        with self.condition:
            if not self.stopping:
                self.error = error
            self.condition.notify_all()

    def _capture(self):
        try:
            while True:
                with self.condition:
                    if self.stopping:
                        return
                left, right = self.camera._read_pair()
                captured = time.monotonic()
                with self.condition:
                    if self.stopping:
                        return
                    self.capture_sequence += 1
                    self.latest_raw = (self.capture_sequence, captured, left, right)
                    self.condition.notify_all()
        except Exception as exc:
            self._fail(exc)

    def _process(self):
        processed = 0
        try:
            while True:
                with self.condition:
                    self.condition.wait_for(lambda: self.stopping or self.error is not None or
                                            (self.latest_raw is not None and self.latest_raw[0] > processed))
                    if self.stopping or self.error is not None:
                        return
                    sequence, captured, left, right = self.latest_raw
                rgb, depth = self.camera._process_pair(left, right)
                with self.condition:
                    if self.stopping:
                        return
                    processed = sequence
                    self.latest_result = (sequence, captured, rgb, depth)
                    self.condition.notify_all()
        except Exception as exc:
            self._fail(exc)

    def get_aligned_frames(self, raw=False, filtered=False):
        if raw:
            raise ValueError("StereoDepthCamera does not expose SDK frame objects")
        with self.condition:
            ready = self.condition.wait_for(
                lambda: self.stopping or self.error is not None or
                (self.latest_result is not None and self.latest_result[0] > self.consumed_sequence),
                timeout=self.timeout_s,
            )
            if self.error is not None:
                raise RuntimeError(f"Stereo camera worker failed: {self.error}") from self.error
            if self.stopping:
                raise RuntimeError("Stereo camera has stopped")
            if not ready:
                raise TimeoutError("Timed out waiting for a new stereo frame")
            sequence, captured, rgb, depth = self.latest_result
            self.consumed_sequence = sequence
            self.last_frame_sequence = sequence
            self.last_frame_capture_monotonic = captured
            return rgb, depth

    def get_camera_intrinsics(self):
        return self.camera.get_camera_intrinsics()

    def rectified_to_left_optical(self, point):
        return self.camera.rectified_to_left_optical(point)

    def stop(self):
        with self.condition:
            if self.stopping:
                return
            self.stopping = True
            self.condition.notify_all()
        self.process_thread.join(timeout=3.0)
        self.capture_thread.join(timeout=3.0)
        if self.capture_thread.is_alive() or self.process_thread.is_alive():
            # Avoid releasing an OpenCV capture while another thread is using it.
            print("[CAMERA] Worker did not stop; camera release deferred.")
            return
        self.camera.stop()
