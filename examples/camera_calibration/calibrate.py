#!/usr/bin/env python3
"""Generate a millimetre-based calibration for examples/11_handshake_live.

Requires: Python 3, OpenCV (opencv-python), NumPy.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import cv2
import numpy as np


IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def image_files(folder: Path) -> list[Path]:
    files = sorted(
        (p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES),
        key=lambda p: p.name.lower(),
    )
    if not files:
        raise RuntimeError(f"No calibration images found in {folder}")
    return files


def make_object_points(cols: int, rows: int, square_size: float) -> np.ndarray:
    points = np.zeros((rows * cols, 3), np.float32)
    points[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2)
    points[:, :2] *= square_size
    return points


def select_indexed_pairs(left_files, right_files, start_index=None, end_index=None):
    """Select matching numeric filename suffixes without mixing older captures."""
    def indexed(files):
        result = {}
        for path in files:
            match = re.search(r"(\d+)$", path.stem)
            if match is None:
                raise RuntimeError(f"Image filename needs a numeric suffix: {path.name}")
            index = int(match.group(1))
            if start_index is not None and not start_index <= index <= end_index:
                continue
            if index in result:
                raise RuntimeError(f"Duplicate pair index {index}: {result[index]}, {path}")
            result[index] = path
        return result
    left, right = indexed(left_files), indexed(right_files)
    indices = (set(range(start_index, end_index + 1)) if start_index is not None
               else set(left) | set(right))
    missing_l, missing_r = sorted(indices - left.keys()), sorted(indices - right.keys())
    if missing_l or missing_r:
        raise RuntimeError(f"Unpaired images: missing left={missing_l}, missing right={missing_r}")
    return [left[i] for i in sorted(indices)], [right[i] for i in sorted(indices)]


def detect_pairs(
    left_files: list[Path],
    right_files: list[Path],
    pattern_size: tuple[int, int],
    square_size: float,
) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray], tuple[int, int], list[dict]]:
    if len(left_files) != len(right_files):
        raise RuntimeError(
            f"Left/right image counts differ ({len(left_files)} vs {len(right_files)})."
        )

    criteria = (
        cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER,
        50,
        1e-4,
    )
    object_template = make_object_points(*pattern_size, square_size)
    object_points, left_points, right_points, accepted = [], [], [], []
    image_size = None

    for index, (left_path, right_path) in enumerate(zip(left_files, right_files), 1):
        left = cv2.imread(str(left_path), cv2.IMREAD_GRAYSCALE)
        right = cv2.imread(str(right_path), cv2.IMREAD_GRAYSCALE)
        if left is None or right is None:
            print(f"[skip {index}] Cannot read {left_path.name} or {right_path.name}")
            continue
        if left.shape != right.shape:
            raise RuntimeError(f"Image size mismatch in pair {index}")
        current_size = (left.shape[1], left.shape[0])
        if current_size != (640, 480):
            raise RuntimeError(f"The handshake demo requires 640x480 per eye, got {current_size}")
        if image_size is None:
            image_size = current_size
        elif current_size != image_size:
            raise RuntimeError(f"Resolution differs in pair {index}")

        flags = cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_NORMALIZE_IMAGE
        ok_l, corners_l = cv2.findChessboardCorners(left, pattern_size, flags)
        ok_r, corners_r = cv2.findChessboardCorners(right, pattern_size, flags)
        if not (ok_l and ok_r):
            print(f"[skip {index}] Checkerboard not found in both images")
            continue

        corners_l = cv2.cornerSubPix(left, corners_l, (11, 11), (-1, -1), criteria)
        corners_r = cv2.cornerSubPix(right, corners_r, (11, 11), (-1, -1), criteria)
        object_points.append(object_template.copy())
        left_points.append(corners_l)
        right_points.append(corners_r)
        accepted.append({"left": str(left_path), "right": str(right_path)})
        print(f"[accept {index}] {left_path.name} <-> {right_path.name}")

    if image_size is None or len(object_points) < 10:
        raise RuntimeError("At least 10 valid stereo checkerboard pairs are required; capture more varied views")
    return object_points, left_points, right_points, image_size, accepted


def view_errors(
    object_points: list[np.ndarray],
    image_points: list[np.ndarray],
    rvecs: tuple[np.ndarray, ...],
    tvecs: tuple[np.ndarray, ...],
    camera_matrix: np.ndarray,
    distortion: np.ndarray,
) -> list[float]:
    errors = []
    for obj, observed, rvec, tvec in zip(object_points, image_points, rvecs, tvecs):
        projected, _ = cv2.projectPoints(obj, rvec, tvec, camera_matrix, distortion)
        # OpenCV versions may return corners as (N, 2) or (N, 1, 2).
        residual = np.asarray(observed).reshape(-1, 2) - projected.reshape(-1, 2)
        errors.append(float(np.sqrt(np.mean(np.sum(residual ** 2, axis=1)))))
    return errors


def draw_rectified_preview(
    left_path: Path,
    right_path: Path,
    map1x: np.ndarray,
    map1y: np.ndarray,
    map2x: np.ndarray,
    map2y: np.ndarray,
    output: Path,
) -> None:
    left = cv2.imread(str(left_path))
    right = cv2.imread(str(right_path))
    left_r = cv2.remap(left, map1x, map1y, cv2.INTER_LINEAR)
    right_r = cv2.remap(right, map2x, map2y, cv2.INTER_LINEAR)
    preview = np.hstack((left_r, right_r))
    for y in range(0, preview.shape[0], max(1, preview.shape[0] // 16)):
        cv2.line(preview, (0, y), (preview.shape[1] - 1, y), (0, 255, 0), 1)
    if not cv2.imwrite(str(output), preview):
        raise RuntimeError(f"Could not save rectified preview: {output}")


def calibrate(args: argparse.Namespace) -> None:
    if args.cols < 2 or args.rows < 2:
        raise ValueError("--cols and --rows must be inner-corner counts of at least 2")
    if not np.isfinite(args.square_size) or args.square_size <= 0:
        raise ValueError("--square-size must be a positive length in millimetres")
    if args.units != "mm":
        raise ValueError("The handshake demo requires calibration in mm")
    if not 0 <= args.alpha <= 1:
        raise ValueError("--alpha must be between 0 and 1")
    if args.output.suffix != ".npz":
        raise ValueError("--output must end in .npz")
    report_path = args.output.with_suffix(".json")
    preview_path = args.output.with_name(args.output.stem + "_rectified_preview.jpg")
    for output_path in (args.output, report_path, preview_path):
        if output_path.exists():
            raise FileExistsError(f"Output already exists: {output_path}. Choose a new --output name.")
    left_files = image_files(args.left_dir)
    right_files = image_files(args.right_dir)
    start_index = getattr(args, "start_index", None)
    end_index = getattr(args, "end_index", None)
    if start_index is not None or end_index is not None:
        if start_index is None or end_index is None or not 0 <= start_index <= end_index:
            raise ValueError("Provide both --start-index and --end-index in increasing order")
    left_files, right_files = select_indexed_pairs(
        left_files, right_files, start_index, end_index)
    pattern_size = (args.cols, args.rows)

    obj, img_l, img_r, image_size, accepted = detect_pairs(
        left_files, right_files, pattern_size, args.square_size
    )
    print(f"Using {len(obj)}/{len(left_files)} stereo pairs")

    calibration_flags = 0 if args.three_radial else cv2.CALIB_FIX_K3
    if args.fix_tangential:
        calibration_flags |= cv2.CALIB_ZERO_TANGENT_DIST

    rms_l, k1, d1, rvecs_l, tvecs_l = cv2.calibrateCamera(
        obj, img_l, image_size, None, None, flags=calibration_flags
    )
    rms_r, k2, d2, rvecs_r, tvecs_r = cv2.calibrateCamera(
        obj, img_r, image_size, None, None, flags=calibration_flags
    )

    stereo_flags = cv2.CALIB_FIX_INTRINSIC
    stereo_rms, k1, d1, k2, d2, rotation, translation, essential, fundamental = cv2.stereoCalibrate(
        obj, img_l, img_r, k1, d1, k2, d2, image_size,
        criteria=(cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 1e-6),
        flags=stereo_flags,
    )

    rect_r1, rect_r2, proj1, proj2, disparity_to_depth, roi1, roi2 = cv2.stereoRectify(
        k1, d1, k2, d2, image_size, rotation, translation,
        flags=cv2.CALIB_ZERO_DISPARITY, alpha=args.alpha,
    )
    arrays = (k1, d1, k2, d2, rotation, translation, proj1, proj2, disparity_to_depth)
    if not all(np.isfinite(value).all() for value in arrays):
        raise RuntimeError("Calibration contains non-finite parameters; recapture clearer, varied views")
    if proj2[0, 3] >= 0 or abs(proj2[1, 3]) > abs(proj2[0, 3]):
        raise RuntimeError("Expected a horizontal left/right stereo pair; check image order and corner detection")
    map1x, map1y = cv2.initUndistortRectifyMap(k1, d1, rect_r1, proj1, image_size, cv2.CV_32FC1)
    map2x, map2y = cv2.initUndistortRectifyMap(k2, d2, rect_r2, proj2, image_size, cv2.CV_32FC1)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output,
        image_size=np.asarray(image_size), camera_matrix_left=k1, distortion_left=d1,
        camera_matrix_right=k2, distortion_right=d2, rotation=rotation,
        translation=translation, essential=essential, fundamental=fundamental,
        rectification_left=rect_r1, rectification_right=rect_r2,
        projection_left=proj1, projection_right=proj2, disparity_to_depth=disparity_to_depth,
        roi_left=np.asarray(roi1), roi_right=np.asarray(roi2),
        map_left_x=map1x, map_left_y=map1y, map_right_x=map2x, map_right_y=map2y,
        square_size=np.asarray(args.square_size), units=np.asarray(args.units),
        pattern_inner_corners=np.asarray(pattern_size),
    )

    left_errors = view_errors(obj, img_l, rvecs_l, tvecs_l, k1, d1)
    right_errors = view_errors(obj, img_r, rvecs_r, tvecs_r, k2, d2)
    vertical_errors = []
    for corners_l, corners_r in zip(img_l, img_r):
        corrected_l = cv2.undistortPoints(corners_l, k1, d1, R=rect_r1, P=proj1).reshape(-1, 2)
        corrected_r = cv2.undistortPoints(corners_r, k2, d2, R=rect_r2, P=proj2).reshape(-1, 2)
        vertical_errors.append(corrected_l[:, 1] - corrected_r[:, 1])
    vertical_all = np.concatenate(vertical_errors)
    report = {
        "image_size": image_size,
        "pattern_inner_corners": [args.cols, args.rows],
        "square_size": args.square_size,
        "units": args.units,
        "selected_index_range": [start_index, end_index],
        "requested_pair_count": len(left_files),
        "accepted_pairs": accepted,
        "left_rms": rms_l,
        "right_rms": rms_r,
        "stereo_rms": stereo_rms,
        "baseline": float(np.linalg.norm(translation)),
        "left_per_view_error": left_errors,
        "right_per_view_error": right_errors,
        "rectified_vertical_rms_px": float(np.sqrt(np.mean(vertical_all ** 2))),
        "rectified_vertical_abs_p95_px": float(np.percentile(np.abs(vertical_all), 95)),
        "rectified_vertical_per_view_rms_px": [float(np.sqrt(np.mean(e ** 2))) for e in vertical_errors],
    }
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    draw_rectified_preview(Path(accepted[0]["left"]), Path(accepted[0]["right"]),
                           map1x, map1y, map2x, map2y, preview_path)

    print(f"Left RMS error:   {rms_l:.4f} px")
    print(f"Right RMS error:  {rms_r:.4f} px")
    print(f"Stereo RMS error: {stereo_rms:.4f} px")
    print(f"Rectified vertical RMS: {report['rectified_vertical_rms_px']:.4f} px")
    print(f"Baseline:         {np.linalg.norm(translation):.4f} {args.units}")
    print(f"Parameters:       {args.output}")
    print(f"Report:           {report_path}")
    print(f"Preview:          {preview_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Calibrate a stereo camera using checkerboard images")
    parser.add_argument("--left-dir", required=True, type=Path)
    parser.add_argument("--right-dir", required=True, type=Path)
    parser.add_argument("--start-index", type=int, help="First filename number to include (inclusive)")
    parser.add_argument("--end-index", type=int, help="Last filename number to include (inclusive)")
    parser.add_argument("--cols", required=True, type=int, help="Checkerboard inner-corner columns")
    parser.add_argument("--rows", required=True, type=int, help="Checkerboard inner-corner rows")
    parser.add_argument("--square-size", required=True, type=float, help="Measured square edge length in mm")
    parser.add_argument("--units", default="mm", choices=["mm"])
    parser.add_argument("--output", type=Path, default=Path("stereo_calibration.npz"))
    parser.add_argument("--alpha", type=float, default=0.0, help="Rectification crop: 0=crop, 1=keep all")
    parser.add_argument("--fix-tangential", action="store_true")
    parser.add_argument("--three-radial", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    calibrate(parse_args())
