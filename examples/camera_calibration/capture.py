"""Capture full-resolution stereo pairs for the D1 handshake camera."""

import argparse
from datetime import datetime
from pathlib import Path
import sys

import cv2


WINDOW_NAME = "Stereo capture | s=save pair | q/Esc=quit"


def build_preview(left_frame, right_frame, width, pair_index):
    combined = cv2.hconcat((left_frame, right_frame))
    height = max(1, round(combined.shape[0] * width / combined.shape[1]))
    preview = cv2.resize(combined, (width, height), interpolation=cv2.INTER_AREA)
    # Labels only touch the preview, not the full-resolution calibration images.
    for label, x in ((f"LEFT | next pair {pair_index}", 10), ("RIGHT", width // 2 + 10)):
        cv2.putText(preview, label, (x, 25), cv2.FONT_HERSHEY_SIMPLEX,
                    0.55, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(preview, label, (x, 25), cv2.FONT_HERSHEY_SIMPLEX,
                    0.55, (255, 255, 255), 1, cv2.LINE_AA)
    return preview


def main(argv=None):
    parser = argparse.ArgumentParser(description="Capture full-resolution stereo calibration pairs")
    parser.add_argument("--camera", default="auto", help="auto, camera index or /dev path")
    parser.add_argument("--output", type=Path, help="New capture directory (must not already exist)")
    parser.add_argument("--preview-width", type=int, default=960, help="Combined preview width (default: 960)")
    args = parser.parse_args(argv)
    if args.preview_width < 320:
        parser.error("--preview-width must be at least 320")

    output = args.output or (Path(__file__).resolve().parent / "captures" /
                             datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    output = output.expanduser().resolve()
    if output.exists():
        parser.error(f"Capture directory already exists: {output}. Choose a new directory.")
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from device_detection import resolve_camera_device
    device = int(args.camera) if args.camera.isdigit() else args.camera
    device = resolve_camera_device(device)
    pair_index = 1
    cap = cv2.VideoCapture(device, cv2.CAP_V4L2)
    try:
        if not cap.isOpened():
            raise RuntimeError(f"Could not open stereo camera: {device}")
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        cap.set(cv2.CAP_PROP_FPS, 30)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        output.mkdir(parents=True, exist_ok=False)
        for side in ("left", "right"):
            (output / side).mkdir()

        cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(WINDOW_NAME, args.preview_width, round(args.preview_width * 480 / 1280))
        print("Camera:", device)
        print("Save directory:", output)
        print(f"Next pair: {pair_index}. Click the preview, then s=save, q/Esc=quit.")
        print("Saved images: left/right each 640x480; only the preview is resized.")

        while True:
            ret, frame = cap.read()
            if not ret:
                raise RuntimeError("Failed to capture video")
            if frame.shape[:2] != (480, 1280):
                raise RuntimeError(f"Expected 1280x480 stereo input, got {frame.shape[1]}x{frame.shape[0]}")

            left_frame = frame[:, :640, :]
            right_frame = frame[:, 640:, :]
            preview = build_preview(left_frame, right_frame, args.preview_width, pair_index)
            cv2.imshow(WINDOW_NAME, preview)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1:
                break
            if key == ord("s"):
                left_path = output / "left" / f"left{pair_index}.png"
                right_path = output / "right" / f"right{pair_index}.png"
                if not cv2.imwrite(str(left_path), left_frame) or not cv2.imwrite(str(right_path), right_frame):
                    raise RuntimeError(f"Failed to save pair {pair_index}; check disk space and file permissions")
                print(f"Saved pair {pair_index}: {left_path}, {right_path}")
                pair_index += 1
    except KeyboardInterrupt:
        pass
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
