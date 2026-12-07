# Apple Vision Pro Teleoperation

[中文版](README_中文.md) · [Main guide](../README.md)

Use Vision Pro hand tracking to control a D1 model in Isaac Gym, or replay a saved recording.

## Setup

Use Python 3.8 and Isaac Gym Preview 4. Install the D1 SDK following the main guide, then install the additional dependencies from the repository root:

```bash
pip install avp_stream numpy==1.24.4 pin==2.7.0 scipy opencv-python
pip install -e lib/dex-retargeting
```

## Run

For live tracking, replace the address with your Vision Pro IP:

```bash
python avp_teleop/d1_isaac_control.py --ip VISION_PRO_IP
```

Press **S** in the Isaac Gym window to calibrate and start. Without `--ip`, the program starts without Vision Pro input.

To replay the included recording:

```bash
python avp_teleop/d1_isaac_replay.py
```

Playback loops automatically. To use a different recording, set `ReplayCfg.tracking_data_path` in `d1_isaac_replay.py`. The recording must contain `timestamps`, `right_wrist_poses`, and `right_pinch`; `right_fingers` is optional.
