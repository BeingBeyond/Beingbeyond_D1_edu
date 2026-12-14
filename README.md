<p align="center">
  <img src="./bb_d1_edu.png" width="400" alt="BeingBeyond D1 EDU">
</p>

# BeingBeyond D1 EDU SDK Examples

This directory provides the BeingBeyond D1 education-version SDK wheel,
example Python scripts, and basic guidance for environment setup,
hardware connections, and first-time troubleshooting.

示例报错以中英文分行显示，按具体故障提示检查设备或关节连接；相同错误不重复输出。
详见 [双语报错与接线排查 / Bilingual troubleshooting](docs/TROUBLESHOOTING.md)。
Examples now explain failures in Chinese and English, with device/port/stage context and connection checks.

> **WARNING**<br>
> Keep the physical emergency stop button within reach at all times.
> Press it immediately if the robot motion looks unsafe.

## 1. Requirements

### 1.1 Hardware

- BeingBeyond D1 EDU robot
  - Head + arm controller
  - DexHand
  - USB stereo RGB camera
- Optional teleoperation devices
  - arm exoskeleton
  - glove
- Linux PC, tested on Ubuntu 20.04 / 22.04
- USB ports for robot controller, RGB camera, exoskeleton, and glove
- CAN interface for DexHand, usually `can0`

### 1.2 Software

- Python 3.8
- Conda
- OpenCV for RGB display
- PyBullet for simulation teleoperation
- Optional: Isaac Gym Preview 4 for Isaac Gym simulation examples
- Pre-built SDK wheel in `lib/`:

```text
lib/beingbeyond_d1_edu_sdk-0.2.0-cp38-cp38-linux_x86_64.whl
```

The recommended dependencies are listed in `environment.yml` and
`requirements.txt`.

---

## 2. Installation

Run all commands from the `Beingbeyond_D1_edu` directory.

### 2.1 Create Conda Environment

```bash
conda env create -f environment.yml
conda activate d1_edu
```

### 2.2 Install the SDK Wheel

```bash
pip install -U pip
pip install lib/beingbeyond_d1_edu_sdk-0.2.0-cp38-cp38-linux_x86_64.whl
```

### 2.3 Install or Refresh Dependencies

If you did not use `environment.yml`, or want to refresh dependencies:

```bash
pip install -r requirements.txt
pip install opencv-python pybullet
```

### 2.4 Optional Isaac Gym Setup

Isaac Gym is only required for examples that use the Isaac Gym viewer, such as
`0_isaac_joint_control.py` and `9_rock_paper_scissors_sim.py`. Skip this
section if you only run the physical robot examples.

Install the Isaac Gym Python package from your Isaac Gym Preview 4 download:

```bash
cd /path/to/IsaacGym_Preview_4_Package/isaacgym/python
pip install -e .
```

Recommended pins for the Isaac Gym environment:

```bash
pip install "numpy==1.24.4"
pip install "pin==2.7.0"
```

Verify the installation:

```bash
python -c "from isaacgym import gymapi; print('Isaac Gym OK')"
```

### 2.5 Optional Hand Retargeting Setup

Camera-based hand retargeting examples, such as
`9_rock_paper_scissors_sim.py` and `10_rock_paper_scissors_real.py`, use the bundled dex-retargeting source directly. Its URDF parser uses
`anytree` for the link tree and `trimesh` for mesh geometry. The runtime
dependencies and MediaPipe version are included in `requirements.txt`,
which is also installed by `environment.yml`.

---

## 3. Connecting Devices

Hardware examples automatically detect the devices they use. Connect the
robot and camera before starting, and close other programs using those devices.
If detection fails or finds multiple devices, check the connections and follow
the message shown. Explicit device paths can also be supplied where supported.

To list or check connected devices:

```bash
python examples/device_detection.py --list
python examples/device_detection.py --check
```

The check does not command motion. Opening a serial port may reset its
controller; CAN must already be configured for this check. See the following
section for device permissions and CAN setup.

---

## 4. USB, Serial, and CAN Permissions

### 4.1 Check USB, Video, and Serial Devices

```bash
ls /dev/ttyACM*
ls /dev/ttyUSB*
ls /dev/video*
ls -l /dev/v4l/by-id/
```

Expected devices for the default examples:

```text
/dev/ttyACM0
/dev/ttyUSB0
/dev/ttyACM1
/dev/v4l/by-id/usb-SunplusIT_Inc_SPCA2100_PC_Camera-video-index0
```

`ls /dev/video*` shows numeric V4L2 nodes such as `/dev/video0`. It does not
show the stable `/dev/v4l/by-id/...` symlink used by the camera examples. Use
`ls -l /dev/v4l/by-id/` to confirm that the symlink exists and points to the
correct numeric video node.

If a USB serial or video device does not appear, reconnect the cable. On
Ubuntu, `brltty` can sometimes occupy serial adapters:

```bash
sudo apt remove brltty
```

Then reconnect the USB device and check again.

### 4.2 Fix Serial Permission Errors

If you see an error similar to:

```text
RuntimeError: Failed to open port /dev/ttyACM0
```

check device permissions:

```bash
ls -l /dev/ttyACM0
ls -l /dev/ttyUSB0
groups
```

If the device belongs to the `dialout` group and your user is not in that
group:

```bash
sudo usermod -aG dialout $USER
```

Then log out and log back in, or run:

```bash
newgrp dialout
```

### 4.3 Bring Up CAN for DexHand

The motion examples and SDK try to bring the selected CAN interface up automatically.
Manual setup is useful for troubleshooting:

```bash
sudo ip link set can0 down
sudo ip link set can0 type can bitrate 1000000 restart-ms 100
sudo ip link set can0 up
ip -details link show can0
```

---

## 5. Hardware Setup

1. Power on the robot.
2. Wait for the DexHand to finish its startup calibration.
3. Keep the emergency stop button reachable.
4. Keep the workspace clear before running motion examples.
5. If abnormal motion occurs:

```text
press E-STOP -> stop scripts -> restore pose -> release E-STOP -> retry
```

6. If hand calibration fails:

```text
press E-STOP -> release E-STOP -> retry
```

---

## 6. Running Examples

Run examples from the `examples` directory:

```bash
cd examples
```

### 6.0 Isaac Gym Joint Control

```bash
python 0_isaac_joint_control.py
```

Simulation-only. This opens an Isaac Gym viewer and a slider panel so you can
inspect D1 joint names, order, limits, and motion directions before running the
physical robot. It is recommended for first-time users, but you can skip it if
you already know the robot and want to run the real hardware examples directly.

### 6.1 DexHand Control

```bash
python 1_control_hand.py
```

Uses `can0`. This verifies DexHand CAN communication, normalized finger
commands, speed, torque, and readback.

After the motion checks, this example opens an OpenCV tactile preview window
for the DexHand 5-finger 4x10 sensor matrices. Press `q` in the tactile window
to exit. The tactile preview requires an SDK build that exposes
`DexHand.read_matrix_touch_4x10`; if you are using an older pre-built wheel,
rebuild/reinstall the SDK from the updated `package/` source before running
this part.

### 6.2 Head + Arm Control

```bash
python 2_control_head_arm.py
```

Uses `/dev/ttyACM0`. This moves each head/arm joint around the initial pose,
one joint at a time.

### 6.3 USB Stereo RGB Viewer

```bash
python 3_show_vision.py
```

Uses `/dev/v4l/by-id/usb-SunplusIT_Inc_SPCA2100_PC_Camera-video-index0`. This example shows RGB from the side-by-side USB stereo
camera in one OpenCV window. Press `q` in the window to exit.

### 6.4 Full D1 Demo

```bash
python 4_control_d1.py
```

Uses head + arm, DexHand, and USB stereo RGB together. Press `q` in the RGB
window to stop the demo and release resources.

### 6.5 IK Control

```bash
python 5_ik_control.py
```

This example:

- Reads the current head + arm joint state
- Computes the current end-effector pose
- Builds a target pose in the base frame
- Solves iterative arm-only IK
- Sends each IK result to the real robot

### 6.6 Keyboard Teleoperation

```bash
python 6_keyboard_teleop.py
```

> **IMPORTANT**<br>
> Run this example in a real terminal. Raw-keyboard mode may not work in
> PyCharm, VSCode, Jupyter, or other IDE consoles.

Keyboard commands:

```text
Translation:
  w / s : X+ / X-
  a / d : Y+ / Y-
  z / x : Z+ / Z-

Orientation:
  u / o : roll  + / -
  i / k : pitch + / -
  j / l : yaw   + / -

Hand:
  Space : toggle hand position between open and closed

Other:
  r     : reset EE target and joint state
  h     : print help
  q     : quit
```

### 6.7 Teleoperation in Simulation

```bash
python 7_exo_teleop_sim.py
```

Default devices:

- Arm exoskeleton: `/dev/ttyUSB0`
- Glove: `/dev/ttyACM1`

This example loads the D1 URDF in PyBullet, reads the exoskeleton and glove,
and applies the teleoperation vector to the simulated head, arm, and hand.
At startup, keep the arm exoskeleton still in its zero pose until zero
calibration finishes.

### 6.8 Teleoperation on Real Hardware

```bash
python 8_exo_teleop_real.py
```

Default devices:

- Head + arm controller: `/dev/ttyACM0`
- DexHand CAN: `can0`
- Arm exoskeleton: `/dev/ttyUSB0`
- Glove: `/dev/ttyACM1`

This example sends exoskeleton arm motion and glove finger values to the real
D1 robot through the `D1Robot` interface. At startup, keep the arm exoskeleton
still in its zero pose until zero calibration finishes.

### 6.9 Rock-Paper-Scissors in Simulation

```bash
python 9_rock_paper_scissors_sim.py
```

Simulation-only. This opens the USB stereo RGB camera, detects the operator's
right hand with MediaPipe, classifies rock, paper, or scissors, and commands
the simulated D1 hand in Isaac Gym to play the winning gesture. This example
requires the optional Isaac Gym setup and optional hand retargeting setup above.

### 6.10 Rock-Paper-Scissors on Real DexHand

```bash
python 10_rock_paper_scissors_real.py
```

Show rock, paper, or scissors with your right hand. The robot responds to your
gesture and shows a thumbs-up when idle. Show a new gesture to continue; press
`q` to exit. This example moves the physical robot, so keep the emergency stop
within reach.

### 6.11 Autonomous Handshake

```bash
python 11_handshake_live/main.py --camera-test
python 11_handshake_live/main.py
```

Use the camera preview first to check the stereo image and depth. The second
command operates the physical head, arm and right hand. Keep the emergency
stop within reach and allow enough space around the robot. Press `q` to exit.
The bundled stereo calibration must match the camera; use `--calibration PATH`
to select its calibration file when needed.
To recalibrate your camera and replace the `.npz` file, see
[Camera calibration / 相机标定](examples/camera_calibration/README_中文.md).

After closing the hand, the controller plans three vertical cycles at a nominal
1 Hz from the measured grip pose. The available travel depends on that pose,
joint limits, and the speed and acceleration profile. A gradual upward offset
compensates for measured downward tracking error. The hand opens after the
last trajectory command and the arm returns home.

---

## 7. Troubleshooting

See [Errors and checks / 报错与自检](docs/TROUBLESHOOTING.md) for each message's next step,
including joint numbering and which cable to check when a chain stops responding.

Normal errors show the problem and one check, without a repeated traceback.
Use `D1_DEBUG=1` to include the full exception, for example:

```bash
D1_DEBUG=1 python examples/device_detection.py --roles head_arm --check
```

This check does not send motion commands. Opening serial ports can reset some controllers.
Other examples retain their normal hardware actions when `D1_DEBUG=1` is set.

---

## 8. License

MIT. See `LICENSE`.
