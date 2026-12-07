# Apple Vision Pro 遥操作

[English](README.md) · [主使用说明](../README.md)

使用 Vision Pro 手部追踪控制 Isaac Gym 中的 D1 模型，或回放已保存的数据。

## 环境准备

使用 Python 3.8 和 Isaac Gym Preview 4。按主使用说明安装 D1 SDK，然后从仓库根目录安装额外依赖：

```bash
pip install avp_stream numpy==1.24.4 pin==2.7.0 scipy opencv-python
pip install -e lib/dex-retargeting
```

## 运行

实时追踪时，将地址替换为 Vision Pro 的 IP：

```bash
python avp_teleop/d1_isaac_control.py --ip VISION_PRO_IP
```

在 Isaac Gym 窗口按 **S** 进行标定并开始操作。不传 `--ip` 时，程序不接收 Vision Pro 输入。

回放随附数据：

```bash
python avp_teleop/d1_isaac_replay.py
```

回放结束后自动循环。如需使用其他数据，请修改 `d1_isaac_replay.py` 中的 `ReplayCfg.tracking_data_path`。数据需包含 `timestamps`、`right_wrist_poses` 和 `right_pinch`，`right_fingers` 为可选项。
