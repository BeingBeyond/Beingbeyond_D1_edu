# Apple Vision Pro 遥操作

[English](README.md) · [主使用说明](../README.md)

通过 Vision Pro 的右手动作控制 D1 机械臂和灵巧手，支持真机、仿真和数据回放。

## 环境准备

按[主使用说明](../README.md)准备 Python 3.8 的 `d1_edu` 环境及 D1 SDK，然后在项目根目录执行：

```bash
conda activate d1_edu
python -m pip install "avp_stream==2.51" "numpy==1.24.4" "pin==2.7.0" "scipy==1.10.1" "opencv-python<5" -e lib/dex-retargeting
```

Vision Pro 与电脑连接同一局域网，在 Vision Pro 上打开 Tracking Streamer 并开始手部追踪。将下方命令中的 `192.168.70.206` 替换为实际 IP。

仅运行真机不需要 Isaac Gym；仿真和回放需要安装 Isaac Gym Preview 4。

## 真机遥操作

按主使用说明完成设备接线、上电及驱动配置。清空工作区并准备物理急停后运行：

```bash
python avp_teleop/d1_real_control.py --ip 192.168.70.206 --execute
```

启动后自动进入初始姿态 HOME 并张手。右手保持在 Vision Pro 可见范围，在运行脚本的终端操作：

- `S`：以当前姿态对齐并开始跟随。
- 空格：暂停；再次按 `S` 重新对齐并继续。
- `Q` / Ctrl+C：回 HOME，到位后张手，再释放力矩退出；再次 Ctrl+C 可中止后续回位/张手动作。

默认关节速度 `120°/s`、加速度 `100°/s²`，灵巧手使用最高速度。可在命令末尾加 `--max-speed 20 --max-acc 40` 降低机械臂速度，或加 `--no-hand` 仅控制机械臂。去掉 `--execute` 可仅检查追踪数据，不驱动真机。

出现 `HOLD` 时检查追踪及设备连接，再按 `S` 继续；出现 `TARGET WAIT` 时将手移回可达范围。

注意：系统无碰撞检测。保持回位路径畅通，退出张手前确认物品有支撑，并在释放力矩前支撑机械臂。异常退出不自动回位或张手；回位失败或中止时不执行后续张手。

## Isaac Gym 仿真

```bash
python avp_teleop/d1_isaac_control.py --ip 192.168.70.206
```

在 Isaac Gym 窗口按 `S` 对齐并开始操作。

## 数据回放

回放随附数据：

```bash
python avp_teleop/d1_isaac_replay.py
```

回放结束后自动循环。
