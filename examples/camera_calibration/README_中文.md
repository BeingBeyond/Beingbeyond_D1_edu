# 双目相机标定

用于重新生成握手 demo 的相机标定文件。准备好 `d1_edu` 环境，以下命令均在项目根目录执行。

用 **A4 纸打印本目录的 [R-C.jpg](R-C.jpg)**，保持纸张平整，**不要弯折**。

## 1. 采集图片

```bash
conda activate d1_edu
python examples/camera_calibration/capture.py --output examples/camera_calibration/captures
```

点击左右合并窗口后，按 `S` 保存一对图片，按 `Q` 或 Esc 结束。采集约 30 对，变换远近、位置和倾斜角度；每次停稳再保存，确保标定板平整、左右都能看到完整棋盘格。

相机自动识别失败时，在采图命令末尾加 `--camera 6` 或设备路径；编号按实际设备填写。

## 2. 生成标定文件

```bash
python examples/camera_calibration/calibrate.py \
  --left-dir examples/camera_calibration/captures/left \
  --right-dir examples/camera_calibration/captures/right \
  --cols 13 --rows 11 --square-size 12 \
  --output examples/camera_calibration/captures/stereo_calibration.npz
```

`--square-size` 填打印后实测的小方格边长（毫米），上面以 `12` 为例。至少需要 10 对有效图片。

## 3. 替换握手 demo 的文件

关闭握手 demo，备份原文件，然后手动复制新文件，覆盖目标位置的同名文件：

- 新文件：`examples/camera_calibration/captures/stereo_calibration.npz`
- 替换位置：`examples/11_handshake_live/stereo_calibration.npz`

重新启动握手 demo 即可生效，无需改代码。若改变了相机在机械臂上的安装位置，还需重新确认相机与机械臂的位置关系。
