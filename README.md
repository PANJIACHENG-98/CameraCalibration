# RealSense 彩色相机与两轴头部标定

采集一次，共用同一组照片。内参脚本从不同视角的棋盘格角点求焦距、主点和畸变。手眼脚本再读取这组照片、刚求出的内参，以及每张图对应的头部末端 6D 位姿，求出彩色相机相对于头部末端的安装变换。整组采集中，棋盘格和基座保持相对静止，相机与头部末端保持刚性连接。 [OpenCV 相机与手眼标定](https://docs.opencv.org/4.11.0/d9/d0c/group__calib3d.html)

## 工程结构与环境

在工程根目录运行脚本。采集、标定和点选共用 [calibration_config.py](calibration_config.py) 中的配置。

| 路径 | 用途 |
| --- | --- |
| `capture_realsense.py` | 采集彩色图和可选深度图，生成位姿模板 |
| `calibrate_intrinsics.py` | 求彩色内参并与相机 SDK 记录对比 |
| `calibrate_hand_eye.py` | 求手眼外参，支持联合重投影精调 |
| `measure_base_point.py` | 点选图像，结合头部关节读数计算胸前基座坐标 |
| `calibration_core/` | 共用数据读写、棋盘格检测和角点预览 |
| `LYX/` | 经典角点检测与 Tsai 手眼标定对照脚本 |
| `data/` | 内参、手眼外参、精调外参及两份 LYX 结果 |

原始采集目录和角点预览图保存在本机。需要重新求解时，可按第 2 节采集，或将已有的一组照片、位姿和 `session.json` 放入 `CALIBRATION_DIR`。

本机验证环境为 Windows 和 Python 3.9。新建环境时，在工程根目录执行以下命令。已有 `realsense` 环境可直接从第 1 节开始。

```powershell
conda create -n realsense python=3.9
conda activate realsense
python -m pip install -r requirements.txt
```

## 1. 配置和连接相机

常用配置在 [calibration_config.py](calibration_config.py) 开头。

| 配置项 | 用途 |
| --- | --- |
| `CALIBRATION_DIR` | 三个脚本共用的采集目录，默认为 `data/calibration` |
| `INTRINSICS_RESULT`、`HAND_EYE_RESULT`、`HAND_EYE_REFINED_RESULT` | 标定结果路径，默认为 `data/intrinsics.json`、`data/hand_eye.json` 和 `data/hand_eye_refined.json` |
| `CAMERA_SERIAL` | 接有多台 RealSense 时指定序列号 |
| `COLOR_WIDTH`、`COLOR_HEIGHT`、`FPS` | 彩色流模式，当前为 `1280 × 720 @ 30 fps` |
| `BOARD_COLS`、`BOARD_ROWS`、`SQUARE_MM` | 棋盘格内角点的列、行数和实测格边长（毫米） |
| `HEAD_POSE_LENGTH_UNIT`、`HEAD_POSE_ANGLE_UNIT`、`HEAD_POSE_ROTATION` | 外部软件的 6D 位姿格式，默认米、弧度和 RPY |
| `HAND_EYE_INTRINSICS_SOURCE` | 手眼求解用的内参，`calibrated` 为棋盘格标定值，`factory` 为 RealSense 内置值 |
| `CAPTURE_COUNT` | 保存指定张数后退出，`None` 时手动结束 |

数棋盘格时，以相邻方格交点为准。实物若有 `12 × 9` 个方格，内角点为 `11 × 8`。实物若有 `12 × 9` 个内角点，配置就填 `12, 9`。

在 PowerShell 中使用本机的 `realsense` 环境。

```powershell
conda activate realsense
python .\capture_realsense.py --list-devices
```

如果当前 PowerShell 尚未初始化 Conda，可在 Anaconda PowerShell Prompt 中进入工程根目录后运行以上命令。

## 2. 一次采集照片和对应位姿

```powershell
python .\capture_realsense.py
```

1. 开拍前摆好棋盘格，让头部能够在水平和俯仰方向转动，同时相机还能看到整块板。固定棋盘格和基座，保持同一彩色流模式和原始图像尺寸。
2. 先拍板位于画面中央的姿态，再分别改变水平和俯仰角，并补一些两轴同时偏转的姿态。让棋盘格在图中覆盖中央和四周，兼顾斜视角度。可以以 15–25 张清晰、完整的图为目标。手眼求解至少需要 3 个姿态，且相对运动包含两个不平行的旋转轴。 [OpenCV 手眼标定的运动条件](https://docs.opencv.org/4.11.0/d9/d0c/group__calib3d.html)
3. 每次等头部停稳，在预览窗口按 **P** 或空格保存。终端会打印图片名，同时记下此刻外部软件显示的末端 6D 位姿和图片编号。
4. 按 **Q** 或 Esc 结束。脚本会按已保存的图片编号生成一个 `head_poses.js`。再次采集时，在配置里将 `CALIBRATION_DIR` 改为新目录，后续两个求解脚本会跟随同一配置。

```text
data/calibration/
  images/
    rgb_000001.png
    rgb_000002.png
  head_poses.js
  session.json
```

`session.json` 保存相机序列号、实际彩色流模式和 SDK 在该模式下报告的内参。将 `SAVE_DEPTH` 设为 `True` 时还会生成 `depths/`，其中 16 位深度 PNG 与彩色图对齐，像素值乘以 `session.json` 中的 `scale_m_per_unit` 得到米。这套标定的求解输入是彩色图。 [RealSense SDK 的内参与流对齐](https://github.com/realsenseai/librealsense/wiki/Projection-in-RealSense-SDK-2.0)

## 3. 在同一个 JS 文件里填位姿

在 `head_poses.js` 中，将各序号下的六个 `null` 替换成外部软件的实测值。保留字段名、双引号和对象结构。图片名末尾的数字用于配对，例如 `rgb_000001.png` 对应 `"000001"`，记录顺序可以和拍摄顺序不同。

```javascript
const headPoses = {
  "000001": {
    "tx_m": 0.0,
    "ty_m": 0.0,
    "tz_m": 0.1416,
    "roll_rad": -1.5708,
    "pitch_rad": -0.1059,
    "yaw_rad": 0.3067
  },
  "000002": {
    "tx_m": 0.0,
    "ty_m": 0.0,
    "tz_m": 0.1416,
    "roll_rad": -1.5708,
    "pitch_rad": 0.0444,
    "yaw_rad": 0.1603
  }
};
```

填写头部末端相对于同一固定基座的变换 `T_base_head`，即末端原点在基座中的位置和末端坐标轴在基座中的朝向。RPY 按 `Rz(yaw) @ Ry(pitch) @ Rx(roll)` 合成。外部软件输出毫米、角度或旋转向量时，把配置改成 `mm`、`deg` 或 `rotvec` 中对应的选项，采集会生成相应字段。旋转向量字段为 `rx`、`ry`、`rz` 加单位后缀，向量的模长表示旋转角。

内参求解会读共用目录中的图像。手眼求解只会使用有完整位姿且检测到棋盘格的照片。某张图暂时缺少位姿时，可以保留该序号的六个 `null`，求解日志会列出跳过的图片。已有符合条件的数据时，可以将 `CALIBRATION_DIR` 指向该组根目录，并带上这组图片对应的 `session.json` 和 `head_poses.js`。

## 4. 求内参并比较 SDK 记录

```powershell
python .\calibrate_intrinsics.py
```

RealSense 自带的标定参数由采集脚本从实际启用的彩色流读取，保存于 `session.json` 的 `color.factory_intrinsics`。`fx`、`fy` 是以像素计的焦距，`cx`、`cy` 是以图像左上角为原点的主点坐标。SDK 的 `ppx`、`ppy` 分别对应这里的 `cx`、`cy`。比较时使用同一台相机和同一彩色流模式的记录。 [RealSense SDK 投影与内参](https://github.com/realsenseai/librealsense/wiki/Projection-in-RealSense-SDK-2.0)

终端会列出 SDK 值、本次 OpenCV 标定值和两者的像素差。默认结果 `data/intrinsics.json` 保存以下内容。

| 字段 | 含义 |
| --- | --- |
| `camera_matrix`、`dist_coeffs` | 本次标定的 `K` 和 OpenCV 畸变系数，顺序为 `[k1, k2, p1, p2, k3]` |
| `factory_intrinsics` | SDK 的焦距、主点、原始畸变系数和模型，以及对应的彩色流模式 |
| `factory_comparison.delta_px` | 四项参数的有符号像素差，计算方式为本次标定值减 SDK 值 |
| `factory_comparison.focal_length_delta_percent` | `fx`、`fy` 的差值相对于各自 SDK 值的百分比 |
| `factory_comparison.distortion_delta` | SDK 使用正向标准 Brown-Conrady 时的逐项系数差，其他 SDK 畸变模型对应 `null` |
| `reprojection_rms_px`、`per_image` | 整组和每张图的角点重投影 RMS，单位为像素 |

SDK 的逆向和修正 Brown-Conrady 采用各自的映射定义，结果中可按原模型查看其系数。重投影 RMS 描述本次拟合对图像角点的解释程度，可结合每张图的误差查找异常样本。普通图像目录也可以求内参，有同组 `session.json` 时才计算 SDK 对比。 [RealSense 畸变模型](https://github.com/realsenseai/librealsense/wiki/Projection-in-RealSense-SDK-2.0) · [OpenCV 系数顺序](https://docs.opencv.org/4.11.0/d9/d0c/group__calib3d.html)

## 5. 用原来的照片求手眼外参

在配置文件中改 `HAND_EYE_INTRINSICS_SOURCE`，再运行手眼脚本即可切换。默认 `calibrated` 从 `data/intrinsics.json` 读取内参和畸变。`factory` 从共用采集目录的 `session.json` 读取相机内置的彩色内参和 SDK 畸变模型，棋盘格参数采用配置文件中的行列数与格边长。两种模式都能直接复用这组照片和位姿。 [RealSense SDK 畸变模型](https://github.com/realsenseai/librealsense/wiki/Projection-in-RealSense-SDK-2.0)

```powershell
python .\calibrate_hand_eye.py
```

临时切换一次时，可加 `--intrinsics-source factory` 或 `--intrinsics-source calibrated`。终端、预览窗口和新生成的结果都会标明实际采用的来源，JSON 中可查看 `intrinsics_source` 和对应参数。

脚本用所选内参和每张图中的棋盘格估计板相对于相机的位姿，再与同编号的 `T_base_head` 一起求解。默认结果 `data/hand_eye.json` 中的 `T_head_camera` 表示相机彩色光学坐标系相对于填写的头部末端坐标系的位姿，4×4 齐次矩阵的平移以米计。彩色光学轴为 x 向右、y 向下、z 向前。文件也提供逆变换 `T_camera_head`。 [OpenCV 眼在手变换方向](https://docs.opencv.org/4.11.0/d9/d0c/group__calib3d.html)

```text
p_head        = T_head_camera @ p_camera
T_base_camera = T_base_head @ T_head_camera
```

终端与结果 JSON 同时提供 `T_head_camera` 对应的 `XYZRPY`。`T_head_camera_xyzrpy` 的平移以米计、旋转以弧度计，`T_head_camera_rpy_deg` 还提供 `roll_deg`、`pitch_deg`、`yaw_deg` 三个角度值。两种单位的欧拉角均按 `Rz(yaw) @ Ry(pitch) @ Rx(roll)` 合成。

固定棋盘格在基座中的位姿应在各样本间一致。检查输出中的 `board_translation_rms_mm` 和 `board_rotation_rms_deg`，以及逐图的 PnP 重投影误差。若少数照片的棋盘格位姿偏离明显，可按图号核对外部软件的读数、单位和拍照时刻。若有效姿态接近只绕一个轴转动，增加另一轴的姿态后再求解。

为点选对照生成精调外参时，运行下面的命令。精调需要 SciPy，使用相同的图像、位姿和彩色内参，联合调整相机外参和固定棋盘格的位姿。

```powershell
python .\calibrate_hand_eye.py --method horaud --intrinsics-source calibrated --refine --no-preview
```

默认写到 `data/hand_eye_refined.json`。其中 `refinement` 记录了初始外参和精调前后的整组角点重投影 RMS。精调后的 XYZRPY 和 RPY 角度继续随外参输出。

## 6. 逐张检查棋盘格识别结果

两个标定脚本在求解后都会打开 `RealSense - Chessboard Review`。窗口按图号显示原图，成功时用彩色角点和连线标出检测结果，并显示该图的重投影 RMS。检出失败的图会显示 `No chessboard detected`。如果角点已检出但样本被求解排除，窗口仍会显示角点，终端会打印排除原因。

- **空格**、**Enter** 或 **右方向键** 查看下一张。
- **左方向键** 或 **Backspace** 返回上一张。
- **Q** 或 **Esc** 关闭预览。

常规棋盘格搜索失败时，脚本会用扩展搜索再试一次。补检成功的图片编号会出现在终端。批量运行时可在命令后加 `--no-preview`，也可以在配置文件中将 `SHOW_DETECTION_PREVIEW` 设为 `False`。

## 7. 点选手臂工具，验证胸前基座坐标

```powershell
python .\measure_base_point.py
```

脚本打开 RealSense 的彩色流和深度流，读取当前流程的 `data/hand_eye.json`。它使用该结果中记录的彩色内参把深度点投到彩色图上，匹配点选像素，并在彩色光学坐标系中求三维坐标。深度点的坐标通过 SDK 提供的深度到彩色变换得到。 [RealSense SDK 点云与相机间变换](https://github.com/realsenseai/librealsense/wiki/Projection-in-RealSense-SDK-2.0)

1. 将头部和手臂移到测试姿态并停稳。用左键点击工具上与手臂运动学输出对应的物理点。
2. 预览会冻结所选画面。在终端按提示输入 **J19 俯仰、J18 水平**两项关节读数，用空格分隔。默认输入单位是弧度，直接回车可以取消本次点选。
3. 终端打印 `胸前基座 XYZ (mm)`，顺序是 X、Y、Z。下一次点选可以测另一个姿态，按 **Q** 或 **Esc** 退出。终端还会显示所用深度点的投影距离，便于检查细小工具或边缘上的匹配。

头部使用 `F:\CommonTool\ShowMyDH\K2-DH.xlsx` 的 `Sheet1` 第 5–8 行。计算顺序为 `胸前基座 T6 → H0 → J18 水平 → J19 俯仰 → 末端 H3`。两个关节均在零位时，H3 的 XYZ 为 `(0, 0, 166.9) mm`，RPY 为 `(-90°, 0°, 0°)`。关节读数的单位、零位、方向和 MDH 参数可在点选验证区修改。 [calibration_config.py](calibration_config.py)

转换使用 `p_base = T_base_head @ T_head_camera @ p_camera`，其中 `T_base_head` 为 H3 到 T6 的变换。与手臂核对时，比较同一个工具物理点在 `T6` 中的位置。如果手臂运动学输出在 `L0` 或 `R0`，先应用该手臂基座到 `T6` 的安装变换。

同一次点选可以比较精调前后的误差。用 `--reference-xyz-mm` 填入手臂算出的**可见表面点**。例如，夹爪中点为 `(512, -14, 149) mm`，所点表面在 T6 的 X 方向偏 `-5 mm`，输入下面的命令。

```powershell
python .\measure_base_point.py --hand-eye .\data\hand_eye_refined.json --reference-xyz-mm 507 -14 149
```

固定手臂，换两个头部姿态并点击同一个表面标记。终端会输出同一次点选的精调前后 3D 误差、参考点与点击位置的像素差，以及实测与参考的光轴深度差。手臂换到另一个位置后，用新表面点的 XYZ 重新启动命令。夹爪转动时，表面相对中点的偏移应按工具姿态转到 T6。

## 8. 对照流程 LYX

对方的脚本在 `LYX/`。按同一份配置读取当前的照片和 `head_poses.js`，使用经典角点和 Tsai 求解，结果写入 `data/intrinsics_LYX.yaml` 和 `data/hand_eye_LYX.yml`。

```powershell
python .\LYX\calibrate_intrinsics_LYX.py
python .\LYX\calibrate_hand_eye_LYX.py
```
