from pathlib import Path

# 本地配置。相对项目的位置通过 ROOT 指定，也可以填写绝对路径。
ROOT = Path(__file__).resolve().parent
CALIBRATION_DIR = ROOT / "data" / "calibration"  # 取图、内参和手眼使用同一组数据
INTRINSICS_RESULT = ROOT / "data" / "intrinsics.json"
HAND_EYE_RESULT = ROOT / "data" / "hand_eye.json"
HAND_EYE_REFINED_RESULT = HAND_EYE_RESULT.with_name(f"{HAND_EYE_RESULT.stem}_refined.json")
INTRINSICS_LYX_RESULT = INTRINSICS_RESULT.with_name(f"{INTRINSICS_RESULT.stem}_LYX.yaml")
HAND_EYE_LYX_RESULT = HAND_EYE_RESULT.with_name(f"{HAND_EYE_RESULT.stem}_LYX.yml")

# 取图。
CAMERA_SERIAL = None  # 接有多台 RealSense 时填写序列号字符串
COLOR_WIDTH, COLOR_HEIGHT, FPS = 1280, 720, 30
SAVE_DEPTH = True
DEPTH_WIDTH, DEPTH_HEIGHT = 640, 480
CAPTURE_COUNT = None  # None 表示一直拍到按 Q，也可填自动停止的张数

# 棋盘格参数。列和行都是内角点数，方格边长取实测值。
BOARD_COLS, BOARD_ROWS, SQUARE_MM = 11, 8, 20.0
SHOW_DETECTION_PREVIEW = True  # 求解后逐张显示棋盘格角点，命令行可用 --no-preview 关闭

# 从外部软件抄录 6D 位姿时，按软件的实际单位和旋转格式设置。
# 采集结束时会生成一张按图片序号填写的 .js 位姿表。
HEAD_POSE_LENGTH_UNIT = "m"  # "m" 或 "mm"
HEAD_POSE_ANGLE_UNIT = "rad"  # "rad" 或 "deg"
HEAD_POSE_ROTATION = "rpy"  # "rpy" 为滚转、俯仰、偏航，"rotvec" 为旋转向量
HAND_EYE_POSES_NAME = "head_poses.js"  # 共用采集目录中的位姿文件名
HAND_EYE_POSES_FILE = None  # 仅在单独指定已有位姿文件时填写路径
HAND_EYE_INTRINSICS_SOURCE = "calibrated"  # "calibrated" 用棋盘格标定值，"factory" 用相机内置值
HAND_EYE_BOARD = None  # 留空时，calibrated 读内参文件的棋盘格，factory 读上面的棋盘格配置
HAND_EYE_METHOD = "horaud"
MAX_PNP_RMS_PX = None  # 可填写单张图 PnP 重投影 RMS 的上限
HAND_EYE_REFINE_LOSS_SCALE_PX = 0.5  # --refine 使用的 soft-L1 尺度

# 点选验证。关节输入顺序为（俯仰 J19，水平 J18），符号与零位用于换算控制器读数。
HEAD_JOINT_ANGLE_UNIT = HEAD_POSE_ANGLE_UNIT  # "rad" 或 "deg"
HEAD_JOINT_ZEROS = (0.0, 0.0)  # 与角度输入同单位
HEAD_JOINT_SIGNS = (1, 1)

# K2-DH.xlsx / Sheet1 第 5–8 行。胸前基座是躯干 Tool T6，头部末端是 H3。
# H0、H3 的固定变换格式为 (XYZ 米, RPY 度)。
HEAD_BASE_TO_H0 = ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0))
# MDH 行顺序为水平、俯仰，列顺序与表一致 (alpha 度, a 米, offset 度, d 米)。
HEAD_MDH = (
    (0.0, 0.0, 0.0, 0.1669),  # J18，H0 → H1
    (-90.0, 0.0, 0.0, 0.0),  # J19，H1 → H2
)
HEAD_H2_TO_H3 = ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0))
POINT_DEPTH_RADIUS_PX = 4.0  # 以彩色图像原始像素为单位的深度匹配半径
