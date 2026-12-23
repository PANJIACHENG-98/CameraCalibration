"""采集数据、位姿、棋盘角点和标定结果的共用处理。"""

import argparse
import json
import math
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Optional

import cv2
import numpy as np


IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
NO_CHESSBOARD = "未检测到棋盘格"
POSE_LENGTH_FACTORS = {"m": 1.0, "mm": 0.001}
POSE_ANGLE_FACTORS = {"rad": 1.0, "deg": math.pi / 180}
ROTATION_FIELDS = {"rpy": ("roll", "pitch", "yaw"), "rotvec": ("rx", "ry", "rz")}


def pose_fields(length_unit, angle_unit, rotation):
    if (length_unit not in POSE_LENGTH_FACTORS
            or angle_unit not in POSE_ANGLE_FACTORS
            or rotation not in ROTATION_FIELDS):
        raise ValueError("头部位姿的单位或旋转格式无效，请检查 calibration_config.py。")
    return (
        *(f"{axis}_{length_unit}" for axis in ("tx", "ty", "tz")),
        *(f"{axis}_{angle_unit}" for axis in ROTATION_FIELDS[rotation]),
    )


POSE_FORMATS = {
    pose_fields(length, angle, rotation): (length_factor, angle_factor, rotation)
    for length, length_factor in POSE_LENGTH_FACTORS.items()
    for angle, angle_factor in POSE_ANGLE_FACTORS.items()
    for rotation in ROTATION_FIELDS
}


@dataclass(frozen=True)
class Board:
    cols: int
    rows: int
    square_mm: float

    def __post_init__(self):
        if self.cols < 3 or self.rows < 3:
            raise ValueError("棋盘格的内角点行数和列数都至少为 3。")
        if not math.isfinite(self.square_mm) or self.square_mm <= 0:
            raise ValueError("方格边长必须是正数，单位为毫米。")

    @property
    def pattern(self):
        return self.cols, self.rows

    def object_points_m(self):
        points = np.zeros((self.rows * self.cols, 3), dtype=np.float32)
        points[:, :2] = np.mgrid[: self.cols, : self.rows].T.reshape(-1, 2)
        return points * (self.square_mm / 1000)


@dataclass(frozen=True)
class ImageSample:
    name: str
    path: Path


@dataclass(frozen=True)
class Dataset:
    root: Path
    samples: list[ImageSample]
    image_size: Optional[tuple[int, int]] = None
    serial: Optional[str] = None
    color_profile: Optional[dict] = None


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("必须是正整数")
    return number


def numbered_path(path):
    match = re.search(r"[0-9]+$", path.stem)
    return int(match[0]) if match else None


def write_pose_template(path, fields, numbers):
    poses = {f"{number:06d}": dict.fromkeys(fields) for number in sorted(numbers)}
    payload = json.dumps(poses, indent=2)
    write_text(path, f"const headPoses = {payload};\n")


def parse_pose(value, label):
    if not isinstance(value, dict):
        raise ValueError(f"{label} 需要一个包含 6 个字段的对象。")
    fields = next((keys for keys in POSE_FORMATS if value.keys() == set(keys)), None)
    if fields is None:
        raise ValueError(f"{label} 需填写一组单位一致的 6D 字段。")
    numbers = [value[field] for field in fields]
    if all(number is None for number in numbers):
        return None
    if any(type(number) not in (float, int) or not math.isfinite(number) for number in numbers):
        raise ValueError(f"{label} 的 6 个字段必须全部填写有限数值。")
    length_factor, angle_factor, rotation = POSE_FORMATS[fields]
    translation = length_factor * np.array(numbers[:3], dtype=np.float64)
    angles = angle_factor * np.array(numbers[3:], dtype=np.float64)
    return translation, angles, rotation


def unique_keys(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("对象中存在重复键。")
    return result


def read_poses(path):
    source = path.read_text(encoding="utf-8-sig").strip()
    match = re.fullmatch(r"const\s+headPoses\s*=\s*(\{.*\})\s*;?", source, flags=re.DOTALL)
    if not match:
        raise ValueError(f"位姿文件需使用 const headPoses = {{ ... }}; 格式：{path}")
    try:
        values = json.loads(match[1], object_pairs_hook=unique_keys)
    except ValueError as exc:
        raise ValueError(f"无法读取 {path}。请保留双引号和对象结构。{exc}") from exc
    poses = {}
    for key, value in values.items():
        if not re.fullmatch(r"[0-9]+", key):
            raise ValueError(f"{path} 中的位姿序号必须是数字：{key}")
        number = int(key)
        if number in poses:
            raise ValueError(f"{path} 中的位姿序号重复：{key}")
        poses[number] = parse_pose(value, f"{path.name} 中的位姿 {key}")
    return poses


def read_json(path):
    with path.open(encoding="utf-8-sig") as source:
        result = json.load(source)
    if not isinstance(result, dict):
        raise ValueError(f"JSON 文件需包含一个对象：{path}")
    return result


def write_text(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = None
    try:
        with NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=path.parent, delete=False
        ) as target:
            temp_path = Path(target.name)
            target.write(value)
        temp_path.replace(path)
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)


def write_json(path, value):
    write_text(path, json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def save_png(path, image):
    encoded, buffer = cv2.imencode(".png", image)
    if not encoded:
        raise OSError(f"PNG 编码失败：{path}")
    path.write_bytes(buffer.tobytes())


def load_dataset(root):
    if not root.is_dir():
        raise ValueError(f"找不到图像目录：{root}")
    if root.name == "images" and (root.parent / "session.json").is_file():
        root = root.parent
    manifest = root / "session.json"
    size = serial = color = None
    if manifest.is_file():
        info = read_json(manifest)
        try:
            color = info["color"]
            size = (int(color["width"]), int(color["height"]))
            serial = info["camera"]["serial"]
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"无法从 {manifest} 读取彩色分辨率和相机序列号。") from exc

    folder = root / "images"
    image_dir = folder if size is not None or folder.is_dir() else root
    samples = [
        ImageSample(path.relative_to(root).as_posix(), path)
        for path in sorted(image_dir.iterdir())
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    ]
    return Dataset(root, samples, size, serial, color)


def factory_color_intrinsics(color_profile):
    if color_profile is None or color_profile.get("factory_intrinsics") is None:
        return None

    try:
        source = color_profile["factory_intrinsics"]
        parameters = {key: float(source[key]) for key in ("fx", "fy", "cx", "cy")}
        coeffs = np.asarray(source["coeffs"], dtype=np.float64)
        model = source["model"]
        size = [int(color_profile["width"]), int(color_profile["height"])]
        if (not np.isfinite(list(parameters.values())).all()
                or min(parameters["fx"], parameters["fy"]) <= 0 or min(size) <= 0
                or coeffs.shape != (5,) or not np.isfinite(coeffs).all()
                or not isinstance(model, str) or not model):
            raise ValueError("无效的焦距、主点、分辨率或畸变模型")
    except (KeyError, TypeError, ValueError, OverflowError) as exc:
        raise ValueError("session.json 中的 SDK 彩色内参记录无效。") from exc
    return {
        **parameters,
        "model": model,
        "coeffs": coeffs.tolist(),
        "image_size": size,
        "fps": color_profile.get("fps"),
        "format": color_profile.get("format"),
    }


def check_output_path(output, dataset, *other_inputs):
    if output.suffix.lower() != ".json":
        raise ValueError("标定结果请保存为 .json 文件。")
    inputs = [dataset.root / "session.json", *other_inputs]
    if output.resolve() in {path.resolve() for path in inputs}:
        raise ValueError("输出路径与输入图像、参数或采集元数据重合。")


def read_image(path, mode):
    try:
        data = path.read_bytes()
        if data:
            return cv2.imdecode(np.frombuffer(data, dtype=np.uint8), mode | cv2.IMREAD_IGNORE_ORIENTATION)
    except (OSError, cv2.error):
        pass
    return None


def detect_views(samples, board, image_size=None):
    views = []
    skipped = {}
    for sample in samples:
        gray = read_image(sample.path, cv2.IMREAD_GRAYSCALE)
        if gray is None:
            skipped[sample.name] = "图像读取失败"
            continue
        size = gray.shape[::-1]
        if image_size is not None and size != image_size:
            raise ValueError(f"{sample.name} 的分辨率为 {size}，标定使用 {image_size}。")
        flags = cv2.CALIB_CB_NORMALIZE_IMAGE
        found, corners = cv2.findChessboardCornersSB(gray, board.pattern, flags=flags)
        if not found:
            found, corners = cv2.findChessboardCornersSB(
                gray, board.pattern, flags=flags | cv2.CALIB_CB_EXHAUSTIVE
            )
            if found:
                print(f"扩展搜索检出棋盘格 {sample.name}")
        if not found:
            skipped[sample.name] = NO_CHESSBOARD
            continue
        image_size = size
        views.append((sample, corners))
    return image_size, views, skipped


def rms(values):
    return float(np.sqrt(np.mean(np.square(values))))


def reprojection_rms(points, corners, rvec, tvec, matrix, distortion):
    projected, _ = cv2.projectPoints(points, rvec, tvec, matrix, distortion)
    displacements = projected.reshape(-1, 2) - corners.reshape(-1, 2)
    return rms(np.linalg.norm(displacements, axis=1))


def report_skipped(skipped):
    for image, reason in skipped.items():
        print(f"跳过 {image}（{reason}）")


def run_cli(main):
    try:
        main()
    except KeyboardInterrupt:
        raise SystemExit(130)
    except (ImportError, OSError, RuntimeError, ValueError, cv2.error) as exc:
        print(f"错误：{exc}", file=sys.stderr)
        raise SystemExit(1)
