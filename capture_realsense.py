"""USB RealSense 取图和存储。可编辑默认参数位于 calibration_config.py 开头。"""

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Optional
from uuid import uuid4

import cv2
import numpy as np

import calibration_config as config
from calibration_core.calibration_common import (
    numbered_path,
    pose_fields,
    positive_int,
    run_cli,
    save_png,
    write_json,
    write_pose_template,
)


PREVIEW = "RealSense RGB"


@dataclass(frozen=True)
class Frame:
    color: np.ndarray
    depth: Optional[np.ndarray]


def device_info(rs, device):
    metadata = {}
    for key, field in (
        ("name", rs.camera_info.name),
        ("serial", rs.camera_info.serial_number),
        ("usb", rs.camera_info.usb_type_descriptor),
    ):
        if device.supports(field):
            metadata[key] = device.get_info(field)
    return metadata


def session_info(rs, profile, with_depth):
    device = profile.get_device()
    color = profile.get_stream(rs.stream.color).as_video_stream_profile()
    intrinsics = color.get_intrinsics()
    result = {
        "camera": device_info(rs, device),
        "color": {
            "width": color.width(), "height": color.height(), "fps": color.fps(), "format": "bgr8",
            "factory_intrinsics": {
                "fx": intrinsics.fx, "fy": intrinsics.fy, "cx": intrinsics.ppx, "cy": intrinsics.ppy,
                "model": str(intrinsics.model), "coeffs": list(intrinsics.coeffs),
            },
        },
        "depth": None,
    }
    if with_depth:
        depth = profile.get_stream(rs.stream.depth).as_video_stream_profile()
        result["depth"] = {
            "input_width": depth.width(), "input_height": depth.height(), "fps": depth.fps(),
            "format": "z16", "aligned_to": "color",
            "scale_m_per_unit": device.first_depth_sensor().get_depth_scale(),
        }
    return result


def read_frame(pipeline, align):
    for _ in range(10):
        frames = pipeline.wait_for_frames(5000)
        if align is not None:
            frames = align.process(frames)
        color = frames.get_color_frame()
        depth = frames.get_depth_frame() if align is not None else None
        if color and (align is None or depth):
            return Frame(
                color=np.asanyarray(color.get_data()).copy(),
                depth=None if depth is None else np.asanyarray(depth.get_data()).copy(),
            )
    raise RuntimeError("连续收到不完整的帧，请检查 USB 连接或降低所用流的分辨率。")


def save_frame(output, number, frame):
    suffix = f"{number:06d}"
    image_path = output / "images" / f"rgb_{suffix}.png"
    staged = output / f".capture-{uuid4().hex}"
    staged.mkdir()
    try:
        destinations = []
        save_png(staged / image_path.name, frame.color)
        if frame.depth is not None:
            depth_path = output / "depths" / f"depth_{suffix}.png"
            save_png(staged / depth_path.name, frame.depth)
            destinations.append(depth_path)
        # 最后发布彩色图，避免标定脚本读到尚未保存配套文件的样本。
        destinations.append(image_path)
        published = []
        try:
            for path in destinations:
                if path.exists():
                    raise FileExistsError(f"采集文件已存在：{path}")
                (staged / path.name).rename(path)
                published.append(path)
        except OSError:
            for path in reversed(published):
                path.unlink(missing_ok=True)
            raise
    finally:
        for path in staged.iterdir():
            path.unlink()
        staged.rmdir()
    return image_path


def save_pose_template(output, fields):
    path = output / config.HAND_EYE_POSES_NAME
    numbers = {
        number for image in (output / "images").glob("rgb_*.png")
        if (number := numbered_path(image)) is not None
    }
    if numbers and not path.exists():
        write_pose_template(path, fields, numbers)
        print(f"已生成位姿模板 {path}")


def preview_key(color, saved):
    display = color.copy()
    status = f"P or Space: save   Q or Esc: quit   Saved: {saved}"
    cv2.putText(display, status, (12, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(display, status, (12, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.imshow(PREVIEW, display)
    key = cv2.waitKey(1) & 0xFF
    try:
        visible = cv2.getWindowProperty(PREVIEW, cv2.WND_PROP_VISIBLE) >= 1
    except cv2.error:
        visible = False
    return key if visible else ord("q")


def capture_loop(pipeline, align, args, output, color):
    if not args.single:
        cv2.namedWindow(PREVIEW, cv2.WINDOW_NORMAL)
        width = min(color["width"], 960)
        cv2.resizeWindow(PREVIEW, width, round(width * color["height"] / color["width"]))
        print("在预览窗口按 P 或空格拍摄，按 Q 或 Esc 退出。")

    saved = 0
    while args.count is None or saved < args.count:
        frame = read_frame(pipeline, align)
        if not args.single:
            key = preview_key(frame.color, saved)
            if key in (27, ord("q"), ord("Q")):
                break
            if key not in (ord("p"), ord("P"), ord(" ")):
                continue
        path = save_frame(output, saved + 1, frame)
        saved += 1
        print(f"已保存 {path.relative_to(output)}")
        if args.single:
            break
    print(f"共保存 {saved} 帧。")


def capture(rs, pipeline, profile, args, output, fields):
    align = rs.align(rs.stream.color) if args.depth else None
    metadata = session_info(rs, profile, args.depth)
    for _ in range(15):
        pipeline.wait_for_frames(5000)

    output.mkdir(parents=True, exist_ok=False)
    (output / "images").mkdir()
    if args.depth:
        (output / "depths").mkdir()
    write_json(output / "session.json", metadata)
    color = metadata["color"]
    print(f"{metadata['camera']['name']}，彩色 {color['width']}×{color['height']} @ {color['fps']} fps")
    print(f"存图目录 {output}")
    print(f"每张图请记录同一时刻的 6D 位姿，退出后按序号填入 {config.HAND_EYE_POSES_NAME}。")
    try:
        capture_loop(pipeline, align, args, output, color)
    finally:
        save_pose_template(output, fields)


def main():
    parser = argparse.ArgumentParser(description="一次采集 RealSense 图像、SDK 内参和头部位姿模板。")
    parser.add_argument("--list-devices", action="store_true", help="列出 SDK 当前识别的设备")
    parser.add_argument("--output", type=Path, default=config.CALIBRATION_DIR, help="新建的共用采集目录")
    parser.add_argument("--serial", default=config.CAMERA_SERIAL, help="指定相机序列号")
    parser.add_argument("--width", type=positive_int, default=config.COLOR_WIDTH)
    parser.add_argument("--height", type=positive_int, default=config.COLOR_HEIGHT)
    parser.add_argument("--fps", type=positive_int, default=config.FPS)
    parser.add_argument("--depth", action=argparse.BooleanOptionalAction, default=config.SAVE_DEPTH,
                        help="同时保存与彩色帧对齐的 16 位深度 PNG")
    parser.add_argument("--depth-width", type=positive_int, default=config.DEPTH_WIDTH)
    parser.add_argument("--depth-height", type=positive_int, default=config.DEPTH_HEIGHT)
    count_options = parser.add_mutually_exclusive_group()
    count_options.add_argument("--count", type=positive_int, default=config.CAPTURE_COUNT, help="拍满指定张数后退出")
    count_options.add_argument("--single", action="store_true", help="跳过预览，保存一帧后退出")
    args = parser.parse_args()

    import pyrealsense2 as rs

    context = rs.context()
    devices = [device_info(rs, device) for device in context.query_devices()]
    if args.list_devices:
        for device in devices:
            print(f"{device['name']}  serial={device['serial']}  USB={device.get('usb', '?')}")
        if not devices:
            print("SDK 未检测到 RealSense 设备。")
        return
    if not devices:
        raise RuntimeError("SDK 未检测到 RealSense。请检查 USB 连接和 Windows 设备管理器后重试。")
    if args.serial is None and len(devices) > 1:
        raise ValueError("检测到多台 RealSense，请用 --list-devices 查看并用 --serial 选定。")
    serial = args.serial or devices[0]["serial"]
    if serial not in {device["serial"] for device in devices}:
        raise ValueError(f"找不到相机 {serial}，请用 --list-devices 核对序列号。")

    output = args.output
    if output.exists():
        raise ValueError(f"采集目录已存在：{output}。请指定新的存图目录。")
    if args.count is not None and args.count < 1:
        raise ValueError("采集张数必须为正整数或 None。")
    name = Path(config.HAND_EYE_POSES_NAME)
    if name.name != str(name) or name.suffix.lower() != ".js":
        raise ValueError("HAND_EYE_POSES_NAME 应为 .js 文件名。")
    fields = pose_fields(config.HEAD_POSE_LENGTH_UNIT, config.HEAD_POSE_ANGLE_UNIT, config.HEAD_POSE_ROTATION)

    pipeline = rs.pipeline(context)
    streams = rs.config()
    streams.enable_device(serial)
    streams.enable_stream(rs.stream.color, args.width, args.height, rs.format.bgr8, args.fps)
    if args.depth:
        streams.enable_stream(rs.stream.depth, args.depth_width, args.depth_height, rs.format.z16, args.fps)
    profile = pipeline.start(streams)
    try:
        capture(rs, pipeline, profile, args, output, fields)
    finally:
        try:
            pipeline.stop()
        finally:
            if not args.single:
                cv2.destroyAllWindows()


if __name__ == "__main__":
    run_cli(main)
