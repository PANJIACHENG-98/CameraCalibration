"""在 RealSense 彩色图中点选一点，输出胸前基座坐标。"""

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

import cv2
import numpy as np

import calibration_config as config
from calibrate_hand_eye import (
    factory_pnp_parameters,
    inverse_transform,
    load_intrinsics,
    project_sdk_points,
    rotation_from_rpy,
    transform,
    undistort_sdk_corners,
)
from calibration_core.calibration_common import POSE_ANGLE_FACTORS, read_json, run_cli
from capture_realsense import device_info


WINDOW = "RealSense - Chest Base Point"


@dataclass(frozen=True)
class PointCalibration:
    T_head_camera: np.ndarray
    size: tuple[int, int]
    serial: Optional[str]
    source: str
    matrix: np.ndarray
    distortion: Optional[np.ndarray]
    project_pixel: Optional[Callable] = None
    T_head_camera_initial: Optional[np.ndarray] = None


def read_pose_matrix(value, field, path):
    try:
        matrix = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field} 应是有效的 4×4 齐次矩阵：{path}") from exc
    if (matrix.shape != (4, 4) or not np.isfinite(matrix).all()
            or not np.allclose(matrix[3], [0, 0, 0, 1])):
        raise ValueError(f"{field} 应是有效的 4×4 齐次矩阵：{path}")
    rotation = matrix[:3, :3]
    if not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-6) or np.linalg.det(rotation) < 0:
        raise ValueError(f"{field} 的旋转矩阵无效：{path}")
    return matrix


def load_point_calibration(path):
    result = read_json(path)
    try:
        width, height = result["image_size"]
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"手眼结果缺少有效的彩色分辨率：{path}") from exc
    size = (width, height)
    if not all(isinstance(value, int) and value > 0 for value in size):
        raise ValueError(f"手眼结果的彩色分辨率无效：{size}")
    if result.get("translation_unit", "m") != "m":
        raise ValueError(f"手眼结果的平移应以米计：{path}")
    T_head_camera = read_pose_matrix(result.get("T_head_camera"), "T_head_camera", path)
    initial = None
    refinement = result.get("refinement")
    if isinstance(refinement, dict) and "T_head_camera_initial" in refinement:
        initial = read_pose_matrix(refinement["T_head_camera_initial"], "T_head_camera_initial", path)

    serial = result.get("camera_serial")
    source = result.get("intrinsics_source", "calibrated")
    project_pixel = None
    intrinsics = result.get("intrinsics")
    if intrinsics is None:
        if source != "calibrated":
            raise ValueError(f"手眼结果需要记录所用内参。请重新运行手眼脚本生成 {path}。")
        matrix, distortion, inner_size, inner_serial, _ = load_intrinsics(config.INTRINSICS_RESULT)
        if inner_size != size or (serial and inner_serial and serial != inner_serial):
            raise ValueError("旧版手眼结果与当前彩色内参的分辨率或相机序列号不一致。")
        print(f"旧版手眼结果的彩色内参读取自 {config.INTRINSICS_RESULT}")
        return PointCalibration(T_head_camera, size, serial or inner_serial, source, matrix, distortion,
                                T_head_camera_initial=initial)

    try:
        matrix = np.asarray(intrinsics["camera_matrix"], dtype=np.float64)
        coeffs = np.asarray(intrinsics["dist_coeffs"], dtype=np.float64).ravel()
        model = intrinsics["distortion_model"]
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"手眼结果里的彩色内参格式无效：{path}") from exc
    if (matrix.shape != (3, 3) or not np.isfinite(matrix).all()
            or min(matrix[0, 0], matrix[1, 1]) <= 0 or not np.allclose(matrix[2], [0, 0, 1])
            or not np.isfinite(coeffs).all()):
        raise ValueError(f"手眼结果里的彩色内参数值无效：{path}")
    if source == "factory" and isinstance(model, str) and coeffs.size == 5:
        distortion, project_pixel = factory_pnp_parameters(matrix, coeffs, size, model)
    elif source == "calibrated" and coeffs.size in (4, 5, 8, 12, 14):
        distortion = coeffs
    else:
        raise ValueError(f"手眼结果的内参来源或畸变系数不匹配：{path}")
    return PointCalibration(T_head_camera, size, serial, source, matrix, distortion, project_pixel, initial)


def mdh_transform(row, joint_rad):
    alpha_deg, a_m, offset_deg, d_m = row
    alpha, offset = np.deg2rad([alpha_deg, offset_deg])
    theta = joint_rad + offset
    ca, sa = np.cos(alpha), np.sin(alpha)
    ct, st = np.cos(theta), np.sin(theta)
    # Modified DH: Tx(a) @ Rx(alpha) @ Rz(theta) @ Tz(d).
    return transform(
        [[ct, -st, 0], [ca * st, ca * ct, -sa], [sa * st, sa * ct, ca]],
        [a_m, -d_m * sa, d_m * ca],
    )


def head_pose_from_joints(pitch_reading, yaw_reading):
    unit = config.HEAD_JOINT_ANGLE_UNIT
    if unit not in POSE_ANGLE_FACTORS:
        raise ValueError("HEAD_JOINT_ANGLE_UNIT 应为 rad 或 deg。")
    readings = np.array([pitch_reading, yaw_reading], dtype=np.float64)
    zeros = np.asarray(config.HEAD_JOINT_ZEROS, dtype=np.float64)
    signs = np.asarray(config.HEAD_JOINT_SIGNS, dtype=np.float64)
    if (zeros.shape != (2,) or signs.shape != (2,) or not np.isfinite(zeros).all()
            or not np.isin(signs, (-1, 1)).all() or not np.isfinite(readings).all()):
        raise ValueError("请检查两个关节的读数、零位和方向，方向应为 +1 或 -1。")
    pitch, yaw = (readings - zeros) * signs * POSE_ANGLE_FACTORS[unit]

    mdh_rows = np.asarray(config.HEAD_MDH, dtype=np.float64)
    if mdh_rows.shape != (2, 4) or not np.isfinite(mdh_rows).all():
        raise ValueError("HEAD_MDH 应按顺序填写水平、俯仰两行，每行四个有限数值。")
    base_xyz, base_rpy_deg = config.HEAD_BASE_TO_H0
    tool_xyz, tool_rpy_deg = config.HEAD_H2_TO_H3
    T_base_h0 = transform(rotation_from_rpy(np.deg2rad(base_rpy_deg)), base_xyz)
    T_h0_h1 = mdh_transform(mdh_rows[0], yaw)
    T_h1_h2 = mdh_transform(mdh_rows[1], pitch)
    T_h2_h3 = transform(rotation_from_rpy(np.deg2rad(tool_rpy_deg)), tool_xyz)
    T_base_head = T_base_h0 @ T_h0_h1 @ T_h1_h2 @ T_h2_h3
    if not np.isfinite(T_base_head).all():
        raise ValueError("请检查头部的固定变换与关节角度是否为有限数值。")
    return T_base_head


def project_color(points, calibration):
    if calibration.project_pixel is not None:
        return project_sdk_points(calibration.project_pixel, points)
    zero = np.zeros(3)
    # Bound the temporary Jacobian allocated by OpenCV when projecting a full depth frame.
    batch_size = 65536
    return np.concatenate([
        cv2.projectPoints(points[i:i + batch_size], zero, zero, calibration.matrix, calibration.distortion)[0]
        for i in range(0, len(points), batch_size)
    ]).reshape(-1, 2)


def color_ray(pixel, calibration):
    corner = np.asarray(pixel, dtype=np.float64).reshape(1, 1, 2)
    if calibration.project_pixel is not None:
        ideal = undistort_sdk_corners(corner, calibration.matrix, calibration.project_pixel)[0]
        xy = (ideal - calibration.matrix[:2, 2]) / calibration.matrix.diagonal()[:2]
    else:
        criteria = (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 30, 1e-8)
        xy = cv2.undistortPointsIter(corner, calibration.matrix, calibration.distortion, None, None, criteria).ravel()
    return np.array([xy[0], xy[1], 1.0])


def point_at_pixel(vertices, T_color_depth, calibration, pixel, radius_px):
    valid = (vertices[:, 2] > 0) & np.isfinite(vertices).all(axis=1)
    depth_points = vertices[valid]
    color_points = depth_points @ T_color_depth[:3, :3].T + T_color_depth[:3, 3]
    color_points = color_points[color_points[:, 2] > 0]
    if not len(color_points):
        raise ValueError("当前帧没有有效深度。")

    projections = project_color(color_points, calibration)
    offsets = projections - pixel
    in_box = np.flatnonzero(np.all(np.abs(offsets) <= radius_px, axis=1))
    squared_distances = np.sum(offsets[in_box] ** 2, axis=1)
    in_radius = squared_distances <= radius_px ** 2
    nearby = in_box[in_radius]
    if not nearby.size:
        raise ValueError(f"所选像素在 {radius_px:g} px 范围内没有匹配的深度点。")
    closest = nearby[np.argmin(squared_distances[in_radius])]
    same_pixel = nearby[np.all(np.abs(offsets[nearby]) < 0.5, axis=1)]
    if same_pixel.size:
        closest = same_pixel[np.argmin(color_points[same_pixel, 2])]

    ray = color_ray(pixel, calibration)
    if not np.isfinite(ray).all() or np.linalg.norm(project_color(ray.reshape(1, 3), calibration)[0] - pixel) > 0.05:
        raise ValueError("所选像素的彩色畸变反解未收敛。")
    # The depth vertex is first expressed in the color optical frame to get color Z.
    return ray * color_points[closest, 2], float(np.linalg.norm(offsets[closest]))


def joint_input():
    unit = config.HEAD_JOINT_ANGLE_UNIT
    while True:
        try:
            value = input(f"请输入 J19 俯仰角、J18 水平角（{unit}，用空格分隔，直接回车取消）\n> ").strip()
        except EOFError as exc:
            raise RuntimeError("请在可输入内容的 PowerShell 或 Conda 终端中运行。") from exc
        if not value:
            return None
        try:
            pitch, yaw = [float(item) for item in value.replace("，", " ").replace(",", " ").split()]
            if np.isfinite([pitch, yaw]).all():
                return pitch, yaw
        except ValueError:
            pass
        print("请输入两个有效数字，顺序为俯仰、水平。")


def display_frame(color_image, status, pixel=None):
    height = color_image.shape[0]
    canvas = cv2.copyMakeBorder(color_image, 0, 38, 0, 0, cv2.BORDER_CONSTANT, value=(28, 24, 20))
    if pixel is not None:
        cv2.drawMarker(canvas, pixel, (35, 235, 245), cv2.MARKER_CROSS, 26, 2, cv2.LINE_AA)
    cv2.putText(canvas, status, (12, height + 25), cv2.FONT_HERSHEY_SIMPLEX, 0.62,
                (245, 245, 245), 1, cv2.LINE_AA)
    cv2.imshow(WINDOW, canvas)


def preview_finished():
    key = cv2.waitKey(1) & 0xFF
    try:
        return key in (27, ord("q"), ord("Q")) or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1
    except cv2.error:
        return True


def report_reference_errors(calibration, T_base_head, T_base_camera, pixel, camera_xyz, base_xyz, reference_xyz):
    initial = calibration.T_head_camera_initial
    if initial is not None:
        initial_xyz = (T_base_head @ initial @ np.r_[camera_xyz, 1.0])[:3]
        initial_error = np.linalg.norm(initial_xyz - reference_xyz) * 1000
        print(f"精调前同一点三维误差 {initial_error:.2f} mm")

    xyz_error = (base_xyz - reference_xyz) * 1000
    print("视觉减参考 ΔXYZ (mm)  " + ", ".join(f"{value:+.3f}" for value in xyz_error)
          + f"，三维误差 {np.linalg.norm(xyz_error):.2f} mm")

    T_camera_base = inverse_transform(T_base_camera)
    camera_reference = (T_camera_base @ np.r_[reference_xyz, 1.0])[:3]
    if not np.isfinite(camera_reference).all() or camera_reference[2] <= 0:
        print("参考点未投影到相机前方，请确认它是胸前 T6 中的表面点。", flush=True)
        return
    projected = project_color(camera_reference.reshape(1, 3), calibration)[0]
    if not np.isfinite(projected).all():
        print("参考点的投影无效，请确认参考点坐标。", flush=True)
        return
    pixel_error = np.linalg.norm(projected - pixel)
    depth_error = (camera_xyz[2] - camera_reference[2]) * 1000
    print(f"参考投影 ({projected[0]:.2f}, {projected[1]:.2f})，与点击相差 {pixel_error:.2f} px")
    print(f"参考彩色光轴深度 {camera_reference[2] * 1000:.2f} mm，实测减参考 {depth_error:+.2f} mm", flush=True)


def measure_live(rs, pipeline, profile, calibration, reference_xyz=None):
    color_profile = profile.get_stream(rs.stream.color).as_video_stream_profile()
    depth_profile = profile.get_stream(rs.stream.depth).as_video_stream_profile()
    width, height = calibration.size
    if (color_profile.width(), color_profile.height()) != calibration.size:
        raise ValueError("当前彩色流分辨率与手眼标定结果不一致。")
    extrinsics = depth_profile.get_extrinsics_to(color_profile)
    T_color_depth = transform(np.reshape(extrinsics.rotation, (3, 3), order="F"), extrinsics.translation)
    pointcloud = rs.pointcloud()
    pending = None

    def on_mouse(event, x, y, flags, userdata):
        nonlocal pending
        if event == cv2.EVENT_LBUTTONDOWN and pending is None and 0 <= x < width and 0 <= y < height:
            pending = (x, y)

    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    try:
        preview_width = min(width, 1050)
        cv2.resizeWindow(WINDOW, preview_width, round((height + 38) * preview_width / width))
        cv2.setMouseCallback(WINDOW, on_mouse)
        print("手臂工具和头部停稳后，左键点选工具上的对应物理点。按 Q 或 Esc 结束。", flush=True)
        while True:
            frames = pipeline.wait_for_frames(5000)
            color, depth = frames.get_color_frame(), frames.get_depth_frame()
            if color and depth:
                image = np.asanyarray(color.get_data())
                display_frame(image, "Left click to measure   Q / Esc to quit")
            if preview_finished():
                break
            if pending is None or not color or not depth:
                continue

            # Keep the same color/depth pair for this click while waiting for the actual joint readings.
            pixel = pending
            display_frame(image, "Selection frozen   Enter joint readings in the terminal", pixel)
            if preview_finished():
                break
            cloud = pointcloud.calculate(depth)
            vertices = np.asanyarray(cloud.get_vertices()).view(np.float32).reshape(-1, 3)
            try:
                camera_xyz, match_px = point_at_pixel(vertices, T_color_depth, calibration, pixel, config.POINT_DEPTH_RADIUS_PX)
            except (ValueError, np.linalg.LinAlgError) as exc:
                print(f"像素 {pixel} 测量失败。{exc}", flush=True)
                pending = None
                continue

            print(f"\n彩色像素 {pixel}，有效深度匹配距离 {match_px:.2f} px，彩色光轴深度 {camera_xyz[2] * 1000:.2f} mm")
            readings = joint_input()
            if readings is not None:
                T_base_head = head_pose_from_joints(*readings)
                T_base_camera = T_base_head @ calibration.T_head_camera
                base_xyz = (T_base_camera @ np.r_[camera_xyz, 1.0])[:3]
                print("胸前基座 XYZ (mm)  " + ", ".join(f"{value * 1000:.3f}" for value in base_xyz), flush=True)
                if reference_xyz is not None:
                    report_reference_errors(calibration, T_base_head, T_base_camera, pixel, camera_xyz, base_xyz,
                                            reference_xyz)
            pending = None
    finally:
        try:
            cv2.destroyWindow(WINDOW)
        except cv2.error:
            pass


def main():
    parser = argparse.ArgumentParser(description="点选 RealSense 彩色图一点，输入头部两关节角度，计算胸前基座 XYZ。")
    parser.add_argument("--hand-eye", type=Path, default=config.HAND_EYE_RESULT, help="当前流程的手眼外参 JSON")
    parser.add_argument("--serial", default=config.CAMERA_SERIAL, help="相机序列号，默认读取手眼结果")
    parser.add_argument("--reference-xyz-mm", nargs=3, type=float, metavar=("X", "Y", "Z"),
                        help="点选表面点在胸前 T6 中的参考位置，单位 mm")
    args = parser.parse_args()

    calibration = load_point_calibration(args.hand_eye)
    reference_xyz = None
    if args.reference_xyz_mm is not None:
        reference_xyz = np.asarray(args.reference_xyz_mm) / 1000
        if not np.isfinite(reference_xyz).all():
            raise ValueError("参考点 XYZ 应是有限的毫米数值。")
    head_pose_from_joints(0.0, 0.0)
    if not np.isfinite(config.POINT_DEPTH_RADIUS_PX) or config.POINT_DEPTH_RADIUS_PX <= 0:
        raise ValueError("POINT_DEPTH_RADIUS_PX 应为正数。")
    if args.serial and calibration.serial and args.serial != calibration.serial:
        raise ValueError("指定的相机序列号与手眼结果中的相机不一致。")

    import pyrealsense2 as rs

    context = rs.context()
    devices = [device_info(rs, device) for device in context.query_devices()]
    if not devices:
        raise RuntimeError("SDK 未检测到 RealSense 设备。接好 USB 后可用 capture_realsense.py --list-devices 检查。")
    serial = args.serial or calibration.serial
    if serial is None and len(devices) > 1:
        raise ValueError("检测到多台相机，请用 --serial 选定标定时的相机。")
    serial = serial or devices[0]["serial"]
    if serial not in {device["serial"] for device in devices}:
        raise ValueError(f"未找到手眼标定对应的相机 {serial}。")

    pipeline = rs.pipeline(context)
    streams = rs.config()
    streams.enable_device(serial)
    streams.enable_stream(rs.stream.color, *calibration.size, rs.format.bgr8, config.FPS)
    streams.enable_stream(rs.stream.depth, config.DEPTH_WIDTH, config.DEPTH_HEIGHT, rs.format.z16, config.FPS)
    profile = pipeline.start(streams)
    try:
        print(f"手眼外参 {args.hand_eye}，彩色内参来源 {calibration.source}")
        if reference_xyz is not None:
            print("胸前 T6 参考点 XYZ (mm)  " + ", ".join(f"{value:g}" for value in args.reference_xyz_mm))
        measure_live(rs, pipeline, profile, calibration, reference_xyz)
    finally:
        pipeline.stop()


if __name__ == "__main__":
    run_cli(main)
