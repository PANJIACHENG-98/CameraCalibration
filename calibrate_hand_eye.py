"""两轴头部眼在手标定。可编辑默认参数位于 calibration_config.py 开头。"""

import argparse
from dataclasses import asdict, dataclass, replace
from functools import partial
from pathlib import Path

import cv2
import numpy as np

import calibration_config as config
from calibration_core import calibration_preview
from calibration_core.calibration_common import (
    Board,
    check_output_path,
    detect_views,
    factory_color_intrinsics,
    load_dataset,
    numbered_path,
    read_json,
    read_poses,
    report_skipped,
    reprojection_rms,
    rms,
    run_cli,
    write_json,
)


METHODS = {"horaud": cv2.CALIB_HAND_EYE_HORAUD, "park": cv2.CALIB_HAND_EYE_PARK}
INTRINSICS_SOURCES = {"calibrated": "棋盘格标定值", "factory": "RealSense 相机内置值"}


def transform(rotation, translation):
    result = np.eye(4)
    result[:3, :3] = rotation
    result[:3, 3] = np.asarray(translation).reshape(3)
    return result


def inverse_transform(matrix):
    rotation = matrix[:3, :3].T
    return transform(rotation, -rotation @ matrix[:3, 3])


def rotation_from_rpy(angles):
    roll, pitch, yaw = angles
    rx = cv2.Rodrigues(np.array([roll, 0.0, 0.0]))[0]
    ry = cv2.Rodrigues(np.array([0.0, pitch, 0.0]))[0]
    rz = cv2.Rodrigues(np.array([0.0, 0.0, yaw]))[0]
    return rz @ ry @ rx


def xyzrpy_from_transform(matrix):
    rotation = matrix[:3, :3]
    cos_pitch = np.hypot(rotation[0, 0], rotation[1, 0])
    pitch = np.arctan2(-rotation[2, 0], cos_pitch)
    if cos_pitch > 1e-10:
        roll = np.arctan2(rotation[2, 1], rotation[2, 2])
        yaw = np.arctan2(rotation[1, 0], rotation[0, 0])
    else:
        # At gimbal lock, use roll = 0 and absorb the coupled angle into yaw.
        roll = 0.0
        yaw = np.arctan2(-rotation[0, 1], rotation[1, 1])
    x, y, z = matrix[:3, 3].tolist()
    return {
        "x_m": x, "y_m": y, "z_m": z,
        "roll_rad": float(roll), "pitch_rad": float(pitch), "yaw_rad": float(yaw),
    }


def rpy_to_degrees(xyzrpy):
    return {f"{axis}_deg": float(np.rad2deg(xyzrpy[f"{axis}_rad"])) for axis in ("roll", "pitch", "yaw")}


def head_transforms(samples, poses):
    head_poses = {}
    skipped = {}
    image_paths = {}
    for sample in samples:
        number = numbered_path(sample.path)
        if number is None:
            skipped[sample.name] = "图片文件名末尾没有序号"
            continue
        if number in image_paths:
            raise ValueError(f"图片序号重复：{image_paths[number]} 和 {sample.name}")
        image_paths[number] = sample.name
        if number not in poses:
            skipped[sample.name] = "位姿文件中没有同编号的记录"
            continue
        pose = poses[number]
        if pose is None:
            skipped[sample.name] = "头部位姿尚未填写"
            continue
        translation, angles, rotation_format = pose
        rotation = rotation_from_rpy(angles) if rotation_format == "rpy" else cv2.Rodrigues(angles)[0]
        head_poses[sample.name] = transform(rotation, translation)
    return head_poses, skipped


def load_intrinsics(path):
    data = read_json(path)
    try:
        matrix = np.asarray(data["camera_matrix"], dtype=np.float64)
        distortion = np.asarray(data["dist_coeffs"], dtype=np.float64).ravel()
        width, height = data["image_size"]
        board = Board(**data["board"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"内参 JSON 格式无效：{path}") from exc
    if (matrix.shape != (3, 3) or not np.isfinite(matrix).all()
            or min(matrix[0, 0], matrix[1, 1]) <= 0 or not np.allclose(matrix[2], [0, 0, 1])
            or distortion.size not in (4, 5, 8, 12, 14) or not np.isfinite(distortion).all()
            or not all(isinstance(value, int) and value > 0 for value in (width, height))):
        raise ValueError(f"内参矩阵、畸变系数或分辨率无效：{path}")
    return matrix, distortion, (width, height), data.get("camera_serial"), board


def load_factory_intrinsics(dataset):
    factory = factory_color_intrinsics(dataset.color_profile)
    if factory is None:
        raise ValueError(f"相机内置内参需要同组采集的 SDK 记录：{dataset.root / 'session.json'}")
    matrix = np.array([
        [factory["fx"], 0.0, factory["cx"]],
        [0.0, factory["fy"], factory["cy"]],
        [0.0, 0.0, 1.0],
    ])
    return matrix, np.array(factory["coeffs"]), factory["model"]


def factory_pnp_parameters(matrix, coeffs, size, model):
    name = model.removeprefix("distortion.")
    if name == "none":
        return np.zeros(5), None
    if name == "brown_conrady":
        return coeffs, None
    if name in ("inverse_brown_conrady", "modified_brown_conrady") and not np.any(coeffs):
        return coeffs, None
    if name not in ("inverse_brown_conrady", "modified_brown_conrady", "ftheta", "kannala_brandt4"):
        raise ValueError(f"未知的 SDK 彩色畸变模型：{model}")
    if name == "ftheta" and coeffs[0] == 0:
        raise ValueError("SDK F-Theta 畸变参数无效。")

    import pyrealsense2 as rs

    sdk = rs.intrinsics()
    sdk.width, sdk.height = size
    sdk.fx, sdk.fy = float(matrix[0, 0]), float(matrix[1, 1])
    sdk.ppx, sdk.ppy = float(matrix[0, 2]), float(matrix[1, 2])
    sdk.model = getattr(rs.distortion, name)
    sdk.coeffs = coeffs.tolist()
    return None, partial(rs.rs2_project_point_to_pixel, sdk)


def project_sdk_points(project_pixel, camera_points):
    return np.asarray([project_pixel(point) for point in camera_points.tolist()], dtype=np.float64)


def undistort_sdk_corners(corners, matrix, project_pixel):
    # Invert the SDK projection to get ideal pixels for ordinary pinhole PnP.
    pixels = corners.reshape(-1, 2).astype(np.float64)
    focal, center = matrix.diagonal()[:2], matrix[:2, 2]
    rays = np.column_stack(((pixels - center) / focal, np.ones(len(pixels))))
    step = 1e-4
    for _ in range(12):
        projected = project_sdk_points(project_pixel, rays)
        residual = pixels - projected
        if np.max(np.abs(residual)) <= 1e-3:
            return rays[:, :2] * focal + center
        derivative_x = project_sdk_points(project_pixel, rays + [step, 0.0, 0.0]) - projected
        derivative_y = project_sdk_points(project_pixel, rays + [0.0, step, 0.0]) - projected
        jacobian = np.stack((derivative_x, derivative_y), axis=-1) / step
        rays[:, :2] += np.linalg.solve(jacobian, residual[..., None])[..., 0]
    raise ValueError("SDK 畸变反解未收敛。")


@dataclass(frozen=True)
class Observation:
    image: str
    T_base_head: np.ndarray
    T_camera_board: np.ndarray
    pnp_rms_px: float
    corners_px: np.ndarray


def estimate_board_poses(views, board, matrix, distortion, head_poses, max_error, project_pixel=None):
    points = board.object_points_m()
    observations = []
    skipped = {}
    for sample, corners in views:
        observed = corners
        if project_pixel is not None:
            try:
                observed = undistort_sdk_corners(corners, matrix, project_pixel)
            except (ValueError, np.linalg.LinAlgError):
                skipped[sample.name] = "SDK 畸变反解失败"
                continue
        success, rvec, tvec = cv2.solvePnP(points, observed, matrix, distortion, flags=cv2.SOLVEPNP_ITERATIVE)
        if not success or not np.isfinite(rvec).all() or not np.isfinite(tvec).all():
            skipped[sample.name] = "PnP 求解失败"
            continue
        rotation = cv2.Rodrigues(rvec)[0]
        if np.any((points @ rotation[2] + tvec.ravel()[2]) <= 0):
            skipped[sample.name] = "PnP 求得的棋盘格不在相机前方"
            continue
        if project_pixel is None:
            error = reprojection_rms(points, corners, rvec, tvec, matrix, distortion)
        else:
            projected = project_sdk_points(project_pixel, points @ rotation.T + tvec.ravel())
            error = rms(np.linalg.norm(projected - corners.reshape(-1, 2), axis=1))
        if not np.isfinite(error) or (max_error is not None and error > max_error):
            skipped[sample.name] = f"PnP 重投影 RMS 无效或超出上限（{error:.3f} px）"
            continue
        observations.append(Observation(
            sample.name, head_poses[sample.name], transform(rotation, tvec), error,
            corners.reshape(-1, 2).astype(np.float64),
        ))
    return observations, skipped


def rotation_angle(rotation):
    skew = rotation - rotation.swapaxes(-1, -2)
    sine = np.linalg.norm(skew, axis=(-2, -1)) / (2 * np.sqrt(2))
    cosine = (np.trace(rotation, axis1=-2, axis2=-1) - 1) / 2
    return np.arctan2(sine, cosine)


def align_board_origins(observations, board):
    # 棋盘角点可绕中心重新编号。正确编号使相机相对旋转与头部相对旋转角度一致。
    center = np.array([board.cols - 1, board.rows - 1, 0.0]) * (board.square_mm / 2000)
    turns = (0, 90, 180, 270) if board.cols == board.rows else (0, 180)
    grid = np.arange(board.rows * board.cols).reshape(board.rows, board.cols)
    corner_orders = [np.rot90(grid, turn // 90).ravel() for turn in turns]
    symmetries = []
    for degrees in turns:
        rotation = cv2.Rodrigues(np.array([0.0, 0.0, np.deg2rad(degrees)]))[0]
        symmetries.append(transform(rotation, center - rotation @ center))

    aligned = [observations[0]]
    for view in observations[1:]:
        head_rotations = np.stack([ref.T_base_head[:3, :3].T for ref in aligned])
        head_angles = rotation_angle(head_rotations @ view.T_base_head[:3, :3])
        camera_rotations = np.stack([ref.T_camera_board[:3, :3] for ref in aligned])
        candidates = [view.T_camera_board @ symmetry for symmetry in symmetries]
        errors = [
            np.median(np.abs(rotation_angle(camera_rotations @ pose[:3, :3].T) - head_angles))
            for pose in candidates
        ]
        index = int(np.argmin(errors))
        aligned.append(replace(view, T_camera_board=candidates[index], corners_px=view.corners_px[corner_orders[index]]))
    return aligned


def solve_hand_eye(observations, method):
    head_rotations = np.stack([view.T_base_head[:3, :3] for view in observations])
    motion = (head_rotations[1:] - head_rotations[0]).reshape(-1, 3)
    strength = np.linalg.svd(motion, compute_uv=False) / np.sqrt(len(observations) - 1)
    if strength[-1] < 1e-3:
        raise ValueError("头部旋转不足或接近单一轴向，请改变水平和俯仰两个轴的角度后重新采集。")

    rotation, translation = cv2.calibrateHandEye(
        list(head_rotations), [view.T_base_head[:3, 3:4] for view in observations],
        [view.T_camera_board[:3, :3] for view in observations],
        [view.T_camera_board[:3, 3:4] for view in observations],
        method=METHODS[method],
    )
    if (not np.isfinite(translation).all() or not np.isfinite(rotation).all()
            or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-6)
            or not np.isclose(np.linalg.det(rotation), 1.0)):
        raise ValueError("手眼求解未得到有效的刚体变换，请核对头部位姿并补拍两个轴的姿态。")
    return transform(rotation, translation), strength


def board_repeatability(observations, T_head_camera):
    base_boards = np.stack([view.T_base_head @ T_head_camera @ view.T_camera_board for view in observations])
    translations = base_boards[:, :3, 3]
    rotations = base_boards[:, :3, :3]
    mean_translation = translations.mean(axis=0)
    u, _, vt = np.linalg.svd(rotations.mean(axis=0))
    if np.linalg.det(u @ vt) < 0:
        u[:, -1] *= -1
    mean_rotation = u @ vt
    translation_errors = 1000 * np.linalg.norm(translations - mean_translation, axis=1)
    rotation_errors = np.rad2deg(rotation_angle(mean_rotation.T @ rotations))
    return transform(mean_rotation, mean_translation), translation_errors, rotation_errors


def refine_hand_eye(observations, board, T_head_camera, T_base_board, project_points):
    try:
        from scipy.optimize import least_squares
    except ImportError as exc:
        raise RuntimeError("联合重投影精调需要 SciPy。请在 realsense 环境中安装 scipy。") from exc
    scale = config.HAND_EYE_REFINE_LOSS_SCALE_PX
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("HAND_EYE_REFINE_LOSS_SCALE_PX 应为正数。")

    object_points = board.object_points_m().astype(np.float64)
    observed = np.stack([view.corners_px for view in observations])
    head_from_base = np.stack([inverse_transform(view.T_base_head) for view in observations])

    def pack(pose):
        rvec = cv2.Rodrigues(pose[:3, :3])[0].ravel()
        return np.r_[rvec, pose[:3, 3]]

    def unpack(parameters):
        return transform(cv2.Rodrigues(parameters[:3])[0], parameters[3:])

    def camera_corners(parameters):
        X, Y = unpack(parameters[:6]), unpack(parameters[6:])
        T_camera_board = inverse_transform(X) @ head_from_base @ Y
        rotations = T_camera_board[:, :3, :3]
        return object_points @ rotations.swapaxes(-1, -2) + T_camera_board[:, None, :3, 3]

    def residuals(parameters):
        points = camera_corners(parameters).reshape(-1, 3)
        return (project_points(points).reshape(observed.shape) - observed).ravel()

    initial = np.r_[pack(T_head_camera), pack(T_base_board)]
    before = np.linalg.norm(residuals(initial).reshape(observed.shape), axis=-1)
    solution = least_squares(residuals, initial, loss="soft_l1", f_scale=scale, x_scale="jac", max_nfev=100)
    if not solution.success or not np.isfinite(solution.x).all():
        raise ValueError(f"联合重投影精调未收敛：{solution.message}")
    if not np.all(camera_corners(solution.x)[..., 2] > 0):
        raise ValueError("联合重投影精调后有角点位于相机后方，请核对图片和对应位姿。")
    after = np.linalg.norm(solution.fun.reshape(observed.shape), axis=-1)
    return unpack(solution.x[:6]), unpack(solution.x[6:]), before, after


def calculate_hand_eye(observations, dataset, board, size, serial, method, skipped, *, refinement_projection=None):
    if len(observations) < 3:
        raise ValueError(f"有效的图片和位姿只有 {len(observations)} 对，至少需要 3 对。请核对位姿记录和棋盘格检测。")

    observations = align_board_origins(observations, board)
    T_head_camera, strength = solve_hand_eye(observations, method)
    T_base_board, position_errors, angle_errors = board_repeatability(observations, T_head_camera)
    refinement = None
    if refinement_projection is not None:
        initial = T_head_camera
        T_head_camera, T_base_board, before, after = refine_hand_eye(
            observations, board, initial, T_base_board, refinement_projection,
        )
        _, position_errors, angle_errors = board_repeatability(observations, T_head_camera)
        refinement = {
            "method": "joint_reprojection",
            "loss": "soft_l1",
            "loss_scale_px": config.HAND_EYE_REFINE_LOSS_SCALE_PX,
            "T_head_camera_initial": initial.tolist(),
            "reprojection_rms_before_px": rms(before),
            "reprojection_rms_after_px": rms(after),
        }
    xyzrpy = xyzrpy_from_transform(T_head_camera)
    result = {
        "calibration": "eye_in_hand",
        "camera_serial": dataset.serial or serial,
        "image_size": list(size),
        "board": asdict(board),
        "method": method,
        "translation_unit": "m",
        "T_head_camera": T_head_camera.tolist(),
        "T_head_camera_xyzrpy": xyzrpy,
        "T_head_camera_rpy_deg": rpy_to_degrees(xyzrpy),
        "T_camera_head": inverse_transform(T_head_camera).tolist(),
        "T_base_board": T_base_board.tolist(),
        "head_rotation_singular_values": strength.tolist(),
        "board_translation_rms_mm": rms(position_errors),
        "board_rotation_rms_deg": rms(angle_errors),
        "per_image": [
            {"image": view.image, "pnp_rms_px": view.pnp_rms_px,
             "board_translation_error_mm": position, "board_rotation_error_deg": angle}
            for view, position, angle in zip(observations, position_errors, angle_errors)
        ],
        "skipped": skipped,
    }
    if refinement is not None:
        result["refinement"] = refinement
        for entry, errors in zip(result["per_image"], after):
            entry["joint_reprojection_rms_px"] = rms(errors)
    return result


def main():
    parser = argparse.ArgumentParser(description="标定两轴头部与 RealSense 彩色光学坐标系之间的变换。")
    parser.add_argument("--images", type=Path, default=config.CALIBRATION_DIR, help="共用采集目录或编号图片目录")
    parser.add_argument("--intrinsics", type=Path, default=config.INTRINSICS_RESULT, help="棋盘格标定得到的内参 JSON")
    parser.add_argument("--intrinsics-source", choices=INTRINSICS_SOURCES, default=config.HAND_EYE_INTRINSICS_SOURCE,
                        help="选择棋盘格标定值 calibrated 或 RealSense 内置值 factory")
    parser.add_argument("--output", type=Path, help="手眼外参 JSON 输出路径，精调默认写入 *_refined.json")
    parser.add_argument("--poses", type=Path, default=config.HAND_EYE_POSES_FILE, help="按图片序号存放位姿的 .js 文件")
    parser.add_argument("--board", nargs=2, metavar=("COLS", "ROWS"), type=int, help="棋盘格内角点的列数和行数")
    parser.add_argument("--square-mm", type=float, help="一格的实测边长（毫米）")
    parser.add_argument("--method", choices=METHODS, default=config.HAND_EYE_METHOD)
    parser.add_argument("--max-pnp-rms-px", type=float, default=config.MAX_PNP_RMS_PX, help="单张 PnP 重投影 RMS 上限")
    parser.add_argument("--refine", action="store_true", help="对固定棋盘格的全部角点做联合重投影精调")
    parser.add_argument("--preview", action=argparse.BooleanOptionalAction, default=config.SHOW_DETECTION_PREVIEW,
                        help="求解后逐张预览棋盘格角点")
    args = parser.parse_args()
    output = args.output or (config.HAND_EYE_REFINED_RESULT if args.refine else config.HAND_EYE_RESULT)

    max_error = args.max_pnp_rms_px
    if max_error is not None and (not np.isfinite(max_error) or max_error <= 0):
        raise ValueError("PnP 重投影 RMS 上限必须为正数。")
    if args.method not in METHODS:
        raise ValueError(f"手眼求解方法无效：{args.method}")

    source = args.intrinsics_source
    if source not in INTRINSICS_SOURCES:
        raise ValueError("HAND_EYE_INTRINSICS_SOURCE 应为 calibrated 或 factory。")
    dataset = load_dataset(args.images)
    project_pixel = None
    if source == "factory":
        matrix, coeffs, model = load_factory_intrinsics(dataset)
        size, serial = dataset.image_size, dataset.serial
        distortion, project_pixel = factory_pnp_parameters(matrix, coeffs, size, model)
        intrinsics_path = dataset.root / "session.json"
        default_board = (config.BOARD_COLS, config.BOARD_ROWS, config.SQUARE_MM)
    else:
        matrix, distortion, size, serial, board = load_intrinsics(args.intrinsics)
        coeffs, model = distortion, "opencv"
        intrinsics_path = args.intrinsics
        default_board = (board.cols, board.rows, board.square_mm)
    if config.HAND_EYE_BOARD is not None:
        default_board = config.HAND_EYE_BOARD
    board = Board(*default_board)
    pattern = args.board or board.pattern
    square_mm = board.square_mm if args.square_mm is None else args.square_mm
    board = Board(*pattern, square_mm)
    check_output_path(output, dataset, args.intrinsics, intrinsics_path)
    if dataset.image_size is not None and size != dataset.image_size:
        raise ValueError(f"内参对应的分辨率 {size} 与手眼采集分辨率 {dataset.image_size} 不同。")
    if serial and dataset.serial and serial != dataset.serial:
        raise ValueError("内参和手眼数据的 RealSense 序列号不同。")
    print(f"手眼标定使用{INTRINSICS_SOURCES[source]}（{intrinsics_path}）")

    poses_path = args.poses or dataset.root / config.HAND_EYE_POSES_NAME
    head_poses, skipped = head_transforms(dataset.samples, read_poses(poses_path))
    samples = [sample for sample in dataset.samples if sample.name in head_poses]
    _, views, detection_skips = detect_views(samples, board, size)
    skipped.update(detection_skips)
    rms_px = {}

    def project_points(points):
        if project_pixel is not None:
            return project_sdk_points(project_pixel, points)
        zero = np.zeros(3)
        return cv2.projectPoints(points, zero, zero, matrix, distortion)[0]

    try:
        observations, pose_skips = estimate_board_poses(
            views, board, matrix, distortion, head_poses, max_error, project_pixel
        )
        skipped.update(pose_skips)
        report_skipped(skipped)
        rms_px = {view.image: view.pnp_rms_px for view in observations}
        result = calculate_hand_eye(
            observations, dataset, board, size, serial, args.method, skipped,
            refinement_projection=project_points if args.refine else None,
        )
        result["intrinsics_source"] = source
        result["intrinsics"] = {
            "file": str(intrinsics_path.resolve()),
            "camera_matrix": matrix.tolist(),
            "distortion_model": model,
            "dist_coeffs": coeffs.tolist(),
        }
        write_json(output, result)
        print(f"使用 {len(observations)}/{len(dataset.samples)} 对图像和位姿。T_head_camera（平移单位 m）")
        print(np.asarray(result["T_head_camera"]))
        xyzrpy = result["T_head_camera_xyzrpy"]
        print("XYZRPY " + ", ".join(f"{axis}={value:.6f}" for axis, value in xyzrpy.items()))
        rpy_deg = result["T_head_camera_rpy_deg"]
        print("RPY (deg) " + ", ".join(f"{axis}={value:.6f}" for axis, value in rpy_deg.items()))
        print(f"固定棋盘格一致性 RMS：{result['board_translation_rms_mm']:.3f} mm，{result['board_rotation_rms_deg']:.3f}°。")
        if args.refine:
            info = result["refinement"]
            print(f"整组固定棋盘格重投影 RMS（精调前 → 后）："
                  f"{info['reprojection_rms_before_px']:.3f} → {info['reprojection_rms_after_px']:.3f} px。")
        print(f"已保存 {output}")
    finally:
        if args.preview:
            calibration_preview.show_reviews([
                calibration_preview.DetectionReview(f"Hand-eye ({source})", dataset.samples, board, views, skipped, rms_px)
            ])


if __name__ == "__main__":
    run_cli(main)
