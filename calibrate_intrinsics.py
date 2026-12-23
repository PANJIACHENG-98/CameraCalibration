"""彩色相机内参标定。可编辑默认参数位于 calibration_config.py 开头。"""

import argparse
from dataclasses import asdict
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
    report_skipped,
    reprojection_rms,
    run_cli,
    write_json,
)


DISTORTION_ORDER = ("k1", "k2", "p1", "p2", "k3")


def compare_factory_intrinsics(color_profile, matrix, distortion):
    try:
        factory = factory_color_intrinsics(color_profile)
    except ValueError:
        print("session.json 的 SDK 内参未通过校验，本次结果仅报告棋盘格标定值。")
        return None, None
    if factory is None:
        return None, None

    measured = {
        "fx": float(matrix[0, 0]), "fy": float(matrix[1, 1]),
        "cx": float(matrix[0, 2]), "cy": float(matrix[1, 2]),
    }
    sdk_values = {key: factory[key] for key in measured}
    model = factory["model"]
    delta_px = {key: measured[key] - sdk_values[key] for key in measured}
    comparison = {
        "delta_px": delta_px,
        "focal_length_delta_percent": {key: 100 * delta_px[key] / sdk_values[key] for key in ("fx", "fy")},
        "distortion_delta": None,
    }
    if model in ("distortion.brown_conrady", "brown_conrady"):
        comparison["distortion_delta"] = dict(zip(DISTORTION_ORDER, (distortion.ravel() - factory["coeffs"]).tolist()))

    print("彩色内参比较（像素，差值为本次标定减 SDK 记录）")
    print(f"{'':4s} {'SDK':>12s} {'OpenCV':>12s} {'Delta':>12s}")
    for key in measured:
        print(f"{key:4s} {sdk_values[key]:12.4f} {measured[key]:12.4f} {delta_px[key]:+12.4f}")
    print(f"SDK 畸变模型 {model}")
    return factory, comparison


def calculate_intrinsics(dataset, board, image_size, views, skipped):
    if len(views) < 3:
        raise ValueError(f"检测到 {len(views)} 张有效图片，内参标定至少需要 3 张不同视角。")

    samples, corners = zip(*views)
    if all(np.array_equal(view, corners[0]) for view in corners[1:]):
        raise ValueError("棋盘格角点在所有图像中相同，请转动头部改变棋盘格在画面中的位置和角度。")

    points = board.object_points_m()
    error, matrix, distortion, rvecs, tvecs = cv2.calibrateCamera(
        [points] * len(views), corners, image_size, None, None
    )
    if not np.isfinite(error) or not cv2.checkRange(matrix)[0] or not cv2.checkRange(distortion)[0]:
        raise ValueError("内参求解未收敛，请采集不同朝向和距离的棋盘格图片。")
    if min(matrix[0, 0], matrix[1, 1]) <= 0:
        raise ValueError("求得的焦距无效，请检查棋盘格参数和采集角度。")

    normals = np.stack([cv2.Rodrigues(rvec)[0][:, 2] for rvec in rvecs])
    if np.max(np.linalg.norm(np.cross(normals[0], normals), axis=1)) < 1e-3:
        raise ValueError("棋盘格在图像中的朝向基本相同，请扩大头部在水平和俯仰方向的运动范围。")

    factory, comparison = compare_factory_intrinsics(dataset.color_profile, matrix, distortion)
    return {
        "calibration": "color_intrinsics",
        "image_size": list(image_size),
        "camera_serial": dataset.serial,
        "board": asdict(board),
        "camera_matrix": matrix.tolist(),
        "distortion_model": "brown_conrady",
        "dist_coeff_order": list(DISTORTION_ORDER),
        "dist_coeffs": distortion.ravel().tolist(),
        "factory_intrinsics": factory,
        "factory_comparison": comparison,
        "reprojection_rms_px": error,
        "per_image": [
            {
                "image": sample.name,
                "reprojection_rms_px": reprojection_rms(points, observed, rv, tv, matrix, distortion),
            }
            for sample, observed, rv, tv in zip(samples, corners, rvecs, tvecs)
        ],
        "skipped": skipped,
    }


def main():
    parser = argparse.ArgumentParser(description="用棋盘格图片标定 RealSense 彩色相机内参。")
    parser.add_argument("--images", type=Path, default=config.CALIBRATION_DIR, help="共用采集目录或普通图片目录")
    parser.add_argument("--output", type=Path, default=config.INTRINSICS_RESULT, help="内参 JSON 输出路径")
    parser.add_argument("--board", nargs=2, metavar=("COLS", "ROWS"), type=int,
                        default=(config.BOARD_COLS, config.BOARD_ROWS), help="棋盘格内角点的列数和行数")
    parser.add_argument("--square-mm", type=float, default=config.SQUARE_MM, help="一格的实测边长（毫米）")
    parser.add_argument("--preview", action=argparse.BooleanOptionalAction, default=config.SHOW_DETECTION_PREVIEW,
                        help="求解后逐张预览棋盘格角点")
    args = parser.parse_args()

    board = Board(*args.board, args.square_mm)
    dataset = load_dataset(args.images)
    check_output_path(args.output, dataset)
    image_size, views, skipped = detect_views(dataset.samples, board, dataset.image_size)
    report_skipped(skipped)
    rms_px = {}
    try:
        result = calculate_intrinsics(dataset, board, image_size, views, skipped)
        rms_px = {item["image"]: item["reprojection_rms_px"] for item in result["per_image"]}
        write_json(args.output, result)
        print(f"使用 {len(views)}/{len(dataset.samples)} 张图片，重投影 RMS 为 {result['reprojection_rms_px']:.4f} px。")
        print(np.asarray(result["camera_matrix"]))
        print(f"已保存 {args.output}")
    finally:
        if args.preview:
            calibration_preview.show_reviews([
                calibration_preview.DetectionReview("Intrinsics", dataset.samples, board, views, skipped, rms_px)
            ])


if __name__ == "__main__":
    run_cli(main)
