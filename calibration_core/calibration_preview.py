"""逐张检查标定实际使用的棋盘格角点。"""

from dataclasses import dataclass

import cv2
import numpy as np

from .calibration_common import Board, ImageSample, NO_CHESSBOARD, read_image


WINDOW_TITLE = "RealSense - Chessboard Review"
NEXT = {10, 13, 32, 0x270000, 65363, ord("n"), ord("N")}
PREVIOUS = {8, 0x250000, 65361}
QUIT = {27, ord("q"), ord("Q")}


@dataclass(frozen=True)
class DetectionReview:
    stage: str
    samples: list[ImageSample]
    board: Board
    views: list[tuple[ImageSample, np.ndarray]]
    skipped: dict[str, str]
    rms_px: dict[str, float]


def render_review(review, index, corners, multiple_stages=False):
    sample = review.samples[index]
    image = read_image(sample.path, cv2.IMREAD_COLOR)
    reason = review.skipped.get(sample.name)
    if image is None:
        image = np.full((460, 960, 3), 31, dtype=np.uint8)
        status, color = "Image could not be read", (120, 129, 255)
    elif corners is not None:
        cv2.drawChessboardCorners(image, review.board.pattern, corners, True)
        if reason:
            status, color = "Chessboard detected | sample excluded", (102, 193, 255)
        else:
            status, color = f"Chessboard detected | {len(corners)} corners", (140, 225, 148)
    elif reason == NO_CHESSBOARD:
        status, color = "No chessboard detected", (120, 129, 255)
    else:
        status, color = "Sample skipped | details in the terminal", (102, 193, 255)

    width, height = image.shape[1], image.shape[0]
    scale = min(1.0, 1120 / width, 560 / height)
    if scale < 1.0:
        size = (max(1, round(width * scale)), max(1, round(height * scale)))
        image = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
    height, width = image.shape[:2]
    canvas_width = max(960, width)
    canvas = np.full((height + 108, canvas_width, 3), (30, 24, 20), dtype=np.uint8)
    left = (canvas_width - width) // 2
    canvas[70:70 + height, left:left + width] = image

    heading = f"{review.stage}   {index + 1:02d}/{len(review.samples):02d}   {sample.path.name}"
    pattern = f"{review.board.cols} x {review.board.rows}"
    status = f"{status}   /   {pattern} inner-corner grid"
    if sample.name in review.rms_px:
        status += f"   /   RMS {review.rms_px[sample.name]:.3f} px"
    controls = "Space / Enter / Right  Next    Left / Backspace  Previous    "
    if multiple_stages:
        controls += "Tab  Switch stage    "
    controls += "Esc / Q  Close"

    cv2.putText(canvas, heading, (16, 29), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (247, 247, 247), 2, cv2.LINE_AA)
    cv2.putText(canvas, status, (16, 54), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1, cv2.LINE_AA)
    cv2.putText(canvas, controls, (16, height + 94), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (216, 211, 204), 1, cv2.LINE_AA)
    return canvas


def wait_for_navigation():
    keys = NEXT | PREVIOUS | QUIT | {9}
    while True:
        key = cv2.waitKeyEx(100)
        try:
            if cv2.getWindowProperty(WINDOW_TITLE, cv2.WND_PROP_VISIBLE) < 1:
                return 27
        except cv2.error:
            return 27
        if key in keys:
            return key


def show_reviews(reviews):
    reviews = [review for review in reviews if review.samples]
    if not reviews:
        return
    corners_by_stage = [{sample.name: corners for sample, corners in review.views} for review in reviews]
    stages = len(reviews)
    print("棋盘格预览已打开。空格或 Enter 下一张，左方向键上一张，Q 或 Esc 关闭。", flush=True)
    stage, index = 0, 0
    cv2.namedWindow(WINDOW_TITLE, cv2.WINDOW_AUTOSIZE)
    try:
        while stage < stages:
            review = reviews[stage]
            sample = review.samples[index]
            if sample.name in review.skipped:
                print(f"{sample.name}（{review.skipped[sample.name]}）", flush=True)
            canvas = render_review(review, index, corners_by_stage[stage].get(sample.name), stages > 1)
            cv2.imshow(WINDOW_TITLE, canvas)
            key = wait_for_navigation()
            if key in QUIT:
                break
            if key in NEXT:
                index += 1
                if index == len(review.samples):
                    stage, index = stage + 1, 0
            elif key in PREVIOUS:
                if index > 0:
                    index -= 1
                elif stage > 0:
                    stage -= 1
                    index = len(reviews[stage].samples) - 1
            elif key == 9 and stages > 1:
                stage = (stage + 1) % stages
                index = min(index, len(reviews[stage].samples) - 1)
    finally:
        try:
            cv2.destroyWindow(WINDOW_TITLE)
        except cv2.error:
            pass
