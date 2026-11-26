"""用单个摄像头预览 VRChat 全身追踪所需的三个位置。"""

import argparse
from contextlib import nullcontext
from pathlib import Path
import socket
import time

import cv2
import mediapipe as mp
from cv2_enumerate_cameras import enumerate_cameras

from vrc_osc import FOOT_LANDMARKS, LiveTrackers


WINDOW = "VRC Pose Preview"
CAMERA_BACKEND = cv2.CAP_MSMF
FULL_MODEL = Path(__file__).with_name("pose_landmarker_full.task")
LITE_MODEL = Path(__file__).with_name("pose_landmarker_lite.task")
MIN_VISIBILITY = 0.55
HOLD_MS = 250
LEFT_HIP, RIGHT_HIP = 23, 24
LEFT_ANKLE, RIGHT_ANKLE = 27, 28


def pixel_position(landmark, width, height):
    """将图像中的归一化坐标换算成像素坐标。"""
    if landmark.visibility is None or landmark.visibility < MIN_VISIBILITY:
        return None
    if not (0 <= landmark.x < 1 and 0 <= landmark.y < 1):
        return None
    return int(landmark.x * width), int(landmark.y * height)


def tracking_points(landmarks, width, height):
    points = dict.fromkeys(("Hips", "Left ankle", "Right ankle"))
    if not landmarks:
        return points

    left_hip = pixel_position(landmarks[LEFT_HIP], width, height)
    right_hip = pixel_position(landmarks[RIGHT_HIP], width, height)
    if left_hip is not None and right_hip is not None:
        points["Hips"] = (
            (left_hip[0] + right_hip[0]) // 2,
            (left_hip[1] + right_hip[1]) // 2,
        )
    points["Left ankle"] = pixel_position(landmarks[LEFT_ANKLE], width, height)
    points["Right ankle"] = pixel_position(landmarks[RIGHT_ANKLE], width, height)
    return points


def hold_recent_points(points, last_seen, timestamp_ms):
    """短暂保留刚丢失的点，供预览标记使用。"""
    held = {}
    for name, point in points.items():
        if point is not None:
            last_seen[name] = (point, timestamp_ms)
        elif name in last_seen:
            last_point, last_timestamp = last_seen[name]
            if timestamp_ms - last_timestamp < HOLD_MS:
                held[name] = last_point
            else:
                del last_seen[name]
    return held


def label(frame, text, x, y):
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(frame, text, (x, y), font, 0.55, (15, 15, 15), 3, cv2.LINE_AA)
    cv2.putText(frame, text, (x, y), font, 0.55, (255, 255, 255), 1, cv2.LINE_AA)


def annotate_frame(frame, landmarker, timestamp_ms, last_seen):
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    result = landmarker.detect_for_video(image, timestamp_ms)
    landmarks = result.pose_landmarks[0] if result.pose_landmarks else []
    height, width = frame.shape[:2]
    points = tracking_points(landmarks, width, height)
    held = hold_recent_points(points, last_seen, timestamp_ms)

    if landmarks:
        for heel_index, toe_index in FOOT_LANDMARKS.values():
            heel = pixel_position(landmarks[heel_index], width, height)
            toe = pixel_position(landmarks[toe_index], width, height)
            if heel is not None and toe is not None:
                cv2.line(frame, heel, toe, (245, 203, 93), 2, cv2.LINE_AA)

    for name, point in points.items():
        position = point if point is not None else held.get(name)
        if position is None:
            continue
        x, y = position
        if point is not None:
            cv2.circle(frame, position, 7, (15, 15, 15), -1, cv2.LINE_AA)
            cv2.circle(frame, position, 5, (90, 232, 125), -1, cv2.LINE_AA)
        else:
            cv2.circle(frame, position, 6, (45, 190, 255), 2, cv2.LINE_AA)
        label(frame, name, max(4, min(x + 10, width - 106)), max(18, y - 8))

    count = sum(point is not None for point in points.values())
    status = f"Tracking {count}/3" if landmarks else "No pose"
    label(frame, f"{status}  |  Held {len(held)}  |  Esc to quit", 12, 24)
    return points, result


def run_camera(camera_index, model_file, send_osc=False, height_cm=None):
    # 先用 Python 读模型，支持工作区路径中的中文字符。
    model_bytes = model_file.read_bytes()
    vision = mp.tasks.vision
    options = vision.PoseLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_buffer=model_bytes),
        running_mode=vision.RunningMode.VIDEO,
    )

    camera = cv2.VideoCapture(camera_index, CAMERA_BACKEND)
    try:
        if not camera.isOpened():
            raise RuntimeError(f"无法打开摄像头 {camera_index}。请检查相机权限或换一个编号。")
        connection = socket.socket(socket.AF_INET, socket.SOCK_DGRAM) if send_osc else nullcontext()
        with connection as sender, vision.PoseLandmarker.create_from_options(options) as landmarker:
            live = LiveTrackers(sender, height_cm=height_cm) if sender is not None else None
            if live is not None:
                print("动捕预览按键　C 对准站姿，D 校准迈步深度，F 前移，B 后移，0 清除微调。", flush=True)
                print("按 D 后有 5 秒到位。右脚留在 C 时的脚印，左脚向镜头迈约 30 厘米，两脚踩平。", flush=True)
            cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
            last_timestamp = -1
            last_seen = {}
            while True:
                ok, frame = camera.read()
                if not ok:
                    raise RuntimeError("摄像头停止返回画面。")
                timestamp = max(last_timestamp + 1, time.monotonic_ns() // 1_000_000)
                points, result = annotate_frame(frame, landmarker, timestamp, last_seen)
                last_timestamp = timestamp
                if live is not None:
                    status = live.update(result, points, timestamp)
                    if live.depth_trim_cm:
                        status += f" | Depth {live.depth_trim_cm:+d}cm"
                    label(frame, status, 12, 48)
                    depth_status = live.depth_status(timestamp)
                    if depth_status:
                        label(frame, depth_status, 12, 72)
                cv2.imshow(WINDOW, frame)
                key = cv2.waitKey(1)
                if key == 27 or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                    break
                if live is not None and key >= 0:
                    live.handle_key(key, time.monotonic_ns() // 1_000_000)
    finally:
        camera.release()
        cv2.destroyAllWindows()


def default_camera(cameras):
    """优先选有硬件标识的摄像头，DroidCam 等虚拟相机由用户指定。"""
    candidates = (
        camera for camera in cameras
        if not any(word in camera.name.casefold() for word in ("droidcam", "virtual camera"))
    )
    return min(
        candidates,
        key=lambda camera: (camera.vid is None or camera.pid is None, camera.index),
        default=None,
    )


def print_cameras(cameras, preferred):
    if not cameras:
        print("没有找到摄像头。")
    for camera in cameras:
        suffix = "（默认）" if camera is preferred else ""
        print(f"{camera.index}: {camera.name}{suffix}")


def main():
    parser = argparse.ArgumentParser(description="预览单摄像头的髋部和双脚踝追踪。")
    parser.add_argument("--camera", type=int, help="使用指定编号的摄像头")
    parser.add_argument("--list-cameras", action="store_true", help="只列出摄像头名称和编号")
    parser.add_argument("--model", type=Path, help="本地 .task 模型路径，优先使用完整模型")
    parser.add_argument("--osc", action="store_true", help="按 C 对齐后向本机 VRChat 发送实时追踪点")
    parser.add_argument("--height-cm", type=float, help="真实身高（厘米），用于调整 OSC 追踪点比例")
    args = parser.parse_args()
    if args.height_cm is not None and not 50 <= args.height_cm <= 300:
        parser.error("--height-cm 需要填写厘米数，例如 170")
    try:
        cameras = enumerate_cameras(CAMERA_BACKEND)
        preferred = default_camera(cameras)
        if args.list_cameras:
            print_cameras(cameras, preferred)
            return

        if args.camera is None and preferred is None:
            print_cameras(cameras, preferred)
            raise RuntimeError("当前没有可默认使用的实体摄像头。可用 --camera 加编号手动选择。")

        camera_index = args.camera if args.camera is not None else preferred.index
        name = next((camera.name for camera in cameras if camera.index == camera_index), "")
        model_file = args.model or (FULL_MODEL if FULL_MODEL.is_file() else LITE_MODEL)
        print(f"正在打开摄像头 {camera_index} {name}".rstrip(), flush=True)
        print(f"姿态模型 {model_file.name}", flush=True)
        run_camera(camera_index, model_file, send_osc=args.osc, height_cm=args.height_cm)
    except (OSError, RuntimeError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
