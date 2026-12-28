#!/usr/bin/env python3
"""
电池目标检测 + 基于位置的视觉伺服

用途：
    1. 复用现有手眼标定结果
    2. 检测桌面上竖直放置的 AA/AAA 类电池
    3. 将电池中心反投影为 3D 点并转换到基座坐标系
    4. 让 TCP 以固定姿态跟随该目标附近的位置

说明：
    - 当前检测器不是训练模型，而是基于颜色和轮廓的启发式检测。
    - 适合图中这种浅色桌面、黄顶黑身、近似竖直放置的电池。
"""

import json
import os
import threading
import time

import cv2
import numpy as np
import pyrealsense2 as rs
from pynput import keyboard as pynput_kb

from Panthera_lib import Panthera


WIDTH = 640
HEIGHT = 480
FPS = 30

HOME_JOINT_POS = [0.0, 0.785, 0.785, 0.0, 0.0, 0.0]
SAFE_JOINT_POS = [0.0, 0.5, 0.6, 0.0, 0.0, 0.0]
MAX_TORQUE = [21.0, 36.0, 36.0, 21.0, 10.0, 10.0]
JOINT_VEL = [0.5] * 6
KP = [20.0, 40.0, 45.0, 20.0, 15.0, 10.0]
KD = [2.0, 4.0, 4.5, 2.0, 1.5, 1.0]

X_OFFSET = -0.10
Y_OFFSET = 0.00
Z_OFFSET = 0.05
CTRL_RATE = 0.01
TARGET_SMOOTH_ALPHA = 0.35
IK_DEADZONE = 0.006
MAX_TARGET_AGE = 0.35

MIN_DEPTH_MM = 70
MAX_DEPTH_MM = 900

BATTERY_MIN_AREA = 700
BATTERY_MIN_HEIGHT = 45
BATTERY_ASPECT_MIN = 1.4
BATTERY_ASPECT_MAX = 5.5
BATTERY_FILL_MIN = 0.32

SCRIPT_DIR = os.path.dirname(__file__)
CALIB_CANDIDATES = [
    os.path.join(SCRIPT_DIR, "hand_eye_calibration_charuco.json"),
    os.path.join(SCRIPT_DIR, "hand_eye_calibration.json"),
]


def load_hand_eye_calibration():
    """加载手眼标定矩阵。"""
    for calib_file in CALIB_CANDIDATES:
        if os.path.exists(calib_file):
            with open(calib_file, "r") as file:
                data = json.load(file)
            return np.array(data["T_tcp_camera"], dtype=np.float64), calib_file
    raise FileNotFoundError("未找到手眼标定文件")


def init_realsense():
    """初始化 RealSense D405。"""
    pipeline = rs.pipeline()
    config = rs.config()
    config.enable_stream(rs.stream.depth, WIDTH, HEIGHT, rs.format.z16, FPS)
    config.enable_stream(rs.stream.color, WIDTH, HEIGHT, rs.format.bgr8, FPS)

    profile = pipeline.start(config)
    depth_sensor = profile.get_device().first_depth_sensor()
    depth_scale = depth_sensor.get_depth_scale()

    color_profile = rs.video_stream_profile(profile.get_stream(rs.stream.color))
    intrinsic = color_profile.get_intrinsics()
    align = rs.align(rs.stream.color)

    print(f"Depth scale: {depth_scale:.8f} m/unit")
    print(
        f"相机内参: fx={intrinsic.fx:.2f} fy={intrinsic.fy:.2f} "
        f"cx={intrinsic.ppx:.2f} cy={intrinsic.ppy:.2f}"
    )

    for _ in range(30):
        pipeline.wait_for_frames()

    return pipeline, align, intrinsic, depth_scale


def pixel_to_3d(u, v, depth_m, intrinsic):
    """像素坐标 + 深度 -> 相机坐标系 3D 点。"""
    x = (u - intrinsic.ppx) * depth_m / intrinsic.fx
    y = (v - intrinsic.ppy) * depth_m / intrinsic.fy
    z = depth_m
    return np.array([x, y, z], dtype=np.float64)


def get_median_depth(depth_frame, cx, cy, depth_scale, radius=4):
    """读取目标附近深度中值，抑制单点噪声。"""
    depth_values = []
    height = depth_frame.get_height()
    width = depth_frame.get_width()

    for dy in range(-radius, radius + 1):
        py = cy + dy
        if py < 0 or py >= height:
            continue
        for dx in range(-radius, radius + 1):
            px = cx + dx
            if px < 0 or px >= width:
                continue
            depth_raw = depth_frame.get_distance(px, py)
            if depth_raw <= 0.0:
                continue
            depth_mm = depth_raw * 1000.0
            if MIN_DEPTH_MM <= depth_mm <= MAX_DEPTH_MM:
                depth_values.append(depth_raw)

    if not depth_values:
        return None
    return float(np.median(depth_values))


def camera_point_to_base(point_camera, robot, t_tcp_camera):
    """相机坐标系 -> 基座坐标系。"""
    fk = robot.forward_kinematics()
    t_base_tcp = np.eye(4)
    t_base_tcp[:3, :3] = np.array(fk["rotation"], dtype=np.float64)
    t_base_tcp[:3, 3] = np.array(fk["position"], dtype=np.float64)
    t_base_camera = t_base_tcp @ t_tcp_camera

    point_h = np.append(np.asarray(point_camera, dtype=np.float64), 1.0)
    return (t_base_camera @ point_h)[:3]


def build_battery_masks(image):
    """构造电池相关颜色掩码。"""
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

    yellow_mask = cv2.inRange(hsv, np.array([12, 70, 70]), np.array([40, 255, 255]))
    dark_mask = cv2.inRange(hsv, np.array([0, 0, 0]), np.array([180, 120, 95]))

    kernel3 = np.ones((3, 3), np.uint8)
    kernel5 = np.ones((5, 5), np.uint8)
    yellow_mask = cv2.morphologyEx(yellow_mask, cv2.MORPH_OPEN, kernel3)
    yellow_mask = cv2.morphologyEx(yellow_mask, cv2.MORPH_CLOSE, kernel5)
    dark_mask = cv2.morphologyEx(dark_mask, cv2.MORPH_OPEN, kernel3)
    dark_mask = cv2.morphologyEx(dark_mask, cv2.MORPH_CLOSE, kernel5)

    battery_mask = cv2.bitwise_or(yellow_mask, dark_mask)
    battery_mask = cv2.morphologyEx(battery_mask, cv2.MORPH_CLOSE, kernel5)
    battery_mask = cv2.dilate(battery_mask, kernel3, iterations=1)

    return yellow_mask, dark_mask, battery_mask


def score_battery_candidate(x, y, w, h, contour_area, yellow_mask, dark_mask):
    """对候选轮廓打分。"""
    aspect_ratio = h / max(float(w), 1.0)
    fill_ratio = contour_area / max(float(w * h), 1.0)

    if contour_area < BATTERY_MIN_AREA:
        return None
    if h < BATTERY_MIN_HEIGHT:
        return None
    if not (BATTERY_ASPECT_MIN <= aspect_ratio <= BATTERY_ASPECT_MAX):
        return None
    if fill_ratio < BATTERY_FILL_MIN:
        return None

    roi_yellow = yellow_mask[y:y + h, x:x + w]
    roi_dark = dark_mask[y:y + h, x:x + w]
    if roi_yellow.size == 0 or roi_dark.size == 0:
        return None

    top_h = max(1, int(h * 0.35))
    body_start = min(h - 1, int(h * 0.30))

    yellow_ratio_top = float(np.count_nonzero(roi_yellow[:top_h])) / float(roi_yellow[:top_h].size)
    dark_ratio_body = float(np.count_nonzero(roi_dark[body_start:])) / float(roi_dark[body_start:].size)

    if yellow_ratio_top < 0.08:
        return None
    if dark_ratio_body < 0.10:
        return None

    center_x = x + w * 0.5
    horizontal_center_score = 1.0 - min(abs(center_x - WIDTH * 0.5) / (WIDTH * 0.5), 1.0)

    score = (
        2.4 * yellow_ratio_top +
        1.8 * dark_ratio_body +
        0.8 * fill_ratio +
        0.4 * horizontal_center_score
    )
    return {
        "score": score,
        "yellow_ratio_top": yellow_ratio_top,
        "dark_ratio_body": dark_ratio_body,
        "fill_ratio": fill_ratio,
        "aspect_ratio": aspect_ratio,
    }


def detect_battery(image):
    """检测图像中最像电池的目标。"""
    yellow_mask, dark_mask, battery_mask = build_battery_masks(image)
    contours, _ = cv2.findContours(battery_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    best = None
    for contour in contours:
        contour_area = cv2.contourArea(contour)
        x, y, w, h = cv2.boundingRect(contour)
        score_info = score_battery_candidate(x, y, w, h, contour_area, yellow_mask, dark_mask)
        if score_info is None:
            continue

        moments = cv2.moments(contour)
        if abs(moments["m00"]) > 1e-6:
            cx = int(moments["m10"] / moments["m00"])
            cy = int(moments["m01"] / moments["m00"])
        else:
            cx = x + w // 2
            cy = y + h // 2

        candidate = {
            "bbox": (x, y, w, h),
            "center": (cx, cy),
            "contour": contour,
            "score": score_info["score"],
            "yellow_ratio_top": score_info["yellow_ratio_top"],
            "dark_ratio_body": score_info["dark_ratio_body"],
            "fill_ratio": score_info["fill_ratio"],
            "aspect_ratio": score_info["aspect_ratio"],
            "mask_debug": battery_mask,
        }
        if best is None or candidate["score"] > best["score"]:
            best = candidate

    return best, yellow_mask, dark_mask, battery_mask


def draw_detection_overlay(image, detection, depth_m, p_base):
    """绘制检测与位姿信息。"""
    if detection is None:
        cv2.putText(
            image,
            "Battery: not found",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 0, 255),
            2,
            cv2.LINE_AA,
        )
        return

    x, y, w, h = detection["bbox"]
    cx, cy = detection["center"]
    cv2.rectangle(image, (x, y), (x + w, y + h), (0, 220, 255), 2)
    cv2.drawMarker(image, (cx, cy), (0, 255, 0), cv2.MARKER_CROSS, 18, 2)
    cv2.putText(
        image,
        f"Battery score={detection['score']:.2f} ar={detection['aspect_ratio']:.2f}",
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (0, 255, 0),
        2,
        cv2.LINE_AA,
    )

    if depth_m is not None:
        cv2.putText(
            image,
            f"Depth={depth_m * 1000.0:.1f}mm",
            (10, 60),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 255, 255),
            2,
            cv2.LINE_AA,
        )

    if p_base is not None:
        cv2.putText(
            image,
            f"base=[{p_base[0]:.3f}, {p_base[1]:.3f}, {p_base[2]:.3f}]",
            (10, 90),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 0),
            2,
            cv2.LINE_AA,
        )


def move_to_joint_target(robot, joint_target):
    """下发关节目标，保持重力补偿。"""
    robot_gra = robot.get_Gravity()
    zero_vel = [0.0] * robot.motor_count
    robot.pos_vel_tqe_kp_kd(joint_target, zero_vel, np.array(robot_gra), KP, KD)


def move_to_safe_position(robot):
    """回到安全关节位置。"""
    print("\n正在回到安全位置...")
    robot.Joint_Pos_Vel(SAFE_JOINT_POS, JOINT_VEL, MAX_TORQUE, iswait=True)


def main():
    t_tcp_camera, calib_path = load_hand_eye_calibration()
    print(f"使用手眼标定: {calib_path}")

    print("初始化 RealSense D405 相机...")
    pipeline, align, intrinsic, depth_scale = init_realsense()

    print("\n初始化机械臂...")
    robot = Panthera()
    print(f"移动到初始位置: {HOME_JOINT_POS}")
    robot.Joint_Pos_Vel(HOME_JOINT_POS, JOINT_VEL, MAX_TORQUE, iswait=True)
    time.sleep(0.5)

    fk_home = robot.forward_kinematics()
    home_rotation = np.array(fk_home["rotation"], dtype=np.float64)
    print(f"初始末端位置: {np.array(fk_home['position']).round(3)} m")

    lock = threading.Lock()
    target_base = [None]
    target_timestamp = [0.0]
    tracking_enabled = [False]
    last_joint = [list(robot.get_current_pos())]

    print("\n" + "=" * 60)
    print("操作说明：")
    print("  SPACE: 开启/停止电池跟踪")
    print("  R: 回到安全位置")
    print("  Q / ESC: 退出程序")
    print("  当前为基于位置的视觉伺服，固定姿态，只跟位置")
    print("=" * 60 + "\n")

    def on_press(key):
        try:
            if key == pynput_kb.Key.space:
                with lock:
                    tracking_enabled[0] = not tracking_enabled[0]
                print("\n跟踪状态:", "ON" if tracking_enabled[0] else "OFF")
            elif hasattr(key, "char") and key.char in ("r", "R"):
                with lock:
                    tracking_enabled[0] = False
                    target_base[0] = None
                move_to_safe_position(robot)
        except AttributeError:
            pass

    kb_listener = pynput_kb.Listener(on_press=on_press)
    kb_listener.start()

    stop_ctrl = threading.Event()
    filtered_target = [None]
    last_ik_target = [None]

    def control_loop():
        while not stop_ctrl.is_set():
            start_time = time.time()

            with lock:
                follow = tracking_enabled[0]
                active_target = None if target_base[0] is None else target_base[0].copy()
                active_age = time.time() - target_timestamp[0]

            if follow and active_target is not None and active_age <= MAX_TARGET_AGE:
                desired_target = active_target.copy()
                desired_target[0] += X_OFFSET
                desired_target[1] += Y_OFFSET
                desired_target[2] += Z_OFFSET

                if filtered_target[0] is None:
                    filtered_target[0] = desired_target.copy()
                else:
                    filtered_target[0] = (
                        TARGET_SMOOTH_ALPHA * desired_target +
                        (1.0 - TARGET_SMOOTH_ALPHA) * filtered_target[0]
                    )

                if (
                    last_ik_target[0] is None or
                    np.linalg.norm(filtered_target[0] - last_ik_target[0]) > IK_DEADZONE
                ):
                    joint_pos = robot.inverse_kinematics(
                        filtered_target[0].tolist(),
                        home_rotation,
                        last_joint[0],
                        multi_init=False,
                    )
                    if joint_pos is not None:
                        last_joint[0] = joint_pos
                        last_ik_target[0] = filtered_target[0].copy()

                move_to_joint_target(robot, last_joint[0])
            else:
                filtered_target[0] = None
                last_ik_target[0] = None
                move_to_joint_target(robot, last_joint[0])

            elapsed = time.time() - start_time
            remaining = CTRL_RATE - elapsed
            if remaining > 0.0:
                time.sleep(remaining)

    ctrl_thread = threading.Thread(target=control_loop, daemon=True)
    ctrl_thread.start()

    window_name = "Battery PBVS Tracking"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window_name, WIDTH, HEIGHT)

    try:
        while True:
            frames = pipeline.wait_for_frames()
            aligned_frames = align.process(frames)
            depth_frame = aligned_frames.get_depth_frame()
            color_frame = aligned_frames.get_color_frame()
            if not depth_frame or not color_frame:
                continue

            color_image = np.asanyarray(color_frame.get_data())
            display = color_image.copy()

            detection, yellow_mask, dark_mask, battery_mask = detect_battery(color_image)
            depth_m = None
            p_base = None

            if detection is not None:
                cx, cy = detection["center"]
                depth_m = get_median_depth(depth_frame, cx, cy, depth_scale)
                if depth_m is not None:
                    p_camera = pixel_to_3d(cx, cy, depth_m, intrinsic)
                    p_base = camera_point_to_base(p_camera, robot, t_tcp_camera)
                    with lock:
                        target_base[0] = p_base.copy()
                        target_timestamp[0] = time.time()

            draw_detection_overlay(display, detection, depth_m, p_base)

            with lock:
                follow = tracking_enabled[0]
                active_age = time.time() - target_timestamp[0]
                has_recent_target = target_base[0] is not None and active_age <= MAX_TARGET_AGE

            status_text = "Tracking ON" if follow else "Tracking OFF"
            status_color = (0, 255, 0) if follow else (0, 0, 255)
            cv2.putText(
                display,
                status_text,
                (10, HEIGHT - 50),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.75,
                status_color,
                2,
                cv2.LINE_AA,
            )
            cv2.putText(
                display,
                f"Target recent: {'yes' if has_recent_target else 'no'}",
                (10, HEIGHT - 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )

            mask_small = cv2.cvtColor(battery_mask, cv2.COLOR_GRAY2BGR)
            mask_small = cv2.resize(mask_small, (192, 144))
            display[10:154, WIDTH - 202:WIDTH - 10] = mask_small
            cv2.putText(
                display,
                "mask",
                (WIDTH - 80, 170),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )

            cv2.imshow(window_name, display)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break

    except KeyboardInterrupt:
        print("\n程序被中断")
    finally:
        stop_ctrl.set()
        ctrl_thread.join(timeout=1.0)
        kb_listener.stop()
        cv2.destroyAllWindows()
        pipeline.stop()
        print("\n回到零位...")
        robot.Joint_Pos_Vel([0.0] * robot.motor_count, JOINT_VEL, MAX_TORQUE, iswait=True)
        robot.Joint_Pos_Vel([0.0] * robot.motor_count, [0.0] * robot.motor_count, iswait=False)
        print("程序退出")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"\n错误: {exc}")
        import traceback
        traceback.print_exc()
