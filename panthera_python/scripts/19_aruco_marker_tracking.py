#!/usr/bin/env python3
"""
单 ArUco 标记连续跟踪脚本（RealSense D405 + Eye-in-Hand）

用途：
    1. 读取 hand_eye_calibration_charuco.json 中的 TCP->Camera 外参
    2. 持续检测单个 ArUco 标记
    3. 按空格开关连续跟踪
    4. 让 TCP 以视觉位置伺服跟踪 marker 中心前方固定安全距离

说明：
    - 相比大 ChArUco 板，单 marker 更适合运动时部分出画面的场景
    - 当前为视觉位置伺服：marker 目标点 -> IK -> 关节位置保持
"""

import json
import os
import sys
import time

import cv2
import numpy as np
import pyrealsense2 as rs
from Panthera_lib import Panthera
from pynput import keyboard


running = True
tracking_enabled = False
pipeline = None
align = None
CAMERA_MATRIX = None
DIST_COEFFS = None
T_TCP_CAMERA = None
filtered_target_position = None
filtered_marker_center = None
filtered_marker_normal = None
filtered_display_corners = None
filtered_display_marker_id = None
tracking_orientation = None
smoothed_ik_target_position = None
last_ik_target_position = None
commanded_joint_target = None
last_valid_target_time = 0.0
last_status_lines = 0

CALIB_FILE = os.path.join(os.path.dirname(__file__), "hand_eye_calibration_charuco.json")
ARUCO_DICT_CANDIDATES = ["DICT_7X7_100"]
ARUCO_PRINT_SIZE = 0.130  # 米，整张打印图尺寸（含白边）
# 位姿估计用的是黑色 marker 方块边长，不是整张打印图尺寸。
# 按你这张带白边的 130mm x 130mm 图，黑色 marker 实际边长先按约 102mm 处理。
ARUCO_MARKER_LENGTH = 0.102  # 米，黑色 marker 方块边长
ARUCO_TARGET_ID = 59
TRACK_STANDOFF = 0.150  # 米，TCP 与 marker 中心保持 15cm 安全距离
MARKER_CENTER_ALPHA = 0.34
MARKER_NORMAL_ALPHA = 0.24
POSITION_DEADBAND = 0.007
HOLD_TARGET_TIMEOUT = 0.60
TARGET_JITTER_TRANSLATION = 0.004
TARGET_JITTER_NORMAL_ANGLE_DEG = 3.0
IK_TARGET_ALPHA = 0.44
FAST_TARGET_DELTA = 0.018
IK_TARGET_DEADBAND = 0.004
JOINT_TARGET_BLEND_ALPHA = 0.46
JOINT_TARGET_BLEND_ALPHA_MAX = 0.82
IK_HOLD_KP = [26.0, 50.0, 56.0, 26.0, 19.0, 13.0]
IK_HOLD_KD = [2.6, 5.0, 5.6, 2.6, 1.9, 1.3]
DISPLAY_CORNERS_ALPHA = 0.32
SAFE_MOVE_VEL = 0.50
MAX_TORQUE = [10.0] * 6
SAFE_JOINT_POS = [0.0, 0.5, 0.6, 0.0, 0.0, 0.0]


def normalize_vector(vector, fallback):
    vector = np.asarray(vector, dtype=np.float64)
    norm = np.linalg.norm(vector)
    if norm < 1e-8:
        return np.asarray(fallback, dtype=np.float64)
    return vector / norm


def print_runtime_status(main_text, torque_text=None):
    global last_status_lines

    lines = [main_text]
    if torque_text is not None:
        lines.append(f"Torque | {torque_text}")

    if last_status_lines > 0:
        sys.stdout.write("\r")
        for _ in range(last_status_lines - 1):
            sys.stdout.write("\033[1A")
        for index in range(last_status_lines):
            sys.stdout.write("\r\033[K")
            if index < last_status_lines - 1:
                sys.stdout.write("\n")
        if last_status_lines > 1:
            for _ in range(last_status_lines - 1):
                sys.stdout.write("\033[1A")

    sys.stdout.write("\r")
    for index, line in enumerate(lines):
        sys.stdout.write(line)
        if index < len(lines) - 1:
            sys.stdout.write("\n")
    sys.stdout.flush()
    last_status_lines = len(lines)


def init_realsense():
    print("初始化 RealSense D405 相机...")

    profile = None
    pipeline = None
    last_error = None
    selected_fps = None

    for fps in (60, 30):
        try:
            pipeline = rs.pipeline()
            config = rs.config()
            config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, fps)
            config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, fps)
            profile = pipeline.start(config)
            selected_fps = fps
            break
        except Exception as exc:
            last_error = exc
            try:
                pipeline.stop()
            except Exception:
                pass
            pipeline = None

    if profile is None or pipeline is None:
        raise RuntimeError(f"RealSense 流启动失败: {last_error}")

    color_stream = profile.get_stream(rs.stream.color)
    intrinsics = color_stream.as_video_stream_profile().get_intrinsics()

    camera_matrix = np.array([
        [intrinsics.fx, 0, intrinsics.ppx],
        [0, intrinsics.fy, intrinsics.ppy],
        [0, 0, 1],
    ], dtype=np.float32)
    dist_coeffs = np.array(intrinsics.coeffs, dtype=np.float32)
    align = rs.align(rs.stream.color)

    print("✓ 相机初始化成功")
    print(f"  分辨率: {intrinsics.width}x{intrinsics.height}")
    print(f"  帧率: {selected_fps} FPS")
    print(f"  焦距: fx={intrinsics.fx:.2f}, fy={intrinsics.fy:.2f}")
    print(f"  主点: cx={intrinsics.ppx:.2f}, cy={intrinsics.ppy:.2f}")

    print("预热相机...")
    for _ in range(30):
        pipeline.wait_for_frames()

    return pipeline, align, camera_matrix, dist_coeffs


def get_realsense_frame(pipeline, align):
    frames = pipeline.wait_for_frames()
    aligned_frames = align.process(frames)
    color_frame = aligned_frames.get_color_frame()
    depth_frame = aligned_frames.get_depth_frame()

    if not color_frame or not depth_frame:
        return None, None

    color_image = np.asanyarray(color_frame.get_data())
    depth_image = np.asanyarray(depth_frame.get_data())
    return color_image, depth_image


def load_calibration(calib_file):
    if not os.path.exists(calib_file):
        raise FileNotFoundError(f"未找到标定文件: {calib_file}")

    with open(calib_file, "r") as file:
        data = json.load(file)

    tcp_camera = np.array(data["T_tcp_camera"], dtype=np.float64)
    return tcp_camera, data


def choose_marker(marker_corners, marker_ids):
    if marker_ids is None or len(marker_ids) == 0:
        return None

    ids_flat = np.asarray(marker_ids, dtype=np.int32).reshape(-1)
    best_index = None
    best_area = -1.0

    for index, marker_id in enumerate(ids_flat):
        if ARUCO_TARGET_ID is not None and marker_id != ARUCO_TARGET_ID:
            continue
        corners = np.asarray(marker_corners[index], dtype=np.float32).reshape(-1, 2)
        area = abs(cv2.contourArea(corners))
        if area > best_area:
            best_area = area
            best_index = index

    return best_index


def detect_aruco_marker(image, camera_matrix, dist_coeffs, dictionaries):
    global filtered_display_corners, filtered_display_marker_id

    annotated_image = image.copy()

    detector_params = cv2.aruco.DetectorParameters()
    detector_params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    best_detection = None

    for dict_name, dictionary in dictionaries:
        detector = cv2.aruco.ArucoDetector(dictionary, detector_params)
        marker_corners, marker_ids, _ = detector.detectMarkers(image)
        num_markers = 0 if marker_ids is None else len(marker_ids)
        selected_index = choose_marker(marker_corners, marker_ids)
        if selected_index is None:
            continue

        selected_corners = np.asarray(marker_corners[selected_index], dtype=np.float32).reshape(4, 2)
        selected_id = int(np.asarray(marker_ids).reshape(-1)[selected_index])
        selected_area = abs(cv2.contourArea(selected_corners))
        candidate = {
            "dict_name": dict_name,
            "dictionary": dictionary,
            "marker_corners": marker_corners,
            "marker_ids": marker_ids,
            "num_markers": num_markers,
            "selected_index": selected_index,
            "selected_corners": selected_corners,
            "selected_id": selected_id,
            "selected_area": selected_area,
        }
        if best_detection is None or candidate["selected_area"] > best_detection["selected_area"]:
            best_detection = candidate

    if best_detection is None:
        cv2.putText(annotated_image, "No target ArUco detected", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2, cv2.LINE_AA)
        cv2.putText(annotated_image, f"Tried: {', '.join(name.replace('DICT_', '') for name, _ in dictionaries)}", (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 200, 255), 2, cv2.LINE_AA)
        return False, None, annotated_image, {"num_markers": 0, "marker_id": None, "dict_name": None}

    marker_corners = best_detection["marker_corners"]
    marker_ids = best_detection["marker_ids"]
    num_markers = best_detection["num_markers"]
    selected_index = best_detection["selected_index"]
    selected_corners = best_detection["selected_corners"]
    selected_id = best_detection["selected_id"]
    detected_dict_name = best_detection["dict_name"]

    cv2.aruco.drawDetectedMarkers(annotated_image, marker_corners, marker_ids)

    if filtered_display_marker_id != selected_id or filtered_display_corners is None:
        filtered_display_corners = selected_corners.copy()
        filtered_display_marker_id = selected_id
    else:
        filtered_display_corners = (
            DISPLAY_CORNERS_ALPHA * selected_corners +
            (1.0 - DISPLAY_CORNERS_ALPHA) * filtered_display_corners
        )

    rvecs, tvecs, _ = cv2.aruco.estimatePoseSingleMarkers(
        [selected_corners],
        ARUCO_MARKER_LENGTH,
        camera_matrix,
        dist_coeffs,
    )

    if rvecs is None or tvecs is None or len(rvecs) == 0:
        cv2.putText(annotated_image, "ArUco pose estimation failed", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2, cv2.LINE_AA)
        cv2.putText(annotated_image, f"Markers: {num_markers}", (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 200, 255), 2, cv2.LINE_AA)
        return False, None, annotated_image, {"num_markers": num_markers, "marker_id": selected_id}

    rotation, _ = cv2.Rodrigues(rvecs[0])
    t_camera_marker = np.eye(4)
    t_camera_marker[:3, :3] = rotation
    t_camera_marker[:3, 3] = tvecs[0].reshape(3)

    cv2.drawFrameAxes(
        annotated_image,
        camera_matrix,
        dist_coeffs,
        rvecs[0],
        tvecs[0],
        ARUCO_MARKER_LENGTH * 1.8,
    )

    smoothed_box = filtered_display_corners.astype(np.int32).reshape(-1, 1, 2)
    cv2.polylines(annotated_image, [smoothed_box], True, (0, 255, 255), 2, cv2.LINE_AA)

    marker_center_px = np.mean(filtered_display_corners, axis=0)
    cv2.putText(annotated_image, f"{detected_dict_name}  id={selected_id}  markers={num_markers}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2, cv2.LINE_AA)
    cv2.putText(annotated_image, f"Distance: {np.linalg.norm(tvecs[0])*1000:.1f}mm", (10, 60),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2, cv2.LINE_AA)
    cv2.circle(annotated_image, tuple(marker_center_px.astype(int)), 5, (0, 255, 255), -1)

    return True, t_camera_marker, annotated_image, {
        "num_markers": num_markers,
        "marker_id": selected_id,
        "dict_name": detected_dict_name,
    }


def get_robot_tcp_pose(robot):
    fk = robot.forward_kinematics()
    transform = np.eye(4)
    transform[:3, :3] = fk["rotation"]
    transform[:3, 3] = fk["position"]
    return transform, np.asarray(fk["rotation"], dtype=np.float64), np.asarray(fk["position"], dtype=np.float64)


def get_marker_center_base(t_base_marker):
    center_h = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
    return (t_base_marker @ center_h)[:3]


def extract_marker_measurement(t_base_marker, tcp_position_base):
    marker_center_base = get_marker_center_base(t_base_marker)
    marker_normal_base = normalize_vector(
        t_base_marker[:3, 2],
        np.array([1.0, 0.0, 0.0], dtype=np.float64),
    )

    tcp_to_marker = np.asarray(tcp_position_base, dtype=np.float64) - marker_center_base
    if np.dot(tcp_to_marker, marker_normal_base) < 0.0:
        marker_normal_base = -marker_normal_base

    return marker_center_base, marker_normal_base


def smooth_marker_measurement(marker_center_base, marker_normal_base):
    global filtered_marker_center, filtered_marker_normal

    marker_center_base = np.asarray(marker_center_base, dtype=np.float64)
    marker_normal_base = normalize_vector(
        marker_normal_base,
        np.array([1.0, 0.0, 0.0], dtype=np.float64),
    )

    if filtered_marker_center is None:
        filtered_marker_center = marker_center_base.copy()
    else:
        filtered_marker_center = (
            MARKER_CENTER_ALPHA * marker_center_base +
            (1.0 - MARKER_CENTER_ALPHA) * filtered_marker_center
        )

    if filtered_marker_normal is None:
        filtered_marker_normal = marker_normal_base.copy()
    else:
        if np.dot(filtered_marker_normal, marker_normal_base) < 0.0:
            marker_normal_base = -marker_normal_base
        filtered_marker_normal = (
            MARKER_NORMAL_ALPHA * marker_normal_base +
            (1.0 - MARKER_NORMAL_ALPHA) * filtered_marker_normal
        )
        filtered_marker_normal = normalize_vector(filtered_marker_normal, marker_normal_base)

    return filtered_marker_center.copy(), filtered_marker_normal.copy()


def build_safe_target_from_marker(marker_center_base, marker_normal_base, tcp_position_base):
    marker_center_base = np.asarray(marker_center_base, dtype=np.float64)
    marker_normal_base = normalize_vector(
        marker_normal_base,
        np.array([1.0, 0.0, 0.0], dtype=np.float64),
    )
    tcp_to_marker = np.asarray(tcp_position_base, dtype=np.float64) - marker_center_base
    if np.dot(tcp_to_marker, marker_normal_base) < 0.0:
        marker_normal_base = -marker_normal_base
    target_position = marker_center_base + marker_normal_base * TRACK_STANDOFF
    return target_position, marker_normal_base


def should_accept_target_update(previous_target_position, previous_normal, target_position, target_normal):
    if previous_target_position is None or previous_normal is None:
        return True

    translation_delta = np.linalg.norm(
        np.asarray(target_position, dtype=np.float64) - np.asarray(previous_target_position, dtype=np.float64)
    )
    cos_angle = np.clip(
        np.dot(
            normalize_vector(previous_normal, target_normal),
            normalize_vector(target_normal, previous_normal),
        ),
        -1.0,
        1.0,
    )
    normal_angle_deg = np.degrees(np.arccos(cos_angle))
    return (
        translation_delta >= TARGET_JITTER_TRANSLATION or
        normal_angle_deg >= TARGET_JITTER_NORMAL_ANGLE_DEG
    )


def project_camera_point_to_image(point_camera, camera_matrix, dist_coeffs):
    point_camera = np.asarray(point_camera, dtype=np.float64).reshape(1, 1, 3)
    if point_camera[0, 0, 2] <= 1e-6:
        return None

    image_points, _ = cv2.projectPoints(
        point_camera,
        np.zeros(3, dtype=np.float64),
        np.zeros(3, dtype=np.float64),
        camera_matrix,
        dist_coeffs,
    )
    pixel = image_points.reshape(-1, 2)[0]
    return int(round(pixel[0])), int(round(pixel[1]))


def project_base_point_to_image(point_base, t_base_tcp, camera_matrix, dist_coeffs):
    point_base = np.asarray(point_base, dtype=np.float64).reshape(-1)
    if point_base.size != 3:
        return None

    t_base_camera = t_base_tcp @ T_TCP_CAMERA
    t_camera_base = np.linalg.inv(t_base_camera)
    point_base_h = np.append(point_base, 1.0)
    point_camera = (t_camera_base @ point_base_h)[:3]
    return project_camera_point_to_image(point_camera, camera_matrix, dist_coeffs)


def draw_cross(image, pixel, color, label):
    if pixel is None:
        return

    x, y = pixel
    h, w = image.shape[:2]
    if not (0 <= x < w and 0 <= y < h):
        return

    cv2.drawMarker(image, (x, y), color, markerType=cv2.MARKER_CROSS, markerSize=18, thickness=2)
    cv2.putText(image, label, (x + 8, y - 8),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2, cv2.LINE_AA)


def move_to_safe_position(robot):
    print("\n正在移动到安全位置...")
    robot.send_get_motor_state_cmd()
    robot.motor_send_cmd()
    time.sleep(0.3)

    success = robot.Joint_Pos_Vel(
        SAFE_JOINT_POS,
        [SAFE_MOVE_VEL] * robot.motor_count,
        MAX_TORQUE[:robot.motor_count],
        iswait=True,
    )
    print("✓ 已到达安全位置" if success else "✗ 移动到安全位置失败")
    return success


def reset_tracking_state():
    global filtered_target_position, filtered_marker_center, filtered_marker_normal
    global filtered_display_corners, filtered_display_marker_id
    global tracking_orientation, smoothed_ik_target_position
    global last_ik_target_position, commanded_joint_target, last_valid_target_time

    filtered_target_position = None
    filtered_marker_center = None
    filtered_marker_normal = None
    filtered_display_corners = None
    filtered_display_marker_id = None
    tracking_orientation = None
    smoothed_ik_target_position = None
    last_ik_target_position = None
    commanded_joint_target = None
    last_valid_target_time = 0.0


def on_press(key):
    global running, tracking_enabled

    if key == keyboard.Key.space:
        tracking_enabled = not tracking_enabled
        reset_tracking_state()
        print("\n[空格键] 启动连续跟踪" if tracking_enabled else "\n[空格键] 停止连续跟踪")
        return

    if key == keyboard.Key.esc:
        print("\n[按下 ESC 键] 准备退出...")
        running = False
        return False

    try:
        if hasattr(key, "char") and key.char and key.char in ("r", "R"):
            tracking_enabled = False
            reset_tracking_state()
            print("\n[R 键] 停止跟踪并回到安全位置")
            return "safe"
    except AttributeError:
        pass


def main():
    global CAMERA_MATRIX, DIST_COEFFS, pipeline, align, T_TCP_CAMERA
    global filtered_target_position, tracking_orientation
    global smoothed_ik_target_position, last_ik_target_position
    global commanded_joint_target, last_valid_target_time
    global running, tracking_enabled

    print("=" * 60)
    print("单 ArUco 连续跟踪程序 (RealSense D405)")
    print("=" * 60)

    try:
        T_TCP_CAMERA, calib_meta = load_calibration(CALIB_FILE)
    except Exception as exc:
        print(f"加载标定结果失败: {exc}")
        return

    aruco_dicts = []
    for dict_name in ARUCO_DICT_CANDIDATES:
        if not hasattr(cv2.aruco, dict_name):
            print(f"OpenCV 不支持字典: {dict_name}")
            continue
        aruco_dicts.append((dict_name, cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, dict_name))))

    if not aruco_dicts:
        print("未找到可用的 ArUco 字典")
        return

    print(f"✓ 已加载标定结果: {CALIB_FILE}")
    print(f"  扫描字典: {', '.join(name for name, _ in aruco_dicts)}")
    print(f"  打印图尺寸: {ARUCO_PRINT_SIZE * 1000:.1f}mm")
    print(f"  marker 黑边长: {ARUCO_MARKER_LENGTH * 1000:.1f}mm")
    print(f"  跟踪 marker id: {'largest visible' if ARUCO_TARGET_ID is None else ARUCO_TARGET_ID}")

    try:
        pipeline, align, CAMERA_MATRIX, DIST_COEFFS = init_realsense()
    except Exception as exc:
        print(f"相机初始化失败: {exc}")
        return

    print("\n初始化机械臂...")
    robot = Panthera()

    print("\n" + "=" * 60)
    print("操作说明：")
    print("  1. 把单个 ArUco 标记固定在可见位置")
    print("  2. 手动把机械臂拖到一个能稳定看到 marker 的位置")
    print("  3. 按空格开始/停止连续跟踪")
    print(f"  4. 默认跟踪 marker 中心前方 {TRACK_STANDOFF * 1000:.0f}mm 安全位置")
    print("  5. 当前为视觉位置伺服 + IK")
    print("  6. 按 R 回到安全位置")
    print("  7. 按 ESC 退出")
    print("=" * 60)
    print("\n提示：第一次测试请留足空间，手放在急停附近。")

    window_name = "Single ArUco Tracking"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window_name, 640, 480)

    print("\n✓ 重力补偿已启用，可以轻松拖动机械臂")

    safe_requested = False

    def handle_key(key):
        nonlocal safe_requested
        result = on_press(key)
        if result == "safe":
            safe_requested = True

    listener = keyboard.Listener(on_press=handle_key)
    listener.start()

    try:
        while running:
            joint_pos = robot.get_current_pos()
            gravity = robot.get_Gravity(joint_pos)

            if not tracking_enabled:
                robot.pos_vel_tqe_kp_kd(
                    [0.0] * robot.motor_count,
                    [0.0] * robot.motor_count,
                    gravity,
                    [0.0] * robot.motor_count,
                    [0.0] * robot.motor_count,
                )

            color_image, _ = get_realsense_frame(pipeline, align)
            if color_image is None:
                print("无法获取相机图像")
                time.sleep(0.1)
                continue

            success, t_camera_marker, annotated_image, info = detect_aruco_marker(
                color_image, CAMERA_MATRIX, DIST_COEFFS, aruco_dicts
            )

            _, current_rotation, current_position = get_robot_tcp_pose(robot)
            active_target_position = None
            vision_fresh = False

            if success:
                t_base_tcp = np.eye(4)
                t_base_tcp[:3, :3] = current_rotation
                t_base_tcp[:3, 3] = current_position
                t_base_marker = t_base_tcp @ T_TCP_CAMERA @ t_camera_marker

                raw_marker_center_base, raw_marker_normal_base = extract_marker_measurement(
                    t_base_marker,
                    current_position,
                )
                marker_center_base, marker_normal_base = smooth_marker_measurement(
                    raw_marker_center_base,
                    raw_marker_normal_base,
                )
                target_position, marker_normal_base = build_safe_target_from_marker(
                    marker_center_base,
                    marker_normal_base,
                    current_position,
                )

                now = time.time()
                if should_accept_target_update(
                    filtered_target_position,
                    filtered_marker_normal,
                    target_position,
                    marker_normal_base,
                ):
                    filtered_target_position = target_position.copy()
                elif filtered_target_position is None:
                    filtered_target_position = target_position.copy()

                last_valid_target_time = now
                vision_fresh = True
                active_target_position = filtered_target_position.copy()

                marker_mm = marker_center_base * 1000.0
                target_mm = filtered_target_position * 1000.0
                current_mm = current_position * 1000.0
                cv2.putText(annotated_image, f"Marker x={marker_mm[0]:.1f} y={marker_mm[1]:.1f} z={marker_mm[2]:.1f}mm", (10, 95),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 0), 2, cv2.LINE_AA)
                cv2.putText(annotated_image, f"Target x={target_mm[0]:.1f} y={target_mm[1]:.1f} z={target_mm[2]:.1f}mm", (10, 120),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 0), 2, cv2.LINE_AA)
                cv2.putText(annotated_image, f"TCP x={current_mm[0]:.1f} y={current_mm[1]:.1f} z={current_mm[2]:.1f}mm", (10, 145),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 0), 2, cv2.LINE_AA)
                normal_text = f"Normal [{marker_normal_base[0]:.2f}, {marker_normal_base[1]:.2f}, {marker_normal_base[2]:.2f}]"
                cv2.putText(annotated_image, normal_text, (10, 170),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.50, (0, 220, 255), 2, cv2.LINE_AA)

                marker_center_camera = np.array([0.0, 0.0, 0.0], dtype=np.float64)
                marker_center_pixel = project_camera_point_to_image(
                    marker_center_camera,
                    CAMERA_MATRIX,
                    DIST_COEFFS,
                )
                target_pixel = project_base_point_to_image(
                    filtered_target_position,
                    t_base_tcp,
                    CAMERA_MATRIX,
                    DIST_COEFFS,
                )

                draw_cross(annotated_image, marker_center_pixel, (0, 255, 0), "MARKER_CENTER")
                draw_cross(annotated_image, target_pixel, (255, 255, 0), "POS_TARGET")
                if marker_center_pixel is not None and target_pixel is not None:
                    cv2.line(annotated_image, marker_center_pixel, target_pixel, (0, 200, 255), 2)
                cv2.putText(annotated_image, "Visual position servo + IK", (10, 230),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2, cv2.LINE_AA)
                cv2.putText(annotated_image, f"Target: marker center + normal * {TRACK_STANDOFF * 1000:.0f}mm", (10, 255),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 0), 2, cv2.LINE_AA)

            if tracking_enabled and filtered_target_position is not None:
                target_age = time.time() - last_valid_target_time
                if target_age <= HOLD_TARGET_TIMEOUT:
                    active_target_position = filtered_target_position.copy()

            status_text = "Tracking: ON" if tracking_enabled else "Tracking: OFF"
            status_color = (0, 255, 0) if tracking_enabled else (0, 0, 255)
            cv2.putText(annotated_image, status_text, (10, 195),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, status_color, 2, cv2.LINE_AA)
            cv2.putText(annotated_image, "SPACE: toggle   R: safe", (10, 220),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2, cv2.LINE_AA)
            cv2.imshow(window_name, annotated_image)
            cv2.waitKey(1)

            if safe_requested:
                move_to_safe_position(robot)
                safe_requested = False
                time.sleep(0.2)

            if tracking_enabled and active_target_position is not None:
                if tracking_orientation is None:
                    tracking_orientation = current_rotation.copy()
                if commanded_joint_target is None:
                    commanded_joint_target = list(joint_pos)

                position_error = active_target_position - current_position
                position_error_norm = np.linalg.norm(position_error)
                if smoothed_ik_target_position is None:
                    smoothed_ik_target_position = active_target_position.copy()
                else:
                    target_delta = np.linalg.norm(active_target_position - smoothed_ik_target_position)
                    target_alpha = np.clip(
                        IK_TARGET_ALPHA + target_delta / FAST_TARGET_DELTA * 0.40,
                        IK_TARGET_ALPHA,
                        0.92,
                    )
                    smoothed_ik_target_position = (
                        target_alpha * active_target_position +
                        (1.0 - target_alpha) * smoothed_ik_target_position
                    )

                need_ik = (
                    last_ik_target_position is None or
                    np.linalg.norm(smoothed_ik_target_position - last_ik_target_position) > IK_TARGET_DEADBAND
                )

                ik_state = "hold"
                target_step_mm = 0.0
                try:
                    if need_ik:
                        target_step_mm = 0.0 if last_ik_target_position is None else np.linalg.norm(
                            smoothed_ik_target_position - last_ik_target_position
                        ) * 1000.0
                        joint_solution = robot.inverse_kinematics(
                            smoothed_ik_target_position.tolist(),
                            tracking_orientation,
                            commanded_joint_target,
                            max_iter=200,
                            eps=POSITION_DEADBAND,
                            damping=0.02,
                            adaptive_damping=True,
                            multi_init=False,
                        )
                        if joint_solution is not None:
                            joint_solution = np.asarray(joint_solution, dtype=np.float64)
                            current_joint_target = np.asarray(commanded_joint_target, dtype=np.float64)
                            blend_alpha = np.clip(
                                JOINT_TARGET_BLEND_ALPHA + target_step_mm / 18.0 * 0.34,
                                JOINT_TARGET_BLEND_ALPHA,
                                JOINT_TARGET_BLEND_ALPHA_MAX,
                            )
                            blended_joint_target = (
                                blend_alpha * joint_solution +
                                (1.0 - blend_alpha) * current_joint_target
                            )
                            commanded_joint_target = blended_joint_target.tolist()
                            last_ik_target_position = smoothed_ik_target_position.copy()
                            ik_state = "update"
                        else:
                            ik_state = "ik_fail"

                    robot.pos_vel_tqe_kp_kd(
                        commanded_joint_target,
                        [0.0] * robot.motor_count,
                        gravity,
                        IK_HOLD_KP[:robot.motor_count],
                        IK_HOLD_KD[:robot.motor_count],
                    )
                    joint_torque = robot.get_current_torque()
                    torque_text = " ".join(
                        f"J{idx + 1}:{torque:.2f}"
                        for idx, torque in enumerate(joint_torque[:robot.motor_count])
                    )

                    mode_text = "Vision" if vision_fresh else "Hold"
                    err_mm = position_error_norm * 1000.0
                    print_runtime_status(
                        f"{mode_text} | err={err_mm:5.1f}mm | "
                        f"ik={ik_state} | step={target_step_mm:4.1f}mm | "
                        f"{info['dict_name']} id={info['marker_id']}",
                        torque_text,
                    )
                except Exception as exc:
                    print_runtime_status(f"IK 跟踪失败: {exc}")
            elif tracking_enabled:
                smoothed_ik_target_position = None
                last_ik_target_position = None
                if commanded_joint_target is None:
                    commanded_joint_target = list(joint_pos)
                robot.pos_vel_tqe_kp_kd(
                    commanded_joint_target,
                    [0.0] * robot.motor_count,
                    gravity,
                    IK_HOLD_KP[:robot.motor_count],
                    IK_HOLD_KD[:robot.motor_count],
                )
                print_runtime_status("等待稳定 marker，保持当前 IK 目标")

            time.sleep(0.01)

    except KeyboardInterrupt:
        print("\n程序被中断")
    finally:
        listener.stop()
        cv2.destroyAllWindows()
        if pipeline is not None:
            try:
                pipeline.stop()
            except Exception:
                pass


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print("\n程序退出")
        print(f"\n错误: {exc}")
        import traceback
        traceback.print_exc()
