#!/usr/bin/env python3
"""
单鸭子目标连续跟踪脚本（RealSense D405 + Eye-in-Hand）

用途：
    1. 读取 hand_eye_calibration_charuco.json 中的 TCP->Camera 外参
    2. 持续检测单个鸭子目标
    3. 按空格开关连续跟踪
    4. 保持与鸭子中心前方固定安全距离
    5. 使用 PBVS 位姿误差生成 TCP 速度，再通过速度雅可比发送关节速度

说明：
    - 以 19_aruco_marker_tracking_velocity_jacobian.py 为母版
    - 只替换目标观测：ArUco -> YOLO 鸭子检测 + 深度反投影
    - 控制链路仍然是：视觉目标 -> TCP 速度 -> Jacobian 伪逆 -> Joint_Vel
"""

import json
import os
import site
import sys
import sysconfig
import time


def prioritize_non_ros_python_paths():
    preferred_paths = []
    purelib = sysconfig.get_paths().get("purelib")
    if purelib:
        preferred_paths.append(purelib)

    usersite = site.getusersitepackages()
    preferred_paths.append(usersite)
    preferred_paths.append(os.path.join(usersite, "cmeel.prefix", "lib", "python3.10", "site-packages"))

    existing = []
    for path in preferred_paths:
        if path and path in sys.path and path not in existing:
            existing.append(path)

    ros_paths = [path for path in sys.path if path.startswith("/opt/ros/")]
    other_paths = [path for path in sys.path if path not in existing and path not in ros_paths]
    sys.path[:] = existing + other_paths + ros_paths


prioritize_non_ros_python_paths()

import cv2
import numpy as np
import pinocchio as pin
import pyrealsense2 as rs
from Panthera_lib import Panthera
from pynput import keyboard
from scipy.spatial.transform import Rotation as Rot

try:
    from ultralytics import YOLO
except ImportError:
    YOLO = None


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
filtered_marker_tangent = None
filtered_display_corners = None
filtered_display_marker_id = None
tracking_orientation = None
smoothed_servo_target_position = None
actual_tcp_twist = np.zeros(6, dtype=np.float64)
position_error_integral = np.zeros(3, dtype=np.float64)
previous_position_error = np.zeros(3, dtype=np.float64)
filtered_position_error_derivative = np.zeros(3, dtype=np.float64)
last_valid_target_time = 0.0
last_status_lines = 0
locked_tracking_offset_base = None

CALIB_FILE = os.path.join(os.path.dirname(__file__), "hand_eye_calibration_charuco.json")
DUCK_MODEL_PATH = os.path.abspath(os.path.join(
    os.path.dirname(__file__),
    "..",
    "..",
    "..",
    "duck_yolo",
    "runs",
    "duck_seg",
    "weights",
    "best.pt",
))
DUCK_CONF_THRESHOLD = 0.25
DUCK_DEPTH_MIN_M = 0.08
DUCK_DEPTH_MAX_M = 1.20
TRACK_STANDOFF = 0.150
MARKER_CENTER_ALPHA = 0.34
MARKER_NORMAL_ALPHA = 0.24
MARKER_TANGENT_ALPHA = 0.24
POSITION_DEADBAND = 0.004
ORIENTATION_DEADBAND_RAD = np.deg2rad(1.5)
HOLD_TARGET_TIMEOUT = 0.60
TARGET_JITTER_TRANSLATION = 0.004
TARGET_JITTER_NORMAL_ANGLE_DEG = 3.0
TARGET_BLEND_ALPHA = 0.82
FAST_TARGET_DELTA = 0.018
DISPLAY_CORNERS_ALPHA = 0.32
SAFE_MOVE_VEL = 0.50
MAX_TORQUE = [10.0] * 6
SAFE_JOINT_POS = [0.0, 0.5, 0.6, 0.0, 0.0, 0.0]

CONTROL_DT = 0.01
TOOL_OFFSET = np.array([0.165, 0.0, 0.0], dtype=np.float64)
PBVS_LINEAR_GAIN = 5.0
PBVS_LINEAR_INTEGRAL_GAIN = 1.2
PBVS_LINEAR_DERIVATIVE_GAIN = 0.08
PBVS_ANGULAR_GAIN = 2.6
MAX_TCP_LINEAR_VEL = 0.35
MAX_TCP_ANGULAR_VEL = 2.20
TCP_TWIST_SMOOTH_ALPHA = 0.72
JACOBIAN_DAMPING_BASE = 0.02
MANIPULABILITY_THRESHOLD = 0.006
JOINT_VEL_LIMIT_RATIO = 1.00
POSITION_INTEGRAL_CLAMP = 0.05
POSITION_DERIVATIVE_ALPHA = 0.35
POSITION_ONLY_SERVO = True


def normalize_vector(vector, fallback):
    vector = np.asarray(vector, dtype=np.float64)
    norm = np.linalg.norm(vector)
    if norm < 1e-8:
        return np.asarray(fallback, dtype=np.float64)
    return vector / norm


def skew(vector):
    vector = np.asarray(vector, dtype=np.float64)
    return np.array([
        [0.0, -vector[2], vector[1]],
        [vector[2], 0.0, -vector[0]],
        [-vector[1], vector[0], 0.0],
    ], dtype=np.float64)


def orientation_error_axis_angle(rotation_desired, rotation_current):
    rotation_error = rotation_current.T @ rotation_desired
    return rotation_current @ Rot.from_matrix(rotation_error).as_rotvec()


def project_to_plane(vector, plane_normal):
    vector = np.asarray(vector, dtype=np.float64)
    plane_normal = normalize_vector(plane_normal, np.array([1.0, 0.0, 0.0], dtype=np.float64))
    return vector - np.dot(vector, plane_normal) * plane_normal


def build_target_tcp_rotation(marker_normal_base, marker_tangent_base, fallback_rotation=None):
    if fallback_rotation is None:
        fallback_rotation = np.eye(3, dtype=np.float64)
    fallback_rotation = np.asarray(fallback_rotation, dtype=np.float64)

    # TCP +X 轴朝向 marker，本体前向与接近方向一致。
    x_axis = normalize_vector(
        -np.asarray(marker_normal_base, dtype=np.float64),
        fallback_rotation[:, 0],
    )

    tangent_projected = project_to_plane(marker_tangent_base, x_axis)
    tangent_norm = np.linalg.norm(tangent_projected)
    if tangent_norm < 1e-6:
        tangent_projected = project_to_plane(fallback_rotation[:, 1], x_axis)
        tangent_norm = np.linalg.norm(tangent_projected)
    if tangent_norm < 1e-6:
        tangent_projected = project_to_plane(np.array([0.0, 1.0, 0.0], dtype=np.float64), x_axis)
        tangent_norm = np.linalg.norm(tangent_projected)

    y_axis = normalize_vector(tangent_projected, fallback_rotation[:, 1])
    z_axis = normalize_vector(np.cross(x_axis, y_axis), fallback_rotation[:, 2])
    y_axis = normalize_vector(np.cross(z_axis, x_axis), y_axis)
    return np.column_stack((x_axis, y_axis, z_axis))


def compute_damped_pseudoinverse(jacobian, damping):
    rows, _ = jacobian.shape
    jjt = jacobian @ jacobian.T
    damping_matrix = (damping ** 2) * np.eye(rows, dtype=np.float64)
    try:
        return jacobian.T @ np.linalg.inv(jjt + damping_matrix)
    except np.linalg.LinAlgError:
        stronger = (damping * 10.0) ** 2 * np.eye(rows, dtype=np.float64)
        return jacobian.T @ np.linalg.inv(jjt + stronger)


def compute_manipulability(jacobian):
    jjt = jacobian @ jacobian.T
    determinant = np.linalg.det(jjt)
    return np.sqrt(max(0.0, determinant))


def scale_joint_velocity_to_limits(joint_velocity, velocity_limits):
    joint_velocity = np.asarray(joint_velocity, dtype=np.float64)
    velocity_limits = np.asarray(velocity_limits, dtype=np.float64)

    if joint_velocity.shape != velocity_limits.shape:
        raise ValueError("关节速度与限幅维度不一致")

    safe_limits = np.maximum(velocity_limits, 1e-6)
    ratio = np.max(np.abs(joint_velocity) / safe_limits)
    if ratio > 1.0:
        joint_velocity = joint_velocity / ratio
    return joint_velocity


def build_pin_q(robot, joint_positions):
    q_full = np.zeros(robot.model.nq, dtype=np.float64)
    for index, joint_name in enumerate(robot.joint_names):
        joint_id = robot.model.getJointId(joint_name)
        q_index = robot.model.joints[joint_id].idx_q
        q_full[q_index] = joint_positions[index]
    return q_full


def compute_tcp_fk_and_jacobian(robot, data, joint_positions):
    q_full = build_pin_q(robot, joint_positions)

    pin.forwardKinematics(robot.model, data, q_full)
    pin.updateFramePlacements(robot.model, data)
    pin.computeJointJacobians(robot.model, data, q_full)

    last_joint_id = robot.model.getJointId(robot.joint_names[-1])
    tcp_last_transform = data.oMi[last_joint_id]
    rotation_last = tcp_last_transform.rotation
    position_last = tcp_last_transform.translation

    tool_offset_world = rotation_last @ TOOL_OFFSET
    tcp_position = position_last + tool_offset_world
    tcp_rotation = rotation_last.copy()

    jacobian_full = pin.getJointJacobian(
        robot.model,
        data,
        last_joint_id,
        pin.ReferenceFrame.LOCAL_WORLD_ALIGNED,
    )
    tcp_jacobian = jacobian_full.copy()
    tcp_jacobian[:3, :] -= skew(tool_offset_world) @ jacobian_full[3:, :]

    column_indices = [
        robot.model.joints[robot.model.getJointId(joint_name)].idx_v
        for joint_name in robot.joint_names
    ]
    return tcp_position.copy(), tcp_rotation, tcp_jacobian[:, column_indices]


def compute_pbvs_tcp_twist(target_position, current_position, target_rotation, current_rotation):
    global position_error_integral, previous_position_error, filtered_position_error_derivative

    position_error = np.asarray(target_position, dtype=np.float64) - np.asarray(current_position, dtype=np.float64)
    if POSITION_ONLY_SERVO:
        orientation_error = np.zeros(3, dtype=np.float64)
    else:
        orientation_error = orientation_error_axis_angle(target_rotation, current_rotation)

    position_error_norm = np.linalg.norm(position_error)
    if position_error_norm >= POSITION_DEADBAND:
        proportional_velocity = PBVS_LINEAR_GAIN * position_error

        raw_derivative = (position_error - previous_position_error) / max(CONTROL_DT, 1e-6)
        filtered_position_error_derivative = (
            POSITION_DERIVATIVE_ALPHA * raw_derivative +
            (1.0 - POSITION_DERIVATIVE_ALPHA) * filtered_position_error_derivative
        )
        derivative_velocity = PBVS_LINEAR_DERIVATIVE_GAIN * filtered_position_error_derivative

        candidate_integral = position_error_integral + position_error * CONTROL_DT
        candidate_integral = np.clip(
            candidate_integral,
            -POSITION_INTEGRAL_CLAMP,
            POSITION_INTEGRAL_CLAMP,
        )
        integral_velocity = PBVS_LINEAR_INTEGRAL_GAIN * candidate_integral
        linear_velocity = proportional_velocity + integral_velocity + derivative_velocity

        speed_norm = np.linalg.norm(linear_velocity)
        if speed_norm > MAX_TCP_LINEAR_VEL:
            linear_velocity *= MAX_TCP_LINEAR_VEL / speed_norm
        else:
            position_error_integral = candidate_integral
    else:
        position_error_integral *= 0.5
        filtered_position_error_derivative *= 0.5
        linear_velocity = np.zeros(3, dtype=np.float64)

    angular_velocity = PBVS_ANGULAR_GAIN * orientation_error
    previous_position_error = position_error.copy()

    orientation_error_norm = np.linalg.norm(orientation_error)
    if POSITION_ONLY_SERVO or orientation_error_norm < ORIENTATION_DEADBAND_RAD:
        angular_velocity[:] = 0.0
    else:
        angular_speed_norm = np.linalg.norm(angular_velocity)
        if angular_speed_norm > MAX_TCP_ANGULAR_VEL:
            angular_velocity *= MAX_TCP_ANGULAR_VEL / angular_speed_norm

    tcp_twist = np.concatenate([linear_velocity, angular_velocity])
    return tcp_twist, position_error, orientation_error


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


def query_depth_scale(pipeline):
    profile = pipeline.get_active_profile()
    depth_sensor = profile.get_device().first_depth_sensor()
    return float(depth_sensor.get_depth_scale())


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

    with open(calib_file, "r", encoding="utf-8") as file:
        data = json.load(file)

    tcp_camera = np.array(data["T_tcp_camera"], dtype=np.float64)
    return tcp_camera, data


def build_camera_transform(t_base_tcp):
    t_base_camera = t_base_tcp @ T_TCP_CAMERA
    return t_base_camera, np.linalg.inv(t_base_camera)


def camera_point_to_base(point_camera, t_base_tcp):
    t_base_camera, _ = build_camera_transform(t_base_tcp)
    point_camera_h = np.append(np.asarray(point_camera, dtype=np.float64), 1.0)
    return (t_base_camera @ point_camera_h)[:3]


def estimate_duck_center_pixel(mask, bbox_xyxy):
    if mask is not None and np.any(mask):
        ys, xs = np.where(mask)
        return int(round(np.mean(xs))), int(round(np.mean(ys)))
    x1, y1, x2, y2 = bbox_xyxy
    return int(round((x1 + x2) * 0.5)), int(round((y1 + y2) * 0.5))


def estimate_duck_depth(depth_image, center_px, bbox_xyxy, mask, depth_scale):
    center_u, center_v = center_px
    x1, y1, x2, y2 = bbox_xyxy
    region = depth_image[y1:y2, x1:x2]
    if region.size == 0:
        return None

    valid_mask = region > 0
    if mask is not None:
        mask_roi = mask[y1:y2, x1:x2]
        valid_mask = valid_mask & mask_roi

    region_depth = region[valid_mask].astype(np.float64) * depth_scale
    region_depth = region_depth[
        (region_depth >= DUCK_DEPTH_MIN_M) &
        (region_depth <= DUCK_DEPTH_MAX_M)
    ]
    if region_depth.size == 0:
        raw_depth = float(depth_image[center_v, center_u]) * depth_scale
        if raw_depth <= 0.0:
            return None
        return raw_depth
    return float(np.median(region_depth))


def detect_duck_target(image, depth_image, camera_matrix, dist_coeffs, model, t_base_tcp, tcp_position, tcp_rotation, depth_scale):
    annotated_image = image.copy()

    if model is None:
        cv2.putText(annotated_image, "YOLO model unavailable", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2, cv2.LINE_AA)
        return False, None, annotated_image, {"source": "yolo", "score": 0.0}

    results = model.predict(image, conf=DUCK_CONF_THRESHOLD, verbose=False)
    if not results:
        cv2.putText(annotated_image, "No duck detected", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2, cv2.LINE_AA)
        return False, None, annotated_image, {"source": "yolo", "score": 0.0}

    result = results[0]
    if result.boxes is None or len(result.boxes) == 0:
        cv2.putText(annotated_image, "No duck detected", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2, cv2.LINE_AA)
        return False, None, annotated_image, {"source": "yolo", "score": 0.0}

    boxes_xyxy = result.boxes.xyxy.cpu().numpy()
    scores = result.boxes.conf.cpu().numpy()
    areas = (boxes_xyxy[:, 2] - boxes_xyxy[:, 0]) * (boxes_xyxy[:, 3] - boxes_xyxy[:, 1])
    best_index = int(np.argmax(scores + 1e-6 * areas))

    bbox = boxes_xyxy[best_index]
    x1, y1, x2, y2 = [int(round(v)) for v in bbox]
    x1 = max(0, min(image.shape[1] - 1, x1))
    y1 = max(0, min(image.shape[0] - 1, y1))
    x2 = max(x1 + 1, min(image.shape[1], x2))
    y2 = max(y1 + 1, min(image.shape[0], y2))
    bbox_xyxy = (x1, y1, x2, y2)

    duck_mask = None
    if result.masks is not None and len(result.masks.data) > best_index:
        duck_mask = result.masks.data[best_index].cpu().numpy() > 0.5

    center_px = estimate_duck_center_pixel(duck_mask, bbox_xyxy)
    depth_m = estimate_duck_depth(depth_image, center_px, bbox_xyxy, duck_mask, depth_scale)
    if depth_m is None:
        cv2.rectangle(annotated_image, (x1, y1), (x2, y2), (0, 165, 255), 2)
        cv2.putText(annotated_image, "Duck depth invalid", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2, cv2.LINE_AA)
        return False, None, annotated_image, {"source": "yolo", "score": float(scores[best_index])}

    center_camera = np.array([
        (float(center_px[0]) - float(camera_matrix[0, 2])) * depth_m / float(camera_matrix[0, 0]),
        (float(center_px[1]) - float(camera_matrix[1, 2])) * depth_m / float(camera_matrix[1, 1]),
        depth_m,
    ], dtype=np.float64)
    center_base = camera_point_to_base(center_camera, t_base_tcp)
    normal_base = normalize_vector(
        np.asarray(tcp_position, dtype=np.float64) - center_base,
        np.array([1.0, 0.0, 0.0], dtype=np.float64),
    )
    tangent_base = normalize_vector(
        project_to_plane(np.asarray(tcp_rotation[:, 1], dtype=np.float64), normal_base),
        np.asarray(tcp_rotation[:, 1], dtype=np.float64),
    )

    cv2.rectangle(annotated_image, (x1, y1), (x2, y2), (0, 255, 0), 2)
    cv2.circle(annotated_image, center_px, 5, (0, 255, 255), -1)
    cv2.putText(annotated_image, f"duck score={float(scores[best_index]):.3f}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2, cv2.LINE_AA)
    cv2.putText(annotated_image, f"Depth: {depth_m * 1000.0:.1f}mm", (10, 60),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2, cv2.LINE_AA)

    measurement = {
        "center_px": center_px,
        "center_camera": center_camera,
        "center_base": center_base,
        "normal_base": normal_base,
        "tangent_base": tangent_base,
        "bbox_xyxy": bbox_xyxy,
        "mask": duck_mask,
    }
    return True, measurement, annotated_image, {"source": "yolo", "score": float(scores[best_index])}


def extract_marker_measurement(marker_center_base, marker_normal_base, marker_tangent_base):
    marker_center_base = np.asarray(marker_center_base, dtype=np.float64)
    marker_normal_base = normalize_vector(
        marker_normal_base,
        np.array([1.0, 0.0, 0.0], dtype=np.float64),
    )
    marker_tangent_base = normalize_vector(
        marker_tangent_base,
        np.array([0.0, 1.0, 0.0], dtype=np.float64),
    )
    return marker_center_base, marker_normal_base, marker_tangent_base


def smooth_marker_measurement(marker_center_base, marker_normal_base, marker_tangent_base):
    global filtered_marker_center, filtered_marker_normal, filtered_marker_tangent

    marker_center_base = np.asarray(marker_center_base, dtype=np.float64)
    marker_normal_base = normalize_vector(
        marker_normal_base,
        np.array([1.0, 0.0, 0.0], dtype=np.float64),
    )
    marker_tangent_base = normalize_vector(
        project_to_plane(marker_tangent_base, marker_normal_base),
        np.array([0.0, 1.0, 0.0], dtype=np.float64),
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

    if filtered_marker_tangent is None:
        filtered_marker_tangent = marker_tangent_base.copy()
    else:
        if np.dot(filtered_marker_tangent, marker_tangent_base) < 0.0:
            marker_tangent_base = -marker_tangent_base
        filtered_marker_tangent = (
            MARKER_TANGENT_ALPHA * marker_tangent_base +
            (1.0 - MARKER_TANGENT_ALPHA) * filtered_marker_tangent
        )
        filtered_marker_tangent = normalize_vector(
            project_to_plane(filtered_marker_tangent, filtered_marker_normal),
            marker_tangent_base,
        )

    return (
        filtered_marker_center.copy(),
        filtered_marker_normal.copy(),
        filtered_marker_tangent.copy(),
    )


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
    height, width = image.shape[:2]
    if not (0 <= x < width and 0 <= y < height):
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
    global filtered_marker_tangent
    global filtered_display_corners, filtered_display_marker_id
    global tracking_orientation, smoothed_servo_target_position
    global actual_tcp_twist, position_error_integral
    global previous_position_error, filtered_position_error_derivative
    global last_valid_target_time, locked_tracking_offset_base

    filtered_target_position = None
    filtered_marker_center = None
    filtered_marker_normal = None
    filtered_marker_tangent = None
    filtered_display_corners = None
    filtered_display_marker_id = None
    tracking_orientation = None
    smoothed_servo_target_position = None
    actual_tcp_twist = np.zeros(6, dtype=np.float64)
    position_error_integral = np.zeros(3, dtype=np.float64)
    previous_position_error = np.zeros(3, dtype=np.float64)
    filtered_position_error_derivative = np.zeros(3, dtype=np.float64)
    last_valid_target_time = 0.0
    locked_tracking_offset_base = None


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
    global smoothed_servo_target_position, actual_tcp_twist
    global last_valid_target_time, running, tracking_enabled, locked_tracking_offset_base

    print("=" * 60)
    print("单鸭子目标连续跟踪程序 (速度雅可比版本)")
    print("=" * 60)

    try:
        T_TCP_CAMERA, _ = load_calibration(CALIB_FILE)
    except Exception as exc:
        print(f"加载标定结果失败: {exc}")
        return

    if YOLO is None:
        print("未安装 ultralytics，无法加载鸭子检测模型")
        return
    if not os.path.exists(DUCK_MODEL_PATH):
        print(f"未找到鸭子检测模型: {DUCK_MODEL_PATH}")
        return
    duck_model = YOLO(DUCK_MODEL_PATH)

    print(f"✓ 已加载标定结果: {CALIB_FILE}")
    print(f"✓ 鸭子检测模型: {DUCK_MODEL_PATH}")
    print(f"  跟踪安全距离: {TRACK_STANDOFF * 1000:.0f}mm")
    print(f"  检测阈值: {DUCK_CONF_THRESHOLD:.2f}")

    try:
        pipeline, align, CAMERA_MATRIX, DIST_COEFFS = init_realsense()
    except Exception as exc:
        print(f"相机初始化失败: {exc}")
        return
    depth_scale = query_depth_scale(pipeline)

    print("\n初始化机械臂...")
    robot = Panthera()
    if robot.model is None:
        print("Pinocchio 模型未加载，无法计算速度雅可比")
        return

    print("\n" + "=" * 60)
    print("操作说明：")
    print("  1. 把鸭子放在相机可见位置")
    print("  2. 手动把机械臂拖到一个能稳定看到鸭子的位置")
    print("  3. 按空格开始/停止连续跟踪")
    print(f"  4. 默认跟踪鸭子中心前方 {TRACK_STANDOFF * 1000:.0f}mm 安全位置")
    print("  5. 当前为 PBVS 位姿误差 -> 速度雅可比 -> 关节速度")
    print("  6. 按 R 回到安全位置")
    print("  7. 按 ESC 退出")
    print("=" * 60)
    print("\n提示：第一次测试请留足空间，手放在急停附近。")

    window_name = "Duck Tracking Velocity Jacobian"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window_name, 640, 480)

    print("\n✓ 非跟踪状态保持重力补偿，可手拖；跟踪状态发送关节速度")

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

            tcp_position, tcp_rotation, tcp_jacobian = compute_tcp_fk_and_jacobian(robot, robot.data, joint_pos)
            t_base_tcp = np.eye(4, dtype=np.float64)
            t_base_tcp[:3, :3] = tcp_rotation
            t_base_tcp[:3, 3] = tcp_position

            if not tracking_enabled:
                robot.pos_vel_tqe_kp_kd(
                    [0.0] * robot.motor_count,
                    [0.0] * robot.motor_count,
                    gravity,
                    [0.0] * robot.motor_count,
                    [0.0] * robot.motor_count,
                )

            color_image, depth_image = get_realsense_frame(pipeline, align)
            if color_image is None or depth_image is None:
                print("无法获取相机图像")
                time.sleep(0.1)
                continue

            success, duck_measurement, annotated_image, info = detect_duck_target(
                color_image,
                depth_image,
                CAMERA_MATRIX,
                DIST_COEFFS,
                duck_model,
                t_base_tcp,
                tcp_position,
                tcp_rotation,
                depth_scale,
            )

            active_target_position = None
            active_target_orientation = None
            vision_fresh = False

            if success:
                raw_marker_center_base, raw_marker_normal_base, raw_marker_tangent_base = extract_marker_measurement(
                    duck_measurement["center_base"],
                    duck_measurement["normal_base"],
                    duck_measurement["tangent_base"],
                )
                marker_center_base, marker_normal_base, marker_tangent_base = smooth_marker_measurement(
                    raw_marker_center_base,
                    raw_marker_normal_base,
                    raw_marker_tangent_base,
                )
                target_position = marker_center_base + marker_normal_base * TRACK_STANDOFF
                target_rotation = build_target_tcp_rotation(
                    marker_normal_base,
                    marker_tangent_base,
                    tcp_rotation,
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
                tracking_orientation = target_rotation.copy()
                active_target_orientation = tracking_orientation.copy()

                marker_mm = marker_center_base * 1000.0
                target_mm = filtered_target_position * 1000.0
                current_mm = tcp_position * 1000.0
                cv2.putText(annotated_image, f"Duck x={marker_mm[0]:.1f} y={marker_mm[1]:.1f} z={marker_mm[2]:.1f}mm", (10, 95),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 0), 2, cv2.LINE_AA)
                cv2.putText(annotated_image, f"Target x={target_mm[0]:.1f} y={target_mm[1]:.1f} z={target_mm[2]:.1f}mm", (10, 120),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 0), 2, cv2.LINE_AA)
                cv2.putText(annotated_image, f"TCP x={current_mm[0]:.1f} y={current_mm[1]:.1f} z={current_mm[2]:.1f}mm", (10, 145),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 0), 2, cv2.LINE_AA)
                normal_text = f"Normal [{marker_normal_base[0]:.2f}, {marker_normal_base[1]:.2f}, {marker_normal_base[2]:.2f}]"
                cv2.putText(annotated_image, normal_text, (10, 170),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.50, (0, 220, 255), 2, cv2.LINE_AA)

                marker_center_pixel = duck_measurement["center_px"]
                visual_target_position = target_position
                target_pixel = project_base_point_to_image(
                    visual_target_position,
                    t_base_tcp,
                    CAMERA_MATRIX,
                    DIST_COEFFS,
                )

                draw_cross(annotated_image, marker_center_pixel, (0, 255, 0), "DUCK_CENTER")
                draw_cross(annotated_image, target_pixel, (255, 255, 0), "VEL_TARGET")
                if marker_center_pixel is not None and target_pixel is not None:
                    cv2.line(annotated_image, marker_center_pixel, target_pixel, (0, 200, 255), 2)
                mode_text_overlay = "PBVS Position Only + Velocity Jacobian" if POSITION_ONLY_SERVO else "PBVS Pose + Velocity Jacobian"
                cv2.putText(annotated_image, mode_text_overlay, (10, 230),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2, cv2.LINE_AA)
                target_text = f"VEL_TARGET: locked tracking offset ({TRACK_STANDOFF * 1000:.0f}mm)"
                cv2.putText(annotated_image, target_text, (10, 255),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 0), 2, cv2.LINE_AA)

            if tracking_enabled and filtered_target_position is not None and tracking_orientation is not None:
                target_age = time.time() - last_valid_target_time
                if target_age <= HOLD_TARGET_TIMEOUT:
                    active_target_position = filtered_target_position.copy()
                    active_target_orientation = tracking_orientation.copy()

            status_text = "Tracking: ON" if tracking_enabled else "Tracking: OFF"
            status_color = (0, 255, 0) if tracking_enabled else (0, 0, 255)
            cv2.putText(annotated_image, status_text, (10, 195),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, status_color, 2, cv2.LINE_AA)
            cv2.putText(annotated_image, "SPACE: toggle   R: safe", (10, 220),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2, cv2.LINE_AA)
            cv2.imshow(window_name, annotated_image)
            cv2.waitKey(1)

            if safe_requested:
                try:
                    robot.Joint_Vel([0.0] * robot.motor_count)
                except Exception:
                    pass
                move_to_safe_position(robot)
                safe_requested = False
                actual_tcp_twist = np.zeros(6, dtype=np.float64)
                time.sleep(0.2)
                continue

            if tracking_enabled and active_target_position is not None and active_target_orientation is not None:
                if smoothed_servo_target_position is None:
                    smoothed_servo_target_position = active_target_position.copy()
                else:
                    target_delta = np.linalg.norm(active_target_position - smoothed_servo_target_position)
                    target_alpha = np.clip(
                        TARGET_BLEND_ALPHA + target_delta / FAST_TARGET_DELTA * 0.38,
                        TARGET_BLEND_ALPHA,
                        0.90,
                    )
                    smoothed_servo_target_position = (
                        target_alpha * active_target_position +
                        (1.0 - target_alpha) * smoothed_servo_target_position
                    )

                target_twist, position_error, orientation_error = compute_pbvs_tcp_twist(
                    smoothed_servo_target_position,
                    tcp_position,
                    active_target_orientation,
                    tcp_rotation,
                )

                try:
                    manipulability = compute_manipulability(tcp_jacobian)
                    damping = JACOBIAN_DAMPING_BASE
                    twist_scale = 1.0
                    if manipulability < MANIPULABILITY_THRESHOLD:
                        damping = JACOBIAN_DAMPING_BASE * (
                            1.0 + (MANIPULABILITY_THRESHOLD - manipulability) * 120.0
                        )
                        twist_scale = max(0.15, manipulability / MANIPULABILITY_THRESHOLD)

                    target_twist_scaled = target_twist * twist_scale
                    actual_tcp_twist = actual_tcp_twist + (
                        target_twist_scaled - actual_tcp_twist
                    ) * TCP_TWIST_SMOOTH_ALPHA

                    if (
                        np.linalg.norm(position_error) < POSITION_DEADBAND and
                        np.linalg.norm(orientation_error) < ORIENTATION_DEADBAND_RAD
                    ):
                        actual_tcp_twist[:] = 0.0

                    jacobian_pinv = compute_damped_pseudoinverse(tcp_jacobian, damping)
                    joint_velocity = jacobian_pinv @ actual_tcp_twist
                    joint_limits = np.asarray(robot.velocity_limits[:robot.motor_count], dtype=np.float64) * JOINT_VEL_LIMIT_RATIO
                    joint_velocity = scale_joint_velocity_to_limits(joint_velocity, joint_limits)

                    robot.Joint_Vel(joint_velocity.tolist())

                    joint_torque = robot.get_current_torque()
                    torque_text = " ".join(
                        f"J{idx + 1}:{torque:.2f}"
                        for idx, torque in enumerate(joint_torque[:robot.motor_count])
                    )

                    mode_text = "Vision" if vision_fresh else "Hold"
                    err_mm = np.linalg.norm(position_error) * 1000.0
                    rot_deg = np.degrees(np.linalg.norm(orientation_error))
                    tcp_vel_mm = np.linalg.norm(actual_tcp_twist[:3]) * 1000.0
                    tcp_rot = np.linalg.norm(actual_tcp_twist[3:])
                    print_runtime_status(
                        f"{mode_text} | err={err_mm:5.1f}mm | rot={rot_deg:4.1f}deg | "
                        f"tcp={tcp_vel_mm:4.1f}mm/s {tcp_rot:4.2f}rad/s | "
                        f"mu={manipulability:.4f} | {info['source']} score={info['score']:.3f}",
                        torque_text,
                    )
                except Exception as exc:
                    print_runtime_status(f"速度雅可比跟踪失败: {exc}")
            elif tracking_enabled:
                smoothed_servo_target_position = None
                actual_tcp_twist[:] = 0.0
                robot.Joint_Vel([0.0] * robot.motor_count)
                print_runtime_status("等待稳定鸭子目标，关节速度置零")

            time.sleep(CONTROL_DT)

    except KeyboardInterrupt:
        print("\n程序被中断")
    finally:
        listener.stop()
        try:
            robot.Joint_Vel([0.0] * robot.motor_count)
        except Exception:
            pass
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
