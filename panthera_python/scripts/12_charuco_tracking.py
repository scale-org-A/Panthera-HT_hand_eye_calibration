#!/usr/bin/env python3
"""
ChArUco 连续跟踪脚本（RealSense D405 + Eye-in-Hand）

用途：
    1. 读取 hand_eye_calibration_charuco.json
    2. 持续检测固定不动的 ChArUco 标定板
    3. 按空格开关连续跟踪
    4. 让 TCP 做纯位置伺服，跟踪板中心前方固定安全距离

操作：
    SPACE: 启动/停止跟踪
    R: 回到安全位置
    ESC: 退出
"""

import json
import os
import sys
import time

import cv2
import numpy as np
import pinocchio as pin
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
CHARUCO_BOARD = None
CALIB_META = None
filtered_target_position = None
filtered_target_normal = None
filtered_board_center = None
filtered_board_normal = None
tracking_orientation = None
smoothed_ik_target_position = None
last_ik_target_position = None
commanded_joint_target = None
last_valid_target_time = 0.0
actual_tcp_velocity = np.zeros(6, dtype=np.float64)
last_status_lines = 0
settling_active = False
settling_start_time = 0.0
settling_stable_since = 0.0
last_settled_time = None
last_settle_reference = None

CALIB_FILE = os.path.join(os.path.dirname(__file__), "hand_eye_calibration_charuco.json")
MIN_CORNERS = 6
TRACK_STANDOFF = 0.100  # 米，TCP 与板中心保持 10cm 安全距离
BOARD_CENTER_ALPHA = 0.26  # 板中心低通滤波基准系数
BOARD_NORMAL_ALPHA = 0.18  # 板法向低通滤波基准系数
POSITION_DEADBAND = 0.007  # 米，小于该误差时认为已接近目标
HOLD_TARGET_TIMEOUT = 0.60  # 秒，短时丢帧继续跟踪最近目标
CONTROL_DT = 0.01
LINEAR_GAIN = 5.8
SMOOTH_ALPHA = 0.32
MAX_TCP_LINEAR_VEL = 0.38  # m/s
MAX_JOINT_VEL = np.array([1.60, 1.60, 1.60, 1.80, 2.10, 2.10], dtype=np.float64)
LINEAR_FULL_SPEED_ERROR = 0.025  # m，大于该位置误差时允许线速度上限全开
MIN_SPEED_SCALE = 0.78
MANIP_THRESHOLD = 0.002
DAMPING_BASE = 0.012
SAFE_MOVE_VEL = 0.50
MAX_TORQUE = [10.0] * 6
SAFE_JOINT_POS = [0.0, 0.5, 0.6, 0.0, 0.0, 0.0]
SETTLE_TRIGGER_DELTA = 0.008  # 米，目标变化超过该值开始重新计时
SETTLE_DONE_ERROR = 0.010  # 米，误差小于该值认为已进入收敛区
SETTLE_HOLD_TIME = 0.30  # 秒，误差持续稳定多久算收敛完成
FAST_CENTER_DELTA = 0.012  # 米，板中心突变超过该值时提高滤波跟随速度
FAST_NORMAL_ANGLE_DEG = 8.0  # 度，板法向变化超过该角度时提高滤波跟随速度
TARGET_JITTER_TRANSLATION = 0.004  # 米，小于该值的目标抖动直接忽略
TARGET_JITTER_NORMAL_ANGLE_DEG = 3.0  # 度，小于该角度的法向微抖直接忽略
IK_TARGET_ALPHA = 0.28  # IK 目标点平滑基准系数
IK_TARGET_DEADBAND = 0.010  # 米，小于该值不重新求 IK
IK_HOLD_KP = [20.0, 40.0, 45.0, 20.0, 15.0, 10.0]
IK_HOLD_KD = [2.0, 4.0, 4.5, 2.0, 1.5, 1.0]


def init_realsense():
    """初始化 RealSense D405 相机。"""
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
    """获取 RealSense 彩色图像和深度图像。"""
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
    """加载手眼标定结果和 ChArUco 板参数。"""
    if not os.path.exists(calib_file):
        raise FileNotFoundError(f"未找到标定文件: {calib_file}")

    with open(calib_file, "r") as file:
        data = json.load(file)

    dictionary_name = data["dictionary"]
    if not hasattr(cv2.aruco, dictionary_name):
        raise ValueError(f"OpenCV 不支持字典: {dictionary_name}")

    dictionary = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, dictionary_name))
    board = cv2.aruco.CharucoBoard(
        (data["charuco_squares_x"], data["charuco_squares_y"]),
        data["checker_size_m"],
        data["marker_size_m"],
        dictionary,
    )

    tcp_camera = np.array(data["T_tcp_camera"], dtype=np.float64)
    return tcp_camera, board, data


def detect_charuco_board(image, camera_matrix, dist_coeffs, board):
    """
    检测 ChArUco 板并估计位姿。

    返回：
        success: 是否检测成功
        T_camera_board: 4x4 变换矩阵
        annotated_image: 标注图像
        info: {"num_corners": int, "num_markers": int}
    """
    annotated_image = image.copy()

    charuco_params = cv2.aruco.CharucoParameters()
    charuco_params.cameraMatrix = camera_matrix
    charuco_params.distCoeffs = dist_coeffs
    detector_params = cv2.aruco.DetectorParameters()
    detector_params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    detector = cv2.aruco.CharucoDetector(board, charuco_params, detector_params)

    charuco_corners, charuco_ids, marker_corners, marker_ids = detector.detectBoard(image)

    num_markers = 0 if marker_ids is None else len(marker_ids)
    num_corners = 0 if charuco_ids is None else len(charuco_ids)

    if marker_ids is not None and len(marker_ids) > 0:
        cv2.aruco.drawDetectedMarkers(annotated_image, marker_corners, marker_ids)

    pose_mode = "charuco"
    pose_ok = False
    rvec = None
    tvec = None

    if charuco_ids is not None and len(charuco_ids) >= MIN_CORNERS:
        cv2.aruco.drawDetectedCornersCharuco(annotated_image, charuco_corners, charuco_ids)
        pose_ok, rvec, tvec = cv2.aruco.estimatePoseCharucoBoard(
            charuco_corners,
            charuco_ids,
            board,
            camera_matrix,
            dist_coeffs,
            None,
            None,
        )

    if (not pose_ok) and marker_ids is not None and len(marker_ids) >= 2:
        board_ids = np.asarray(board.getIds(), dtype=np.int32).reshape(-1)
        board_obj_points = board.getObjPoints()
        object_points = []
        image_points = []

        for detected_index, marker_id in enumerate(np.asarray(marker_ids, dtype=np.int32).reshape(-1)):
            matches = np.where(board_ids == marker_id)[0]
            if matches.size == 0:
                continue

            board_index = int(matches[0])
            object_points.extend(np.asarray(board_obj_points[board_index], dtype=np.float32).reshape(-1, 3))
            image_points.extend(np.asarray(marker_corners[detected_index], dtype=np.float32).reshape(-1, 2))

        obj_points = np.asarray(object_points, dtype=np.float32).reshape(-1, 3)
        img_points = np.asarray(image_points, dtype=np.float32).reshape(-1, 2)
        if len(obj_points) >= 4 and len(img_points) >= 4:
            pose_ok, rvec, tvec = cv2.solvePnP(
                obj_points,
                img_points,
                camera_matrix,
                dist_coeffs,
                flags=cv2.SOLVEPNP_ITERATIVE,
            )
            pose_mode = "markers"

    if not pose_ok:
        cv2.putText(annotated_image, "Board pose lost", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2, cv2.LINE_AA)
        cv2.putText(annotated_image, f"Markers: {num_markers}  Corners: {num_corners}", (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 200, 255), 2, cv2.LINE_AA)
        return False, None, annotated_image, {"num_corners": num_corners, "num_markers": num_markers}

    rotation, _ = cv2.Rodrigues(rvec)
    t_camera_board = np.eye(4)
    t_camera_board[:3, :3] = rotation
    t_camera_board[:3, 3] = tvec.flatten()

    cv2.putText(annotated_image, f"Pose: {pose_mode}  Markers: {num_markers}  Corners: {num_corners}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2, cv2.LINE_AA)
    cv2.putText(annotated_image, f"Distance: {np.linalg.norm(tvec)*1000:.1f}mm", (10, 60),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2, cv2.LINE_AA)

    return True, t_camera_board, annotated_image, {"num_corners": num_corners, "num_markers": num_markers}


def get_robot_tcp_pose(robot):
    """获取机械臂末端位姿（base -> TCP）。"""
    fk = robot.forward_kinematics()
    transform = np.eye(4)
    transform[:3, :3] = fk["rotation"]
    transform[:3, 3] = fk["position"]
    return transform, fk["rotation"], fk["position"]


def move_to_safe_position(robot):
    """移动到安全位置。"""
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


def get_board_center_base(t_base_board):
    """计算板中心在基座坐标系下的位置。"""
    checker_size = CALIB_META["checker_size_m"]
    center_x = (CALIB_META["charuco_squares_x"] - 1) * checker_size * 0.5
    center_y = (CALIB_META["charuco_squares_y"] - 1) * checker_size * 0.5

    center_h = np.array([center_x, center_y, 0.0, 1.0], dtype=np.float64)
    return (t_base_board @ center_h)[:3]


def extract_board_measurement(t_base_board, tcp_position_base):
    """提取板中心和朝向当前 TCP 一侧的板法向。"""
    board_center_base = get_board_center_base(t_base_board)
    board_normal_base = normalize_vector(
        t_base_board[:3, 2],
        np.array([1.0, 0.0, 0.0], dtype=np.float64),
    )

    # 让目标始终落在当前 TCP 所在这一侧，避免穿板或撞板。
    tcp_to_board = np.asarray(tcp_position_base, dtype=np.float64) - board_center_base
    if np.dot(tcp_to_board, board_normal_base) < 0.0:
        board_normal_base = -board_normal_base

    return board_center_base, board_normal_base


def smooth_board_measurement(board_center_base, board_normal_base):
    """对板中心和板法向做低通滤波，并保持法向连续。"""
    global filtered_board_center, filtered_board_normal

    board_center_base = np.asarray(board_center_base, dtype=np.float64)
    board_normal_base = normalize_vector(
        board_normal_base,
        np.array([1.0, 0.0, 0.0], dtype=np.float64),
    )

    if filtered_board_center is None:
        filtered_board_center = board_center_base.copy()
    else:
        center_delta = np.linalg.norm(board_center_base - filtered_board_center)
        center_alpha = np.clip(
            BOARD_CENTER_ALPHA + center_delta / FAST_CENTER_DELTA * 0.45,
            BOARD_CENTER_ALPHA,
            0.85,
        )
        filtered_board_center = (
            center_alpha * board_center_base +
            (1.0 - center_alpha) * filtered_board_center
        )

    if filtered_board_normal is None:
        filtered_board_normal = board_normal_base.copy()
    else:
        # 保持法向方向连续，避免相邻帧翻转。
        if np.dot(filtered_board_normal, board_normal_base) < 0.0:
            board_normal_base = -board_normal_base
        cos_angle = np.clip(np.dot(filtered_board_normal, board_normal_base), -1.0, 1.0)
        angle_deg = np.degrees(np.arccos(cos_angle))
        normal_alpha = np.clip(
            BOARD_NORMAL_ALPHA + angle_deg / FAST_NORMAL_ANGLE_DEG * 0.40,
            BOARD_NORMAL_ALPHA,
            0.78,
        )
        filtered_board_normal = (
            normal_alpha * board_normal_base +
            (1.0 - normal_alpha) * filtered_board_normal
        )
        filtered_board_normal = normalize_vector(
            filtered_board_normal,
            board_normal_base,
        )

    return filtered_board_center.copy(), filtered_board_normal.copy()


def build_safe_target_from_board(board_center_base, board_normal_base, tcp_position_base):
    """根据滤波后的板中心/法向构建安全目标点。"""
    board_center_base = np.asarray(board_center_base, dtype=np.float64)
    board_normal_base = normalize_vector(
        board_normal_base,
        np.array([1.0, 0.0, 0.0], dtype=np.float64),
    )
    tcp_to_board = np.asarray(tcp_position_base, dtype=np.float64) - board_center_base
    if np.dot(tcp_to_board, board_normal_base) < 0.0:
        board_normal_base = -board_normal_base
    target_position = board_center_base + board_normal_base * TRACK_STANDOFF
    return target_position, board_normal_base


def should_accept_target_update(previous_target_position, previous_normal, target_position, target_normal):
    """忽略很小的目标抖动，避免末端在近目标区来回追噪声。"""
    if previous_target_position is None or previous_normal is None:
        return True

    translation_delta = np.linalg.norm(
        np.asarray(target_position, dtype=np.float64) -
        np.asarray(previous_target_position, dtype=np.float64)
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


def normalize_vector(vector, fallback):
    """归一化向量，失败时使用回退向量。"""
    vector = np.asarray(vector, dtype=np.float64)
    norm = np.linalg.norm(vector)
    if norm < 1e-8:
        return np.asarray(fallback, dtype=np.float64)
    return vector / norm


def project_camera_point_to_image(point_camera, camera_matrix, dist_coeffs):
    """将相机坐标系下的 3D 点投影到图像。"""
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


def to_cv_point(pixel):
    """将像素点统一转换为 OpenCV 可接受的 (int, int)。"""
    if pixel is None:
        return None

    pixel_array = np.asarray(pixel).reshape(-1)
    if pixel_array.size < 2:
        return None
    return int(round(float(pixel_array[0]))), int(round(float(pixel_array[1])))


def project_base_point_to_image(point_base, t_base_tcp, camera_matrix, dist_coeffs):
    """将基座坐标系下的 3D 点投影到当前图像。"""
    point_base = np.asarray(point_base, dtype=np.float64).reshape(-1)
    if point_base.size != 3:
        return None

    t_base_camera = t_base_tcp @ T_TCP_CAMERA
    t_camera_base = np.linalg.inv(t_base_camera)
    point_base_h = np.append(point_base, 1.0)
    point_camera = (t_camera_base @ point_base_h)[:3]
    return project_camera_point_to_image(point_camera, camera_matrix, dist_coeffs)


def draw_cross(image, pixel, color, label):
    """绘制带标签的十字标记。"""
    pixel = to_cv_point(pixel)
    if pixel is None:
        return

    x, y = pixel
    h, w = image.shape[:2]
    if not (0 <= x < w and 0 <= y < h):
        return

    cv2.drawMarker(
        image,
        (x, y),
        color,
        markerType=cv2.MARKER_CROSS,
        markerSize=18,
        thickness=2,
    )
    cv2.putText(
        image,
        label,
        (x + 8, y - 8),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        color,
        2,
        cv2.LINE_AA,
    )


def print_runtime_status(main_text, torque_text=None):
    """用两行原地刷新终端状态。"""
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


def compute_damped_pseudoinverse(jacobian, damping):
    """计算阻尼伪逆。"""
    rows, _ = jacobian.shape
    jjt = jacobian @ jacobian.T
    damping_matrix = (damping ** 2) * np.eye(rows)
    try:
        return jacobian.T @ np.linalg.inv(jjt + damping_matrix)
    except np.linalg.LinAlgError:
        stronger = (damping * 10.0) ** 2 * np.eye(rows)
        return jacobian.T @ np.linalg.inv(jjt + stronger)


def compute_manipulability(jacobian):
    """计算可操作度。"""
    jjt = jacobian @ jacobian.T
    det = np.linalg.det(jjt)
    return np.sqrt(max(0.0, det))


def scale_joint_velocity_to_limits(joint_velocity, velocity_limits):
    """按比例整体缩放关节速度，避免逐轴裁剪破坏方向。"""
    joint_velocity = np.asarray(joint_velocity, dtype=np.float64)
    velocity_limits = np.asarray(velocity_limits, dtype=np.float64)

    if joint_velocity.shape != velocity_limits.shape:
        raise ValueError("关节速度与限幅维度不一致")

    safe_limits = np.maximum(velocity_limits, 1e-6)
    ratio = np.max(np.abs(joint_velocity) / safe_limits)
    if ratio > 1.0:
        joint_velocity = joint_velocity / ratio
    return joint_velocity


def get_end_effector_jacobian(robot, joint_positions):
    """使用 Pinocchio 获取末端雅可比矩阵。"""
    q_full = np.zeros(robot.model.nq)
    for index, joint_name in enumerate(robot.joint_names):
        joint_id = robot.model.getJointId(joint_name)
        q_index = robot.model.joints[joint_id].idx_q
        q_full[q_index] = joint_positions[index]

    pin.forwardKinematics(robot.model, robot.data, q_full)
    pin.updateFramePlacements(robot.model, robot.data)

    last_joint_name = robot.joint_names[-1]
    joint_id = robot.model.getJointId(last_joint_name)
    jacobian_full = pin.computeJointJacobian(robot.model, robot.data, q_full, joint_id)

    jacobian = np.zeros((6, robot.motor_count), dtype=np.float64)
    for index, joint_name in enumerate(robot.joint_names):
        jid = robot.model.getJointId(joint_name)
        v_index = robot.model.joints[jid].idx_v
        jacobian[:, index] = jacobian_full[:, v_index]

    return jacobian


def update_settling_timer(target_position, position_error_norm):
    """更新收敛时间统计。"""
    global settling_active, settling_start_time, settling_stable_since
    global last_settled_time, last_settle_reference

    now = time.time()
    target_position = np.asarray(target_position, dtype=np.float64)

    if last_settle_reference is None:
        last_settle_reference = target_position.copy()
        settling_active = True
        settling_start_time = now
        settling_stable_since = 0.0
        last_settled_time = None
    elif np.linalg.norm(target_position - last_settle_reference) > SETTLE_TRIGGER_DELTA:
        last_settle_reference = target_position.copy()
        settling_active = True
        settling_start_time = now
        settling_stable_since = 0.0
        last_settled_time = None

    if settling_active:
        if position_error_norm <= SETTLE_DONE_ERROR:
            if settling_stable_since <= 0.0:
                settling_stable_since = now
            elif now - settling_stable_since >= SETTLE_HOLD_TIME:
                last_settled_time = now - settling_start_time
                settling_active = False
        else:
            settling_stable_since = 0.0

    if settling_active:
        return f"settle={now - settling_start_time:.2f}s"
    if last_settled_time is not None:
        return f"settled={last_settled_time:.2f}s"
    return "settle=--"


def on_press(key):
    """键盘按下事件处理。"""
    global running, tracking_enabled, filtered_target_position, filtered_target_normal
    global filtered_board_center, filtered_board_normal
    global tracking_orientation, smoothed_ik_target_position
    global last_ik_target_position, commanded_joint_target
    global last_valid_target_time, actual_tcp_velocity
    global settling_active, settling_start_time, settling_stable_since
    global last_settled_time, last_settle_reference

    if key == keyboard.Key.space:
        tracking_enabled = not tracking_enabled
        if tracking_enabled:
            filtered_target_position = None
            filtered_target_normal = None
            filtered_board_center = None
            filtered_board_normal = None
            tracking_orientation = None
            smoothed_ik_target_position = None
            last_ik_target_position = None
            commanded_joint_target = None
            actual_tcp_velocity = np.zeros(6, dtype=np.float64)
            last_valid_target_time = 0.0
            settling_active = False
            settling_start_time = 0.0
            settling_stable_since = 0.0
            last_settled_time = None
            last_settle_reference = None
            print("\n[空格键] 启动连续跟踪")
        else:
            filtered_target_position = None
            filtered_target_normal = None
            filtered_board_center = None
            filtered_board_normal = None
            tracking_orientation = None
            smoothed_ik_target_position = None
            last_ik_target_position = None
            commanded_joint_target = None
            actual_tcp_velocity = np.zeros(6, dtype=np.float64)
            settling_active = False
            settling_start_time = 0.0
            settling_stable_since = 0.0
            last_settled_time = None
            last_settle_reference = None
            print("\n[空格键] 停止连续跟踪")
        return

    if key == keyboard.Key.esc:
        print("\n[按下 ESC 键] 准备退出...")
        running = False
        return False

    try:
        if hasattr(key, "char") and key.char:
            if key.char in ("r", "R"):
                tracking_enabled = False
                filtered_target_position = None
                filtered_target_normal = None
                filtered_board_center = None
                filtered_board_normal = None
                tracking_orientation = None
                smoothed_ik_target_position = None
                last_ik_target_position = None
                commanded_joint_target = None
                actual_tcp_velocity = np.zeros(6, dtype=np.float64)
                last_valid_target_time = 0.0
                settling_active = False
                settling_start_time = 0.0
                settling_stable_since = 0.0
                last_settled_time = None
                last_settle_reference = None
                print("\n[R 键] 停止跟踪并回到安全位置")
                return "safe"
    except AttributeError:
        pass


def main():
    """主函数。"""
    global CAMERA_MATRIX, DIST_COEFFS, pipeline, align
    global T_TCP_CAMERA, CHARUCO_BOARD, CALIB_META
    global running, tracking_enabled, filtered_target_position, filtered_target_normal
    global filtered_board_center, filtered_board_normal
    global tracking_orientation, smoothed_ik_target_position
    global last_ik_target_position, commanded_joint_target
    global last_valid_target_time, actual_tcp_velocity
    global settling_active, settling_start_time, settling_stable_since
    global last_settled_time, last_settle_reference

    print("=" * 60)
    print("ChArUco 连续跟踪程序 (RealSense D405)")
    print("=" * 60)

    try:
        T_TCP_CAMERA, CHARUCO_BOARD, CALIB_META = load_calibration(CALIB_FILE)
    except Exception as exc:
        print(f"加载标定结果失败: {exc}")
        return

    print(f"✓ 已加载标定结果: {CALIB_FILE}")
    print(f"  板参数: {CALIB_META['charuco_squares_x']}x{CALIB_META['charuco_squares_y']}, "
          f"checker={CALIB_META['checker_size_m']*1000:.1f}mm, "
          f"marker={CALIB_META['marker_size_m']*1000:.1f}mm, dict={CALIB_META['dictionary']}")

    try:
        pipeline, align, CAMERA_MATRIX, DIST_COEFFS = init_realsense()
    except Exception as exc:
        print(f"相机初始化失败: {exc}")
        return

    print("\n初始化机械臂...")
    robot = Panthera()

    print("\n" + "=" * 60)
    print("操作说明：")
    print("  1. 固定 ChArUco 标定板，不要移动")
    print("  2. 手动把机械臂拖到一个能稳定看到板的位置")
    print("  3. 按空格开始/停止连续跟踪")
    print("  4. 默认跟踪板中心前方 10cm 安全位置")
    print("  5. 当前为固定姿态的 IK 位置跟踪")
    print("  6. 按 R 回到安全位置")
    print("  7. 按 ESC 退出")
    print("=" * 60)
    print("\n提示：第一次测试请留足空间，手放在急停附近。")

    window_name = "ChArUco Tracking"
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

            success, t_camera_board, annotated_image, info = detect_charuco_board(
                color_image, CAMERA_MATRIX, DIST_COEFFS, CHARUCO_BOARD
            )

            current_fk = robot.forward_kinematics()
            current_rotation = current_fk["rotation"]
            current_position = np.array(current_fk["position"], dtype=np.float64)

            board_center_base = None
            board_normal_base = None
            active_target_position = None
            vision_fresh = False

            if success:
                t_base_tcp = np.eye(4)
                t_base_tcp[:3, :3] = current_rotation
                t_base_tcp[:3, 3] = current_position
                t_base_board = t_base_tcp @ T_TCP_CAMERA @ t_camera_board
                raw_board_center_base, raw_board_normal_base = extract_board_measurement(
                    t_base_board,
                    current_position,
                )
                board_center_base, board_normal_base = smooth_board_measurement(
                    raw_board_center_base,
                    raw_board_normal_base,
                )
                target_position, board_normal_base = build_safe_target_from_board(
                    board_center_base,
                    board_normal_base,
                    current_position,
                )

                now = time.time()
                if should_accept_target_update(
                    filtered_target_position,
                    filtered_target_normal,
                    target_position,
                    board_normal_base,
                ):
                    filtered_target_position = target_position.copy()
                    filtered_target_normal = board_normal_base.copy()
                elif filtered_target_position is None:
                    filtered_target_position = target_position.copy()
                    filtered_target_normal = board_normal_base.copy()
                last_valid_target_time = now
                vision_fresh = True
                active_target_position = filtered_target_position.copy()

                board_mm = board_center_base * 1000.0
                target_mm = filtered_target_position * 1000.0
                current_mm = current_position * 1000.0
                cv2.putText(annotated_image, f"Center x={board_mm[0]:.1f} y={board_mm[1]:.1f} z={board_mm[2]:.1f}mm", (10, 95),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 0), 2, cv2.LINE_AA)
                cv2.putText(annotated_image, f"Target x={target_mm[0]:.1f} y={target_mm[1]:.1f} z={target_mm[2]:.1f}mm", (10, 120),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 0), 2, cv2.LINE_AA)
                cv2.putText(annotated_image, f"TCP x={current_mm[0]:.1f} y={current_mm[1]:.1f} z={current_mm[2]:.1f}mm", (10, 145),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 0), 2, cv2.LINE_AA)
                if board_normal_base is not None:
                    normal_text = f"Normal [{board_normal_base[0]:.2f}, {board_normal_base[1]:.2f}, {board_normal_base[2]:.2f}]"
                    cv2.putText(annotated_image, normal_text, (10, 170),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.50, (0, 220, 255), 2, cv2.LINE_AA)

                checker_size = CALIB_META["checker_size_m"]
                center_x = (CALIB_META["charuco_squares_x"] - 1) * checker_size * 0.5
                center_y = (CALIB_META["charuco_squares_y"] - 1) * checker_size * 0.5
                board_center_h = np.array([center_x, center_y, 0.0, 1.0], dtype=np.float64)
                board_center_camera = (t_camera_board @ board_center_h)[:3]
                board_center_pixel = project_camera_point_to_image(
                    board_center_camera,
                    CAMERA_MATRIX,
                    DIST_COEFFS,
                )
                target_pixel = project_base_point_to_image(
                    filtered_target_position,
                    t_base_tcp,
                    CAMERA_MATRIX,
                    DIST_COEFFS,
                )

                draw_cross(annotated_image, board_center_pixel, (0, 255, 0), "BOARD_CENTER")
                draw_cross(annotated_image, target_pixel, (255, 255, 0), "POS_TARGET")
                board_center_pixel = to_cv_point(board_center_pixel)
                target_pixel = to_cv_point(target_pixel)
                if board_center_pixel is not None and target_pixel is not None:
                    cv2.line(annotated_image, board_center_pixel, target_pixel, (0, 200, 255), 2)
                cv2.putText(annotated_image, "IK position tracking", (10, 230),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2, cv2.LINE_AA)
                cv2.putText(annotated_image, "Target: board center + normal * 10cm", (10, 255),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 0), 2, cv2.LINE_AA)

            if tracking_enabled and filtered_target_position is not None:
                target_age = time.time() - last_valid_target_time
                if target_age <= HOLD_TARGET_TIMEOUT:
                    active_target_position = filtered_target_position.copy()

            status_text = "Tracking: ON" if tracking_enabled else "Tracking: OFF"
            status_color = (0, 255, 0) if tracking_enabled else (0, 0, 255)
            cv2.putText(annotated_image, status_text, (10, 175),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, status_color, 2, cv2.LINE_AA)
            cv2.putText(annotated_image, "SPACE: toggle   R: safe", (10, 205),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2, cv2.LINE_AA)
            cv2.imshow(window_name, annotated_image)
            cv2.waitKey(1)

            if safe_requested:
                move_to_safe_position(robot)
                safe_requested = False
                time.sleep(0.2)

            if tracking_enabled and active_target_position is not None:
                if tracking_orientation is None:
                    tracking_orientation = np.asarray(current_rotation, dtype=np.float64).copy()
                if commanded_joint_target is None:
                    commanded_joint_target = list(joint_pos)

                position_error = active_target_position - current_position
                position_error_norm = np.linalg.norm(position_error)
                if smoothed_ik_target_position is None:
                    smoothed_ik_target_position = active_target_position.copy()
                else:
                    target_delta = np.linalg.norm(active_target_position - smoothed_ik_target_position)
                    target_alpha = np.clip(
                        IK_TARGET_ALPHA + target_delta / 0.020 * 0.45,
                        IK_TARGET_ALPHA,
                        0.85,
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
                try:
                    if need_ik:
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
                            commanded_joint_target = np.asarray(joint_solution, dtype=np.float64).tolist()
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
                    target_step_mm = 0.0 if last_ik_target_position is None else np.linalg.norm(
                        smoothed_ik_target_position - last_ik_target_position
                    ) * 1000.0
                    settle_text = update_settling_timer(active_target_position, position_error_norm)
                    print_runtime_status(
                        f"{mode_text} | err={err_mm:5.1f}mm | "
                        f"ik={ik_state} | step={target_step_mm:4.1f}mm | {settle_text}",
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
                print_runtime_status("等待稳定目标，保持当前 IK 目标")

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
            pipeline.stop()
        print("程序退出")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"\n错误: {exc}")
        import traceback
        traceback.print_exc()
