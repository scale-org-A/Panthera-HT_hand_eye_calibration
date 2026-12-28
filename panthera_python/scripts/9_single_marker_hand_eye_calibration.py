#!/usr/bin/env python3
"""
Eye-in-Hand 手眼标定程序（单 ArUco Marker + RealSense D405）

功能：
    1. 手动拖动机械臂到不同姿态
    2. 在每个姿态下按空格键采集数据（机械臂位姿 + 相机观测）
    3. 使用单 ArUco Marker 估计 camera -> marker 位姿
    4. 使用 OpenCV Hand-Eye 标定求解 TCP -> Camera 变换矩阵
    5. 保存标定结果

标定板参数（默认 DICT_5X5_100，单 marker）：
    - Marker ID: 0（在标定板上画一个就行）
    - Marker Size: 30 mm（根据你的实际标定板改 MARKER_LENGTH）
"""

import json
import os
import time

import cv2
import numpy as np
import pyrealsense2 as rs
from Panthera_lib import Panthera
from pynput import keyboard


# 全局变量
robot_poses = []  # 机械臂末端位姿列表 (base -> TCP)
camera_poses = []  # 相机观测到的标定板位姿列表 (camera -> marker)
current_mode = "wait"  # wait / collect / calibrate / done
running = True
pipeline = None
align = None
CAMERA_MATRIX = None
DIST_COEFFS = None

# 单 Marker 参数（和 19_aruco_marker_tracking.py 一致）
MARKER_LENGTH = 0.102      # marker 黑色方块边长（米），你的板 102mm
MARKER_DICT_NAME = "DICT_7X7_100"
MARKER_DICT = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_7X7_100)
MARKER_TARGET_ID = 59       # 标定板上的 marker ID
SAVE_FILE = "hand_eye_calibration_charuco.json"


def init_realsense():
    """初始化 RealSense D405 相机"""
    print("初始化 RealSense D405 相机...")
    global pipeline, align, CAMERA_MATRIX, DIST_COEFFS

    pipeline = rs.pipeline()
    config = rs.config()
    config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
    config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)

    profile = pipeline.start(config)
    color_stream = profile.get_stream(rs.stream.color)
    intrinsics = color_stream.as_video_stream_profile().get_intrinsics()

    CAMERA_MATRIX = np.array([
        [intrinsics.fx, 0, intrinsics.ppx],
        [0, intrinsics.fy, intrinsics.ppy],
        [0, 0, 1],
    ], dtype=np.float32)

    DIST_COEFFS = np.array(intrinsics.coeffs, dtype=np.float32)
    align = rs.align(rs.stream.color)

    print("✓ 相机初始化成功")
    print(f"  分辨率: {intrinsics.width}x{intrinsics.height}")
    print(f"  焦距: fx={intrinsics.fx:.2f}, fy={intrinsics.fy:.2f}")
    print(f"  主点: cx={intrinsics.ppx:.2f}, cy={intrinsics.ppy:.2f}")

    print("预热相机...")
    for _ in range(30):
        pipeline.wait_for_frames()

    return pipeline, align, CAMERA_MATRIX, DIST_COEFFS


def get_realsense_frame(pipeline, align):
    """获取 RealSense 彩色图像"""
    frames = pipeline.wait_for_frames()
    aligned_frames = align.process(frames)
    color_frame = aligned_frames.get_color_frame()
    if not color_frame:
        return None
    return np.asanyarray(color_frame.get_data())


def detect_single_marker(image):
    """
    检测单 ArUco Marker 并估计位姿。

    返回：
        success: 是否检测成功
        rvec: 旋转向量
        tvec: 平移向量
        annotated_image: 标注图像
    """
    annotated_image = image.copy()

    corners, ids, _ = cv2.aruco.detectMarkers(image, MARKER_DICT)
    num_markers = 0 if ids is None else len(ids)

    if ids is None or MARKER_TARGET_ID not in ids:
        cv2.putText(annotated_image, "No target marker detected", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2, cv2.LINE_AA)
        cv2.putText(annotated_image, f"Markers: {num_markers}", (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 200, 255), 2, cv2.LINE_AA)
        return False, None, None, annotated_image

    # 找到目标 marker
    target_idx = None
    for i, marker_id in enumerate(ids.flatten()):
        if marker_id == MARKER_TARGET_ID:
            target_idx = i
            break

    if target_idx is None:
        return False, None, None, annotated_image

    # 绘制所有检测到的 marker
    cv2.aruco.drawDetectedMarkers(annotated_image, corners, ids)

    # 估计单 marker 位姿
    rvec, tvec, _ = cv2.aruco.estimatePoseSingleMarkers(
        corners[target_idx], MARKER_LENGTH, CAMERA_MATRIX, DIST_COEFFS
    )

    if rvec is None:
        cv2.putText(annotated_image, "Pose estimation failed", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2, cv2.LINE_AA)
        return False, None, None, annotated_image

    rvec = rvec[0]  # 去掉最外层维度
    tvec = tvec[0]

    cv2.drawFrameAxes(annotated_image, CAMERA_MATRIX, DIST_COEFFS, rvec, tvec, MARKER_LENGTH * 0.8)

    distance = np.linalg.norm(tvec)
    cv2.putText(annotated_image, f"Marker ID: {MARKER_TARGET_ID}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2, cv2.LINE_AA)
    cv2.putText(annotated_image, f"Markers detected: {num_markers}", (10, 60),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2, cv2.LINE_AA)
    cv2.putText(annotated_image, f"Distance: {distance*1000:.1f}mm", (10, 90),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2, cv2.LINE_AA)

    return True, rvec, tvec, annotated_image


def rvec_tvec_to_matrix(rvec, tvec):
    """旋转向量 + 平移向量 → 4x4"""
    rotation, _ = cv2.Rodrigues(rvec)
    transform = np.eye(4)
    transform[:3, :3] = rotation
    transform[:3, 3] = tvec.flatten()
    return transform


def rotation_matrix_to_euler(rotation):
    """旋转矩阵 → ZYX 欧拉角"""
    sy = np.sqrt(rotation[0, 0] ** 2 + rotation[1, 0] ** 2)
    singular = sy < 1e-6
    if not singular:
        roll = np.arctan2(rotation[2, 1], rotation[2, 2])
        pitch = np.arctan2(-rotation[2, 0], sy)
        yaw = np.arctan2(rotation[1, 0], rotation[0, 0])
    else:
        roll = np.arctan2(-rotation[1, 2], rotation[1, 1])
        pitch = np.arctan2(-rotation[2, 0], sy)
        yaw = 0.0
    return roll, pitch, yaw


def get_robot_tcp_pose(robot):
    """获取机械臂末端位姿（base -> TCP）"""
    fk = robot.forward_kinematics()
    transform = np.eye(4)
    transform[:3, :3] = fk["rotation"]
    transform[:3, 3] = fk["position"]
    return transform


def collect_calibration_data(robot, image):
    """采集一组手眼标定数据"""
    print("  - 检测 ArUco Marker...")
    success, rvec, tvec, annotated_image = detect_single_marker(image)

    if not success:
        print("  ✗ 未检测到 Marker，请调整机械臂姿态")
        return False, annotated_image

    print("  ✓ Marker 检测成功")
    print("  - 读取机械臂位姿...")

    base_to_tcp = get_robot_tcp_pose(robot)
    camera_to_marker = rvec_tvec_to_matrix(rvec, tvec)

    robot_poses.append(base_to_tcp)
    camera_poses.append(camera_to_marker)

    print(f"  ✓ 第 {len(robot_poses)} 组数据已保存")
    print(f"    机械臂位置: [{base_to_tcp[0,3]:.3f}, {base_to_tcp[1,3]:.3f}, {base_to_tcp[2,3]:.3f}]")
    print(f"    Marker 距离: {np.linalg.norm(tvec)*1000:.1f} mm")

    return True, annotated_image


def perform_hand_eye_calibration():
    """执行 Hand-Eye 标定"""
    if len(robot_poses) < 3:
        print("数据不足，至少需要 3 组数据")
        return False, None

    print(f"\n开始标定，共 {len(robot_poses)} 组数据...")

    rot_gripper = [p[:3, :3] for p in robot_poses]
    trans_gripper = [p[:3, 3] for p in robot_poses]
    rot_target = [p[:3, :3] for p in camera_poses]
    trans_target = [p[:3, 3] for p in camera_poses]

    try:
        rot_tcp_to_camera, trans_tcp_to_camera = cv2.calibrateHandEye(
            rot_gripper, trans_gripper, rot_target, trans_target,
            method=cv2.CALIB_HAND_EYE_TSAI,
        )

        tcp_to_camera = np.eye(4)
        tcp_to_camera[:3, :3] = rot_tcp_to_camera
        tcp_to_camera[:3, 3] = trans_tcp_to_camera.flatten()

        print("\n✓ 标定成功")
        print("\nTCP 到相机的变换矩阵 (T_tcp_camera):")
        print(tcp_to_camera)

        roll, pitch, yaw = rotation_matrix_to_euler(rot_tcp_to_camera)
        print(f"\n位置 (m): [{trans_tcp_to_camera[0,0]:.4f}, {trans_tcp_to_camera[1,0]:.4f}, {trans_tcp_to_camera[2,0]:.4f}]")
        print(f"姿态 (度): [roll={np.rad2deg(roll):.2f}, pitch={np.rad2deg(pitch):.2f}, yaw={np.rad2deg(yaw):.2f}]")

        return True, tcp_to_camera
    except Exception as exc:
        print(f"\n✗ 标定失败: {exc}")
        return False, None


def save_calibration_result(tcp_to_camera, file_path):
    """保存标定结果"""
    result = {
        "T_tcp_camera": tcp_to_camera.tolist(),
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "num_samples": len(robot_poses),
        "board_type": "single_aruco_marker",
        "marker_length_m": MARKER_LENGTH,
        "marker_id": MARKER_TARGET_ID,
        "dictionary": MARKER_DICT_NAME,
    }
    output_path = os.path.join(os.path.dirname(__file__), file_path)
    with open(output_path, "w") as f:
        json.dump(result, f, indent=2)
    print(f"\n标定结果已保存到: {output_path}")


def on_press(key):
    global current_mode, running
    if key == keyboard.Key.space:
        current_mode = "collect"
        print("\n[空格] 准备采集数据...")
    elif key == keyboard.Key.esc:
        running = False
        return False
    elif hasattr(key, "char") and key.char:
        if key.char in ("c", "C"):
            current_mode = "calibrate"
            print("\n[C] 开始标定...")
        elif key.char in ("r", "R"):
            robot_poses.clear()
            camera_poses.clear()
            print("\n[R] 数据已重置")
        elif key.char in ("s", "S"):
            current_mode = "save"
            print("\n[S] 准备保存...")


def print_help():
    print("\n" + "=" * 60)
    print("单 ArUco Marker 手眼标定")
    print("=" * 60)
    print(f"Marker ID: {MARKER_TARGET_ID}, 黑色方块边长: {MARKER_LENGTH*1000:.0f}mm, 字典: {MARKER_DICT_NAME}")
    print(f"（和 19_aruco_marker_tracking.py 参数一致）")
    print(f"标定板放在固定位置不动，拖机械臂到不同姿态采集数据")
    print(f"\n操作说明:")
    print(f"  [空格] - 采集当前帧数据（机械臂位姿 + 相机观测）")
    print(f"  [C]    - 开始标定计算")
    print(f"  [S]    - 保存标定结果")
    print(f"  [R]    - 清除已采集的数据")
    print(f"  [ESC]  - 退出")
    print(f"\n建议采集 10-15 组不同姿态的数据")
    print(f"姿态差异要大：正对、倾斜、左右偏、30-50cm 距离变化")
    print("=" * 60 + "\n")


def main():
    global current_mode

    # 初始化
    robot = Panthera()
    print(f"关节数量: {robot.motor_count}")

    init_realsense()

    print_help()

    # 键盘监听
    listener = keyboard.Listener(on_press=on_press)
    listener.start()

    try:
        while running:
            color_image = get_realsense_frame(pipeline, align)
            if color_image is None:
                continue

            # 纯重力补偿（kp=kd=0，臂可以自由拖动）
            q = robot.get_current_pos()
            grav = robot.get_Gravity(q)
            tau_limit = np.array([15.0, 30.0, 30.0, 15.0, 5.0, 5.0])
            grav = np.clip(grav, -tau_limit, tau_limit)
            zero = [0.0] * robot.motor_count
            robot.pos_vel_tqe_kp_kd(zero, zero, grav.tolist(), zero, zero)
            robot.motor_send_cmd()

            if current_mode == "collect":
                _, annotated = collect_calibration_data(robot, color_image)
                current_mode = "wait"
            else:
                success, _, _, annotated = detect_single_marker(color_image)

            cv2.putText(annotated, f"Samples: {len(robot_poses)}  Mode: {current_mode}", (10, 460),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
            cv2.imshow("Hand-Eye Calibration", annotated)
            cv2.waitKey(10)

            if current_mode == "calibrate":
                ok, tcp_to_camera = perform_hand_eye_calibration()
                current_mode = "done" if ok else "wait"

            if current_mode == "save":
                ok, tcp_to_camera = perform_hand_eye_calibration()
                if ok:
                    save_calibration_result(tcp_to_camera, SAVE_FILE)
                current_mode = "done"

    except KeyboardInterrupt:
        print("\n中断")
    finally:
        listener.stop()
        pipeline.stop()
        cv2.destroyAllWindows()
        robot.set_stop()
        print("程序退出")


if __name__ == "__main__":
    main()
