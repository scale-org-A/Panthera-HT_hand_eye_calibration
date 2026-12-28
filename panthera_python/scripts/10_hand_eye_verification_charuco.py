#!/usr/bin/env python3
"""
Hand-Eye 标定验证脚本（单 ArUco Marker + RealSense D405）

用途：
    1. 读取 hand_eye_calibration_charuco.json
    2. 持续检测固定不动的单 ArUco 标记
    3. 计算 T_base_marker = T_base_tcp @ T_tcp_camera @ T_camera_marker
    4. 通过多次采样统计 marker 在 base 坐标系中的位置和姿态波动

操作：
    空格 / S: 采集一组验证样本
    C: 统计并保存验证结果
    R: 清空样本
    ESC: 退出
"""

import json
import os
import time

import cv2
import numpy as np
import pyrealsense2 as rs
from Panthera_lib import Panthera
from pynput import keyboard


running = True
current_mode = "wait"
pipeline = None
align = None
CAMERA_MATRIX = None
DIST_COEFFS = None
T_TCP_CAMERA = None
base_marker_samples = []

CALIB_FILE = os.path.join(os.path.dirname(__file__), "hand_eye_calibration_charuco.json")
REPORT_FILE = os.path.join(os.path.dirname(__file__), "hand_eye_verification_charuco.json")

# 单 Marker 参数（和标定时一致）
MARKER_LENGTH = 0.102
MARKER_DICT = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_7X7_100)
MARKER_TARGET_ID = 59


def init_realsense():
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

    print(f"✓ 相机初始化成功  fx={intrinsics.fx:.1f} fy={intrinsics.fy:.1f}")
    for _ in range(30):
        pipeline.wait_for_frames()
    return pipeline, align, CAMERA_MATRIX, DIST_COEFFS


def get_realsense_frame(pipeline, align):
    frames = pipeline.wait_for_frames()
    aligned_frames = align.process(frames)
    color_frame = aligned_frames.get_color_frame()
    if not color_frame:
        return None, None
    return np.asanyarray(color_frame.get_data()), None


def load_calibration(calib_file):
    if not os.path.exists(calib_file):
        raise FileNotFoundError(f"标定文件不存在: {calib_file}")
    with open(calib_file) as f:
        data = json.load(f)
    tcp_camera = np.array(data["T_tcp_camera"], dtype=np.float64)
    print(f"✓ 已加载标定结果: {calib_file}")
    print(f"  标定样本数: {data.get('num_samples', 'N/A')}")
    print(f"  标定类型: {data.get('board_type', 'charuco')}")
    return tcp_camera, data


def detect_marker(image):
    annotated = image.copy()
    corners, ids, _ = cv2.aruco.detectMarkers(image, MARKER_DICT)

    if ids is None or MARKER_TARGET_ID not in ids:
        cv2.putText(annotated, "No target marker", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2, cv2.LINE_AA)
        return False, None, annotated

    target_idx = None
    for i, mid in enumerate(ids.flatten()):
        if mid == MARKER_TARGET_ID:
            target_idx = i
            break
    if target_idx is None:
        return False, None, annotated

    cv2.aruco.drawDetectedMarkers(annotated, corners, ids)
    rvec, tvec, _ = cv2.aruco.estimatePoseSingleMarkers(corners[target_idx], MARKER_LENGTH, CAMERA_MATRIX, DIST_COEFFS)
    if rvec is None:
        return False, None, annotated

    rvec, tvec = rvec[0], tvec[0]
    cv2.drawFrameAxes(annotated, CAMERA_MATRIX, DIST_COEFFS, rvec, tvec, MARKER_LENGTH * 0.8)

    rot, _ = cv2.Rodrigues(rvec)
    T = np.eye(4)
    T[:3, :3] = rot
    T[:3, 3] = tvec.flatten()
    cv2.putText(annotated, f"Marker ID:{MARKER_TARGET_ID} dist:{np.linalg.norm(tvec)*1000:.0f}mm",
                (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2, cv2.LINE_AA)
    return True, T, annotated


def get_robot_tcp_pose(robot):
    fk = robot.forward_kinematics()
    T = np.eye(4)
    T[:3, :3] = fk["rotation"]
    T[:3, 3] = fk["position"]
    return T


def rotation_error_deg(R1, R2):
    rel = R1.T @ R2
    t = np.clip((np.trace(rel) - 1.0) / 2.0, -1.0, 1.0)
    return float(np.degrees(np.arccos(t)))


def collect_sample(robot, image):
    success, T_cam_marker, annotated = detect_marker(image)
    if not success:
        print("  ✗ 未检测到目标 Marker")
        return False, annotated

    T_base_tcp = get_robot_tcp_pose(robot)
    T_base_marker = T_base_tcp @ T_TCP_CAMERA @ T_cam_marker
    base_marker_samples.append(T_base_marker)

    pos = T_base_marker[:3, 3]
    print(f"  ✓ 第 {len(base_marker_samples)} 组样本已保存")
    print(f"    base 下 marker 位置: [{pos[0]:.4f}, {pos[1]:.4f}, {pos[2]:.4f}]")
    return True, annotated


def summarize_samples():
    if len(base_marker_samples) < 2:
        print("样本不足，至少采 2 组")
        return False, None

    positions = np.array([s[:3, 3] for s in base_marker_samples])
    pos_mean = positions.mean(axis=0)
    pos_std = positions.std(axis=0)
    radial = np.linalg.norm(positions - pos_mean, axis=1)

    ref_rot = base_marker_samples[0][:3, :3]
    rot_errs = np.array([rotation_error_deg(ref_rot, s[:3, :3]) for s in base_marker_samples])

    report = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "num_samples": len(base_marker_samples),
        "calibration_file": CALIB_FILE,
        "board_type": "single_aruco_marker",
        "marker_id": MARKER_TARGET_ID,
        "marker_length_m": MARKER_LENGTH,
        "position_mean_m": pos_mean.tolist(),
        "position_std_mm": (pos_std * 1000).tolist(),
        "position_peak_to_peak_mm": ((positions.max(axis=0) - positions.min(axis=0)) * 1000).tolist(),
        "radial_error_mean_mm": float(radial.mean() * 1000),
        "radial_error_max_mm": float(radial.max() * 1000),
        "rotation_error_mean_deg": float(rot_errs.mean()),
        "rotation_error_max_deg": float(rot_errs.max()),
    }

    with open(REPORT_FILE, "w") as f:
        json.dump(report, f, indent=2)

    print("\n验证结果")
    print(f"  样本数: {report['num_samples']}")
    print(f"  位置标准差 (mm): {report['position_std_mm']}")
    print(f"  位置峰峰值 (mm): {report['position_peak_to_peak_mm']}")
    print(f"  径向误差均值 (mm): {report['radial_error_mean_mm']:.2f}")
    print(f"  径向误差最大值 (mm): {report['radial_error_max_mm']:.2f}")
    print(f"  姿态误差均值 (deg): {report['rotation_error_mean_deg']:.3f}")
    print(f"  姿态误差最大值 (deg): {report['rotation_error_max_deg']:.3f}")
    print(f"  已保存到: {REPORT_FILE}")
    return True, report


def on_press(key):
    global current_mode, running
    if key == keyboard.Key.space:
        current_mode = "collect"
    elif key == keyboard.Key.esc:
        running = False
        return False
    elif hasattr(key, "char") and key.char:
        if key.char in ("c", "C"):
            current_mode = "summarize"
        elif key.char in ("r", "R"):
            base_marker_samples.clear()
            print("\n[R] 已清空样本")
        elif key.char in ("s", "S"):
            current_mode = "collect"


def main():
    global current_mode, running

    robot = Panthera()
    print(f"关节数量: {robot.motor_count}")

    try:
        global T_TCP_CAMERA
        T_TCP_CAMERA, _ = load_calibration(CALIB_FILE)
    except Exception as e:
        print(f"加载标定结果失败: {e}")
        return

    init_realsense()

    print("\n操作: [空格/S]采样 [C]统计 [R]清空 [ESC]退出")
    print("标定板固定不动，拖机械臂到不同姿态，每个姿态按空格采样一次\n")

    listener = keyboard.Listener(on_press=on_press)
    listener.start()

    try:
        while running:
            color, _ = get_realsense_frame(pipeline, align)
            if color is None:
                continue

            # 纯重力补偿（kp=kd=0，臂可以自由拖动）
            q = robot.get_current_pos()
            g = robot.get_Gravity(q)
            tau_limit = np.array([15.0, 30.0, 30.0, 15.0, 5.0, 5.0])
            g = np.clip(g, -tau_limit, tau_limit)
            zero = [0.0] * robot.motor_count
            robot.pos_vel_tqe_kp_kd(zero, zero, g.tolist(), zero, zero)
            robot.motor_send_cmd()

            if current_mode == "collect":
                collect_sample(robot, color)
                current_mode = "wait"
            else:
                success, _, annotated = detect_marker(color)

            cv2.putText(annotated, f"Samples: {len(base_marker_samples)}", (10, 460),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
            cv2.imshow("Hand-Eye Verification", annotated)
            cv2.waitKey(10)

            if current_mode == "summarize":
                summarize_samples()
                current_mode = "done"

    except KeyboardInterrupt:
        pass
    finally:
        listener.stop()
        pipeline.stop()
        cv2.destroyAllWindows()
        robot.set_stop()


if __name__ == "__main__":
    main()
