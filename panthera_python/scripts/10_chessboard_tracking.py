#!/usr/bin/env python3
"""
视觉伺服程序 - 棋盘格跟踪

功能：
    1. 使用 RealSense D405 相机检测棋盘格
    2. 控制机械臂末端保持在棋盘格上方 20mm
    3. 实时跟踪棋盘格位置
    4. 显示相机画面和检测结果

键盘控制：
    SPACE: 启动/停止自动跟踪
    R: 重置到初始位置
    ESC: 退出程序

注意事项：
    - 棋盘格：8x8，方格尺寸 20mm
    - 最佳工作距离：10-40cm
    - 确保棋盘格在相机视野内
"""

import time
import numpy as np
import cv2
import json
import os
import pyrealsense2 as rs
from pynput import keyboard
from Panthera_lib import Panthera

# 全局变量
running = True
tracking_enabled = False  # 是否启用自动跟踪
pipeline = None
align = None

# 棋盘格参数
CHESSBOARD_SIZE = (7, 7)  # 内角点数量
SQUARE_SIZE = 0.020  # 方格尺寸（米）
TARGET_DISTANCE = 0.020  # 目标距离（米）20mm

# 相机参数
CAMERA_MATRIX = None
DIST_COEFFS = None


def init_realsense():
    """初始化 RealSense D405 相机"""
    print("初始化 RealSense D405 相机...")

    pipeline = rs.pipeline()
    config = rs.config()

    # 配置流
    config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
    config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)

    # 启动 pipeline
    profile = pipeline.start(config)

    # 获取相机内参
    color_stream = profile.get_stream(rs.stream.color)
    intrinsics = color_stream.as_video_stream_profile().get_intrinsics()

    camera_matrix = np.array([
        [intrinsics.fx, 0, intrinsics.ppx],
        [0, intrinsics.fy, intrinsics.ppy],
        [0, 0, 1]
    ], dtype=np.float32)

    dist_coeffs = np.array(intrinsics.coeffs, dtype=np.float32)

    # 创建对齐对象
    align = rs.align(rs.stream.color)

    print(f"✓ 相机初始化成功")
    print(f"  分辨率: {intrinsics.width}x{intrinsics.height}")

    # 预热相机
    for _ in range(30):
        pipeline.wait_for_frames()

    return pipeline, align, camera_matrix, dist_coeffs


def get_realsense_frame(pipeline, align):
    """获取 RealSense 相机图像"""
    frames = pipeline.wait_for_frames()
    aligned_frames = align.process(frames)

    color_frame = aligned_frames.get_color_frame()
    depth_frame = aligned_frames.get_depth_frame()

    if not color_frame or not depth_frame:
        return None, None

    color_image = np.asanyarray(color_frame.get_data())
    depth_image = np.asanyarray(depth_frame.get_data())

    return color_image, depth_image


def detect_chessboard(image, camera_matrix, dist_coeffs):
    """
    检测棋盘格并估计位姿

    返回：
        success: 是否检测成功
        T_camera_board: 相机到棋盘格的变换矩阵
        annotated_image: 标注后的图像
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    annotated_image = image.copy()

    # 查找棋盘格角点
    flags = cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_NORMALIZE_IMAGE
    ret, corners = cv2.findChessboardCorners(gray, CHESSBOARD_SIZE, flags)

    if ret:
        # 亚像素精度优化
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
        corners_refined = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)

        # 绘制角点
        cv2.drawChessboardCorners(annotated_image, CHESSBOARD_SIZE, corners_refined, ret)

        # 构建3D点
        objp = np.zeros((CHESSBOARD_SIZE[0] * CHESSBOARD_SIZE[1], 3), np.float32)
        objp[:, :2] = np.mgrid[0:CHESSBOARD_SIZE[0], 0:CHESSBOARD_SIZE[1]].T.reshape(-1, 2)
        objp *= SQUARE_SIZE

        # 估计位姿
        success, rvec, tvec = cv2.solvePnP(objp, corners_refined, camera_matrix, dist_coeffs)

        if success:
            # 绘制坐标轴
            axis_length = SQUARE_SIZE * 3
            cv2.drawFrameAxes(annotated_image, camera_matrix, dist_coeffs, rvec, tvec, axis_length)

            # 转换为变换矩阵
            R, _ = cv2.Rodrigues(rvec)
            T_camera_board = np.eye(4)
            T_camera_board[:3, :3] = R
            T_camera_board[:3, 3] = tvec.flatten()

            # 显示距离信息
            distance = np.linalg.norm(tvec)
            text = f"Distance: {distance*1000:.1f}mm"
            cv2.putText(annotated_image, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                        1, (0, 255, 0), 2, cv2.LINE_AA)

            # 标记原点
            origin_corner = tuple(corners_refined[0].ravel().astype(int))
            cv2.circle(annotated_image, origin_corner, 8, (0, 0, 255), -1)

            return True, T_camera_board, annotated_image
        else:
            cv2.putText(annotated_image, "Pose estimation failed", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2, cv2.LINE_AA)
            return False, None, annotated_image
    else:
        cv2.putText(annotated_image, "No chessboard detected", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2, cv2.LINE_AA)
        return False, None, annotated_image


def calculate_target_pose(T_base_camera, T_camera_board):
    """
    计算目标末端位姿（棋盘格上方 20mm）

    参数：
        T_base_camera: base 到 camera 的变换矩阵
        T_camera_board: camera 到 board 的变换矩阵

    返回：
        target_position: 目标位置
        target_rotation: 目标姿态
    """
    # 计算棋盘格在 base 坐标系中的位姿
    T_base_board = T_base_camera @ T_camera_board

    # 应用坐标系修正：棋盘格坐标系相对末端坐标系绕 y 轴旋转 90°
    # 旋转矩阵 R_y(90°)
    R_correction = np.array([
        [0, 0, 1],
        [0, 1, 0],
        [-1, 0, 0]
    ], dtype=np.float64)

    T_correction = np.eye(4)
    T_correction[:3, :3] = R_correction

    # 应用修正变换
    T_base_board_corrected = T_base_board @ T_correction

    # 目标位置：棋盘格上方 20mm（沿修正后棋盘格 Z 轴）
    offset = np.array([0, 0, -TARGET_DISTANCE, 1])  # 齐次坐标
    target_pos_homogeneous = T_base_board_corrected @ offset

    target_position = target_pos_homogeneous[:3]
    target_rotation = T_base_board_corrected[:3, :3]

    return target_position, target_rotation


def load_hand_eye_calibration(file_path="hand_eye_calibration.json"):
    """
    加载 hand-eye 标定结果

    参数：
        file_path: 标定结果文件路径

    返回：
        T_tcp_camera: TCP 到相机的变换矩阵
    """
    if not os.path.exists(file_path):
        print(f"警告：未找到标定文件 {file_path}")
        print("使用默认的相机到末端变换（可能不准确）")
        T_tcp_camera = np.eye(4)
        T_tcp_camera[:3, 3] = [-0.03, 0.0, 0.0]  # 示例：相机在末端前方 50mm
        return T_tcp_camera

    try:
        with open(file_path, 'r') as f:
            data = json.load(f)

        T_tcp_camera = np.array(data['T_tcp_camera'])
        print(f"✓ 成功加载标定结果: {file_path}")
        print(f"  采样数量: {data.get('num_samples', 'N/A')}")
        print(f"  标定时间: {data.get('timestamp', 'N/A')}")

        return T_tcp_camera

    except Exception as e:
        print(f"加载标定文件失败: {e}")
        print("使用默认的相机到末端变换")
        T_tcp_camera = np.eye(4)
        T_tcp_camera[:3, 3] = [0.05, 0.0, 0.0]
        return T_tcp_camera


def move_to_safe_position(robot):
    """移动到安全位置"""
    print("\n正在移动到安全位置...")
    safe_joint_pos = [0.0, 0.5, 0.6, 0.0, 0.0, 0.0]

    robot.send_get_motor_state_cmd()
    robot.motor_send_cmd()
    time.sleep(0.3)

    success = robot.Joint_Pos_Vel(safe_joint_pos, [0.5]*robot.motor_count, iswait=True)

    if success:
        print("✓ 已到达安全位置")
    else:
        print("✗ 移动到安全位置失败")
        return False

    time.sleep(0.5)
    return True


def on_press(key):
    """键盘按下事件处理"""
    global running, tracking_enabled

    if key == keyboard.Key.space:
        tracking_enabled = not tracking_enabled
        if tracking_enabled:
            print("\n[空格键] 启动自动跟踪")
        else:
            print("\n[空格键] 停止自动跟踪")
    elif key == keyboard.Key.esc:
        print("\n[ESC键] 准备退出...")
        running = False
        return False

    try:
        if hasattr(key, 'char') and key.char:
            if key.char == 'r' or key.char == 'R':
                print("\n[R键] 重置到安全位置")
                # 这里可以添加重置逻辑
    except AttributeError:
        pass


def main():
    global CAMERA_MATRIX, DIST_COEFFS, pipeline, align, running, tracking_enabled

    print("="*60)
    print("视觉伺服程序 - 棋盘格跟踪")
    print("="*60)

    # 初始化相机
    try:
        pipeline, align, CAMERA_MATRIX, DIST_COEFFS = init_realsense()
    except Exception as e:
        print(f"相机初始化失败: {e}")
        return

    # 初始化机械臂
    print("\n初始化机械臂...")
    robot = Panthera()

    # 移动到安全位置
    if not move_to_safe_position(robot):
        print("初始化失败，退出程序")
        return

    # 获取当前位姿
    current_fk = robot.forward_kinematics()
    current_pos = current_fk['position']

    print(f"\n初始位置: [{current_pos[0]:.3f}, {current_pos[1]:.3f}, {current_pos[2]:.3f}] m")
    print("\n" + "="*60)
    print("操作说明：")
    print("  空格键: 启动/停止自动跟踪")
    print("  R 键: 重置到安全位置")
    print("  ESC 键: 退出程序")
    print("="*60)
    print("\n目标：保持末端在棋盘格上方 20mm")
    print("请将棋盘格放置在相机视野内\n")

    # 启动键盘监听
    listener = keyboard.Listener(on_press=on_press)
    listener.start()

    # 创建显示窗口
    cv2.namedWindow('Chessboard Tracking', cv2.WINDOW_NORMAL)
    cv2.resizeWindow('Chessboard Tracking', 640, 480)

    # 控制参数
    kp = [30.0, 40.0, 55.0, 15.0, 7.0, 5.0]
    kd = [3.0, 4.0, 5.5, 1.5, 0.7, 0.5]

    # 加载 hand-eye 标定结果
    T_tcp_camera = load_hand_eye_calibration("hand_eye_calibration.json")
    print()

    try:
        while running:
            # 获取相机图像
            color_image, depth_image = get_realsense_frame(pipeline, align)

            if color_image is None:
                time.sleep(0.1)
                continue

            # 检测棋盘格
            success, T_camera_board, annotated_image = detect_chessboard(
                color_image, CAMERA_MATRIX, DIST_COEFFS
            )

            # 显示跟踪状态
            status_text = "Tracking: ON" if tracking_enabled else "Tracking: OFF"
            color = (0, 255, 0) if tracking_enabled else (0, 0, 255)
            cv2.putText(annotated_image, status_text, (10, 60), cv2.FONT_HERSHEY_SIMPLEX,
                        1, color, 2, cv2.LINE_AA)

            # 显示图像
            cv2.imshow('Chessboard Tracking', annotated_image)
            cv2.waitKey(1)

            if tracking_enabled and success:
                # 获取当前末端位姿
                current_fk = robot.forward_kinematics()
                T_base_tcp = np.eye(4)
                T_base_tcp[:3, :3] = current_fk['rotation']
                T_base_tcp[:3, 3] = current_fk['position']

                # 计算相机在 base 坐标系中的位姿
                T_base_camera = T_base_tcp @ T_tcp_camera

                # 计算目标位姿
                target_position, target_rotation = calculate_target_pose(
                    T_base_camera, T_camera_board
                )

                # 计算逆运动学
                q = robot.get_current_pos()
                joint_pos = robot.inverse_kinematics(
                    target_position.tolist(),
                    target_rotation,
                    q,
                    multi_init=False
                )

                if joint_pos is not None:
                    # 发送控制命令
                    gra = robot.get_Gravity()
                    robot.pos_vel_tqe_kp_kd(
                        joint_pos,
                        [0.0] * robot.motor_count,
                        gra,
                        kp,
                        kd
                    )

                    # 打印当前位置
                    current_pos = current_fk['position']
                    print(f"\r目标: [{target_position[0]:.3f}, {target_position[1]:.3f}, {target_position[2]:.3f}] | "
                          f"当前: [{current_pos[0]:.3f}, {current_pos[1]:.3f}, {current_pos[2]:.3f}]", end='')
                else:
                    print("\r逆运动学无解", end='')
            elif tracking_enabled and not success:
                # 未检测到棋盘格，保持当前位置
                q = robot.get_current_pos()
                gra = robot.get_Gravity()
                robot.pos_vel_tqe_kp_kd(
                    q,
                    [0.0] * robot.motor_count,
                    gra,
                    [0.0] * robot.motor_count,
                    [0.5, 0.8, 0.8, 0.5, 0.3, 0.3]
                )

            time.sleep(0.01)

    except KeyboardInterrupt:
        print("\n\n程序被中断")
    finally:
        listener.stop()
        cv2.destroyAllWindows()
        if pipeline:
            pipeline.stop()

        # 返回零位
        print("\n返回零位...")
        zero_pos = [0.0] * robot.motor_count
        robot.Joint_Pos_Vel(zero_pos, [0.5]*robot.motor_count, iswait=True)
        print("程序退出")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"\n错误: {e}")
        import traceback
        traceback.print_exc()
