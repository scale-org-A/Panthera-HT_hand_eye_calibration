#!/usr/bin/env python3
"""
ChArUco 静态指向验证脚本（RealSense D405 + Eye-in-Hand）

用途：
    1. 读取 hand_eye_calibration_charuco.json
    2. 检测固定不动的 ChArUco 标定板
    3. 计算板原点在 base 坐标系中的位置
    4. 按空格后，机械臂只执行一次移动到板原点上方固定高度

操作：
    SPACE / S: 检测当前板位姿并执行一次静态指向
    R: 回到安全位置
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
current_mode = "wait"  # wait / move / done
pipeline = None
align = None
CAMERA_MATRIX = None
DIST_COEFFS = None
T_TCP_CAMERA = None
CHARUCO_BOARD = None
CALIB_META = None

CALIB_FILE = os.path.join(os.path.dirname(__file__), "hand_eye_calibration_charuco.json")
MIN_CORNERS = 6
APPROACH_DISTANCE = 0.030  # 米，目标点位于板原点上方 30mm
MOVE_VEL = 0.4
MAX_TORQUE = [10.0] * 6
SAFE_JOINT_POS = [0.0, 0.5, 0.6, 0.0, 0.0, 0.0]


def init_realsense():
    """初始化 RealSense D405 相机。"""
    print("初始化 RealSense D405 相机...")

    pipeline = rs.pipeline()
    config = rs.config()
    config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
    config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)

    profile = pipeline.start(config)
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
    detector = cv2.aruco.CharucoDetector(board, charuco_params)

    charuco_corners, charuco_ids, marker_corners, marker_ids = detector.detectBoard(image)

    num_markers = 0 if marker_ids is None else len(marker_ids)
    num_corners = 0 if charuco_ids is None else len(charuco_ids)

    if marker_ids is not None and len(marker_ids) > 0:
        cv2.aruco.drawDetectedMarkers(annotated_image, marker_corners, marker_ids)

    if charuco_ids is None or len(charuco_ids) < MIN_CORNERS:
        cv2.putText(annotated_image, "No ChArUco board detected", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2, cv2.LINE_AA)
        cv2.putText(annotated_image, f"Markers: {num_markers}  Corners: {num_corners}", (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 200, 255), 2, cv2.LINE_AA)
        return False, None, annotated_image, {"num_corners": num_corners, "num_markers": num_markers}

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

    if not pose_ok:
        cv2.putText(annotated_image, "ChArUco pose estimation failed", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2, cv2.LINE_AA)
        cv2.putText(annotated_image, f"Markers: {num_markers}  Corners: {num_corners}", (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 200, 255), 2, cv2.LINE_AA)
        return False, None, annotated_image, {"num_corners": num_corners, "num_markers": num_markers}

    rotation, _ = cv2.Rodrigues(rvec)
    t_camera_board = np.eye(4)
    t_camera_board[:3, :3] = rotation
    t_camera_board[:3, 3] = tvec.flatten()

    cv2.drawFrameAxes(annotated_image, camera_matrix, dist_coeffs, rvec, tvec, CALIB_META["checker_size_m"] * 3)
    cv2.putText(annotated_image, f"Markers: {num_markers}  Corners: {num_corners}", (10, 30),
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
        [MOVE_VEL] * robot.motor_count,
        MAX_TORQUE[:robot.motor_count],
        iswait=True,
    )

    print("✓ 已到达安全位置" if success else "✗ 移动到安全位置失败")
    return success


def calculate_target_pose(t_base_board, current_rotation):
    """
    计算板原点上方的目标位姿。

    为了先验证手眼和平移链路，这里直接使用板原点，避免中心偏置方向定义不一致。
    同时保持当前末端姿态不变，以降低风险。
    """
    board_origin_base = t_base_board[:3, 3].copy()
    target_position = (t_base_board @ np.array([0.0, 0.0, -APPROACH_DISTANCE, 1.0], dtype=np.float64))[:3]
    target_rotation = current_rotation

    return target_position, target_rotation, board_origin_base


def execute_static_pointing(robot, image):
    """检测当前 ChArUco 板并执行一次静态指向。"""
    success, t_camera_board, annotated_image, info = detect_charuco_board(
        image, CAMERA_MATRIX, DIST_COEFFS, CHARUCO_BOARD
    )

    if not success:
        print("  ✗ 未检测到足够的 ChArUco 角点")
        print(f"    当前可见 markers={info['num_markers']} corners={info['num_corners']}")
        return False, annotated_image

    t_base_tcp, current_rotation, current_position = get_robot_tcp_pose(robot)
    t_base_board = t_base_tcp @ T_TCP_CAMERA @ t_camera_board
    target_position, target_rotation, board_origin_base = calculate_target_pose(t_base_board, current_rotation)

    print("  ✓ ChArUco 检测成功")
    print(f"    当前 TCP (m): [{current_position[0]:.4f}, {current_position[1]:.4f}, {current_position[2]:.4f}]")
    print(f"    板原点(base, m): [{board_origin_base[0]:.4f}, {board_origin_base[1]:.4f}, {board_origin_base[2]:.4f}]")
    print(f"    目标点(base, m): [{target_position[0]:.4f}, {target_position[1]:.4f}, {target_position[2]:.4f}]")
    print(f"    corners={info['num_corners']} markers={info['num_markers']}")

    q_init = robot.get_current_pos()
    joint_pos = robot.inverse_kinematics(
        target_position.tolist(),
        target_rotation,
        q_init,
        multi_init=False,
    )

    if joint_pos is None:
        print("  ✗ 逆运动学无解，无法执行静态指向")
        return False, annotated_image

    success = robot.Joint_Pos_Vel(
        joint_pos.tolist() if hasattr(joint_pos, "tolist") else joint_pos,
        [MOVE_VEL] * robot.motor_count,
        MAX_TORQUE[:robot.motor_count],
        iswait=True,
    )

    if success:
        print("  ✓ 已完成一次静态指向")
    else:
        print("  ✗ 机械臂移动失败")

    return success, annotated_image


def on_press(key):
    """键盘按下事件处理。"""
    global current_mode, running

    if key == keyboard.Key.space:
        current_mode = "move"
        print("\n[按下空格键] 准备执行一次静态指向...")
        return

    if key == keyboard.Key.esc:
        print("\n[按下 ESC 键] 准备退出...")
        running = False
        return False

    try:
        if hasattr(key, "char") and key.char:
            if key.char in ("s", "S"):
                current_mode = "move"
                print("\n[按下 S 键] 准备执行一次静态指向...")
            elif key.char in ("r", "R"):
                current_mode = "safe"
                print("\n[按下 R 键] 回到安全位置...")
    except AttributeError:
        pass


def main():
    """主函数。"""
    global CAMERA_MATRIX, DIST_COEFFS, current_mode, running, pipeline, align
    global T_TCP_CAMERA, CHARUCO_BOARD, CALIB_META

    print("=" * 60)
    print("ChArUco 静态指向验证程序 (RealSense D405)")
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
    print("  2. 手动拖动机械臂到一个合适姿态，对准标定板")
    print("  3. 按空格或 S，机械臂会执行一次静态指向")
    print("  4. 默认目标点是板原点上方 30mm")
    print("  5. 为了降低风险，移动时保持当前末端姿态不变")
    print("  6. 按 R 回到安全位置")
    print("  7. 按 ESC 退出")
    print("=" * 60)
    print("\n提示：如果移动方向明显不对，立即按 ESC 或手动急停。")

    listener = keyboard.Listener(on_press=on_press)
    listener.start()

    window_name = "ChArUco Static Pointing Test"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window_name, 640, 480)

    print("\n✓ 重力补偿已启用，可以轻松拖动机械臂")

    try:
        while running:
            joint_pos = robot.get_current_pos()
            gravity = robot.get_Gravity(joint_pos)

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

            success, t_camera_board, annotated_image, _ = detect_charuco_board(
                color_image, CAMERA_MATRIX, DIST_COEFFS, CHARUCO_BOARD
            )

            if success:
                t_base_tcp, _, _ = get_robot_tcp_pose(robot)
                t_base_board = t_base_tcp @ T_TCP_CAMERA @ t_camera_board
                target_position, _, board_origin_base = calculate_target_pose(
                    t_base_board, t_base_tcp[:3, :3]
                )

                board_origin_mm = board_origin_base * 1000.0
                target_mm = target_position * 1000.0
                cv2.putText(annotated_image, f"Origin x={board_origin_mm[0]:.1f} y={board_origin_mm[1]:.1f} z={board_origin_mm[2]:.1f}mm", (10, 95),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 0), 2, cv2.LINE_AA)
                cv2.putText(annotated_image, f"Target x={target_mm[0]:.1f} y={target_mm[1]:.1f} z={target_mm[2]:.1f}mm", (10, 120),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 0), 2, cv2.LINE_AA)

            cv2.putText(annotated_image, f"Mode: {current_mode}", (10, 150),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
            cv2.putText(annotated_image, "SPACE: point once   R: safe", (10, 180),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2, cv2.LINE_AA)

            cv2.imshow(window_name, annotated_image)
            cv2.waitKey(1)

            if current_mode == "move":
                print("\n执行一次静态指向...")
                ok, _ = execute_static_pointing(robot, color_image)
                print("✓ 静态指向完成" if ok else "✗ 静态指向失败")
                current_mode = "done"

            elif current_mode == "safe":
                move_to_safe_position(robot)
                current_mode = "done"

            elif current_mode == "done":
                time.sleep(0.5)
                current_mode = "wait"

            time.sleep(0.01)

    except KeyboardInterrupt:
        print("\n程序被中断")
    finally:
        listener.stop()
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
