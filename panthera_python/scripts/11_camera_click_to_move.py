#!/usr/bin/env python3
"""
相机点击控制程序 - 点击画面中的点，机械臂移动到该位置

功能：
    1. 显示 RealSense D405 实时画面
    2. 鼠标点击画面中的点，获取其 3D 坐标（相机坐标系）
    3. 将 3D 坐标转换到基坐标系，机械臂移动到该位置
    4. 停留 5 秒后返回初始位置

使用步骤：
    1. 运行程序，机械臂移动到初始位置
    2. 在弹出的相机画面中点击目标点
    3. 机械臂自动移动到该点，停留 5 秒后返回
    4. 按 ESC 退出程序

注意事项：
    - 需要 hand_eye_calibration.json 文件
    - 点击的点必须有有效深度值
    - 建议点击距离相机 10-40cm 的物体表面
    - 机械臂运动范围有限，超出工作空间的点会被拒绝
"""

import os
import json
import time
import numpy as np
import cv2
import pyrealsense2 as rs
from Panthera_lib import Panthera

# ─── 配置参数 ────────────────────────────────────────────────────
HOME_JOINT_POS = [0.0, 1.57, 1.57, -1.57, 0.0, 0.0]  # 初始关节角
STAY_DURATION = 5.0  # 停留时间（秒）
MAX_TORQUE = [21.0, 36.0, 36.0, 21.0, 10.0, 10.0]
JOINT_VEL = [0.5] * 6

# 加载手眼标定
_CALIB_FILE = os.path.join(os.path.dirname(__file__), "hand_eye_calibration.json")
with open(_CALIB_FILE, 'r') as _f:
    _calib = json.load(_f)
T_tcp_camera = np.array(_calib["T_tcp_camera"])  # TCP -> Camera (4x4)
T_camera_tcp = np.linalg.inv(T_tcp_camera)       # Camera -> TCP (4x4)
print(f"已加载手眼标定: {_CALIB_FILE}")
print(f"  TCP->Camera 平移(m): [{T_tcp_camera[0,3]:.4f}, {T_tcp_camera[1,3]:.4f}, {T_tcp_camera[2,3]:.4f}]")

# ─── 全局变量 ────────────────────────────────────────────────────
clicked_point_camera = None  # 点击的点（相机坐标系，单位：米）
robot = None
pipeline = None
align = None


def init_realsense():
    """初始化 RealSense D405 相机"""
    print("\n初始化 RealSense D405 相机...")
    pipeline = rs.pipeline()
    config = rs.config()
    config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
    config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
    profile = pipeline.start(config)

    # 获取相机内参
    color_stream = profile.get_stream(rs.stream.color)
    intrinsics = color_stream.as_video_stream_profile().get_intrinsics()
    align_to_color = rs.align(rs.stream.color)

    print(f"✓ 相机初始化成功")
    print(f"  分辨率: {intrinsics.width}x{intrinsics.height}")
    print(f"  焦距: fx={intrinsics.fx:.2f}, fy={intrinsics.fy:.2f}")

    # 预热
    for _ in range(30):
        pipeline.wait_for_frames()

    return pipeline, align_to_color, intrinsics


def get_realsense_frame(pipeline, align):
    """获取对齐后的彩色图和深度图"""
    frames = pipeline.wait_for_frames()
    aligned_frames = align.process(frames)
    color_frame = aligned_frames.get_color_frame()
    depth_frame = aligned_frames.get_depth_frame()

    if not color_frame or not depth_frame:
        return None, None

    color_image = np.asanyarray(color_frame.get_data())
    depth_image = np.asanyarray(depth_frame.get_data())
    return color_image, depth_frame


def pixel_to_camera_coords(u, v, depth_frame, intrinsics):
    """
    将像素坐标 + 深度转换为相机坐标系 3D 点

    参数：
        u, v: 像素坐标
        depth_frame: RealSense 深度帧对象
        intrinsics: 相机内参

    返回：
        point_camera: 相机坐标系下的 3D 点 [x, y, z] (米)，失败返回 None
    """
    depth = depth_frame.get_distance(u, v)  # 单位：米
    if depth == 0 or depth > 1.0:  # 无效深度或超过 1m
        return None

    # RealSense SDK 提供的反投影函数
    point_camera = rs.rs2_deproject_pixel_to_point(intrinsics, [u, v], depth)
    return np.array(point_camera)


def camera_to_base_coords(point_camera, robot):
    """
    将相机坐标系下的点转换到基坐标系

    参数：
        point_camera: 相机坐标系下的 3D 点 [x, y, z] (米)
        robot: Panthera 机器人实例

    返回：
        point_base: 基坐标系下的 3D 点 [x, y, z] (米)
    """
    # 获取当前末端位姿 (base -> tcp)
    fk = robot.forward_kinematics()
    T_base_tcp = np.eye(4)
    T_base_tcp[:3, :3] = fk['rotation']
    T_base_tcp[:3, 3] = fk['position']

    # 变换链：base -> tcp -> camera
    T_base_camera = T_base_tcp @ T_tcp_camera

    # 点从相机系转到基系
    point_camera_homo = np.append(point_camera, 1.0)  # 齐次坐标
    point_base_homo = T_base_camera @ point_camera_homo
    return point_base_homo[:3]


def mouse_callback(event, x, y, flags, param):
    """鼠标点击回调函数"""
    global clicked_point_camera

    if event == cv2.EVENT_LBUTTONDOWN:
        depth_frame, intrinsics = param
        point_camera = pixel_to_camera_coords(x, y, depth_frame, intrinsics)

        if point_camera is not None:
            clicked_point_camera = point_camera
            print(f"\n✓ 点击像素 ({x}, {y})")
            print(f"  相机坐标系: [{point_camera[0]:.3f}, {point_camera[1]:.3f}, {point_camera[2]:.3f}] m")
        else:
            print(f"\n✗ 点击像素 ({x}, {y}) 无有效深度")


def move_to_target(robot, target_pos_base, target_rot_base):
    """
    移动到目标位置

    参数：
        robot: Panthera 实例
        target_pos_base: 目标位置（基坐标系）
        target_rot_base: 目标姿态（基坐标系，保持当前姿态）

    返回：
        success: 是否成功
    """
    print(f"\n开始移动到目标位置...")
    print(f"  目标位置: [{target_pos_base[0]:.3f}, {target_pos_base[1]:.3f}, {target_pos_base[2]:.3f}] m")

    # 逆运动学求解
    current_joints = robot.get_current_pos()
    target_joints = robot.inverse_kinematics(
        target_pos_base.tolist(),
        target_rot_base,
        current_joints,
        multi_init=True
    )

    if target_joints is None:
        print("✗ 逆运动学无解，目标点可能超出工作空间")
        return False

    # 使用 moveJ 平滑移动
    print("  执行运动...")
    success = robot.moveJ(target_joints, duration=3.0, max_tqu=MAX_TORQUE, iswait=True)

    if success:
        print(f"✓ 已到达目标位置")
        return True
    else:
        print("✗ 运动失败")
        return False


def main():
    global robot, pipeline, align, clicked_point_camera

    print("="*60)
    print("相机点击控制程序")
    print("="*60)

    # 初始化相机
    pipeline, align, intrinsics = init_realsense()

    # 初始化机械臂
    print("\n初始化机械臂...")
    robot = Panthera()

    # 移动到初始位置
    print(f"\n移动到初始位置: {HOME_JOINT_POS}")
    robot.Joint_Pos_Vel(HOME_JOINT_POS, JOINT_VEL, MAX_TORQUE, iswait=True)
    time.sleep(0.5)

    # 记录初始末端姿态（保持姿态不变，只改变位置）
    fk_home = robot.forward_kinematics()
    home_rotation = np.array(fk_home['rotation'])
    print(f"初始末端位置: {fk_home['position']}")

    print("\n" + "="*60)
    print("操作说明：")
    print("  1. 在相机画面中点击目标点")
    print("  2. 机械臂自动移动到该点")
    print("  3. 停留 5 秒后返回初始位置")
    print("  4. 按 ESC 退出程序")
    print("="*60)
    print("\n准备就绪，请点击相机画面中的目标点...\n")

    # 创建窗口
    cv2.namedWindow('RealSense D405 - Click to Move', cv2.WINDOW_NORMAL)
    cv2.resizeWindow('RealSense D405 - Click to Move', 640, 480)

    try:
        while True:
            # 获取图像
            color_image, depth_frame = get_realsense_frame(pipeline, align)
            if color_image is None:
                continue

            # 绘制十字准星
            h, w = color_image.shape[:2]
            cv2.line(color_image, (w//2 - 20, h//2), (w//2 + 20, h//2), (0, 255, 0), 1)
            cv2.line(color_image, (w//2, h//2 - 20), (w//2, h//2 + 20), (0, 255, 0), 1)

            # 显示提示
            cv2.putText(color_image, "Click on target point", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.putText(color_image, "ESC to exit", (10, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

            # 设置鼠标回调
            cv2.setMouseCallback('RealSense D405 - Click to Move', mouse_callback,
                                 (depth_frame, intrinsics))

            # 显示图像
            cv2.imshow('RealSense D405 - Click to Move', color_image)

            # 检查是否有点击
            if clicked_point_camera is not None:
                # 转换到基坐标系
                target_pos_base = camera_to_base_coords(clicked_point_camera, robot)
                print(f"  基坐标系: [{target_pos_base[0]:.3f}, {target_pos_base[1]:.3f}, {target_pos_base[2]:.3f}] m")

                # 询问用户是否执行
                print("\n" + "="*60)
                print(f"目标位置（基坐标系）:")
                print(f"  X = {target_pos_base[0]:+.4f} m")
                print(f"  Y = {target_pos_base[1]:+.4f} m")
                print(f"  Z = {target_pos_base[2]:+.4f} m")
                print("="*60)
                user_input = input("是否执行移动？(y/n): ").strip().lower()

                if user_input == 'y':
                    # 移动到目标
                    if move_to_target(robot, target_pos_base, home_rotation):
                        print(f"\n停留 {STAY_DURATION} 秒...")
                        time.sleep(STAY_DURATION)

                        print("\n返回初始位置...")
                        robot.moveJ(HOME_JOINT_POS, duration=3.0, max_tqu=MAX_TORQUE, iswait=True)
                        print("✓ 已返回初始位置\n")
                else:
                    print("✗ 已取消移动\n")

                # 重置点击状态
                clicked_point_camera = None
                print("准备下一次点击...\n")

            # 按键检测
            key = cv2.waitKey(1)
            if key == 27:  # ESC
                break

    except KeyboardInterrupt:
        print("\n\n程序被中断")
    finally:
        cv2.destroyAllWindows()
        if pipeline:
            pipeline.stop()
        print("\n返回初始位置...")
        robot.moveJ(HOME_JOINT_POS, duration=2.0, max_tqu=MAX_TORQUE, iswait=True)
        print("发送零位命令，电机掉电...")
        robot.Joint_Pos_Vel([0.0]*robot.motor_count, [0.0]*robot.motor_count, iswait=False)
        print("程序退出")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"\n错误: {e}")
        import traceback
        traceback.print_exc()
