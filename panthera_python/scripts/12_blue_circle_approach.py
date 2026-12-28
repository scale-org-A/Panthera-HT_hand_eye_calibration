#!/usr/bin/env python3
"""
蓝色圆形检测 + 机械臂自动定位

流程：
    1. 机械臂移动到初始关节角 [0, 0.785, 0.785, -0.785, 0, 0]
    2. 相机检测蓝色圆形，获取其在相机坐标系下的 3D 位置
    3. 将目标位置转换到基坐标系
    4. 保持末端姿态不变，控制末端在基坐标系 X 轴方向距离物体 15cm 处
    5. 按 'g' 键执行移动，按 'q' 退出

依赖：
    pip install pyrealsense2 opencv-python
    hand_eye_calibration.json 与本脚本同目录
"""

import os
import sys
import json
import time
import numpy as np
import cv2
import pyrealsense2 as rs

# 将检测模块路径加入
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, "/home/hightorque/Project/Realsense/d405")

from blue_circle_detection import (
    CircleTracker, detect_blue_circles, get_median_depth, pixel_to_3d, draw_results
)
from Panthera_lib import Panthera

# ─── 配置参数 ────────────────────────────────────────────────────
HOME_JOINT_POS = [0.0, 0.785, 0.785, 0.0, 0.0, 0.0]
MAX_TORQUE     = [21.0, 36.0, 36.0, 21.0, 10.0, 10.0]
JOINT_VEL      = [0.5] * 6

# 末端在基坐标系 X 轴方向距离物体的偏移（负值 = X 轴负方向，即向基座方向后退）
X_OFFSET = -0.15   # -15cm（基坐标系 X 轴向后）

# ─── 加载手眼标定 ────────────────────────────────────────────────
_CALIB_FILE = os.path.join(os.path.dirname(__file__), "hand_eye_calibration.json")
with open(_CALIB_FILE, 'r') as _f:
    _calib = json.load(_f)
T_tcp_camera = np.array(_calib["T_tcp_camera"])  # TCP -> Camera (4x4)

# ─── 相机初始化 ──────────────────────────────────────────────────
WIDTH, HEIGHT, FPS = 640, 480, 30


def init_realsense():
    pipeline = rs.pipeline()
    config = rs.config()
    config.enable_stream(rs.stream.depth, WIDTH, HEIGHT, rs.format.z16,  FPS)
    config.enable_stream(rs.stream.color, WIDTH, HEIGHT, rs.format.bgr8, FPS)
    profile = pipeline.start(config)

    # 读取实际 depth scale，避免硬编码单位假设
    depth_sensor = profile.get_device().first_depth_sensor()
    depth_scale = depth_sensor.get_depth_scale()
    print(f"Depth scale: {depth_scale} m/unit")

    # 将 MIN/MAX 深度转换为 depth frame 原始单位
    MIN_DEPTH_MM, MAX_DEPTH_MM = 70, 1000
    min_depth_units = MIN_DEPTH_MM / 1000.0 / depth_scale
    max_depth_units = MAX_DEPTH_MM / 1000.0 / depth_scale

    color_profile = rs.video_stream_profile(profile.get_stream(rs.stream.color))
    intrinsic = color_profile.get_intrinsics()
    align = rs.align(rs.stream.color)

    print(f"相机内参: fx={intrinsic.fx:.2f} fy={intrinsic.fy:.2f} "
          f"cx={intrinsic.ppx:.2f} cy={intrinsic.ppy:.2f}")

    for _ in range(30):
        pipeline.wait_for_frames()

    return pipeline, align, intrinsic, depth_scale, min_depth_units, max_depth_units


def camera_point_to_base(point_camera, robot):
    """
    将相机坐标系下的点转换到基坐标系。

    T_base_camera = T_base_tcp @ T_tcp_camera
    p_base = T_base_camera @ [p_cam; 1]
    """
    fk = robot.forward_kinematics()
    T_base_tcp = np.eye(4)
    T_base_tcp[:3, :3] = np.array(fk['rotation'])
    T_base_tcp[:3, 3]  = np.array(fk['position'])

    T_base_camera = T_base_tcp @ T_tcp_camera
    p_homo = np.append(np.array(point_camera), 1.0)
    return (T_base_camera @ p_homo)[:3]


def main():
    # ── 初始化相机 ───────────────────────────────────────────────
    print("初始化 RealSense D405 相机...")
    pipeline, align, intrinsic, depth_scale, min_depth_units, max_depth_units = init_realsense()
    tracker = CircleTracker()

    # ── 初始化机械臂 ─────────────────────────────────────────────
    print("\n初始化机械臂...")
    robot = Panthera()

    print(f"\n移动到初始位置: {HOME_JOINT_POS}")
    robot.Joint_Pos_Vel(HOME_JOINT_POS, JOINT_VEL, MAX_TORQUE, iswait=True)
    time.sleep(0.5)

    # 记录初始末端姿态（后续保持不变）
    fk_home = robot.forward_kinematics()
    home_rotation = np.array(fk_home['rotation'])
    home_position = np.array(fk_home['position'])
    print(f"初始末端位置: [{home_position[0]:.3f}, {home_position[1]:.3f}, {home_position[2]:.3f}] m")

    print("\n" + "="*60)
    print("操作说明：")
    print("  实时显示相机画面和检测结果")
    print("  g: 执行移动（末端到物体 X 轴方向 15cm 处）")
    print("  q: 退出程序")
    print("="*60 + "\n")

    cv2.namedWindow('Blue Circle Detection', cv2.WINDOW_NORMAL)
    cv2.resizeWindow('Blue Circle Detection', 640, 480)

    nearest = None  # 当前检测到的最近目标

    try:
        while True:
            # ── 获取图像 ─────────────────────────────────────────
            frames = pipeline.wait_for_frames()
            aligned_frames = align.process(frames)
            depth_frame = aligned_frames.get_depth_frame()
            color_frame = aligned_frames.get_color_frame()
            if not depth_frame or not color_frame:
                continue

            color_image = np.asanyarray(color_frame.get_data())

            # ── 检测 + 追踪 ──────────────────────────────────────
            detections, _ = detect_blue_circles(color_image)
            tracks = tracker.update(detections)

            for t in tracks:
                if t['lost'] == 0:
                    depth_m = get_median_depth(depth_frame, t['cx'], t['cy'],
                                               depth_scale, min_depth_units, max_depth_units)
                    if depth_m > 0:
                        t['x3d'], t['y3d'], t['z3d'] = pixel_to_3d(
                            t['cx'], t['cy'], depth_m, intrinsic)

            active = [t for t in tracks if t['lost'] == 0 and t['z3d'] > 0]
            nearest = min(active, key=lambda t: t['z3d']) if active else None

            # ── 显示 ─────────────────────────────────────────────
            display = color_image.copy()
            draw_results(display, tracks, nearest)

            if nearest:
                p_cam = np.array([nearest['x3d'], nearest['y3d'], nearest['z3d']])
                p_base = camera_point_to_base(p_cam, robot)
                # 目标位置：物体基坐标系位置 + X 轴偏移 15cm
                target_pos = p_base.copy()
                target_pos[0] += X_OFFSET

                info = (f"obj_base: [{p_base[0]:.3f}, {p_base[1]:.3f}, {p_base[2]:.3f}]  "
                        f"target: [{target_pos[0]:.3f}, {target_pos[1]:.3f}, {target_pos[2]:.3f}]  "
                        f"press 'g' to move")
                cv2.putText(display, info, (10, HEIGHT - 15),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)
            else:
                cv2.putText(display, "No target detected", (10, HEIGHT - 15),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

            cv2.imshow('Blue Circle Detection', display)

            # ── 按键处理 ─────────────────────────────────────────
            key = cv2.waitKey(1) & 0xFF

            if key == ord('q'):
                break

            elif key == ord('g'):
                if nearest is None:
                    print("未检测到目标，停止运动")
                    continue

                p_cam = np.array([nearest['x3d'], nearest['y3d'], nearest['z3d']])
                p_base = camera_point_to_base(p_cam, robot)
                target_pos = p_base.copy()
                target_pos[0] += X_OFFSET

                print("\n" + "="*60)
                print("目标位置（基坐标系）:")
                print(f"  物体位置: X={p_base[0]:+.4f}  Y={p_base[1]:+.4f}  Z={p_base[2]:+.4f} m")
                print(f"  末端目标: X={target_pos[0]:+.4f}  Y={target_pos[1]:+.4f}  Z={target_pos[2]:+.4f} m")
                print(f"  （基坐标系 X 轴向后偏移 {abs(X_OFFSET)*100:.0f}cm）")
                print("="*60)

                # IK 求解
                current_joints = robot.get_current_pos()
                target_joints = robot.inverse_kinematics(
                    target_pos.tolist(),
                    home_rotation,
                    current_joints,
                    multi_init=True
                )

                if target_joints is None:
                    print("✗ 逆运动学无解，目标点可能超出工作空间")
                    continue

                print("执行移动...")
                success = robot.moveJ(target_joints, duration=3.0,
                                      max_tqu=MAX_TORQUE, iswait=True)
                if success:
                    print("✓ 已到达目标位置")
                else:
                    print("✗ 运动失败")

    except KeyboardInterrupt:
        print("\n\n程序被中断")
    finally:
        cv2.destroyAllWindows()
        pipeline.stop()
        print("\n返回初始位置...")
        robot.moveJ(HOME_JOINT_POS, duration=2.0, max_tqu=MAX_TORQUE, iswait=True)
        robot.Joint_Pos_Vel([0.0]*robot.motor_count, [0.0]*robot.motor_count, iswait=False)
        print("程序退出")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"\n错误: {e}")
        import traceback
        traceback.print_exc()
