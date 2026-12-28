#!/usr/bin/env python3
"""
蓝色圆形检测 + 自动抓取

流程：
    1. 机械臂移动到初始关节角 [0, 1.57, 1.57, -1.57, 0, 0]，夹爪打开
    2. 检测蓝色圆形，获取物体在基坐标系下的位置
    3. 保持当前末端姿态，moveJ 到达物体位置
    4. 停留 1s，夹爪闭合，停留 1s
    5. 返回初始位置，停留 1s，夹爪打开
    6. 按 'g' 触发抓取，'q' 退出

依赖：
    hand_eye_calibration.json 与本脚本同目录
"""

import os
import sys
import json
import time
import numpy as np
import cv2
import pyrealsense2 as rs

sys.path.insert(0, "/home/hightorque/Project/Realsense/d405")

from blue_circle_detection import (
    CircleTracker, detect_blue_circles, get_median_depth, pixel_to_3d, draw_results
)
from Panthera_lib import Panthera

# ─── 配置参数 ────────────────────────────────────────────────────
HOME_JOINT_POS = [0.0, 1.57, 1.57, -1.57, 0.0, 0.0]
MAX_TORQUE     = [21.0, 36.0, 36.0, 21.0, 10.0, 10.0]
JOINT_VEL      = [0.4] * 6

GRIPPER_MIN_DEFAULT = 0.8
GRIPPER_MAX_DEFAULT = 1.6

WIDTH, HEIGHT, FPS = 640, 480, 30

# ─── 加载手眼标定 ────────────────────────────────────────────────
_CALIB_FILE = os.path.join(os.path.dirname(__file__), "hand_eye_calibration.json")
with open(_CALIB_FILE, 'r') as _f:
    _calib = json.load(_f)
T_tcp_camera = np.array(_calib["T_tcp_camera"])


def init_realsense():
    pipeline = rs.pipeline()
    config = rs.config()
    config.enable_stream(rs.stream.depth, WIDTH, HEIGHT, rs.format.z16,  FPS)
    config.enable_stream(rs.stream.color, WIDTH, HEIGHT, rs.format.bgr8, FPS)
    profile = pipeline.start(config)

    depth_sensor = profile.get_device().first_depth_sensor()
    depth_scale = depth_sensor.get_depth_scale()

    MIN_DEPTH_MM, MAX_DEPTH_MM = 70, 1000
    min_depth_units = MIN_DEPTH_MM / 1000.0 / depth_scale
    max_depth_units = MAX_DEPTH_MM / 1000.0 / depth_scale

    color_profile = rs.video_stream_profile(profile.get_stream(rs.stream.color))
    intrinsic = color_profile.get_intrinsics()
    align = rs.align(rs.stream.color)

    print(f"Depth scale: {depth_scale} m/unit")
    print(f"相机内参: fx={intrinsic.fx:.2f} fy={intrinsic.fy:.2f} "
          f"cx={intrinsic.ppx:.2f} cy={intrinsic.ppy:.2f}")

    for _ in range(30):
        pipeline.wait_for_frames()

    return pipeline, align, intrinsic, depth_scale, min_depth_units, max_depth_units


def camera_point_to_base(point_camera, robot):
    fk = robot.forward_kinematics()
    T_base_tcp = np.eye(4)
    T_base_tcp[:3, :3] = np.array(fk['rotation'])
    T_base_tcp[:3, 3]  = np.array(fk['position'])
    T_base_camera = T_base_tcp @ T_tcp_camera
    p_homo = np.append(np.array(point_camera), 1.0)
    return (T_base_camera @ p_homo)[:3]


def set_gripper(robot, pos, gripper_min, gripper_max):
    """发送夹爪位置指令"""
    pos = float(np.clip(pos, gripper_min, gripper_max))
    robot.Motors[robot.gripper_id - 1].pos_vel_tqe_kp_kd(
        pos, 0.0, 0.0, GRIPPER_KP, GRIPPER_KD)
    robot.motor_send_cmd()


def grasp_sequence(robot, target_pos_base, home_rotation):
    """
    执行完整抓取序列：
      移动到目标 -> 停1s -> 夹爪闭合 -> 停1s -> 回初始 -> 停1s -> 夹爪打开
    """
    print(f"\n目标位置（基坐标系）: [{target_pos_base[0]:.3f}, "
          f"{target_pos_base[1]:.3f}, {target_pos_base[2]:.3f}] m")

    # ── 1. IK 求解 ───────────────────────────────────────────────
    current_joints = robot.get_current_pos()
    target_joints = robot.inverse_kinematics(
        target_pos_base.tolist(),
        home_rotation,
        current_joints,
        multi_init=True
    )
    if target_joints is None:
        print("✗ 逆运动学无解，目标点可能超出工作空间")
        return False

    # ── 2. 移动到目标位置 ────────────────────────────────────────
    print("移动到目标位置...")
    robot.moveJ(target_joints, duration=3.0, max_tqu=MAX_TORQUE, iswait=True)
    print("✓ 已到达目标位置，停留 1s")
    time.sleep(1.0)

    # ── 3. 夹爪闭合 ─────────────────────────────────────────────
    print("夹爪闭合...")
    robot.gripper_close()
    time.sleep(2.0)
    print("✓ 夹爪已闭合")

    # ── 4. 返回初始位置 ──────────────────────────────────────────
    print("返回初始位置...")
    robot.moveJ(HOME_JOINT_POS, duration=2.0, max_tqu=MAX_TORQUE, iswait=True)
    print("✓ 已返回初始位置，停留 1s")
    time.sleep(1.0)

    # ── 5. 夹爪打开 ─────────────────────────────────────────────
    print("夹爪打开...")
    robot.gripper_open()
    print("✓ 夹爪已打开")

    return True


def main():
    # ── 初始化相机 ───────────────────────────────────────────────
    print("初始化 RealSense D405 相机...")
    pipeline, align, intrinsic, depth_scale, min_depth_units, max_depth_units = init_realsense()
    tracker = CircleTracker()

    # ── 初始化机械臂 ─────────────────────────────────────────────
    print("\n初始化机械臂...")
    robot = Panthera()

    # ── 移动到初始位置 + 夹爪打开 ────────────────────────────────
    print(f"\n移动到初始位置: {HOME_JOINT_POS}")
    robot.Joint_Pos_Vel(HOME_JOINT_POS, JOINT_VEL, MAX_TORQUE, iswait=True)
    time.sleep(0.3)
    print("夹爪打开...")
    robot.gripper_open()
    time.sleep(0.5)

    # 记录初始末端姿态
    fk_home = robot.forward_kinematics()
    home_rotation = np.array(fk_home['rotation'])
    print(f"初始末端位置: {np.array(fk_home['position']).round(3)} m")

    print("\n" + "="*60)
    print("操作说明：")
    print("  g: 触发抓取（使用当前检测到的目标位置）")
    print("  q: 退出程序")
    print("="*60 + "\n")

    cv2.namedWindow('Blue Circle Grasp', cv2.WINDOW_NORMAL)
    cv2.resizeWindow('Blue Circle Grasp', 640, 480)

    nearest = None

    try:
        while True:
            frames = pipeline.wait_for_frames()
            aligned_frames = align.process(frames)
            depth_frame = aligned_frames.get_depth_frame()
            color_frame = aligned_frames.get_color_frame()
            if not depth_frame or not color_frame:
                continue

            color_image = np.asanyarray(color_frame.get_data())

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

            display = color_image.copy()
            draw_results(display, tracks, nearest)

            if nearest:
                p_cam = np.array([nearest['x3d'], nearest['y3d'], nearest['z3d']])
                p_base = camera_point_to_base(p_cam, robot)
                info = (f"target: [{p_base[0]:.3f}, {p_base[1]:.3f}, {p_base[2]:.3f}] m"
                        f"  press 'g' to grasp")
                cv2.putText(display, info, (10, HEIGHT - 15),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)
            else:
                cv2.putText(display, "No target detected", (10, HEIGHT - 15),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

            cv2.imshow('Blue Circle Grasp', display)
            key = cv2.waitKey(1) & 0xFF

            if key == ord('q'):
                break

            elif key == ord('g'):
                if nearest is None:
                    print("未检测到目标，停止运动")
                    continue

                p_cam = np.array([nearest['x3d'], nearest['y3d'], nearest['z3d']])
                p_base = camera_point_to_base(p_cam, robot)
                p_base[2] -= 0.02
                print("\n" + "="*60)
                print(f"目标位置（基坐标系）:")
                print(f"  X = {p_base[0]:+.4f} m")
                print(f"  Y = {p_base[1]:+.4f} m")
                print(f"  Z = {p_base[2]:+.4f} m")
                print("="*60)
                user_input = input("是否执行抓取？(y/n): ").strip().lower()
                if user_input != 'y':
                    print("已取消\n")
                    continue

                grasp_sequence(robot, p_base, home_rotation)

    except KeyboardInterrupt:
        print("\n\n程序被中断")
    finally:
        cv2.destroyAllWindows()
        pipeline.stop()
        print("\n返回初始位置...")
        robot.Joint_Pos_Vel(HOME_JOINT_POS, JOINT_VEL, MAX_TORQUE, iswait=True)
        robot.Joint_Pos_Vel([0.0]*robot.motor_count, [0.0]*robot.motor_count, iswait=False)
        print("程序退出")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"\n错误: {e}")
        import traceback
        traceback.print_exc()
