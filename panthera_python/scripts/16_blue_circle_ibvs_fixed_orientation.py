#!/usr/bin/env python3
"""
IBVS 图像视觉伺服 - 固定姿态版本

改进:
    - 使用零空间投影保持姿态不变
    - 只控制位置 (3 DOF), 姿态固定在初始值
    - 避免姿态漂移问题

控制特征:
    - 圆心像素坐标 (u, v)
    - 圆的面积 (用于深度控制)

操作:
    - 按住 'g': 启动 IBVS 控制
    - 松开 'g': 停止控制
    - 'q': 退出程序
"""

import os
import sys
import json
import time
import threading
import numpy as np
import cv2
import pyrealsense2 as rs
from pynput import keyboard as pynput_kb

sys.path.insert(0, "/home/hightorque/Project/Realsense/d405")

from blue_circle_detection import (
    CircleTracker, detect_blue_circles, get_median_depth, draw_results
)
from Panthera_lib import Panthera

try:
    import pinocchio as pin
    HAS_PINOCCHIO = True
except ImportError:
    HAS_PINOCCHIO = False
    print("警告: 未安装 Pinocchio, 将使用简化的雅可比计算")

# ─── 配置参数 ────────────────────────────────────────────────────
HOME_JOINT_POS = [0.0, 0.785, 0.785, 0.0, 0.0, 0.0]
MAX_TORQUE     = [21.0, 36.0, 36.0, 21.0, 10.0, 10.0]
JOINT_VEL      = [0.5] * 6

# IBVS 控制参数
LAMBDA_GAIN = 0.5        # IBVS 控制增益
K_ORIENTATION = 2.0      # 姿态修正增益
DESIRED_U = 320          # 期望圆心 u 坐标
DESIRED_V = 240          # 期望圆心 v 坐标
DESIRED_AREA = 8000      # 期望圆面积
MAX_VEL_CART = 0.2       # 最大笛卡尔速度 (m/s)
MAX_VEL_JOINT = 0.8      # 最大关节速度 (rad/s)
CTRL_RATE = 0.01         # 控制周期 10ms (100Hz)

# 阻尼和平滑参数
DAMPING_BASE = 0.01      # 基础阻尼系数
DAMPING_ADAPTIVE = True  # 自适应阻尼
SMOOTH_ALPHA = 0.15      # 速度平滑因子

# ─── 加载手眼标定 ────────────────────────────────────────────────
_CALIB_FILE = os.path.join(os.path.dirname(__file__), "hand_eye_calibration.json")
with open(_CALIB_FILE, 'r') as _f:
    _calib = json.load(_f)
T_tcp_camera = np.array(_calib["T_tcp_camera"])

# ─── 相机初始化 ──────────────────────────────────────────────────
WIDTH, HEIGHT, FPS = 640, 480, 30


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


def compute_damped_pseudoinverse(J, damping=0.01):
    """计算阻尼伪逆"""
    m, n = J.shape
    JJT = J @ J.T
    damping_matrix = (damping ** 2) * np.eye(m)
    try:
        JJT_inv = np.linalg.inv(JJT + damping_matrix)
        return J.T @ JJT_inv
    except np.linalg.LinAlgError:
        damping_matrix = (damping * 10) ** 2 * np.eye(m)
        JJT_inv = np.linalg.inv(JJT + damping_matrix)
        return J.T @ JJT_inv


def compute_manipulability(J):
    """计算可操作度"""
    JJT = J @ J.T
    det = np.linalg.det(JJT)
    return np.sqrt(max(0, det))


def rotation_matrix_to_axis_angle(R):
    """旋转矩阵转轴角表示"""
    theta = np.arccos((np.trace(R) - 1) / 2)
    if abs(theta) < 1e-6:
        return np.zeros(3)
    k = 1 / (2 * np.sin(theta)) * np.array([
        R[2, 1] - R[1, 2],
        R[0, 2] - R[2, 0],
        R[1, 0] - R[0, 1]
    ])
    return theta * k


def compute_orientation_error(R_current, R_desired):
    """
    计算姿态误差 (轴角表示)

    返回: ω_error = [ωx, ωy, ωz] (rad)
    """
    R_error = R_desired @ R_current.T
    return rotation_matrix_to_axis_angle(R_error)


def get_end_effector_jacobian_pinocchio(robot, q):
    """使用 Pinocchio 计算雅可比"""
    q_full = np.zeros(robot.model.nq)
    for i, joint_name in enumerate(robot.joint_names):
        joint_id = robot.model.getJointId(joint_name)
        idx = robot.model.joints[joint_id].idx_q
        q_full[idx] = q[i]

    pin.forwardKinematics(robot.model, robot.data, q_full)
    pin.updateFramePlacements(robot.model, robot.data)

    last_joint_name = robot.joint_names[-1]
    joint_id = robot.model.getJointId(last_joint_name)
    J_full = pin.computeJointJacobian(robot.model, robot.data, q_full, joint_id)

    J = np.zeros((6, 6))
    for i, joint_name in enumerate(robot.joint_names):
        jid = robot.model.getJointId(joint_name)
        idx = robot.model.joints[jid].idx_v
        J[:, i] = J_full[:, idx]
    return J


def compute_image_jacobian(u, v, Z, fx, fy):
    """计算图像雅可比矩阵 (3×6)"""
    L = np.zeros((3, 6))

    L[0, 0] = -fx / Z
    L[0, 1] = 0
    L[0, 2] = u / Z
    L[0, 3] = u * v / fx
    L[0, 4] = -(fx + u**2 / fx)
    L[0, 5] = v

    L[1, 0] = 0
    L[1, 1] = -fy / Z
    L[1, 2] = v / Z
    L[1, 3] = fy + v**2 / fy
    L[1, 4] = -u * v / fy
    L[1, 5] = -u

    L[2, 2] = 2 / Z  # 相机前进时面积增大,符号为正

    return L


def camera_velocity_to_tcp(v_camera, T_tcp_camera):
    """相机速度转TCP速度"""
    R_tcp_cam = T_tcp_camera[:3, :3]
    t_tcp_cam = T_tcp_camera[:3, 3]

    t_skew = np.array([
        [0, -t_tcp_cam[2], t_tcp_cam[1]],
        [t_tcp_cam[2], 0, -t_tcp_cam[0]],
        [-t_tcp_cam[1], t_tcp_cam[0], 0]
    ])

    V_transform = np.zeros((6, 6))
    V_transform[:3, :3] = R_tcp_cam
    V_transform[3:, 3:] = R_tcp_cam
    V_transform[3:, :3] = t_skew @ R_tcp_cam

    return V_transform @ v_camera


def main():
    # ── 初始化相机 ───────────────────────────────────────────────
    print("初始化 RealSense D405 相机...")
    pipeline, align, intrinsic, depth_scale, min_depth_units, max_depth_units = init_realsense()
    tracker = CircleTracker()

    fx, fy = intrinsic.fx, intrinsic.fy
    cx, cy = intrinsic.ppx, intrinsic.ppy

    # ── 初始化机械臂 ─────────────────────────────────────────────
    print("\n初始化机械臂...")
    robot = Panthera()

    print(f"\n移动到初始位置: {HOME_JOINT_POS}")
    robot.Joint_Pos_Vel(HOME_JOINT_POS, JOINT_VEL, MAX_TORQUE, iswait=True)
    time.sleep(0.5)

    fk_home = robot.forward_kinematics()
    desired_rotation = np.array(fk_home['rotation'])  # 保存期望姿态
    print(f"初始末端位置: {np.array(fk_home['position']).round(3)} m")
    print(f"固定姿态 (旋转矩阵):\n{desired_rotation}")

    # ── 共享状态 ─────────────────────────────────────────────────
    lock = threading.Lock()
    current_features = [None]
    g_pressed = [False]

    print("\n" + "="*60)
    print("IBVS 图像视觉伺服 - 固定姿态版本")
    print("="*60)
    print(f"期望特征: u={DESIRED_U}, v={DESIRED_V}, area={DESIRED_AREA}")
    print("姿态控制: 使用零空间投影保持初始姿态")
    print("\n操作说明:")
    print("  按住 g: 启动 IBVS 控制")
    print("  松开 g: 停止控制")
    print("  q: 退出程序")
    print("="*60 + "\n")

    # ── 键盘监听 ─────────────────────────────────────────────────
    def on_press(key):
        try:
            if key.char == 'g':
                with lock:
                    g_pressed[0] = True
        except AttributeError:
            pass

    def on_release(key):
        try:
            if key.char == 'g':
                with lock:
                    g_pressed[0] = False
        except AttributeError:
            pass
        if key == pynput_kb.Key.esc:
            return False

    kb_listener = pynput_kb.Listener(on_press=on_press, on_release=on_release)
    kb_listener.start()

    # ── IBVS 控制线程 (零空间投影) ───────────────────────────────
    stop_ctrl = threading.Event()
    actual_velocity = [np.zeros(6)]

    def ibvs_control_loop():
        while not stop_ctrl.is_set():
            t0 = time.time()

            with lock:
                following = g_pressed[0]
                features = current_features[0]

            if following and features is not None:
                u, v, area, Z = features

                # === 主任务: 图像特征收敛 ===
                e_u = u - DESIRED_U
                e_v = v - DESIRED_V
                e_area = area - DESIRED_AREA
                error = np.array([e_u, e_v, e_area])

                u_norm = u - cx
                v_norm = v - cy

                # 图像雅可比 (3×6)
                L_s = compute_image_jacobian(u_norm, v_norm, Z, fx, fy)
                L_s_pinv = compute_damped_pseudoinverse(L_s, DAMPING_BASE)

                # 主任务速度
                v_camera_primary = -LAMBDA_GAIN * L_s_pinv @ error

                # === 次任务: 姿态保持 ===
                current_fk = robot.forward_kinematics()
                current_rotation = np.array(current_fk['rotation'])

                # 计算姿态误差 (轴角)
                orientation_error = compute_orientation_error(current_rotation, desired_rotation)

                # 次任务速度 (只有角速度)
                v_secondary = np.zeros(6)
                v_secondary[3:] = K_ORIENTATION * orientation_error

                # 零空间投影: v = v_primary + (I - L^+L) * v_secondary
                N = np.eye(6) - L_s_pinv @ L_s  # 零空间投影矩阵
                v_camera_target = v_camera_primary + N @ v_secondary

                # 速度限制
                v_camera_target[:3] = np.clip(v_camera_target[:3], -MAX_VEL_CART, MAX_VEL_CART)
                v_camera_target[3:] = np.clip(v_camera_target[3:], -MAX_VEL_JOINT, MAX_VEL_JOINT)

                # 速度平滑
                actual_velocity[0] = (actual_velocity[0] +
                                     (v_camera_target - actual_velocity[0]) * SMOOTH_ALPHA)

                # 转换到 TCP 速度
                v_tcp = camera_velocity_to_tcp(actual_velocity[0], T_tcp_camera)

                # 转换到世界坐标系 (Pinocchio 雅可比需要世界坐标系速度)
                v_world = np.zeros(6)
                v_world[0:3] = current_rotation @ v_tcp[0:3]
                v_world[3:6] = current_rotation @ v_tcp[3:6]

                # 获取机器人雅可比
                current_joints = robot.get_current_pos()
                if HAS_PINOCCHIO and hasattr(robot, 'model') and robot.model is not None:
                    try:
                        J_robot = get_end_effector_jacobian_pinocchio(robot, current_joints)
                    except Exception:
                        J_robot = robot.get_Jacobian(current_joints)
                        if J_robot is not None:
                            J_robot = np.array(J_robot)
                else:
                    J_robot = robot.get_Jacobian(current_joints)
                    if J_robot is not None:
                        J_robot = np.array(J_robot)

                if J_robot is not None:
                    manipulability = compute_manipulability(J_robot)

                    # 自适应阻尼
                    if DAMPING_ADAPTIVE:
                        manip_threshold = 0.01
                        if manipulability < manip_threshold:
                            damping = DAMPING_BASE * (1.0 + (manip_threshold - manipulability) * 100)
                            speed_scale = max(0.1, manipulability / manip_threshold)
                            v_world_scaled = v_world * speed_scale
                        else:
                            damping = DAMPING_BASE
                            v_world_scaled = v_world
                    else:
                        damping = DAMPING_BASE
                        v_world_scaled = v_world

                    # 求解关节速度
                    J_damp = compute_damped_pseudoinverse(J_robot, damping)
                    joint_vel = J_damp @ v_world_scaled
                    joint_vel = np.clip(joint_vel, -MAX_VEL_JOINT, MAX_VEL_JOINT)

                    robot.Joint_Vel(joint_vel.tolist())
            else:
                actual_velocity[0] = np.zeros(6)
                robot.Joint_Vel([0.0] * robot.motor_count)

            elapsed = time.time() - t0
            remaining = CTRL_RATE - elapsed
            if remaining > 0:
                time.sleep(remaining)

    ctrl_thread = threading.Thread(target=ibvs_control_loop, daemon=True)
    ctrl_thread.start()

    # ── 相机主循环 ───────────────────────────────────────────────
    cv2.namedWindow('IBVS Fixed Orientation', cv2.WINDOW_NORMAL)
    cv2.resizeWindow('IBVS Fixed Orientation', 640, 480)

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

            active = []
            for t in tracks:
                if t['lost'] == 0:
                    depth_m = get_median_depth(depth_frame, t['cx'], t['cy'],
                                               depth_scale, min_depth_units, max_depth_units)
                    if depth_m > 0:
                        t['depth'] = depth_m
                        active.append(t)

            nearest = min(active, key=lambda t: t['depth']) if active else None

            with lock:
                if nearest:
                    area = np.pi * nearest['r']**2
                    current_features[0] = [nearest['cx'], nearest['cy'], area, nearest['z3d']]
                else:
                    current_features[0] = None

            display = color_image.copy()
            draw_results(display, tracks, nearest)

            cv2.circle(display, (DESIRED_U, DESIRED_V), 5, (0, 255, 0), 2)
            cv2.circle(display, (DESIRED_U, DESIRED_V), int(np.sqrt(DESIRED_AREA/np.pi)), (0, 255, 0), 2)

            with lock:
                following = g_pressed[0]

            status = "IBVS ACTIVE (Fixed Orientation)" if following else "HOLD (press g)"
            color = (0, 255, 0) if following else (0, 200, 255)
            cv2.putText(display, status, (10, HEIGHT - 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

            if nearest:
                area = np.pi * nearest['r']**2
                error_u = nearest['cx'] - DESIRED_U
                error_v = nearest['cy'] - DESIRED_V
                error_a = area - DESIRED_AREA

                # 显示姿态误差
                current_fk = robot.forward_kinematics()
                current_rot = np.array(current_fk['rotation'])
                ori_error = compute_orientation_error(current_rot, desired_rotation)
                ori_error_deg = np.linalg.norm(ori_error) * 180 / np.pi

                cv2.putText(display,
                            f"Img Error: u={error_u:.1f} v={error_v:.1f} a={error_a:.0f}",
                            (10, HEIGHT - 15),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1)
                cv2.putText(display,
                            f"Ori Error: {ori_error_deg:.2f} deg",
                            (10, 25),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 100, 100), 1)

            cv2.imshow('IBVS Fixed Orientation', display)

            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break

    except KeyboardInterrupt:
        print("\n\n程序被中断")
    finally:
        stop_ctrl.set()
        ctrl_thread.join(timeout=1.0)
        kb_listener.stop()
        cv2.destroyAllWindows()
        pipeline.stop()
        print("\n停止机械臂...")
        robot.Joint_Vel([0.0]*robot.motor_count)
        time.sleep(0.2)
        print("\n返回零位...")
        robot.Joint_Pos_Vel([0.0]*robot.motor_count, JOINT_VEL, MAX_TORQUE, iswait=True)
        robot.Joint_Pos_Vel([0.0]*robot.motor_count, [0.0]*robot.motor_count, iswait=False)
        print("程序退出")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"\n错误: {e}")
        import traceback
        traceback.print_exc()
