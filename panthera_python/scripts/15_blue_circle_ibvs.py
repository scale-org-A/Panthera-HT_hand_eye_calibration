#!/usr/bin/env python3
"""
IBVS 图像视觉伺服 - 蓝色圆形跟踪

基于图像的视觉伺服(Image-Based Visual Servoing):
    - 直接在图像空间中定义误差
    - 使用图像雅可比矩阵将图像误差映射到相机速度
    - 通过机器人雅可比将相机速度转换为关节速度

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
DESIRED_U = 320          # 期望圆心 u 坐标 (图像中心)
DESIRED_V = 240          # 期望圆心 v 坐标 (图像中心)
DESIRED_AREA = 8000      # 期望圆面积 (控制深度)
MAX_VEL_CART = 0.2       # 最大笛卡尔速度 (m/s)
MAX_VEL_JOINT = 0.8      # 最大关节速度 (rad/s)
CTRL_RATE = 0.01         # 控制周期 10ms (100Hz)

# 阻尼和平滑参数
DAMPING_BASE = 0.01      # 基础阻尼系数
DAMPING_ADAPTIVE = True  # 自适应阻尼
SMOOTH_ALPHA = 0.15      # 速度平滑因子 (0-1, 越小越平滑)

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
    """
    计算阻尼伪逆（Damped Least Squares）避免奇异性

    J_damp = J^T (JJ^T + λ^2I)^(-1)

    参数:
        J: 雅可比矩阵
        damping: 阻尼系数 λ

    返回:
        J_damp: 阻尼伪逆矩阵
    """
    m, n = J.shape
    JJT = J @ J.T
    damping_matrix = (damping ** 2) * np.eye(m)

    try:
        JJT_inv = np.linalg.inv(JJT + damping_matrix)
        J_damp = J.T @ JJT_inv
        return J_damp
    except np.linalg.LinAlgError:
        # 增大阻尼系数重试
        damping_matrix = (damping * 10) ** 2 * np.eye(m)
        JJT_inv = np.linalg.inv(JJT + damping_matrix)
        J_damp = J.T @ JJT_inv
        return J_damp


def compute_manipulability(J):
    """
    计算可操作度 μ = sqrt(det(JJ^T))

    可操作度越小,越接近奇异位形
    """
    JJT = J @ J.T
    det = np.linalg.det(JJT)
    if det < 0:
        det = 0
    return np.sqrt(det)


def get_end_effector_jacobian_pinocchio(robot, q):
    """
    使用 Pinocchio 计算末端执行器雅可比矩阵

    参数:
        robot: Panthera 机器人实例
        q: 当前关节角度

    返回:
        J: 6×6 雅可比矩阵
    """
    # 构建完整的关节角度向量
    q_full = np.zeros(robot.model.nq)
    for i, joint_name in enumerate(robot.joint_names):
        joint_id = robot.model.getJointId(joint_name)
        idx = robot.model.joints[joint_id].idx_q
        q_full[idx] = q[i]

    # 更新运动学
    pin.forwardKinematics(robot.model, robot.data, q_full)
    pin.updateFramePlacements(robot.model, robot.data)

    # 获取最后一个关节的ID
    last_joint_name = robot.joint_names[-1]
    joint_id = robot.model.getJointId(last_joint_name)

    # 计算雅可比矩阵（世界坐标系）
    J_full = pin.computeJointJacobian(robot.model, robot.data, q_full, joint_id)

    # 提取对应6个关节的列
    J = np.zeros((6, 6))
    for i, joint_name in enumerate(robot.joint_names):
        jid = robot.model.getJointId(joint_name)
        idx = robot.model.joints[jid].idx_v  # 速度空间索引
        J[:, i] = J_full[:, idx]

    return J


def compute_image_jacobian(u, v, Z, fx, fy):
    """
    计算图像雅可比矩阵 L_s (3x6)

    特征: s = [u, v, area]^T
    相机速度: v_c = [vx, vy, vz, wx, wy, wz]^T (相机坐标系)

    关系: ds/dt = L_s * v_c

    对于点特征 (u, v):
        du/dt = -fx/Z * vx + u/Z * vz + u*v/fx * wx - (fx + u^2/fx) * wy + v * wz
        dv/dt = -fy/Z * vy + v/Z * vz + (fy + v^2/fy) * wx - u*v/fy * wy - u * wz

    对于面积特征 (近似):
        dA/dt ≈ -2*A/Z * vz
    """
    L = np.zeros((3, 6))

    # 第一行: u 特征
    L[0, 0] = -fx / Z
    L[0, 1] = 0
    L[0, 2] = u / Z
    L[0, 3] = u * v / fx
    L[0, 4] = -(fx + u**2 / fx)
    L[0, 5] = v

    # 第二行: v 特征
    L[1, 0] = 0
    L[1, 1] = -fy / Z
    L[1, 2] = v / Z
    L[1, 3] = fy + v**2 / fy
    L[1, 4] = -u * v / fy
    L[1, 5] = -u

    # 第三行: 面积特征 (简化模型)
    L[2, 2] = 2 / Z  # 相机前进时面积增大,符号为正

    return L


def camera_velocity_to_tcp(v_camera, T_tcp_camera):
    """
    将相机速度转换到 TCP 速度

    v_tcp = [R_tcp_cam, 0; [t]_x * R_tcp_cam, R_tcp_cam] * v_camera
    """
    R_tcp_cam = T_tcp_camera[:3, :3]
    t_tcp_cam = T_tcp_camera[:3, 3]

    # 构造速度变换矩阵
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
    print(f"初始末端位置: {np.array(fk_home['position']).round(3)} m")

    # ── 共享状态 ─────────────────────────────────────────────────
    lock = threading.Lock()
    current_features = [None]  # [u, v, area, depth]
    g_pressed = [False]

    print("\n" + "="*60)
    print("IBVS 图像视觉伺服")
    print("="*60)
    print(f"期望特征: u={DESIRED_U}, v={DESIRED_V}, area={DESIRED_AREA}")
    print("\n操作说明:")
    print("  按住 g: 启动 IBVS 控制")
    print("  松开 g: 停止控制")
    print("  q: 退出程序")
    print("="*60 + "\n")

    # ── pynput 键盘监听 ──────────────────────────────────────────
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

    # ── IBVS 控制线程 ────────────────────────────────────────────
    stop_ctrl = threading.Event()
    actual_velocity = [np.zeros(6)]  # 平滑后的实际速度

    def ibvs_control_loop():
        while not stop_ctrl.is_set():
            t0 = time.time()

            with lock:
                following = g_pressed[0]
                features = current_features[0]

            if following and features is not None:
                u, v, area, Z = features

                # 计算图像特征误差
                e_u = u - DESIRED_U
                e_v = v - DESIRED_V
                e_area = area - DESIRED_AREA

                error = np.array([e_u, e_v, e_area])

                # 归一化坐标 (相对于主点)
                u_norm = u - cx
                v_norm = v - cy

                # 计算图像雅可比矩阵
                L_s = compute_image_jacobian(u_norm, v_norm, Z, fx, fy)

                # 使用阻尼伪逆求解相机速度
                L_s_pinv = compute_damped_pseudoinverse(L_s, DAMPING_BASE)
                v_camera_target = -LAMBDA_GAIN * L_s_pinv @ error

                # 限制相机速度
                v_camera_target[:3] = np.clip(v_camera_target[:3], -MAX_VEL_CART, MAX_VEL_CART)
                v_camera_target[3:] = np.clip(v_camera_target[3:], -MAX_VEL_JOINT, MAX_VEL_JOINT)

                # 速度平滑 (指数平滑)
                actual_velocity[0] = (actual_velocity[0] +
                                     (v_camera_target - actual_velocity[0]) * SMOOTH_ALPHA)

                # 转换到 TCP 速度
                v_tcp = camera_velocity_to_tcp(actual_velocity[0], T_tcp_camera)

                # 获取当前末端姿态并转换到世界坐标系 (Pinocchio 雅可比需要世界坐标系速度)
                current_fk = robot.forward_kinematics()
                current_rotation = np.array(current_fk['rotation'])
                v_world = np.zeros(6)
                v_world[0:3] = current_rotation @ v_tcp[0:3]
                v_world[3:6] = current_rotation @ v_tcp[3:6]

                # 获取机器人雅可比
                current_joints = robot.get_current_pos()

                # 尝试使用 Pinocchio 计算雅可比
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
                    # 计算可操作度
                    manipulability = compute_manipulability(J_robot)

                    # 自适应阻尼
                    if DAMPING_ADAPTIVE:
                        manip_threshold = 0.01
                        if manipulability < manip_threshold:
                            # 接近奇异,增大阻尼并减速
                            damping = DAMPING_BASE * (1.0 + (manip_threshold - manipulability) * 100)
                            speed_scale = max(0.1, manipulability / manip_threshold)
                            v_world_scaled = v_world * speed_scale
                        else:
                            damping = DAMPING_BASE
                            v_world_scaled = v_world
                    else:
                        damping = DAMPING_BASE
                        v_world_scaled = v_world

                    # 使用阻尼伪逆求解关节速度
                    J_damp = compute_damped_pseudoinverse(J_robot, damping)
                    joint_vel = J_damp @ v_world_scaled

                    # 限制关节速度
                    joint_vel = np.clip(joint_vel, -MAX_VEL_JOINT, MAX_VEL_JOINT)

                    # 发送速度控制命令
                    robot.Joint_Vel(joint_vel.tolist())
            else:
                # 未跟随时停止并重置平滑速度
                actual_velocity[0] = np.zeros(6)
                robot.Joint_Vel([0.0] * robot.motor_count)

            elapsed = time.time() - t0
            remaining = CTRL_RATE - elapsed
            if remaining > 0:
                time.sleep(remaining)

    ctrl_thread = threading.Thread(target=ibvs_control_loop, daemon=True)
    ctrl_thread.start()

    # ── 相机主循环 ───────────────────────────────────────────────
    cv2.namedWindow('IBVS Control', cv2.WINDOW_NORMAL)
    cv2.resizeWindow('IBVS Control', 640, 480)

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

            # 找到最近的目标
            active = []
            for t in tracks:
                if t['lost'] == 0:
                    depth_m = get_median_depth(depth_frame, t['cx'], t['cy'],
                                               depth_scale, min_depth_units, max_depth_units)
                    if depth_m > 0:
                        t['depth'] = depth_m
                        active.append(t)

            nearest = min(active, key=lambda t: t['depth']) if active else None

            # 更新共享特征
            with lock:
                if nearest:
                    area = np.pi * nearest['r']**2
                    current_features[0] = [nearest['cx'], nearest['cy'], area, nearest['z3d']]
                else:
                    current_features[0] = None

            # 显示
            display = color_image.copy()
            draw_results(display, tracks, nearest)

            # 绘制期望位置
            cv2.circle(display, (DESIRED_U, DESIRED_V), 5, (0, 255, 0), 2)
            cv2.circle(display, (DESIRED_U, DESIRED_V), int(np.sqrt(DESIRED_AREA/np.pi)), (0, 255, 0), 2)

            with lock:
                following = g_pressed[0]

            status = "IBVS ACTIVE" if following else "HOLD (press g to start)"
            color = (0, 255, 0) if following else (0, 200, 255)
            cv2.putText(display, status, (10, HEIGHT - 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

            if nearest:
                area = np.pi * nearest['r']**2
                error_u = nearest['cx'] - DESIRED_U
                error_v = nearest['cy'] - DESIRED_V
                error_a = area - DESIRED_AREA
                cv2.putText(display,
                            f"Error: u={error_u:.1f} v={error_v:.1f} area={error_a:.0f}",
                            (10, HEIGHT - 15),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)

            cv2.imshow('IBVS Control', display)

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
