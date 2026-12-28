#!/usr/bin/env python3
"""
键盘笛卡尔空间阻抗控制 — 水平极坐标版 (Polar Cartesian Impedance Control)

基于 11_keyboard_cartesian_impedance_control.py，增加水平极坐标 wrapper。

架构：双线程
  控制线程 (2000Hz) ── FK + 解析 Jacobian + 笛卡尔阻抗 → 关节力矩
  键盘线程 (250Hz)  ── pygame 检测按键，通过极坐标更新笛卡尔目标位姿 x_des

水平极坐标键盘映射：
  W/S: 径向移动（远离/靠近基座中心），朝向不变
  A/D: 绕基座 Z 轴旋转，位置和朝向同步旋转
  Q/E: 垂直升降（与原版一致）

控制律：
  e_x = [p_des - p ; orientation_error_axis_angle(R_des, R)]
  ẋ   = J(q) * dq
  F   = K_cart * e_x - B_cart * ẋ
  τ   = J^T(JJ^T + λ²I)^{-1} F + G(q) + f(dq) - B_joint * dq

键盘控制（水平极坐标）：
  位置: W/S=径向(远离/靠近基座)  A/D=绕Z轴(逆时针/顺时针)  Q/E=垂直
  姿态 (末端坐标系): I/K=Pitch  J/L=Yaw  U/O=Roll
  夹爪: Z=关闭  X=张开
  Space=打印目标位姿  R=回初始  Esc=退出
"""
import time
import threading
import numpy as np
from scipy.spatial.transform import Rotation as Rot
import pinocchio as pin
import pygame
from Panthera_lib import Panthera

# ─── 控制参数（移植自 C++ pure_cartesian_impedance_control.cpp）──────
POS_STEP        = 0.001             # 键盘每帧位移步长 (m)
ROT_STEP        = 0.2               # 键盘每帧旋转步长 (度)
POLAR_ANGLE_MAX = np.radians(0.5)   # 极坐标旋转最大角度步长 (rad/frame)，防止 r≈0 时跳变
CTRL_FREQ_IMP = 500    # 控制线程频率 (Hz)
CTRL_FREQ_KEY = 250     # 键盘线程频率 (Hz)

MAX_TORQUE = [21.0, 36.0, 36.0, 21.0, 10.0, 10.0]
JOINT_VEL  = [0.5] * 6

# 笛卡尔空间刚度（降低并均匀化，避免 J^T 放大导致抖动）
K_POS = np.array([20.0, 20.0, 60.0])     # N/m，原 [10,20,30]
K_ROT = np.array([20.0, 30.0, 40.0])     # Nm/rad，原 [10,20,20]，大幅降低
K_CART = np.concatenate([K_POS, K_ROT])

# 笛卡尔空间阻尼（尽量小！大值会通过 J^T@B@J 双重放大速度噪声导致抖动）
B_POS = np.array([0.01, 0.01, 0.01])     # N·s/m，仅提供微量笛卡尔阻尼
B_ROT = np.array([0.01, 0.01, 0.01])     # Nm·s/rad，主要阻尼由 JOINT_DAMPING 承担
B_CART = np.concatenate([B_POS, B_ROT])

# DLS 奇异位形正则化参数
LAMBDA_DAMP = 0.05

# 关节力矩限幅
TAU_LIMIT = np.array([20.0, 30.0, 30.0, 20.0, 10.0, 10.0])

# 关节空间阻尼（主要阻尼来源，直接抑制关节速度，不经过 J^T 放大）
# 大关节承受力大→阻尼可高，小关节力矩限幅小→阻尼需低
JOINT_DAMPING = np.array([2, 2, 2, 2, 0.8, 0.6])

# 关节摩擦补偿
IMP_Fc         = np.array([0.05, 0.05, 0.05, 0.05, 0.01, 0.01])
IMP_Fv         = np.array([0.03, 0.03, 0.03, 0.03, 0.01, 0.01])
IMP_VEL_THRESH = 0.02

# 工具偏置
TOOL_OFFSET = np.array([0.165, 0.0, 0.0])

# 夹爪控制参数
GRIPPER_STEP        = 0.02
GRIPPER_KP          = 8.0
GRIPPER_KD          = 0.5
GRIPPER_MIN_DEFAULT = 0.0
GRIPPER_MAX_DEFAULT = 1.6

# 初始末端工作位姿
HOME_POS       = [0.24, 0.0, 0.15]
HOME_ROT_EULER = (0.0, np.pi / 2, 0.0)


# ─── 数学工具 ────────────────────────────────────────────────

def skew(v):
    """反对称矩阵 [v]×"""
    return np.array([[0.0, -v[2], v[1]],
                     [v[2], 0.0, -v[0]],
                     [-v[1], v[0], 0.0]])


def orientation_error_axis_angle(R_des, R_cur):
    """
    姿态误差（轴角法），与 C++ 版 computeOrientationError() 完全一致。

    R_err = R_cur^T @ R_des → angle*axis (当前系) → R_cur 转到世界系
    """
    R_err = R_cur.T @ R_des
    rot = Rot.from_matrix(R_err)
    rotvec = rot.as_rotvec()
    return R_cur @ rotvec


def _build_pin_q(robot, joint_angles):
    """将关节角数组转换为 pinocchio q 向量。"""
    q = np.zeros(robot.model.nq)
    for i, name in enumerate(robot.joint_names):
        jid = robot.model.getJointId(name)
        q[robot.model.joints[jid].idx_q] = joint_angles[i]
    return q


def compute_fk_and_jacobian(robot, data, joint_angles):
    """
    一次 pinocchio 调用同时返回 TCP 位姿 + 解析 Jacobian（含工具偏移修正）。
    """
    q = _build_pin_q(robot, joint_angles)
    pin.computeJointJacobians(robot.model, data, q)

    last_jid = robot.model.getJointId(robot.joint_names[-1])
    T_last = data.oMi[last_jid]
    R_last = T_last.rotation
    p_last = T_last.translation

    r_world = R_last @ TOOL_OFFSET
    p_tcp = (p_last + r_world).copy()
    R_tcp = R_last.copy()

    J_full = pin.getJointJacobian(
        robot.model, data, last_jid,
        pin.ReferenceFrame.LOCAL_WORLD_ALIGNED
    )

    J_tcp = J_full.copy()
    J_tcp[:3, :] -= skew(r_world) @ J_full[3:, :]

    cols = [robot.model.joints[robot.model.getJointId(n)].idx_v
            for n in robot.joint_names]
    J6 = J_tcp[:, cols]

    return p_tcp, R_tcp, J6


def print_pose(pos, rot, label="末端位姿"):
    euler = Rot.from_matrix(rot).as_euler('xyz', degrees=True)
    print(f"\n[{label}]")
    print(f"  位置 (m):  X={pos[0]:+.4f}  Y={pos[1]:+.4f}  Z={pos[2]:+.4f}")
    print(f"  姿态 (°):  Roll={euler[0]:+.1f}  Pitch={euler[1]:+.1f}  Yaw={euler[2]:+.1f}")


# ─── 主程序 ──────────────────────────────────────────────────

def main():
    print("""
╔══════════════════════════════════════════════════════════════╗
║  键盘笛卡尔阻抗控制（水平极坐标 + 轴角法）                    ║
╠══════════════════════════════════════════════════════════════╣
║  位置控制 (水平极坐标):                                      ║
║    W / S   →  径向 远离 / 靠近 基座                          ║
║    A / D   →  绕基座Z轴 逆时针 / 顺时针（朝向同步）          ║
║    Q / E   →  Z轴 上升 / 下降                               ║
╠══════════════════════════════════════════════════════════════╣
║  姿态控制 (末端坐标系):                                      ║
║    I / K   →  绕Y轴 俯仰 (Pitch) +/-                       ║
║    J / L   →  绕Z轴 偏航 (Yaw)   +/-                       ║
║    U / O   →  绕X轴 横滚 (Roll)  +/-                       ║
╠══════════════════════════════════════════════════════════════╣
║  其他:                                                       ║
║    Z / X   →  夹爪 关闭 / 张开                              ║
║    Space   →  打印当前笛卡尔目标位姿                         ║
║    R       →  回到初始位置                                   ║
║    Esc     →  退出程序                                       ║
╚══════════════════════════════════════════════════════════════╝
【注意】请将焦点切换到弹出的 pygame 窗口
""")

    # ── 初始化 pygame ────────────────────────────────────────
    pygame.init()
    screen = pygame.display.set_mode((520, 160))
    pygame.display.set_caption("Cartesian Impedance (Polar) — focus here!")
    font = pygame.font.SysFont(None, 22)

    # ── 初始化机器人 ─────────────────────────────────────────
    robot = Panthera()
    zero_pos = [0.0] * robot.motor_count
    _z6 = [0.0] * 6

    ctrl_data = robot.model.createData()

    # 1. 回零位
    print("初始化: 关节回零位...")
    robot.Joint_Pos_Vel(zero_pos, JOINT_VEL, MAX_TORQUE, iswait=True)
    time.sleep(0.5)

    # 2. 移动到初始位姿
    home_rot = robot.rotation_matrix_from_euler(*HOME_ROT_EULER)
    init_joints = robot.inverse_kinematics(HOME_POS, home_rot, robot.get_current_pos())
    if init_joints is None:
        print("[警告] 初始位置 IK 失败，保持零位")
    else:
        print(f"移动到初始关节位置，末端目标: {HOME_POS}")
        robot.moveJ(init_joints, duration=3.0, max_tqu=MAX_TORQUE, iswait=True)
    time.sleep(0.5)

    # 3. 末端沿 Z 轴上升 0.1m
    fk_after_home = robot.forward_kinematics()
    p_lift = np.array(fk_after_home['position'])
    R_lift = np.array(fk_after_home['rotation'])
    p_lift[2] += 0.1

    print(f"末端沿 Z 轴上升 0.1m，目标 Z = {p_lift[2]:.3f} m ...")
    success = robot.moveL(
        target_position=p_lift,
        target_rotation=R_lift,
        duration=2.0,
        use_spline=True
    )
    if not success:
        print("[警告] moveL 上升失败，以当前位置作为笛卡尔控制起点")
    time.sleep(0.5)

    # 4. 读取当前位姿作为笛卡尔目标初值
    q0 = np.array(robot.get_current_pos())
    p0, R0, _ = compute_fk_and_jacobian(robot, robot.data, q0)
    print_pose(p0, R0, "笛卡尔阻抗控制起始位姿（轴角法）")

    # 夹爪限位
    gripper_min = robot.gripper_limits['lower'] if robot.gripper_limits else GRIPPER_MIN_DEFAULT
    gripper_max = robot.gripper_limits['upper'] if robot.gripper_limits else GRIPPER_MAX_DEFAULT
    print(f"夹爪限位: [{gripper_min:.2f}, {gripper_max:.2f}] rad")

    # ── 线程间共享状态 ───────────────────────────────────────
    lock = threading.Lock()
    x_des_pos = p0.copy()
    x_des_rot = R0.copy()
    gripper_des = float(np.clip(robot.get_current_pos_gripper(), gripper_min, gripper_max))
    ctrl_enabled = threading.Event()
    stop_event = threading.Event()
    ctrl_enabled.set()

    disp_err = np.zeros(6)
    disp_gripper = np.zeros(2)
    disp_lock = threading.Lock()

    # ── 笛卡尔阻抗控制线程 ──────────────────────────────────
    def impedance_loop():
        dt = 1.0 / CTRL_FREQ_IMP
        while not stop_event.is_set():
            t0 = time.time()

            if ctrl_enabled.is_set():
                q = np.array(robot.get_current_pos())
                dq = np.array(robot.get_current_vel())

                # FK + Jacobian
                p_cur, R_cur, J = compute_fk_and_jacobian(robot, ctrl_data, q)

                with lock:
                    p_des = x_des_pos.copy()
                    R_des = x_des_rot.copy()
                    g_des = gripper_des

                # 6D 笛卡尔误差（轴角法姿态误差，与 C++ 版一致）
                e_pos = p_des - p_cur
                e_rot = orientation_error_axis_angle(R_des, R_cur)
                e_x = np.concatenate([e_pos, e_rot])

                # 笛卡尔速度
                dx = J @ dq

                # 笛卡尔弹簧-阻尼力: F = K * e_x - B * ẋ
                F = K_CART * e_x - B_CART * dx

                # DLS 阻尼最小二乘映射
                JJT = J @ J.T
                alpha = np.linalg.solve(JJT + LAMBDA_DAMP**2 * np.eye(6), F)
                tor_cart = J.T @ alpha

                # 关节空间阻尼（直接抑制关节速度，不经过 J^T 放大）
                tor_joint_damp = -JOINT_DAMPING * dq

                # 重力 + 摩擦补偿
                tor_gra = np.array(robot.get_Gravity())
                tor_fri = np.array(robot.get_friction_compensation(
                    dq, IMP_Fc, IMP_Fv, IMP_VEL_THRESH))

                tor = np.clip(tor_cart + tor_joint_damp + tor_gra + tor_fri,
                              -TAU_LIMIT, TAU_LIMIT)

                # 夹爪 + 机械臂力矩命令
                robot.Motors[robot.gripper_id - 1].pos_vel_tqe_kp_kd(
                    g_des, 0.0, 0.0, GRIPPER_KP, GRIPPER_KD)
                robot.pos_vel_tqe_kp_kd(_z6, _z6, tor.tolist(), _z6, _z6)

                # 更新显示缓冲
                g_actual = robot.get_current_pos_gripper()
                with disp_lock:
                    disp_err[:] = e_x
                    disp_gripper[:] = [g_des, g_actual]

            elapsed = time.time() - t0
            remaining = dt - elapsed
            if remaining > 0:
                time.sleep(remaining)

    ctrl_thread = threading.Thread(target=impedance_loop, daemon=True)
    ctrl_thread.start()

    print("\n开始键盘控制（请将焦点切换到 pygame 窗口）...\n")

    rot_step_rad = np.radians(ROT_STEP)
    # W/S/A/D 已改为极坐标处理，不在此 map 中
    PYGAME_KEY_MAP = {
        pygame.K_q: (np.array([0, 0, POS_STEP]), None),
        pygame.K_e: (np.array([0, 0, -POS_STEP]), None),
        pygame.K_i: (np.zeros(3), (0, rot_step_rad, 0)),
        pygame.K_k: (np.zeros(3), (0, -rot_step_rad, 0)),
        pygame.K_j: (np.zeros(3), (0, 0, rot_step_rad)),
        pygame.K_l: (np.zeros(3), (0, 0, -rot_step_rad)),
        pygame.K_u: (np.zeros(3), (rot_step_rad, 0, 0)),
        pygame.K_o: (np.zeros(3), (-rot_step_rad, 0, 0)),
    }

    clock = pygame.time.Clock()

    try:
        running = True
        while running:
            # ── 事件处理 ──────────────────────────────────────
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False

                elif event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_ESCAPE:
                        running = False

                    elif event.key == pygame.K_SPACE:
                        with lock:
                            p_print = x_des_pos.copy()
                            R_print = x_des_rot.copy()
                        print_pose(p_print, R_print, "当前笛卡尔目标位姿")

                    elif event.key == pygame.K_r:
                        ctrl_enabled.clear()
                        print("\n回到初始位置...")
                        home_q = init_joints if init_joints is not None else zero_pos
                        robot.moveJ(home_q, duration=2.0, max_tqu=MAX_TORQUE, iswait=True)
                        q_now = np.array(robot.get_current_pos())
                        p_now, R_now, _ = compute_fk_and_jacobian(
                            robot, robot.data, q_now)
                        with lock:
                            x_des_pos[:] = p_now
                            x_des_rot[:] = R_now
                        print_pose(p_now, R_now, "已回到初始位置")
                        ctrl_enabled.set()

            # ── 持续按键 → 更新笛卡尔目标 ────────────────────
            if ctrl_enabled.is_set():
                keys = pygame.key.get_pressed()
                combined_pos = np.zeros(3)
                first_rot_euler = None
                any_pressed = False

                for k, (dp, rot_euler) in PYGAME_KEY_MAP.items():
                    if keys[k]:
                        combined_pos += dp
                        if rot_euler is not None and first_rot_euler is None:
                            first_rot_euler = rot_euler
                        any_pressed = True

                # ── 极坐标处理 (W/S=径向, A/D=绕Z轴旋转) ──────
                with lock:
                    px, py = x_des_pos[0], x_des_pos[1]
                r_horiz = np.hypot(px, py)

                if keys[pygame.K_a] or keys[pygame.K_d]:
                    # A/D: 绕基座 Z 轴旋转位置 + 朝向
                    dtheta = POS_STEP / max(r_horiz, 0.01)
                    dtheta = min(dtheta, POLAR_ANGLE_MAX)
                    if keys[pygame.K_d]:
                        dtheta = -dtheta
                    c, s = np.cos(dtheta), np.sin(dtheta)
                    Rz = np.array([[c, -s, 0.0],
                                   [s,  c, 0.0],
                                   [0.0, 0.0, 1.0]])
                    with lock:
                        x_des_pos[:] = Rz @ x_des_pos
                        x_des_rot[:] = Rz @ x_des_rot
                    any_pressed = True

                if keys[pygame.K_w] or keys[pygame.K_s]:
                    # W/S: 沿水平径向移动（朝向不变）
                    if r_horiz > 0.001:
                        radial_dir = np.array([px, py, 0.0]) / r_horiz
                    else:
                        radial_dir = np.array([1.0, 0.0, 0.0])
                    dr = POS_STEP if keys[pygame.K_w] else -POS_STEP
                    with lock:
                        x_des_pos += dr * radial_dir
                    any_pressed = True

                if any_pressed:
                    with lock:
                        # Q/E 等非极坐标位移
                        x_des_pos += combined_pos
                        if first_rot_euler is not None:
                            dR = robot.rotation_matrix_from_euler(*first_rot_euler)
                            new_rot = x_des_rot @ dR
                            U, _, Vt = np.linalg.svd(new_rot)
                            x_des_rot[:] = U @ Vt

                # 夹爪控制
                if keys[pygame.K_z] or keys[pygame.K_x]:
                    with lock:
                        if keys[pygame.K_z]:
                            gripper_des = max(gripper_min, gripper_des - GRIPPER_STEP)
                        if keys[pygame.K_x]:
                            gripper_des = min(gripper_max, gripper_des + GRIPPER_STEP)

            # ── pygame 窗口刷新 ───────────────────────────────
            screen.fill((20, 20, 30))
            screen.blit(font.render(
                "W/S=radial  A/D=orbit  Q/E=Z  I/K/J/L/U/O  Z/X  R  Esc",
                True, (160, 190, 220)), (10, 6))

            with disp_lock:
                err_snap = disp_err.copy()
                g_snap = disp_gripper.copy()
            ep_mm = err_snap[:3] * 1000.0
            er_deg = np.degrees(err_snap[3:])
            ep_n = np.linalg.norm(ep_mm)
            er_n = np.linalg.norm(er_deg)

            def _err_color(val, lo, hi):
                if val < lo:  return (80, 220, 80)
                if val < hi:  return (220, 200, 60)
                return (220, 70, 70)

            screen.blit(font.render(
                f"Pos err(mm) X:{ep_mm[0]:+6.1f}  Y:{ep_mm[1]:+6.1f}  Z:{ep_mm[2]:+6.1f}  |e|:{ep_n:5.1f}",
                True, _err_color(ep_n, 3, 15)), (10, 36))
            screen.blit(font.render(
                f"Rot err(deg) X:{er_deg[0]:+6.1f}  Y:{er_deg[1]:+6.1f}  Z:{er_deg[2]:+6.1f}  |e|:{er_n:5.1f}",
                True, _err_color(er_n, 2, 8)), (10, 58))
            with lock:
                g_des_disp = gripper_des
                polar_pos = x_des_pos.copy()
            g_pct = (g_des_disp - gripper_min) / max(gripper_max - gripper_min, 1e-6) * 100
            polar_r = np.hypot(polar_pos[0], polar_pos[1])
            polar_theta = np.degrees(np.arctan2(polar_pos[1], polar_pos[0]))
            screen.blit(font.render(
                f"Gripper des:{g_des_disp:.3f} act:{g_snap[1]:.3f} {g_pct:.0f}%"
                f"   Polar r={polar_r:.3f}m  \u03b8={polar_theta:+.1f}\u00b0  z={polar_pos[2]:.3f}m",
                True, (160, 200, 240)), (10, 80))
            screen.blit(font.render(
                f"ctrl={'ON ' if ctrl_enabled.is_set() else 'OFF'}   "
                f"K_pos=[{K_POS[0]:.0f},{K_POS[1]:.0f},{K_POS[2]:.0f}]  "
                f"K_rot=[{K_ROT[0]:.0f},{K_ROT[1]:.0f},{K_ROT[2]:.0f}]  "
                f"Polar+AxisAngle",
                True, (130, 130, 150)), (10, 103))
            pygame.display.flip()

            clock.tick(CTRL_FREQ_KEY)

    finally:
        stop_event.set()
        ctrl_thread.join(timeout=1.0)
        pygame.quit()
        print("\n\n程序已退出（电机将保持当前位置直至超时掉电）")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n程序被中断")
    except Exception as e:
        print(f"\n错误: {e}")
        import traceback
        traceback.print_exc()
