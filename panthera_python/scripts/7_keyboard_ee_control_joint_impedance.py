#!/usr/bin/env python3
"""
键盘末端执行器控制 - pygame 三线程异步版 (Keyboard EE Control - pygame Async)

架构:
  键盘线程 (50Hz)   ── pygame key.get_pressed() 检测按键状态，推送增量命令到 ik_queue
  IK 线程           ── 消费 ik_queue，计算逆运动学，更新共享 q_des
  控制线程 (1000Hz) ── 关节阻抗控制，时序严格，不受 IK 耗时影响

pygame 优势:
  - key.get_pressed() 直接读硬件按键状态，无 OS key-repeat 初始延迟
  - 长按立即连续响应，无卡顿；松键立即停止，无残余移动

【注意】需要将焦点切换到弹出的 pygame 小窗口，键盘输入才会生效

位置控制 (基坐标系, 1mm × 50Hz = 5cm/s):
  W / S  →  X轴 前进 / 后退
  A / D  →  Y轴 左移 / 右移
  Q / E  →  Z轴 上升 / 下降

姿态控制 (末端坐标系, 0.04° × 50Hz = 2°/s):
  I / K  →  绕Y轴 俯仰 (Pitch) +/-
  J / L  →  绕Z轴 偏航 (Yaw)   +/-
  U / O  →  绕X轴 横滚 (Roll)  +/-

夹爪控制 (连续按住，到达限位后不再更新):
  Z      →  夹爪关闭
  X      →  夹爪张开

其他:
  Space  →  打印当前末端位姿
  R      →  回到初始位置
  Esc    →  退出程序
"""
import queue
import time
import threading
import numpy as np
from scipy.spatial.transform import Rotation as R
import pygame
from Panthera_lib import Panthera

# ─── 控制参数 ────────────────────────────────────────────────
POS_STEP      = 0.001   # 每帧位移步长 (m)
ROT_STEP      = 0.1    # 每帧旋转步长 (度)
CTRL_FREQ_IMP = 1500    # 阻抗控制线程频率 (Hz)
CTRL_FREQ_KEY = 200      # 键盘轮询频率 (Hz)

MAX_TORQUE = [21.0, 36.0, 36.0, 21.0, 10.0, 10.0]
JOINT_VEL  = [0.5] * 6

# ─── 关节阻抗控制参数 ─────────────────────────────────────────
# τ = K*(q_des − q) + B*(0 − dq) + G + f
IMP_K         = np.array([20.0,  25.0, 25.0,  20.0,  10.0, 5.0])
IMP_B         = np.array([1,   1.0,  1.0,   0.8,   0.4, 0.2])
IMP_TAU_LIMIT = np.array([10.0, 20.0, 20.0,  10.0,   5.0, 5.0])
IMP_Fc        = np.array([0.05, 0.05, 0.05,  0.05,   0.0, 0.0])
IMP_Fv        = np.array([0.03, 0.03, 0.03,  0.03,   0.0, 0.0])
IMP_VEL_THRESH = 0.02

# ─── 夹爪控制参数 ─────────────────────────────────────────────
GRIPPER_STEP        = 0.02   # 键盘每帧步长 (rad)，200Hz × 0.02 ≈ 4 rad/s 最大速度
GRIPPER_KP          = 8.0    # 位置刚度
GRIPPER_KD          = 0.5    # 速度阻尼
GRIPPER_MIN_DEFAULT = 0.0
GRIPPER_MAX_DEFAULT = 1.6

# 初始末端工作位姿
HOME_POS       = [0.24, 0.0, 0.15]
HOME_ROT_EULER = (0.0, np.pi / 2, 0.0)  # 末端指向前方


# ─── 工具函数 ────────────────────────────────────────────────

def print_pose(pos, rot, label: str = "末端位姿"):
    euler = R.from_matrix(rot).as_euler('xyz', degrees=True)
    print(f"\n[{label}]")
    print(f"  位置 (m):  X={pos[0]:+.4f}  Y={pos[1]:+.4f}  Z={pos[2]:+.4f}")
    print(f"  姿态 (°):  Roll={euler[0]:+.1f}  Pitch={euler[1]:+.1f}  Yaw={euler[2]:+.1f}")


# ─── 主程序 ──────────────────────────────────────────────────

def main():
    print("""
╔══════════════════════════════════════════════════════════╗
║  键盘末端执行器控制 - pygame 三线程异步版                ║
╠══════════════════════════════════════════════════════════╣
║  位置控制 (基坐标系):                                    ║
║    W / S   →  X轴 前进 / 后退                           ║
║    A / D   →  Y轴 左移 / 右移                           ║
║    Q / E   →  Z轴 上升 / 下降                           ║
╠══════════════════════════════════════════════════════════╣
║  姿态控制 (末端坐标系):                                  ║
║    I / K   →  绕Y轴 俯仰 (Pitch) +/-                   ║
║    J / L   →  绕Z轴 偏航 (Yaw)   +/-                   ║
║    U / O   →  绕X轴 横滚 (Roll)  +/-                   ║
╠══════════════════════════════════════════════════════════╣
║  夹爪控制 (连续按住，到达限位后不再更新):                ║
║    Z       →  夹爪关闭                                   ║
║    X       →  夹爪张开                                   ║
╠══════════════════════════════════════════════════════════╣
║  其他:                                                   ║
║    Space   →  打印当前末端位姿                           ║
║    R       →  回到初始位置                               ║
║    Esc     →  退出程序                                   ║
╚══════════════════════════════════════════════════════════╝
【注意】请将焦点切换到弹出的 pygame 窗口，键盘输入才会生效
""")

    # ── 初始化 pygame ────────────────────────────────────────
    pygame.init()
    screen = pygame.display.set_mode((480, 92))
    pygame.display.set_caption("EE Ctrl — focus here!")
    font = pygame.font.SysFont(None, 22)

    # ── 初始化机器人 ─────────────────────────────────────────
    robot    = Panthera()
    zero_pos = [0.0] * robot.motor_count
    _z6      = [0.0] * 6

    # 1. 回零位
    print("初始化: 关节回零位...")
    robot.Joint_Pos_Vel(zero_pos, JOINT_VEL, MAX_TORQUE, iswait=True)
    time.sleep(0.5)

    # 2. 移动到初始工作位置
    home_rot    = robot.rotation_matrix_from_euler(*HOME_ROT_EULER)
    init_joints = robot.inverse_kinematics(HOME_POS, home_rot, robot.get_current_pos())
    if init_joints is None:
        print("[警告] 初始位置 IK 失败，保持零位作为起点")
    else:
        print(f"移动到初始末端位置: {HOME_POS}")
        robot.moveJ(init_joints, duration=3.0, max_tqu=MAX_TORQUE, iswait=True)
    time.sleep(0.5)

    # 3. 读取初始状态
    fk         = robot.forward_kinematics()
    target_pos = np.array(fk['position'])
    target_rot = np.array(fk['rotation'])
    print_pose(target_pos, target_rot, "初始末端位姿")

    # 夹爪限位（优先读配置文件，否则用默认值）
    gripper_min = robot.gripper_limits['lower'] if robot.gripper_limits else GRIPPER_MIN_DEFAULT
    gripper_max = robot.gripper_limits['upper'] if robot.gripper_limits else GRIPPER_MAX_DEFAULT
    print(f"夹爪限位: [{gripper_min:.2f}, {gripper_max:.2f}] rad  (Z=关, X=开)")

    # ── 线程间共享状态 ───────────────────────────────────────
    lock         = threading.Lock()
    q_des        = np.array(robot.get_current_pos())   # IK 线程写，控制线程读
    q_cur_cache  = q_des.copy()                         # 控制线程写，IK 线程读（初始猜测）
    # 夹爪目标（rad）：键盘线程写，控制线程读，到限位后不再更新
    gripper_des  = float(np.clip(robot.get_current_pos_gripper(), gripper_min, gripper_max))
    ctrl_enabled = threading.Event()   # set=运行，clear=暂停（moveJ 期间）
    stop_event   = threading.Event()   # set=全部退出
    ctrl_enabled.set()

    # maxsize=1：若 IK 来不及处理，丢弃最新命令，避免积压
    ik_queue   = queue.Queue(maxsize=1)
    warn_queue = queue.Queue()

    rot_step_rad = np.radians(ROT_STEP)

    PYGAME_KEY_MAP = {
        pygame.K_w: (np.array([ POS_STEP,  0,  0]),  None),
        pygame.K_s: (np.array([-POS_STEP,  0,  0]),  None),
        pygame.K_a: (np.array([0,  POS_STEP,  0]),  None),
        pygame.K_d: (np.array([0, -POS_STEP,  0]),  None),
        pygame.K_q: (np.array([0,  0,  POS_STEP]),  None),
        pygame.K_e: (np.array([0,  0, -POS_STEP]),  None),
        pygame.K_i: (np.zeros(3), ( 0,  rot_step_rad,  0)),
        pygame.K_k: (np.zeros(3), ( 0, -rot_step_rad,  0)),
        pygame.K_j: (np.zeros(3), ( 0,  0,  rot_step_rad)),
        pygame.K_l: (np.zeros(3), ( 0,  0, -rot_step_rad)),
        pygame.K_u: (np.zeros(3), ( rot_step_rad,  0,  0)),
        pygame.K_o: (np.zeros(3), (-rot_step_rad,  0,  0)),
    }

    # ── 阻抗控制线程（1000Hz，严格时序）────────────────────
    def impedance_loop():
        dt = 1.0 / CTRL_FREQ_IMP
        while not stop_event.is_set():
            t0 = time.time()
            if ctrl_enabled.is_set():
                q  = np.array(robot.get_current_pos())
                dq = np.array(robot.get_current_vel())
                with lock:
                    q_cur_cache[:] = q
                    target  = q_des.copy()
                    g_des   = gripper_des
                tor_imp = IMP_K * (target - q) + IMP_B * (-dq)
                tor_gra = np.array(robot.get_Gravity())
                tor_fri = np.array(robot.get_friction_compensation(
                    dq, IMP_Fc, IMP_Fv, IMP_VEL_THRESH))
                tor = np.clip(tor_imp + tor_gra + tor_fri, -IMP_TAU_LIMIT, IMP_TAU_LIMIT)
                # 夹爪指令写入电机缓冲区，随机械臂 motor_send_cmd 一起发出（无额外发包）
                robot.Motors[robot.gripper_id - 1].pos_vel_tqe_kp_kd(
                    g_des, 0.0, 0.0, GRIPPER_KP, GRIPPER_KD)
                robot.pos_vel_tqe_kp_kd(_z6, _z6, tor, _z6, _z6)
            elapsed = time.time() - t0
            remaining = dt - elapsed
            if remaining > 0:
                time.sleep(remaining)

    # ── IK 工作线程 ──────────────────────────────────────────
    # ik_state 只由 IK 线程读写，无需加锁
    ik_state = {'pos': target_pos.copy(), 'rot': target_rot.copy()}

    def ik_worker():
        while not stop_event.is_set():
            try:
                cmd = ik_queue.get(timeout=0.1)
            except queue.Empty:
                continue

            if cmd[0] == 'move':
                _, delta_pos, rot_euler = cmd
                new_pos = ik_state['pos'] + delta_pos

                if rot_euler is not None:
                    new_rot = ik_state['rot'] @ robot.rotation_matrix_from_euler(*rot_euler)
                    # SVD 重正交化，防止浮点累积误差使旋转矩阵漂移出 SO(3)
                    U, _, Vt = np.linalg.svd(new_rot)
                    new_rot = U @ Vt
                else:
                    new_rot = ik_state['rot']

                # 用上一次 IK 目标（而非实际位置）作初始猜测，保证解连续
                with lock:
                    q_init = q_des.copy()
                joint_angles = robot.inverse_kinematics(new_pos, new_rot, q_init)

                if joint_angles is not None:
                    ik_state['pos'] = new_pos
                    ik_state['rot'] = new_rot
                    with lock:
                        q_des[:] = joint_angles
                else:
                    warn_queue.put(
                        f"[警告] IK 失败，目标 "
                        f"[{new_pos[0]:.3f}, {new_pos[1]:.3f}, {new_pos[2]:.3f}] "
                        f"超出工作空间，运动已停止"
                    )

            elif cmd[0] == 'reset':
                _, new_pos, new_rot = cmd
                ik_state['pos'] = new_pos.copy()
                ik_state['rot'] = new_rot.copy()

    ctrl_thread = threading.Thread(target=impedance_loop, daemon=True)
    ik_thread   = threading.Thread(target=ik_worker,      daemon=True)
    ctrl_thread.start()
    ik_thread.start()

    print("\n开始键盘控制（请将焦点切换到 pygame 窗口）...\n")

    clock = pygame.time.Clock()

    try:
        running = True
        while running:
            # ── 处理 pygame 事件（单次触发动作）────────────
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False

                elif event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_ESCAPE:
                        running = False

                    elif event.key == pygame.K_SPACE:
                        with lock:
                            q_snap = q_cur_cache.copy()
                        fk = robot.forward_kinematics(q_snap)
                        print_pose(fk['position'], fk['rotation'], "当前末端位姿")

                    elif event.key == pygame.K_r:
                        ctrl_enabled.clear()
                        print("\n回到初始位置...")
                        home_q = init_joints if init_joints is not None else zero_pos
                        robot.moveJ(home_q, duration=2.0, max_tqu=MAX_TORQUE, iswait=True)
                        with lock:
                            q_des[:] = robot.get_current_pos()
                        fk = robot.forward_kinematics()
                        new_pos = np.array(fk['position'])
                        new_rot = np.array(fk['rotation'])
                        # 清空 ik_queue 并同步 IK 状态
                        while not ik_queue.empty():
                            try: ik_queue.get_nowait()
                            except queue.Empty: break
                        ik_queue.put(('reset', new_pos, new_rot))
                        print_pose(new_pos, new_rot, "已回到初始位置")
                        ctrl_enabled.set()

            # ── 打印 IK 警告（在终端显示）──────────────────
            while not warn_queue.empty():
                try:
                    print(warn_queue.get_nowait())
                except queue.Empty:
                    break

            # ── 持续按键检测 → 推送 IK 任务 ─────────────────
            # get_pressed() 直接读硬件状态，无 OS key-repeat 延迟
            if ctrl_enabled.is_set():
                keys = pygame.key.get_pressed()
                # 合并同帧内所有按键的位移增量（支持对角线移动）
                combined_pos   = np.zeros(3)
                first_rot_euler = None
                any_pressed    = False

                for k, (delta_pos, rot_euler) in PYGAME_KEY_MAP.items():
                    if keys[k]:
                        combined_pos += delta_pos
                        if rot_euler is not None and first_rot_euler is None:
                            first_rot_euler = rot_euler
                        any_pressed = True

                if any_pressed:
                    try:
                        ik_queue.put_nowait(('move', combined_pos, first_rot_euler))
                    except queue.Full:
                        pass  # IK 仍在计算上一帧，跳过本帧（不积压）

                # ── 夹爪控制（Z=关, X=开；到限位后不再更新）──
                if keys[pygame.K_z] or keys[pygame.K_x]:
                    with lock:
                        if keys[pygame.K_z]:
                            gripper_des = max(gripper_min, gripper_des - GRIPPER_STEP)
                        if keys[pygame.K_x]:
                            gripper_des = min(gripper_max, gripper_des + GRIPPER_STEP)

            # ── pygame 窗口刷新 ─────────────────────────────
            screen.fill((20, 20, 20))
            screen.blit(font.render(
                "W/S/A/D/Q/E  I/K/J/L/U/O  Space  R  Esc",
                True, (160, 210, 160)), (10, 8))
            screen.blit(font.render(
                "Gripper:  Z=关闭  X=张开",
                True, (160, 200, 240)), (10, 34))
            with lock:
                g_disp = gripper_des
            g_act  = robot.get_current_pos_gripper()
            g_pct  = (g_disp - gripper_min) / max(gripper_max - gripper_min, 1e-6) * 100
            screen.blit(font.render(
                f"des:{g_disp:.3f}  act:{g_act:.3f}  {g_pct:.0f}%"
                f"  [{gripper_min:.2f}~{gripper_max:.2f}]",
                True, (160, 200, 240)), (10, 58))
            pygame.display.flip()

            clock.tick(CTRL_FREQ_KEY)

    finally:
        stop_event.set()
        ctrl_thread.join(timeout=1.0)
        ik_thread.join(timeout=1.0)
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
