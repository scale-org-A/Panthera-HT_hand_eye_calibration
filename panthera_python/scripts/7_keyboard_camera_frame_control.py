#!/usr/bin/env python3
"""
机械臂笛卡尔空间键盘控制程序（相机坐标系模式）

功能：
    1. 启动时机械臂缓慢移动到安全位置
    2. 使用键盘控制末端效应器在相机坐标系下移动
    3. 实时显示当前末端位置

坐标系说明：
    键盘输入的位移/旋转增量定义在相机坐标系下，
    通过手眼标定结果 T_tcp_camera 转换到基坐标系后执行 IK。

    转换关系：
        dp_base = R_base_tcp @ R_tcp_camera @ dp_camera
        dR_tcp  = R_tcp_camera @ dR_camera @ R_camera_tcp

    RealSense D405 相机坐标系：Z 朝前，X 朝右，Y 朝下

键盘控制（相机坐标系）：
    W/S: 相机 Z 轴前进/后退（靠近/远离相机正前方）
    A/D: 相机 X 轴左移/右移
    Q/E: 相机 Y 轴上移/下移
    1/2: 绕相机 X 轴旋转 (+/-)
    3/4: 绕相机 Y 轴旋转 (+/-)
    5/6: 绕相机 Z 轴旋转 (+/-)
    ESC: 退出程序

注意事项：
    - 需要 hand_eye_calibration.json 文件（与脚本同目录）
    - 由于逆运动学的多解和无解特征，在某些姿态下关节可能会突变
    - 建议在机械臂工作空间中心区域操作
    - 使用者应远离机械臂的工作空间
"""

import os
import json
import time
import numpy as np
from pynput import keyboard
from Panthera_lib import Panthera

# ─── 加载手眼标定 ────────────────────────────────────────────────
_CALIB_FILE = os.path.join(os.path.dirname(__file__), "hand_eye_calibration.json")
with open(_CALIB_FILE, 'r') as _f:
    _calib = json.load(_f)
T_tcp_camera = np.array(_calib["T_tcp_camera"])  # TCP -> Camera (4x4)
R_tcp_camera = T_tcp_camera[:3, :3]              # 旋转：TCP系 -> Camera系
R_camera_tcp = R_tcp_camera.T                    # 旋转：Camera系 -> TCP系（正交矩阵转置=逆）
print(f"已加载手眼标定: {_CALIB_FILE}")
print(f"  TCP->Camera 平移(m): [{T_tcp_camera[0,3]:.4f}, {T_tcp_camera[1,3]:.4f}, {T_tcp_camera[2,3]:.4f}]")

# ─── 全局变量 ────────────────────────────────────────────────────
target_position = np.array([0.24, 0.0, 0.15])
target_rotation = np.array([[0, 0, 1], [0, 1, 0], [-1, 0, 0]], dtype=float)
position_delta = 0.005  # 位置增量 5mm
rotation_delta = 0.03   # 旋转增量 约1.7度
running = True
position_changed = False


def _rot(axis, angle):
    """绕指定轴旋转矩阵，axis: 'x'/'y'/'z'"""
    c, s = np.cos(angle), np.sin(angle)
    if axis == 'x':
        return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
    elif axis == 'y':
        return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    else:
        return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def on_press(key):
    """键盘按下事件处理（相机坐标系）"""
    global target_position, target_rotation, running, position_changed

    if not (hasattr(key, 'char') and key.char):
        return

    c = key.char.lower()
    R_base_tcp = target_rotation  # 当前末端姿态旋转部分

    # ── 位置控制：相机坐标系增量 -> 基坐标系增量 ──────────────
    # dp_base = R_base_tcp @ R_tcp_camera @ dp_camera
    if c == 'w':    # 相机 Z+ 前进
        target_position += R_base_tcp @ R_tcp_camera @ np.array([0, 0,  position_delta])
        position_changed = True
    elif c == 's':  # 相机 Z- 后退
        target_position += R_base_tcp @ R_tcp_camera @ np.array([0, 0, -position_delta])
        position_changed = True
    elif c == 'a':  # 相机 X- 向左
        target_position += R_base_tcp @ R_tcp_camera @ np.array([-position_delta, 0, 0])
        position_changed = True
    elif c == 'd':  # 相机 X+ 向右
        target_position += R_base_tcp @ R_tcp_camera @ np.array([ position_delta, 0, 0])
        position_changed = True
    elif c == 'q':  # 相机 Y- 向上
        target_position += R_base_tcp @ R_tcp_camera @ np.array([0, -position_delta, 0])
        position_changed = True
    elif c == 'e':  # 相机 Y+ 向下
        target_position += R_base_tcp @ R_tcp_camera @ np.array([0,  position_delta, 0])
        position_changed = True

    # ── 姿态控制：绕相机坐标系轴旋转 ─────────────────────────
    # dR_tcp = R_tcp_camera @ dR_camera @ R_camera_tcp
    elif c == '1':
        target_rotation = target_rotation @ (R_tcp_camera @ _rot('x',  rotation_delta) @ R_camera_tcp)
        position_changed = True
    elif c == '2':
        target_rotation = target_rotation @ (R_tcp_camera @ _rot('x', -rotation_delta) @ R_camera_tcp)
        position_changed = True
    elif c == '3':
        target_rotation = target_rotation @ (R_tcp_camera @ _rot('y',  rotation_delta) @ R_camera_tcp)
        position_changed = True
    elif c == '4':
        target_rotation = target_rotation @ (R_tcp_camera @ _rot('y', -rotation_delta) @ R_camera_tcp)
        position_changed = True
    elif c == '5':
        target_rotation = target_rotation @ (R_tcp_camera @ _rot('z',  rotation_delta) @ R_camera_tcp)
        position_changed = True
    elif c == '6':
        target_rotation = target_rotation @ (R_tcp_camera @ _rot('z', -rotation_delta) @ R_camera_tcp)
        position_changed = True


def on_release(key):
    global running
    if key == keyboard.Key.esc:
        print("\n检测到ESC键，准备退出...")
        running = False
        return False


def move_to_safe_position(robot):
    print("\n" + "="*60)
    print("正在移动到安全位置...")
    print("="*60)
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


def main():
    global target_position, target_rotation, running, position_changed

    print("="*60)
    print("机械臂键盘控制程序（相机坐标系模式）")
    print("="*60)

    robot = Panthera()

    if not move_to_safe_position(robot):
        print("初始化失败，退出程序")
        return

    robot.send_get_motor_state_cmd()
    robot.motor_send_cmd()
    time.sleep(0.1)

    current_fk = robot.forward_kinematics()
    target_position = np.array(current_fk['position'])
    target_rotation = np.array(current_fk['rotation'], dtype=float)

    print(f"\n初始位置: [{target_position[0]:.3f}, {target_position[1]:.3f}, {target_position[2]:.3f}] m")
    print("\n" + "="*60)
    print("键盘控制说明（相机坐标系）：")
    print("  W/S: 相机 Z 轴前进/后退")
    print("  A/D: 相机 X 轴左移/右移")
    print("  Q/E: 相机 Y 轴上移/下移")
    print("  1/2: 绕相机 X 轴旋转 (+/-)")
    print("  3/4: 绕相机 Y 轴旋转 (+/-)")
    print("  5/6: 绕相机 Z 轴旋转 (+/-)")
    print("  ESC: 退出程序")
    print("="*60)
    print("\n开始控制，请小心操作！\n")

    listener = keyboard.Listener(on_press=on_press, on_release=on_release)
    listener.start()

    last_valid_joint_pos = robot.get_current_pos()
    control_rate = 0.01
    kp = [30.0, 50.0, 60.0, 25.0, 15.0, 10.0]
    kd = [3.0, 5.0, 6.0, 2.5, 1.5, 1.0]

    robot_gra = robot.get_Gravity()
    robot.pos_vel_tqe_kp_kd(last_valid_joint_pos, [0.0]*robot.motor_count,
                             np.array(robot_gra), kp, kd)
    time.sleep(0.2)

    try:
        while running:
            if position_changed:
                joint_pos = robot.inverse_kinematics(
                    target_position.tolist(),
                    target_rotation,
                    last_valid_joint_pos,
                    multi_init=False
                )
                if joint_pos is not None:
                    robot_gra = robot.get_Gravity()
                    robot.pos_vel_tqe_kp_kd(joint_pos, [0.0]*robot.motor_count,
                                            np.array(robot_gra), kp, kd)
                    last_valid_joint_pos = joint_pos
                else:
                    print("\r逆运动学无解，保持当前位置", end='')
                position_changed = False

            current_fk = robot.forward_kinematics()
            current_pos = current_fk['position']
            print(f"\r目标: [{target_position[0]:.3f}, {target_position[1]:.3f}, {target_position[2]:.3f}] | "
                  f"当前: [{current_pos[0]:.3f}, {current_pos[1]:.3f}, {current_pos[2]:.3f}]", end='')

            time.sleep(control_rate)

    except KeyboardInterrupt:
        print("\n\n程序被中断")
    finally:
        listener.stop()
        print("\n\n返回零位...")
        robot.Joint_Pos_Vel([0.0]*robot.motor_count, [0.5]*robot.motor_count, iswait=True)
        print("所有电机已停止")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"\n错误: {e}")
        import traceback
        traceback.print_exc()
